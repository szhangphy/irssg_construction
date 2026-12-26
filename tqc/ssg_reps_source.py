#!/usr/bin/env python3
"""
Backend adapter for little-group representation data.

This module is not the paper-layer object/graph logic. It only loads the
external SSGReps backend and rewrites its output into the strict local schema
consumed by the Python mainline.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import contextlib
import importlib.util
import io
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from msg_ops_source import (
    build_msg_primitive_ops_from_entry,
    fraction_to_json,
    full_operation_lookup_signature,
    load_msg_entry_for_label,
    mod_one_fraction,
    parse_fraction,
    spin_o3_key,
    transform_op_to_primitive_exact,
)
from rep_utils import SU2

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
DEFAULT_SSG_REPS = HERE / "SSGReps.py"
DEFAULT_SSG_MSG_PKL = DEFAULT_SSG_REPS.with_name("msg.pkl")


def _sample_point_fractions_from_kv(kv: dict[str, Any], alpha: list[Fraction]) -> list[Fraction]:
    constant_vector = [parse_fraction(value) for value in kv["constant_vector"]]
    free_matrix = [
        [parse_fraction(value) for value in row]
        for row in kv["free_matrix"]
    ]
    coordinates: list[Fraction] = []
    for row_idx, constant in enumerate(constant_vector):
        total = constant
        for col_idx, coeff in enumerate(free_matrix[row_idx]):
            total += coeff * alpha[col_idx]
        coordinates.append(total)
    return coordinates


def _stabilizer_global_indices_at_sample_point(
    point: list[Fraction],
    point_group_data: dict[str, Any],
) -> tuple[int, ...]:
    reciprocal_rotations = point_group_data.get(
        "magnetic_point_rotations",
        point_group_data["reciprocal_rotations"],
    )
    indices: list[int] = []
    for rot_idx, reciprocal_rotation in enumerate(reciprocal_rotations):
        mapped = [
            sum(Fraction(reciprocal_rotation[row][col], 1) * point[col] for col in range(3))
            for row in range(3)
        ]
        diff = [mapped[idx] - point[idx] for idx in range(3)]
        if all(value.denominator == 1 for value in diff):
            indices.append(rot_idx + 1)
    return tuple(indices)


def _sample_parameters_from_kv(
    kv: dict[str, Any],
    point_group_data: dict[str, Any],
    *,
    expected_generic_global_indices: tuple[int, ...] | None,
) -> list[Fraction]:
    alpha = [Fraction(0, 1) for _ in range(3)]
    free_parameter_indices = [int(index) - 1 for index in kv["free_parameter_indices"]]
    if not free_parameter_indices:
        return alpha
    if expected_generic_global_indices is None:
        raise ValueError("non-point k-manifold queries must provide generic_little_cogroup_indices")

    denominator = 2
    while True:
        for candidate in np.ndindex(*([denominator - 1] * len(free_parameter_indices))):
            candidate_alpha = [Fraction(0, 1) for _ in range(3)]
            for n, free_idx in enumerate(free_parameter_indices):
                candidate_alpha[free_idx] = Fraction(candidate[n] + 1, denominator)
            point = _sample_point_fractions_from_kv(kv, candidate_alpha)
            stabilizer = _stabilizer_global_indices_at_sample_point(
                point,
                point_group_data,
            )
            if stabilizer == expected_generic_global_indices:
                return candidate_alpha
        denominator += 1


def _complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _complex_matrix_pairs(matrix: Any) -> list[list[list[float]]]:
    array = np.array(matrix, dtype=complex)
    return [[_complex_pair(complex(value)) for value in row] for row in array.tolist()]


def _load_ssg_module(ssg_reps_path: Path):
    resolved = ssg_reps_path.resolve()
    module_name = f"_strict_ssg_reps_{abs(hash(str(resolved)))}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import SSGReps module from {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    module_dir = str(resolved.parent)
    with contextlib.ExitStack() as stack:
        original_sys_path = list(sys.path)
        sys.path.insert(0, module_dir)
        stack.callback(lambda: sys.path.__setitem__(slice(None), original_sys_path))
        spec.loader.exec_module(module)
    return module


def _entry_ssgnum(entry: dict[str, Any]) -> str:
    if "ssgNum" not in entry:
        raise ValueError(f"operation-table entry is missing ssgNum: {entry}")
    return str(entry["ssgNum"])


def _load_operation_entry_for_label(label: str | int, operation_table_path: Path) -> dict[str, Any]:
    return load_msg_entry_for_label(label, msg_pkl=operation_table_path)


def _resolve_operation_table_path(
    operation_table_path: Path | None,
    msg_pkl: Path | None = None,
) -> Path:
    selected = operation_table_path if operation_table_path is not None else msg_pkl
    if selected is None:
        raise ValueError("operation_table_path is required")
    return Path(selected)


def _rotation_key(rotation: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(value) for value in row) for row in rotation)


def _full_op_signature(
    rotation: tuple[tuple[int, ...], ...],
    translation: list[Fraction] | tuple[Fraction, ...],
    spin_o3: Any,
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    return (
        rotation,
        tuple(mod_one_fraction(value) for value in translation),
        spin_o3_key(spin_o3),
    )


def _translations_match_mod_integer_numeric(
    left: list[Fraction] | tuple[Fraction, ...],
    right: list[Fraction] | tuple[Fraction, ...],
    *,
    tol: float = 1e-8,
) -> bool:
    if len(left) != len(right):
        return False
    for left_value, right_value in zip(left, right):
        diff = float(Fraction(left_value) - Fraction(right_value))
        if abs(diff - round(diff)) > tol:
            return False
    return True


def _transform_little_group_op_to_primitive(
    sgnum: int,
    ssg_entry: dict[str, Any],
    rotation: Any,
    translation: Any,
) -> tuple[tuple[tuple[int, ...], ...], list[Fraction]]:
    rotation_key, translation_key = transform_op_to_primitive_exact(
        sgnum,
        ssg_entry,
        rotation,
        translation,
        context=f"SSGReps little-group op transform for SG {sgnum} ({_entry_ssgnum(ssg_entry)})",
    )
    return rotation_key, [mod_one_fraction(value) for value in translation_key]


def _primitive_operation_lookup_tables(
    primitive_ops: list[dict[str, Any]],
) -> tuple[
    dict[tuple[Any, ...], int],
    dict[
        tuple[tuple[tuple[int, ...], ...], tuple[int, tuple[float, float, float, float]]],
        list[tuple[tuple[Fraction, ...], int]],
    ],
]:
    primitive_op_index: dict[tuple[Any, ...], int] = {}
    primitive_op_candidates: dict[
        tuple[tuple[tuple[int, ...], ...], tuple[int, tuple[float, float, float, float]]],
        list[tuple[tuple[Fraction, ...], int]],
    ] = {}
    for idx, op in enumerate(primitive_ops):
        signature = full_operation_lookup_signature(
            _rotation_key(op["rotation"]),
            tuple(parse_fraction(value) for value in op["translation"]),
            op["spin_o3"],
        )
        primitive_op_index[signature] = idx
        primitive_op_candidates.setdefault((signature[0], signature[2]), []).append((signature[1], idx))
    return primitive_op_index, primitive_op_candidates


_PRIMITIVE_OPERATION_LOOKUP_CACHE: dict[
    tuple[int, int],
    tuple[
        dict[tuple[Any, ...], int],
        dict[
            tuple[tuple[tuple[int, ...], ...], tuple[int, tuple[float, float, float, float]]],
            list[tuple[tuple[Fraction, ...], int]],
        ],
    ],
] = {}


def _primitive_operation_lookup_tables_for_entry(
    sgnum: int,
    ssg_entry: dict[str, Any],
) -> tuple[
    dict[tuple[Any, ...], int],
    dict[
        tuple[tuple[tuple[int, ...], ...], tuple[int, tuple[float, float, float, float]]],
        list[tuple[tuple[Fraction, ...], int]],
    ],
]:
    cache_key = (int(sgnum), id(ssg_entry))
    cached = _PRIMITIVE_OPERATION_LOOKUP_CACHE.get(cache_key)
    if cached is not None:
        return cached
    primitive_ops = build_msg_primitive_ops_from_entry(ssg_entry, sgnum=sgnum)
    primitive_op_index_zero_based, primitive_op_candidates_zero_based = _primitive_operation_lookup_tables(primitive_ops)
    primitive_op_index = {signature: idx + 1 for signature, idx in primitive_op_index_zero_based.items()}
    primitive_op_candidates = {
        key: [(translation, idx + 1) for translation, idx in candidates]
        for key, candidates in primitive_op_candidates_zero_based.items()
    }
    cached = (primitive_op_index, primitive_op_candidates)
    _PRIMITIVE_OPERATION_LOOKUP_CACHE[cache_key] = cached
    return cached


def _resolve_primitive_operation_index(
    primitive_op_index: dict[tuple[Any, ...], int],
    primitive_op_candidates: dict[
        tuple[tuple[tuple[int, ...], ...], tuple[int, tuple[float, float, float, float]]],
        list[tuple[tuple[Fraction, ...], int]],
    ],
    rotation_key: tuple[tuple[int, ...], ...],
    translation_key: list[Fraction] | tuple[Fraction, ...],
    spin_o3: Any,
) -> tuple[int | None, tuple[Fraction, ...]]:
    op_lookup_signature = full_operation_lookup_signature(rotation_key, translation_key, spin_o3)
    operation_index = primitive_op_index.get(op_lookup_signature)
    if operation_index is not None:
        return operation_index, op_lookup_signature[1]
    fallback_matches = [
        (candidate_translation, candidate_index)
        for candidate_translation, candidate_index in primitive_op_candidates.get(
            (op_lookup_signature[0], op_lookup_signature[2]),
            (),
        )
        if _translations_match_mod_integer_numeric(translation_key, candidate_translation)
    ]
    if len(fallback_matches) == 1:
        canonical_translation_key, candidate_index = fallback_matches[0]
        return candidate_index, canonical_translation_key
    if len(fallback_matches) > 1:
        raise ValueError(
            "ambiguous primitive operation matches for little-group op "
            f"{_full_op_signature(rotation_key, translation_key, spin_o3)}"
        )
    return None, tuple(mod_one_fraction(value) for value in translation_key)


def _basis_from_ssg_little_group(
    little_group: Any,
    sgnum: int,
    ssg_entry: dict[str, Any],
    kv: dict[str, Any],
    point_group_data: dict[str, Any],
    double_su2_lifts: list[list[list[list[float]]]] | None,
) -> dict[str, Any]:
    preserve_irssg_order = bool(getattr(little_group, "irssg_direct_operations", False))
    irssg_indices = list(getattr(little_group, "irssg_operation_indices", []))
    rotation_to_index = {
        _rotation_key(rotation): idx + 1
        for idx, rotation in enumerate(point_group_data["direct_rotations"])
    }
    primitive_op_index, primitive_op_candidates = _primitive_operation_lookup_tables_for_entry(sgnum, ssg_entry)
    all_op_rows: list[dict[str, Any]] = []
    unitary_op_rows: list[dict[str, Any]] = []
    for row_idx, (time_reversal, rotation, translation, spin_o3) in enumerate(zip(
        little_group.time_reversal,
        little_group.rotC,
        little_group.tauC,
        little_group.spin,
    )):
        rotation_key, translation_key = _transform_little_group_op_to_primitive(
            sgnum,
            ssg_entry,
            rotation,
            translation,
        )
        if rotation_key not in rotation_to_index:
            raise ValueError(f"little-group rotation not found in primitive point-group data: {rotation_key}")
        operation_index, canonical_translation_key = _resolve_primitive_operation_index(
            primitive_op_index,
            primitive_op_candidates,
            rotation_key,
            translation_key,
            spin_o3,
        )
        if operation_index is None:
            raise ValueError(
                "little-group operation not found in primitive operation table: "
                f"{_full_op_signature(rotation_key, translation_key, spin_o3)}"
            )
        op_signature = _full_op_signature(rotation_key, canonical_translation_key, spin_o3)
        row = {
            "time_reversal": int(round(float(time_reversal))),
            "global_index": rotation_to_index[rotation_key],
            "operation_index": operation_index,
            "rotation": [list(row) for row in rotation_key],
            "translation": [fraction_to_json(value) for value in canonical_translation_key],
            "spin_o3": [list(row) for row in op_signature[2]],
        }
        if row_idx < len(irssg_indices):
            row["irssg_operation_index"] = int(irssg_indices[row_idx])
        all_op_rows.append(row)
        if row["time_reversal"] > 0:
            unitary_op_rows.append(row)
    if preserve_irssg_order:
        permutation = list(range(len(unitary_op_rows)))
    else:
        permutation = sorted(
            range(len(unitary_op_rows)),
            key=lambda idx: (unitary_op_rows[idx]["global_index"], unitary_op_rows[idx]["operation_index"]),
        )
    little_group_ops = [
            {
                "rotation": unitary_op_rows[idx]["rotation"],
                "translation": unitary_op_rows[idx]["translation"],
                "spin_o3": unitary_op_rows[idx]["spin_o3"],
            }
        for idx in permutation
    ]
    little_group_global_indices = [int(unitary_op_rows[idx]["global_index"]) for idx in permutation]
    little_group_operation_indices = [int(unitary_op_rows[idx]["operation_index"]) for idx in permutation]
    if preserve_irssg_order:
        magnetic_rows = list(all_op_rows)
    else:
        magnetic_rows = sorted(
            all_op_rows,
            key=lambda row: (0 if row["time_reversal"] > 0 else 1, row["global_index"], row["operation_index"]),
        )
    magnetic_little_group_ops = [
        {
            "rotation": row["rotation"],
            "translation": row["translation"],
            "spin_o3": row["spin_o3"],
            "time_reversal": row["time_reversal"],
            **(
                {"irssg_operation_index": row["irssg_operation_index"]}
                if "irssg_operation_index" in row
                else {}
            ),
        }
        for row in magnetic_rows
    ]
    magnetic_little_group_operation_indices = [
        int(row["operation_index"])
        for row in magnetic_rows
    ]
    magnetic_little_group_time_reversal = [
        int(row["time_reversal"])
        for row in magnetic_rows
    ]
    unitary_irssg_operation_indices = [
        int(unitary_op_rows[idx]["irssg_operation_index"])
        for idx in permutation
        if "irssg_operation_index" in unitary_op_rows[idx]
    ]
    magnetic_irssg_operation_indices = [
        int(row["irssg_operation_index"])
        for row in magnetic_rows
        if "irssg_operation_index" in row
    ]
    phases = [complex(value) for value in getattr(little_group, "phase", [])]
    reordered_phases = [phases[idx] for idx in permutation] if phases else []

    irreps: list[dict[str, Any]] = []
    for irrep_idx, (projective_character, linear_character, torsion, rep_degree) in enumerate(
        zip(
            little_group.character,
            getattr(little_group, "linear_character", little_group.character),
            little_group.torsion,
            little_group.rep_degree,
        ),
        start=1,
    ):
        if len(projective_character) != len(little_group_ops):
            raise ValueError(
                f"projective character length mismatch for irrep {irrep_idx}: "
                f"{len(projective_character)} vs {len(little_group_ops)}"
            )
        reordered_characters = [projective_character[idx] for idx in permutation]
        reordered_linear_characters = [linear_character[idx] for idx in permutation]
        irreps.append(
            {
                "label": f"IR{irrep_idx}",
                "characters_zero": [_complex_pair(complex(value)) for value in reordered_characters],
                "characters_with_phase": [
                    _complex_pair(complex(value))
                    for value in reordered_linear_characters
                ],
                "translations": [["0", "0", "0"] for _ in little_group_ops],
                "torsion": int(torsion),
                "rep_degree": int(rep_degree),
            }
        )

    basis = {
        "kv": dict(kv),
        "little_group_ops": little_group_ops,
        "little_group_global_indices": little_group_global_indices,
        "little_group_operation_indices": little_group_operation_indices,
        "irssg_unitary_little_group_operation_indices": unitary_irssg_operation_indices,
        "magnetic_little_group_ops": magnetic_little_group_ops,
        "magnetic_little_group_operation_indices": magnetic_little_group_operation_indices,
        "irssg_magnetic_little_group_operation_indices": magnetic_irssg_operation_indices,
        "magnetic_little_group_time_reversal": magnetic_little_group_time_reversal,
        "irssg_phase": [_complex_pair(value) for value in reordered_phases],
        "irreps": irreps,
        "character_mode": "projective_only",
        "has_antiunitary_little_group": bool(any(time < 0 for time in magnetic_little_group_time_reversal)),
    }
    if double_su2_lifts is not None:
        basis["double_su2_lifts"] = double_su2_lifts
    return basis


def _global_double_su2_lifts(
    ssg_module: Any,
    sgnum: int,
    ssg_entry: dict[str, Any],
    point_group_data: dict[str, Any],
    group_type: str,
) -> list[list[list[list[float]]]] | None:
    if group_type != "double":
        return None
    if len(point_group_data["direct_rotations"]) != len(point_group_data["point_spin_o3"]):
        raise ValueError("point_group_data direct_rotations and point_spin_o3 have inconsistent lengths")
    lifts: list[list[list[list[float]]]] = []
    for spin_o3 in point_group_data["point_spin_o3"]:
        # For improper O(3) matrices (det=-1), SU2() already uses the proper
        # part det(R) * R. Full-operation SU2 data are stored separately in
        # point_group_data["operation_su2"]; this rotation-indexed table is only
        # the canonical point-action fallback and must not collapse distinct
        # Seitz/spin operations that share the same spatial rotation.
        su2_array = np.array(SU2(np.array(spin_o3, dtype=float)), dtype=complex)
        lifts.append(_complex_matrix_pairs(su2_array))
    return lifts


def _global_double_operation_su2(
    ssg_module: Any,
    sgnum: int,
    ssg_entry: dict[str, Any],
    point_group_data: dict[str, Any],
    group_type: str,
) -> list[list[list[list[float]]]] | None:
    if group_type != "double":
        return None
    ssg_num = str(ssg_entry["ssgNum"])
    with contextlib.redirect_stdout(io.StringIO()):
        ssg = ssg_module.loadSsgGroup(ssg_num, [0.0, 0.0, 0.0], group_type, ssg_entry)
    primitive_ops = build_msg_primitive_ops_from_entry(ssg_entry, sgnum=sgnum)
    primitive_op_index, primitive_op_candidates = _primitive_operation_lookup_tables(primitive_ops)
    su2_by_operation: dict[int, np.ndarray] = {}
    for rotation, translation, spin_o3, su2 in zip(ssg.rotC, ssg.tauC, ssg.spin, ssg.su2s):
        rotation_key, translation_key = _transform_little_group_op_to_primitive(
            sgnum,
            ssg_entry,
            rotation,
            translation,
        )
        operation_index, canonical_translation_key = _resolve_primitive_operation_index(
            primitive_op_index,
            primitive_op_candidates,
            rotation_key,
            translation_key,
            spin_o3,
        )
        op_signature = _full_op_signature(rotation_key, canonical_translation_key, spin_o3)
        if operation_index is None:
            raise ValueError(f"missing primitive operation for SU2 lift signature {op_signature}")
        su2_array = np.array(su2, dtype=complex)
        existing = su2_by_operation.get(operation_index)
        if existing is not None:
            if np.linalg.norm(existing - su2_array) > 1e-4 and np.linalg.norm(existing + su2_array) > 1e-4:
                raise ValueError(
                    f"SSGReps returned inconsistent SU2 lifts for primitive full operation {op_signature}"
                )
            continue
        su2_by_operation[operation_index] = su2_array
    operation_su2: list[list[list[list[float]]]] = []
    for idx in range(len(point_group_data["operation_rotations"])):
        if idx not in su2_by_operation:
            raise ValueError(f"missing SSGReps SU2 lift for primitive operation index {idx}")
        operation_su2.append(_complex_matrix_pairs(su2_by_operation[idx]))
    return operation_su2


def query_basis_from_ssg_at_kv(
    sgnum: int,
    kv: dict[str, Any],
    point_group_data: dict[str, Any],
    *,
    ssg_reps_path: Path,
    operation_table_path: Path | None = None,
    operation_label: str | int | None = None,
    msg_pkl: Path | None = None,
    msg_label: str | int | None = None,
    group_type: str,
    optimize: bool,
    expected_generic_global_indices: tuple[int, ...] | None,
    double_su2_lifts: list[list[list[list[float]]]] | None = None,
    preloaded_ssg_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ssg_module = _load_ssg_module(ssg_reps_path)
    selected_table = _resolve_operation_table_path(operation_table_path, msg_pkl)
    selected_label = operation_label if operation_label is not None else msg_label
    if selected_label is None:
        raise ValueError("query_basis_from_ssg_at_kv requires an explicit material operation label")
    if preloaded_ssg_entry is None:
        ssg_entry = _load_operation_entry_for_label(selected_label, selected_table)
    else:
        ssg_entry = preloaded_ssg_entry
        if str(ssg_entry["ssgNum"]) != str(selected_label):
            raise ValueError(
                "preloaded operation-table entry does not match requested operation_label: "
                f"{ssg_entry['ssgNum']!r} vs {selected_label!r}"
            )
    ssg_num = str(ssg_entry["ssgNum"])
    alpha = _sample_parameters_from_kv(
        kv,
        point_group_data,
        expected_generic_global_indices=expected_generic_global_indices,
    )
    sample_point = [float(value) for value in _sample_point_fractions_from_kv(kv, alpha)]
    with contextlib.redirect_stdout(io.StringIO()):
        little_group = ssg_module.load_little_group(
            ssg_num,
            sample_point,
            optimize,
            group_type,
            ssg_entry,
        )
    return _basis_from_ssg_little_group(
        little_group,
        int(sgnum),
        ssg_entry,
        kv,
        point_group_data,
        double_su2_lifts,
    )


def _query_basis_worker(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": str(payload["label"]),
        "nfree": int(payload["nfree"]),
        "geometry_metadata": dict(payload["geometry_metadata"]),
        "basis": query_basis_from_ssg_at_kv(
            int(payload["sgnum"]),
            dict(payload["kv"]),
            dict(payload["point_group_data"]),
            ssg_reps_path=Path(payload["ssg_reps_path"]),
            operation_table_path=Path(payload.get("operation_table_path") or payload["msg_pkl"]),
            operation_label=str(payload.get("operation_label") or payload["msg_label"]),
            group_type=str(payload["group_type"]),
            optimize=bool(payload["optimize"]),
            expected_generic_global_indices=tuple(payload["expected_generic_global_indices"])
            if payload["expected_generic_global_indices"] is not None
            else None,
            double_su2_lifts=payload["double_su2_lifts"],
            preloaded_ssg_entry=payload["ssg_entry"],
        ),
    }


def build_representations_from_ssg(
    geometry_payload: dict[str, Any],
    *,
    ssg_reps_path: Path,
    operation_table_path: Path | None = None,
    operation_label: str | int | None = None,
    msg_pkl: Path | None = None,
    msg_label: str | int | None = None,
    group_type: str,
    optimize: bool,
    workers: int = 1,
) -> dict[str, Any]:
    if "point_group_data" not in geometry_payload:
        raise ValueError("geometry payload must contain point_group_data")
    if "k_labels" not in geometry_payload:
        raise ValueError("geometry payload must contain k_labels")

    ssg_module = _load_ssg_module(ssg_reps_path)
    selected_table = _resolve_operation_table_path(operation_table_path, msg_pkl)
    metadata_label = geometry_payload.get("metadata", {}).get("operation_label")
    if metadata_label is None:
        metadata_label = geometry_payload.get("metadata", {}).get("msg_label")
    selected_label = operation_label if operation_label is not None else (msg_label if msg_label is not None else metadata_label)
    if selected_label is None:
        raise ValueError("geometry payload metadata is missing operation_label; expected a material operation label")
    ssg_entry = _load_operation_entry_for_label(selected_label, selected_table)
    double_su2_lifts = _global_double_su2_lifts(
        ssg_module,
        int(geometry_payload["sgnum"]),
        ssg_entry,
        geometry_payload["point_group_data"],
        group_type,
    )
    operation_su2 = _global_double_operation_su2(
        ssg_module,
        int(geometry_payload["sgnum"]),
        ssg_entry,
        geometry_payload["point_group_data"],
        group_type,
    )
    if operation_su2 is not None:
        geometry_payload = dict(geometry_payload)
        point_group_data = dict(geometry_payload["point_group_data"])
        point_group_data["operation_su2"] = operation_su2
        geometry_payload["point_group_data"] = point_group_data

    tasks: list[dict[str, Any]] = []
    for entry in geometry_payload["k_labels"]:
        if "geometry_metadata" not in entry:
            raise ValueError(f"geometry k-label entry {entry['label']} is missing geometry_metadata")
        kv = dict(entry["basis"]["kv"])
        geometry_metadata = dict(entry["geometry_metadata"])
        if "generic_little_cogroup_indices" not in geometry_metadata:
            raise ValueError(
                f"geometry k-label entry {entry['label']} is missing generic_little_cogroup_indices"
            )
        expected_generic_global_indices = tuple(
            int(value) for value in geometry_metadata["generic_little_cogroup_indices"]
        ) or None
        tasks.append(
            {
                "label": str(entry["label"]),
                "nfree": int(entry["nfree"]),
                "geometry_metadata": geometry_metadata,
                "kv": kv,
                "sgnum": int(geometry_payload["sgnum"]),
                "point_group_data": geometry_payload["point_group_data"],
                "ssg_reps_path": str(ssg_reps_path),
                "operation_table_path": str(selected_table),
                "operation_label": str(ssg_entry["ssgNum"]),
                "group_type": group_type,
                "optimize": bool(optimize),
                "expected_generic_global_indices": expected_generic_global_indices,
                "double_su2_lifts": double_su2_lifts,
                "ssg_entry": ssg_entry,
            }
        )
    worker_count = max(1, int(workers))
    if worker_count == 1 or len(tasks) <= 1:
        merged_k_labels = [_query_basis_worker(task) for task in tasks]
    else:
        with futures.ProcessPoolExecutor(max_workers=worker_count) as executor:
            merged_k_labels = list(executor.map(_query_basis_worker, tasks))

    merged = dict(geometry_payload)
    merged["k_labels"] = merged_k_labels
    if "metadata" not in merged:
        raise ValueError("geometry payload must contain metadata")
    metadata = dict(merged["metadata"])
    if str(metadata.get("operation_source", "")).startswith("IRSSG get_ssg_op"):
        metadata["representation_source"] = (
            "IRSSG-operation-table direct little-group characters; "
            "little-group test and phase convention follow IRSSG kgroup/get_ch_from_op"
        )
    else:
        metadata["representation_source"] = "SSGReps exact little-group characters from primitive-basis k-point coordinates"
    metadata["representation_backend"] = str(ssg_reps_path)
    metadata["representation_operation_table"] = str(selected_table)
    metadata["representation_operation_label"] = str(ssg_entry["ssgNum"])
    metadata["representation_group_type"] = group_type
    metadata["representation_optimize"] = bool(optimize)
    merged["metadata"] = metadata
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fill primitive-basis geometry JSON with exact little-group characters from SSGReps."
    )
    parser.add_argument("input", type=Path, help="Input JSON with sgnum, point_group_data, and k_labels geometry.")
    parser.add_argument("output", type=Path, help="Output JSON with merged geometry + SSGReps representations.")
    parser.add_argument("--ssg-reps", type=Path, default=DEFAULT_SSG_REPS, help="Path to SSGReps.py.")
    parser.add_argument(
        "--operation-table",
        type=Path,
        default=None,
        help="Path to the material operation table consumed by SSGReps.",
    )
    parser.add_argument(
        "--operation-label",
        default=None,
        help="Material operation-table label. Defaults to metadata.operation_label or metadata.msg_label.",
    )
    parser.add_argument("--msg-pkl", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--group-type",
        choices=("single", "double"),
        default="single",
        help="Representation type requested from SSGReps.",
    )
    parser.add_argument("--optimize", action="store_true", help="Enable SSGReps beautify/optimize flag.")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for independent k-label representation queries.",
    )
    args = parser.parse_args()

    geometry_payload = json.loads(args.input.read_text(encoding="utf-8"))
    merged = build_representations_from_ssg(
        geometry_payload,
        ssg_reps_path=args.ssg_reps,
        operation_table_path=args.operation_table or args.msg_pkl or DEFAULT_SSG_MSG_PKL,
        operation_label=args.operation_label,
        group_type=args.group_type,
        optimize=args.optimize,
        workers=args.workers,
    )
    args.output.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
