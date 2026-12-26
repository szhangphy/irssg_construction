#!/usr/bin/env python3
"""
Backend adapter for little-group representation data.

This module is not the paper-layer object/graph logic. It only loads the
external SSGReps backend and rewrites its output into the strict local schema
consumed by the Python mainline.
"""
from __future__ import annotations

import argparse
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
        raise ValueError(f"msg.pkl entry is missing ssgNum: {entry}")
    return str(entry["ssgNum"])


def _load_msg_entry_for_label(label: str | int, msg_pkl: Path) -> dict[str, Any]:
    return load_msg_entry_for_label(label, msg_pkl=msg_pkl)


def _load_ssg_entry_for_label(label: str | int, msg_pkl: Path) -> dict[str, Any]:
    return _load_msg_entry_for_label(label, msg_pkl)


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
    rotation_to_index = {
        _rotation_key(rotation): idx + 1
        for idx, rotation in enumerate(point_group_data["direct_rotations"])
    }
    primitive_op_index, primitive_op_candidates = _primitive_operation_lookup_tables_for_entry(sgnum, ssg_entry)
    all_op_rows: list[dict[str, Any]] = []
    unitary_op_rows: list[dict[str, Any]] = []
    for time_reversal, rotation, translation, spin_o3 in zip(
        little_group.time_reversal,
        little_group.rotC,
        little_group.tauC,
        little_group.spin,
    ):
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
        all_op_rows.append(row)
        if row["time_reversal"] > 0:
            unitary_op_rows.append(row)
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
    magnetic_little_group_ops = [
        {
            "rotation": row["rotation"],
            "translation": row["translation"],
            "spin_o3": row["spin_o3"],
            "time_reversal": row["time_reversal"],
        }
        for row in sorted(
            all_op_rows,
            key=lambda row: (0 if row["time_reversal"] > 0 else 1, row["global_index"], row["operation_index"]),
        )
    ]
    magnetic_little_group_operation_indices = [
        int(row["operation_index"])
        for row in sorted(
            all_op_rows,
            key=lambda row: (0 if row["time_reversal"] > 0 else 1, row["global_index"], row["operation_index"]),
        )
    ]
    magnetic_little_group_time_reversal = [
        int(row["time_reversal"])
        for row in sorted(
            all_op_rows,
            key=lambda row: (0 if row["time_reversal"] > 0 else 1, row["global_index"], row["operation_index"]),
        )
    ]

    irreps: list[dict[str, Any]] = []
    for irrep_idx, (projective_character, torsion, rep_degree) in enumerate(
        zip(
            little_group.character,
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
        irreps.append(
            {
                "label": f"IR{irrep_idx}",
                "characters_zero": [_complex_pair(complex(value)) for value in reordered_characters],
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
        "magnetic_little_group_ops": magnetic_little_group_ops,
        "magnetic_little_group_operation_indices": magnetic_little_group_operation_indices,
        "magnetic_little_group_time_reversal": magnetic_little_group_time_reversal,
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
            if np.linalg.norm(existing - su2_array) > 1e-6 and np.linalg.norm(existing + su2_array) > 1e-6:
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
    msg_pkl: Path,
    msg_label: str | int | None = None,
    group_type: str,
    optimize: bool,
    expected_generic_global_indices: tuple[int, ...] | None,
    double_su2_lifts: list[list[list[list[float]]]] | None = None,
    preloaded_ssg_entry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ssg_module = _load_ssg_module(ssg_reps_path)
    if msg_label is None:
        raise ValueError("query_basis_from_ssg_at_kv requires an explicit complete ssgNum msg_label")
    if preloaded_ssg_entry is None:
        ssg_entry = _load_ssg_entry_for_label(msg_label, msg_pkl)
    else:
        ssg_entry = preloaded_ssg_entry
        if str(ssg_entry["ssgNum"]) != str(msg_label):
            raise ValueError(
                "preloaded SSG entry does not match requested msg_label: "
                f"{ssg_entry['ssgNum']!r} vs {msg_label!r}"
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


def build_representations_from_ssg(
    geometry_payload: dict[str, Any],
    *,
    ssg_reps_path: Path,
    msg_pkl: Path,
    msg_label: str | int | None = None,
    group_type: str,
    optimize: bool,
) -> dict[str, Any]:
    if "point_group_data" not in geometry_payload:
        raise ValueError("geometry payload must contain point_group_data")
    if "k_labels" not in geometry_payload:
        raise ValueError("geometry payload must contain k_labels")

    ssg_module = _load_ssg_module(ssg_reps_path)
    selected_msg_label = msg_label if msg_label is not None else geometry_payload.get("metadata", {}).get("msg_label")
    if selected_msg_label is None:
        raise ValueError("geometry payload metadata is missing msg_label; expected a complete spin-group ssgNum")
    ssg_entry = _load_ssg_entry_for_label(selected_msg_label, msg_pkl)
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

    merged_k_labels = []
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
        merged_k_labels.append(
            {
                "label": str(entry["label"]),
                "nfree": int(entry["nfree"]),
                "geometry_metadata": geometry_metadata,
                "basis": query_basis_from_ssg_at_kv(
                    int(geometry_payload["sgnum"]),
                    kv,
                    geometry_payload["point_group_data"],
                    ssg_reps_path=ssg_reps_path,
                    msg_pkl=msg_pkl,
                    msg_label=str(ssg_entry["ssgNum"]),
                    group_type=group_type,
                    optimize=optimize,
                    expected_generic_global_indices=expected_generic_global_indices,
                    double_su2_lifts=double_su2_lifts,
                    preloaded_ssg_entry=ssg_entry,
                ),
            }
        )

    merged = dict(geometry_payload)
    merged["k_labels"] = merged_k_labels
    if "metadata" not in merged:
        raise ValueError("geometry payload must contain metadata")
    metadata = dict(merged["metadata"])
    metadata["representation_source"] = "SSGReps exact little-group characters from primitive-basis k-point coordinates"
    metadata["representation_backend"] = str(ssg_reps_path)
    metadata["representation_msg_pkl"] = str(msg_pkl)
    metadata["representation_msg_label"] = str(ssg_entry["ssgNum"])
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
    parser.add_argument("--msg-pkl", type=Path, default=DEFAULT_SSG_MSG_PKL, help="Path to the SSGReps msg.pkl.")
    parser.add_argument(
        "--group-type",
        choices=("single", "double"),
        default="single",
        help="Representation type requested from SSGReps.",
    )
    parser.add_argument("--optimize", action="store_true", help="Enable SSGReps beautify/optimize flag.")
    args = parser.parse_args()

    geometry_payload = json.loads(args.input.read_text(encoding="utf-8"))
    merged = build_representations_from_ssg(
        geometry_payload,
        ssg_reps_path=args.ssg_reps,
        msg_pkl=args.msg_pkl,
        group_type=args.group_type,
        optimize=args.optimize,
    )
    args.output.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
