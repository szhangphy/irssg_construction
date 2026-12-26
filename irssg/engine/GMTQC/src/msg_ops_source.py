#!/usr/bin/env python3
"""
Primitive-operation source adapter.

This module loads and normalizes the external MSG/SG operation data used by the
strict Python mainline. It is an input adapter, not part of the paper-layer
graph logic.
"""
from __future__ import annotations

import os
import pickle
import copy
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent
CRYSTALLOGRAPHIC_FLOAT_MAX_DENOMINATOR = 72
CRYSTALLOGRAPHIC_FLOAT_TOLERANCE = 1e-7


def fraction_from_legacy_float(value: float) -> Fraction:
    """Decode a legacy crystallographic float as a bounded exact rational."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"cannot parse non-finite float as a rational number: {value}")
    if value == 0.0:
        return Fraction(0, 1)
    candidate = Fraction(value).limit_denominator(CRYSTALLOGRAPHIC_FLOAT_MAX_DENOMINATOR)
    if abs(float(candidate) - value) <= CRYSTALLOGRAPHIC_FLOAT_TOLERANCE:
        return candidate
    raise ValueError(
        f"legacy crystallographic float {value!r} is not within "
        f"{CRYSTALLOGRAPHIC_FLOAT_TOLERANCE:g} of a rational with denominator <= "
        f"{CRYSTALLOGRAPHIC_FLOAT_MAX_DENOMINATOR}; refusing to use the exact "
        "binary float in a group closure"
    )


def parse_fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value), 1)
    if isinstance(value, (float, np.floating)):
        return fraction_from_legacy_float(float(value))
    text = str(value).strip()
    if "//" in text:
        left, right = text.split("//", 1)
        return Fraction(int(left), int(right))
    if any(marker in text for marker in (".", "e", "E")):
        return fraction_from_legacy_float(float(text))
    return Fraction(text)


def fraction_to_json(value: Fraction) -> str:
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def mod_one_fraction(value: Fraction) -> Fraction:
    reduced = value % 1
    if reduced < 0:
        reduced += 1
    if reduced == 1:
        return Fraction(0, 1)
    return reduced


def identity_rotation(dim: int = 3) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(1 if row == col else 0 for col in range(dim)) for row in range(dim))


def rotation_key(rotation: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(v) for v in row) for row in rotation)


def _canonical_float(value: float, *, digits: int = 12) -> float:
    rounded = round(float(value), digits)
    if abs(rounded) < 10 ** (-digits):
        return 0.0
    if rounded == -0.0:
        return 0.0
    return rounded


def spin_o3_key(spin_o3: Any) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(_canonical_float(value) for value in row) for row in spin_o3)


def spin_time_reversal_sign(spin_o3: Any) -> int:
    det = float(np.linalg.det(np.array(spin_o3, dtype=float)))
    sign = int(round(det))
    if sign not in (-1, 1) or abs(det - sign) > 1e-6:
        raise ValueError(f"spin O3 matrix does not have determinant +/-1: det={det}, spin_o3={spin_o3}")
    return sign


def translation_key(translation: Any) -> tuple[Fraction, ...]:
    return tuple(mod_one_fraction(parse_fraction(v)) for v in translation)


def _fraction_sort_key(values: tuple[Fraction, ...]) -> tuple[tuple[int, int], ...]:
    return tuple((value.numerator, value.denominator) for value in values)


def _matrix_to_fraction(matrix: Any) -> list[list[Fraction]]:
    array = np.array(matrix, dtype=object)
    if array.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {array.shape}")
    return [
        [parse_fraction(value.item() if hasattr(value, "item") else value) for value in row]
        for row in array.tolist()
    ]


def _matrix_to_float(matrix: Any) -> list[list[float]]:
    array = np.array(matrix, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {array.shape}")
    return [[float(value) for value in row] for row in array.tolist()]


def _vector_to_fraction(vector: Any) -> list[Fraction]:
    array = np.array(vector, dtype=object).reshape(-1)
    return [parse_fraction(value.item() if hasattr(value, "item") else value) for value in array.tolist()]


def _matmul_fraction(left: list[list[Fraction]], right: list[list[Fraction]]) -> list[list[Fraction]]:
    if not left or not right:
        return [[] for _ in left]
    return [
        [
            sum(left[row][mid] * right[mid][col] for mid in range(len(right)))
            for col in range(len(right[0]))
        ]
        for row in range(len(left))
    ]


def _matvec_fraction(matrix: list[list[Fraction]], vector: list[Fraction]) -> list[Fraction]:
    return [
        sum(matrix[row][col] * vector[col] for col in range(len(vector)))
        for row in range(len(matrix))
    ]


def _matmul_float(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    if not left or not right:
        return [[] for _ in left]
    return [
        [
            sum(left[row][mid] * right[mid][col] for mid in range(len(right)))
            for col in range(len(right[0]))
        ]
        for row in range(len(left))
    ]


def _matmul_spin_o3(
    left: tuple[tuple[float, ...], ...],
    right: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(
            _canonical_float(
                sum(left[row][mid] * right[mid][col] for mid in range(3))
            )
            for col in range(3)
        )
        for row in range(3)
    )


def _so3_quaternion_key(
    proper_rotation: np.ndarray,
    *,
    digits: int = 10,
) -> tuple[float, float, float, float]:
    trace = float(proper_rotation[0, 0] + proper_rotation[1, 1] + proper_rotation[2, 2])
    if trace > 0.0:
        scale = math.sqrt(max(trace + 1.0, 0.0)) * 2.0
        quaternion = np.array(
            [
                0.25 * scale,
                (proper_rotation[2, 1] - proper_rotation[1, 2]) / scale,
                (proper_rotation[0, 2] - proper_rotation[2, 0]) / scale,
                (proper_rotation[1, 0] - proper_rotation[0, 1]) / scale,
            ],
            dtype=float,
        )
    elif proper_rotation[0, 0] > proper_rotation[1, 1] and proper_rotation[0, 0] > proper_rotation[2, 2]:
        scale = math.sqrt(max(1.0 + proper_rotation[0, 0] - proper_rotation[1, 1] - proper_rotation[2, 2], 0.0)) * 2.0
        quaternion = np.array(
            [
                (proper_rotation[2, 1] - proper_rotation[1, 2]) / scale,
                0.25 * scale,
                (proper_rotation[0, 1] + proper_rotation[1, 0]) / scale,
                (proper_rotation[0, 2] + proper_rotation[2, 0]) / scale,
            ],
            dtype=float,
        )
    elif proper_rotation[1, 1] > proper_rotation[2, 2]:
        scale = math.sqrt(max(1.0 + proper_rotation[1, 1] - proper_rotation[0, 0] - proper_rotation[2, 2], 0.0)) * 2.0
        quaternion = np.array(
            [
                (proper_rotation[0, 2] - proper_rotation[2, 0]) / scale,
                (proper_rotation[0, 1] + proper_rotation[1, 0]) / scale,
                0.25 * scale,
                (proper_rotation[1, 2] + proper_rotation[2, 1]) / scale,
            ],
            dtype=float,
        )
    else:
        scale = math.sqrt(max(1.0 + proper_rotation[2, 2] - proper_rotation[0, 0] - proper_rotation[1, 1], 0.0)) * 2.0
        quaternion = np.array(
            [
                (proper_rotation[1, 0] - proper_rotation[0, 1]) / scale,
                (proper_rotation[0, 2] + proper_rotation[2, 0]) / scale,
                (proper_rotation[1, 2] + proper_rotation[2, 1]) / scale,
                0.25 * scale,
            ],
            dtype=float,
        )
    norm = float(np.linalg.norm(quaternion))
    if norm == 0.0:
        raise ValueError(f"failed to build a unit quaternion for proper rotation {proper_rotation}")
    quaternion /= norm
    for value in quaternion:
        if abs(value) <= 10 ** (-digits):
            continue
        if value < 0:
            quaternion = -quaternion
        break
    return tuple(_canonical_float(value, digits=digits) for value in quaternion)


def _spin_o3_equivalence_key(
    spin_o3: Any,
    *,
    digits: int = 10,
) -> tuple[int, tuple[float, float, float, float]]:
    matrix = np.array(spin_o3_key(spin_o3), dtype=float)
    sign = spin_time_reversal_sign(matrix)
    proper_rotation = matrix if sign > 0 else -matrix
    return sign, _so3_quaternion_key(proper_rotation, digits=digits)


def full_operation_lookup_signature(
    rotation: Any,
    translation: Any,
    spin_o3: Any,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[Fraction, ...],
    tuple[int, tuple[float, float, float, float]],
]:
    return (
        rotation_key(rotation),
        translation_key(translation),
        _spin_o3_equivalence_key(spin_o3),
    )


def _matrix_inverse_3x3_fraction(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("expected a 3x3 matrix for exact inverse")
    a = matrix
    det = (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )
    if det == 0:
        raise ValueError("cannot invert a singular 3x3 transform")
    cofactors: list[list[Fraction]] = []
    for row in range(3):
        cofactor_row: list[Fraction] = []
        minor_rows = [idx for idx in range(3) if idx != row]
        for col in range(3):
            minor_cols = [idx for idx in range(3) if idx != col]
            minor_det = (
                a[minor_rows[0]][minor_cols[0]] * a[minor_rows[1]][minor_cols[1]]
                - a[minor_rows[0]][minor_cols[1]] * a[minor_rows[1]][minor_cols[0]]
            )
            cofactor_row.append((Fraction(-1, 1) if (row + col) % 2 else Fraction(1, 1)) * minor_det)
        cofactors.append(cofactor_row)
    return [[cofactors[col][row] / det for col in range(3)] for row in range(3)]


def _transpose_float(matrix: tuple[tuple[float, ...], ...]) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(_canonical_float(matrix[col][row]) for col in range(len(matrix)))
        for row in range(len(matrix))
    )


def _require_integer_matrix(matrix: list[list[Fraction]], *, context: str) -> list[list[int]]:
    out: list[list[int]] = []
    for row in matrix:
        out_row: list[int] = []
        for value in row:
            if value.denominator != 1:
                raise ValueError(f"{context} produced non-integer rotation entry {value}")
            out_row.append(int(value))
        out.append(out_row)
    return out


def _integer_inverse_rotation(rotation: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    inverse = _matrix_inverse_3x3_fraction([
        [Fraction(value, 1) for value in row]
        for row in rotation
    ])
    return rotation_key(_require_integer_matrix(inverse, context="rotation inverse"))


def primitive_basis_matrix(sgnum: int) -> list[list[Fraction]]:
    _lattice, primitive_basis = identify_sg_lattice(int(sgnum))
    return _matrix_to_fraction(primitive_basis)


def primitive_chart_bz_metric(sgnum: int) -> list[list[Fraction]]:
    primitive_basis = primitive_basis_matrix(int(sgnum))
    inverse = _matrix_inverse_3x3_fraction(primitive_basis)
    return [
        [
            sum(inverse[axis][row] * inverse[axis][col] for axis in range(3))
            for col in range(3)
        ]
        for row in range(3)
    ]


def primitive_chart_bz_metric_from_msg_entry(
    sgnum: int,
    entry: dict[str, Any],
) -> list[list[Fraction]]:
    transform, inverse = exact_primitive_transform_from_msg_entry(int(sgnum), entry)
    return [
        [
            sum(inverse[axis][row] * inverse[axis][col] for axis in range(3))
            for col in range(3)
        ]
        for row in range(3)
    ]


def exact_primitive_transform_from_msg_entry(
    sgnum: int,
    entry: dict[str, Any],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    primitive_basis = primitive_basis_matrix(int(sgnum))
    super_cell = _matrix_to_fraction(entry["superCell"])
    transform = _matmul_fraction(primitive_basis, super_cell)
    return transform, _matrix_inverse_3x3_fraction(transform)


def transform_op_to_primitive_exact(
    sgnum: int,
    entry: dict[str, Any],
    rotation: Any,
    translation: Any,
    *,
    context: str,
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]]:
    transform, inv_transform = exact_primitive_transform_from_msg_entry(int(sgnum), entry)
    rotation_matrix = _matrix_to_fraction(rotation)
    translation_vector = _vector_to_fraction(translation)
    rotation_primitive = _matmul_fraction(
        _matmul_fraction(inv_transform, rotation_matrix),
        transform,
    )
    translation_primitive = _matvec_fraction(inv_transform, translation_vector)
    return (
        rotation_key(_require_integer_matrix(rotation_primitive, context=context)),
        tuple(mod_one_fraction(value) for value in translation_primitive),
    )


def _reciprocal_rotation(rotation: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    inverse = _integer_inverse_rotation(rotation)
    return rotation_key([[inverse[col][row] for col in range(3)] for row in range(3)])


def identify_sg_lattice(gid: int) -> tuple[str, np.ndarray]:
    sg_tric_p = {1, 2}
    sg_mono_p = {3, 4, 6, 7, 10, 11, 13, 14}
    sg_mono_b = {5, 8, 9, 12, 15}
    sg_orth_p = {
        16, 17, 18, 19, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 47,
        48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
    }
    sg_orth_b1 = {20, 21, 35, 36, 37, 63, 64, 65, 66, 67, 68}
    sg_orth_b2 = {38, 39, 40, 41}
    sg_orth_f = {22, 42, 43, 69, 70}
    sg_orth_i = {23, 24, 44, 45, 46, 71, 72, 73, 74}
    sg_tetr_p = {
        75, 76, 77, 78, 81, 83, 84, 85, 86, 89, 90, 91, 92, 93, 94,
        95, 96, 99, 100, 101, 102, 103, 104, 105, 106, 111, 112, 113,
        114, 115, 116, 117, 118, 123, 124, 125, 126, 127, 128, 129,
        130, 131, 132, 133, 134, 135, 136, 137, 138,
    }
    sg_tetr_i = {79, 80, 82, 87, 88, 97, 98, 107, 108, 109, 110, 119, 120, 121, 122, 139, 140, 141, 142}
    sg_trig_p = {146, 148, 155, 160, 161, 166, 167}
    sg_hexa_p = {
        143, 144, 145, 147, 149, 150, 151, 152, 153, 154, 156, 157,
        158, 159, 162, 163, 164, 165, 168, 169, 170, 171, 172, 173,
        174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185,
        186, 187, 188, 189, 190, 191, 192, 193, 194,
    }
    sg_cub_p = {195, 198, 200, 201, 205, 207, 208, 212, 213, 215, 218, 221, 222, 223, 224}
    sg_cub_f = {196, 202, 203, 209, 210, 216, 219, 225, 226, 227, 228}
    sg_cub_i = {197, 199, 204, 206, 211, 214, 217, 220, 229, 230}

    if gid in sg_tric_p | sg_mono_p | sg_orth_p | sg_tetr_p | sg_hexa_p | sg_cub_p:
        lattice = "P"
        prim_vec = np.array(
            [
                [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
                [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)],
                [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)],
            ],
            dtype=object,
        )
    elif gid in sg_mono_b | sg_orth_b1:
        lattice = "B"
        prim_vec = np.array(
            [
                [Fraction(1, 2), Fraction(-1, 2), Fraction(0, 1)],
                [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)],
                [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)],
            ],
            dtype=object,
        )
    elif gid in sg_orth_b2:
        lattice = "B2"
        prim_vec = np.array(
            [
                [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
                [Fraction(0, 1), Fraction(1, 2), Fraction(1, 2)],
                [Fraction(0, 1), Fraction(-1, 2), Fraction(1, 2)],
            ],
            dtype=object,
        )
    elif gid in sg_orth_i | sg_tetr_i | sg_cub_i:
        lattice = "I"
        prim_vec = np.array(
            [
                [Fraction(-1, 2), Fraction(1, 2), Fraction(1, 2)],
                [Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2)],
                [Fraction(1, 2), Fraction(1, 2), Fraction(-1, 2)],
            ],
            dtype=object,
        )
    elif gid in sg_orth_f | sg_cub_f:
        lattice = "F"
        prim_vec = np.array(
            [
                [Fraction(0, 1), Fraction(1, 2), Fraction(1, 2)],
                [Fraction(1, 2), Fraction(0, 1), Fraction(1, 2)],
                [Fraction(1, 2), Fraction(1, 2), Fraction(0, 1)],
            ],
            dtype=object,
        )
    elif gid in sg_trig_p:
        lattice = "R"
        prim_vec = np.array(
            [
                [Fraction(2, 3), Fraction(1, 3), Fraction(1, 3)],
                [Fraction(-1, 3), Fraction(1, 3), Fraction(1, 3)],
                [Fraction(-1, 3), Fraction(-2, 3), Fraction(1, 3)],
            ],
            dtype=object,
        )
    else:
        raise ValueError(f"Unsupported SG number for lattice lookup: {gid}")
    return lattice, prim_vec.T


def default_msg_pkl_candidates() -> list[Path]:
    candidates: list[Path] = []
    env_value = os.environ.get("MSG_PKL")
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.extend(
        [
            HERE / "msg.pkl",
            ROOT_DIR / "msg.pkl",
        ]
    )
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        resolved = path.expanduser()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def resolve_msg_pkl_path(msg_pkl: Path | None = None) -> Path:
    candidates = [msg_pkl] if msg_pkl is not None else []
    candidates.extend(default_msg_pkl_candidates())
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate
    joined = ", ".join(str(path) for path in default_msg_pkl_candidates())
    raise FileNotFoundError(
        "Could not find msg.pkl for msg-based primitive operations. "
        f"Searched: {joined}"
    )


def _unique_match(values: list[Any], *, context: str) -> Any:
    if len(values) != 1:
        raise ValueError(f"{context}: expected a unique match, found {len(values)}")
    (match,) = values
    return match


def entry_ssgnum(entry: dict[str, Any]) -> str:
    if "ssgNum" not in entry:
        raise ValueError(f"msg.pkl entry is missing ssgNum: {entry}")
    return str(entry["ssgNum"])


def sgnum_from_msg_label(label: str | int) -> int:
    return int(str(label).split(".", 1)[0])


def sgnum_from_msg_entry(entry: dict[str, Any]) -> int:
    if "Gid" in entry:
        return int(entry["Gid"])
    return sgnum_from_msg_label(str(entry["ssgNum"]))


def _load_msg_entries(msg_pkl: Path | None = None) -> tuple[Path, list[dict[str, Any]]]:
    path = resolve_msg_pkl_path(msg_pkl)
    with path.open("rb") as handle:
        entries = pickle.load(handle)
    return path, entries


def _matches_for_sg(entries: list[dict[str, Any]], sgnum: int) -> list[dict[str, Any]]:
    return [
        entry
        for entry in entries
        if str(entry.get("Gid", "")) == str(sgnum)
        or entry_ssgnum(entry).split(".", 1)[0] == str(sgnum)
    ]


def _conventional_sg_entry(entries: list[dict[str, Any]], sgnum: int) -> dict[str, Any]:
    matches = _matches_for_sg(entries, sgnum)
    if not matches:
        raise KeyError(f"SG {sgnum} not found in msg.pkl")
    if len(matches) == 1:
        return _unique_match(matches, context=f"msg.pkl entry for SG {sgnum}")

    conventional_entries = [
        entry for entry in matches
        if entry_ssgnum(entry).split(".")[1:2] == ["1"]
        and entry_ssgnum(entry).split(".")[-1:] == ["1000"]
    ]
    if conventional_entries:
        return _unique_match(
            conventional_entries,
            context=f"unique conventional msg.pkl entry for SG {sgnum}",
        )
    raise ValueError(f"Multiple msg.pkl entries found for SG {sgnum}: {[entry_ssgnum(entry) for entry in matches]}")


def load_msg_entry_for_sgnum(sgnum: int, *, msg_pkl: Path | None = None) -> dict[str, Any]:
    _path, entries = _load_msg_entries(msg_pkl)
    return _conventional_sg_entry(entries, int(sgnum))


def load_msg_entry_for_label(label: str | int, *, msg_pkl: Path | None = None) -> dict[str, Any]:
    path, entries = _load_msg_entries(msg_pkl)
    ssgnum = str(label)
    matches = [entry for entry in entries if entry_ssgnum(entry) == ssgnum]
    if not matches:
        raise KeyError(f"exact spin-group ssgNum {ssgnum!r} not found in {path}")
    return _unique_match(matches, context=f"exact spin-group ssgNum {ssgnum}")


def load_msg_entry_for_bns(bns_label: str | int, *, msg_pkl: Path | None = None) -> dict[str, Any]:
    path, entries = _load_msg_entries(msg_pkl)
    target = str(bns_label).strip()
    matches = [entry for entry in entries if str(entry.get("BNS", "")).strip() == target]
    if not matches:
        raise KeyError(f"exact BNS label {target!r} not found in {path}")
    return _unique_match(matches, context=f"exact BNS label {target}")


def load_all_msg_entries(*, msg_pkl: Path | None = None) -> list[dict[str, Any]]:
    _path, entries = _load_msg_entries(msg_pkl)
    return list(entries)


def build_msg_primitive_ops_from_entry(
    entry: dict[str, Any],
    *,
    sgnum: int | None = None,
) -> list[dict[str, Any]]:
    if "ssgNum" not in entry:
        raise ValueError(f"msg.pkl entry is missing ssgNum: {entry}")
    ssg_label = str(entry["ssgNum"])
    sg_number = int(sgnum if sgnum is not None else sgnum_from_msg_entry(entry))

    h_rot = [_matrix_to_fraction(item) for item in entry["HRotC"]]
    h_tau = [_vector_to_fraction(item) for item in entry["HTauC"]]
    q_rot = [_matrix_to_fraction(item) for item in entry["QRotC"]]
    q_tau = [_vector_to_fraction(item) for item in entry["QTauC"]]
    suffix = ssg_label.rsplit(".", 1)[-1].upper()
    spins = entry["URot"][-1]
    if suffix == "P":
        from spin_plane import in_plane
        spins = in_plane(spins)
    q_spin = [_matrix_to_float(item) for item in spins]

    known_spin_o3: list[tuple[tuple[float, ...], ...]] = []
    known_spin_o3_by_key: dict[
        tuple[int, tuple[float, float, float, float]],
        tuple[tuple[float, ...], ...],
    ] = {}

    def canonicalize_spin_o3(
        spin_o3: tuple[tuple[float, ...], ...],
    ) -> tuple[tuple[float, ...], ...]:
        representative = spin_o3_key(spin_o3)
        equivalence_key = _spin_o3_equivalence_key(representative)
        if equivalence_key in known_spin_o3_by_key:
            return known_spin_o3_by_key[equivalence_key]
        known_spin_o3.append(representative)
        known_spin_o3_by_key[equivalence_key] = representative
        return representative

    seed_signatures: set[tuple[Any, ...]] = set()

    def add_signature(
        rot_new: list[list[Fraction]],
        tau_new: list[Fraction],
        spin_new: Any,
    ) -> tuple[
        tuple[tuple[int, ...], ...],
        tuple[Fraction, ...],
        tuple[tuple[float, ...], ...],
    ]:
        rotation, translation = transform_op_to_primitive_exact(
            sg_number,
            entry,
            rot_new,
            tau_new,
            context=f"msg primitive-operation transform for SG {sg_number} ({ssg_label})",
        )
        spin_o3 = canonicalize_spin_o3(spin_o3_key(spin_new))
        signature = (rotation, translation, spin_o3)
        seed_signatures.add(signature)
        return signature

    p_anti_spin = spin_o3_key(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)))
    l_anti_spin = spin_o3_key(((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    l_c2z_spin = spin_o3_key(((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)))

    for rot_h, tau_h in zip(h_rot, h_tau):
        for rot_q, tau_q, spin_q in zip(q_rot, q_tau, q_spin):
            rot_new = _matmul_fraction(rot_q, rot_h)
            tau_new = [
                sum(rot_q[row][col] * tau_h[col] for col in range(3)) + tau_q[row]
                for row in range(3)
            ]
            spin_arr = spin_o3_key(spin_q)
            if suffix == "P":
                if spin_time_reversal_sign(spin_arr) < 0:
                    spin_arr = _matmul_spin_o3(p_anti_spin, spin_arr)
                _, _, unitary_spin = add_signature(rot_new, tau_new, spin_arr)
                add_signature(rot_new, tau_new, _matmul_spin_o3(p_anti_spin, unitary_spin))
            elif suffix == "L":
                if spin_time_reversal_sign(spin_arr) < 0:
                    spin_arr = _matmul_spin_o3(l_anti_spin, spin_arr)
                _, _, unitary_spin = add_signature(rot_new, tau_new, spin_arr)
                _, _, c2z_spin = add_signature(rot_new, tau_new, _matmul_spin_o3(l_c2z_spin, unitary_spin))
                add_signature(rot_new, tau_new, _matmul_spin_o3(l_anti_spin, unitary_spin))
                add_signature(rot_new, tau_new, _matmul_spin_o3(l_anti_spin, c2z_spin))
            else:
                add_signature(rot_new, tau_new, spin_arr)

    def compose_signature(
        left: tuple[Any, ...],
        right: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        left_rotation, left_translation, left_spin = left
        right_rotation, right_translation, right_spin = right
        product_rotation = rotation_key(
            [
                [
                    sum(left_rotation[row_idx][mid] * right_rotation[mid][col_idx] for mid in range(3))
                    for col_idx in range(3)
                ]
                for row_idx in range(3)
            ]
        )
        product_translation = tuple(
            mod_one_fraction(
                left_translation[row_idx]
                + sum(Fraction(left_rotation[row_idx][mid], 1) * right_translation[mid] for mid in range(3))
            )
            for row_idx in range(3)
        )
        product_spin = canonicalize_spin_o3(_matmul_spin_o3(left_spin, right_spin))
        return product_rotation, product_translation, product_spin

    def inverse_signature(signature: tuple[Any, ...]) -> tuple[Any, ...]:
        rotation, translation, spin = signature
        inverse_rotation = _integer_inverse_rotation(rotation)
        inverse_translation = tuple(
            mod_one_fraction(
                -sum(Fraction(inverse_rotation[row_idx][mid], 1) * translation[mid] for mid in range(3))
            )
            for row_idx in range(3)
        )
        inverse_spin = canonicalize_spin_o3(_transpose_float(spin))
        return inverse_rotation, inverse_translation, inverse_spin

    identity_signature = (
        identity_rotation(),
        (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
        canonicalize_spin_o3(spin_o3_key(identity_rotation())),
    )
    generators = set(seed_signatures)
    generators.update(inverse_signature(signature) for signature in tuple(seed_signatures))
    closed_signatures = {identity_signature}
    frontier = [identity_signature]
    while frontier:
        current = frontier.pop()
        for generator in generators:
            candidate = compose_signature(current, generator)
            if candidate not in closed_signatures:
                closed_signatures.add(candidate)
                frontier.append(candidate)

    ops = [
        {
            "rotation": [list(row) for row in rotation],
            "translation": [fraction_to_json(value) for value in translation],
            "spin_o3": [list(row) for row in spin_o3],
        }
        for rotation, translation, spin_o3 in closed_signatures
    ]

    ops.sort(
        key=lambda op: (
            0
            if (
                rotation_key(op["rotation"]) == identity_rotation()
                and all(parse_fraction(v) == 0 for v in op["translation"])
                and spin_o3_key(op["spin_o3"]) == spin_o3_key(identity_rotation())
            )
            else 1,
            rotation_key(op["rotation"]),
            _fraction_sort_key(translation_key(op["translation"])),
            spin_o3_key(op["spin_o3"]),
        )
    )
    return ops


def build_legacy_flat_msg_entry_from_primitive_ops(
    entry: dict[str, Any],
    *,
    sgnum: int | None = None,
) -> dict[str, Any]:
    """
    Build a legacy H/Q-style msg entry whose generated full group is exactly the
    primitive full-operation group produced by build_msg_primitive_ops_from_entry.

    This is an adapter for legacy consumers such as SSGReps.py and swyckoff_r.py
    that still reconstruct the magnetic group from a reduced H/Q schema. The
    returned entry keeps the original working primitive chart (`superCell`) but
    flattens the group structure to:

    - H = { identity }
    - Q(unitary) = all primitive unitary full operations
    - Q(antiunitary) = one antiunitary seed A, if present

    Since any magnetic MSG has the form M = U + A U, this recovers the exact
    primitive full-operation set while avoiding consumer-side assumptions about
    nontrivial H translation subgroups.
    """
    primitive_ops = build_msg_primitive_ops_from_entry(entry, sgnum=sgnum)
    sg_number = int(sgnum if sgnum is not None else sgnum_from_msg_entry(entry))
    transform, inv_transform = exact_primitive_transform_from_msg_entry(sg_number, entry)

    def primitive_op_to_entry_chart(op: dict[str, Any]) -> dict[str, Any]:
        rotation_primitive = _matrix_to_fraction(op["rotation"])
        translation_primitive = tuple(parse_fraction(value) for value in op["translation"])
        rotation_chart = _matmul_fraction(
            _matmul_fraction(transform, rotation_primitive),
            inv_transform,
        )
        translation_chart = _matvec_fraction(transform, list(translation_primitive))
        return {
            "rotation": _require_integer_matrix(
                rotation_chart,
                context=f"legacy flat msg entry rotation for {entry_ssgnum(entry)}",
            ),
            "translation": [fraction_to_json(mod_one_fraction(value)) for value in translation_chart],
            "spin_o3": copy.deepcopy(op["spin_o3"]),
        }

    unitary_ops: list[dict[str, Any]] = []
    antiunitary_ops: list[dict[str, Any]] = []
    for op in primitive_ops:
        sign = spin_time_reversal_sign(op["spin_o3"])
        if sign > 0:
            unitary_ops.append(primitive_op_to_entry_chart(op))
        else:
            antiunitary_ops.append(primitive_op_to_entry_chart(op))
    if not unitary_ops:
        raise ValueError(f"legacy flat msg entry requires at least one unitary primitive op: {entry_ssgnum(entry)}")

    flat_q_ops = unitary_ops[:]
    if antiunitary_ops:
        flat_q_ops.append(antiunitary_ops[0])

    flat_entry = copy.deepcopy(entry)
    flat_entry["HRotC"] = np.asarray([np.eye(3, dtype=float)], dtype=float)
    flat_entry["HTauC"] = np.zeros((1, 3), dtype=float)
    flat_entry["QRotC"] = np.asarray([op["rotation"] for op in flat_q_ops], dtype=float)
    flat_entry["QTauC"] = [
        [float(parse_fraction(value)) for value in op["translation"]]
        for op in flat_q_ops
    ]
    flat_entry["URot"] = np.asarray(
        [[np.asarray(op["spin_o3"], dtype=float) for op in flat_q_ops]],
        dtype=float,
    )
    return flat_entry


def build_point_group_data_from_ops(primitive_ops: list[dict[str, Any]]) -> dict[str, Any]:
    known_spin_o3: list[tuple[tuple[float, ...], ...]] = []
    known_spin_o3_by_key: dict[
        tuple[int, tuple[float, float, float, float]],
        tuple[tuple[float, ...], ...],
    ] = {}

    def canonicalize_spin_o3(
        spin_o3: tuple[tuple[float, ...], ...],
    ) -> tuple[tuple[float, ...], ...]:
        representative = spin_o3_key(spin_o3)
        equivalence_key = _spin_o3_equivalence_key(representative)
        if equivalence_key in known_spin_o3_by_key:
            return known_spin_o3_by_key[equivalence_key]
        known_spin_o3.append(representative)
        known_spin_o3_by_key[equivalence_key] = representative
        return representative

    per_rotation: dict[tuple[tuple[int, ...], ...], list[tuple[Fraction, ...]]] = {}
    spins_by_rotation: dict[tuple[tuple[int, ...], ...], list[tuple[tuple[float, ...], ...]]] = {}
    for op in primitive_ops:
        rot = rotation_key(op["rotation"])
        tau = translation_key(op["translation"])
        spin_o3 = canonicalize_spin_o3(spin_o3_key(op["spin_o3"]))
        if rot not in per_rotation:
            per_rotation[rot] = []
        if tau not in per_rotation[rot]:
            per_rotation[rot].append(tau)
        if rot not in spins_by_rotation:
            spins_by_rotation[rot] = []
        if spin_o3 not in spins_by_rotation[rot]:
            spins_by_rotation[rot].append(spin_o3)

    identity = identity_rotation()
    direct_rotations = sorted(per_rotation, key=lambda rot: (0 if rot == identity else 1, rot))
    point_translations = [
        min(per_rotation[rot], key=_fraction_sort_key)
        for rot in direct_rotations
    ]
    point_spin_o3 = [
        min(
            spins_by_rotation[rot],
            key=lambda spin: (
                0 if spin_time_reversal_sign(spin) > 0 else 1,
                spin,
            ),
        )
        for rot in direct_rotations
    ]
    rotation_to_index = {rot: idx for idx, rot in enumerate(direct_rotations)}

    operation_signatures = [
        full_operation_lookup_signature(
            op["rotation"],
            op["translation"],
            op["spin_o3"],
        )
        for op in primitive_ops
    ]
    operation_to_index = {signature: idx for idx, signature in enumerate(operation_signatures)}

    magnetic_reciprocal_rotations = [
        rotation_key(_reciprocal_rotation(op["rotation"]))
        if spin_time_reversal_sign(op["spin_o3"]) > 0
        else rotation_key([
            [-value for value in row]
            for row in _reciprocal_rotation(op["rotation"])
        ])
        for op in primitive_ops
    ]
    magnetic_point_rotations = sorted(
        {
            rot
            for rot in magnetic_reciprocal_rotations
        },
        key=lambda rot: (0 if rot == identity else 1, rot),
    )
    magnetic_point_rotation_to_index = {
        rot: idx for idx, rot in enumerate(magnetic_point_rotations)
    }
    magnetic_point_rotation_by_unitary_rotation: dict[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] = {}
    for rot, spin in zip(direct_rotations, point_spin_o3):
        reciprocal_rot = rotation_key(_reciprocal_rotation([[int(v) for v in row] for row in rot]))
        magnetic_rot = (
            reciprocal_rot
            if spin_time_reversal_sign(spin) > 0
            else rotation_key([[-value for value in row] for row in reciprocal_rot])
        )
        magnetic_point_rotation_by_unitary_rotation[rot] = magnetic_rot

    multiplication: list[list[int]] = []
    for left in direct_rotations:
        row: list[int] = []
        for right in direct_rotations:
            product = rotation_key([
                [
                    sum(left[row][mid] * right[mid][col] for mid in range(3))
                    for col in range(3)
                ]
                for row in range(3)
            ])
            row.append(rotation_to_index[product] + 1)
        multiplication.append(row)

    magnetic_multiplication: list[list[int]] = []
    for left in magnetic_point_rotations:
        row: list[int] = []
        for right in magnetic_point_rotations:
            product = rotation_key([
                [
                    sum(left[row][mid] * right[mid][col] for mid in range(3))
                    for col in range(3)
                ]
                for row in range(3)
            ])
            row.append(magnetic_point_rotation_to_index[product] + 1)
        magnetic_multiplication.append(row)

    inverses = []
    for rotation in direct_rotations:
        inverse = _integer_inverse_rotation(rotation)
        inverses.append(rotation_to_index[inverse] + 1)

    magnetic_inverses = []
    for rotation in magnetic_point_rotations:
        inverse = _integer_inverse_rotation(rotation)
        magnetic_inverses.append(magnetic_point_rotation_to_index[inverse] + 1)

    operation_multiplication: list[list[int]] = []
    for left_op in primitive_ops:
        left_rot = rotation_key(left_op["rotation"])
        left_tau = translation_key(left_op["translation"])
        left_spin = canonicalize_spin_o3(spin_o3_key(left_op["spin_o3"]))
        row: list[int] = []
        for right_op in primitive_ops:
            right_rot = rotation_key(right_op["rotation"])
            right_tau = translation_key(right_op["translation"])
            right_spin = canonicalize_spin_o3(spin_o3_key(right_op["spin_o3"]))
            product_rot = rotation_key([
                [
                    sum(left_rot[row_idx][mid] * right_rot[mid][col_idx] for mid in range(3))
                    for col_idx in range(3)
                ]
                for row_idx in range(3)
            ])
            product_tau = tuple(
                mod_one_fraction(
                    left_tau[row_idx] + sum(Fraction(left_rot[row_idx][mid], 1) * right_tau[mid] for mid in range(3))
                )
                for row_idx in range(3)
            )
            product_spin = canonicalize_spin_o3(_matmul_spin_o3(left_spin, right_spin))
            signature = full_operation_lookup_signature(product_rot, product_tau, product_spin)
            if signature not in operation_to_index:
                raise ValueError(f"full primitive operation product missing from operation table: {signature}")
            row.append(operation_to_index[signature] + 1)
        operation_multiplication.append(row)

    operation_inverses: list[int] = []
    for op in primitive_ops:
        rotation = rotation_key(op["rotation"])
        translation = translation_key(op["translation"])
        spin = canonicalize_spin_o3(spin_o3_key(op["spin_o3"]))
        inverse_rotation = _integer_inverse_rotation(rotation)
        inverse_translation = tuple(
            mod_one_fraction(
                -sum(Fraction(inverse_rotation[row_idx][mid], 1) * translation[mid] for mid in range(3))
            )
            for row_idx in range(3)
        )
        inverse_spin = canonicalize_spin_o3(_transpose_float(spin))
        signature = full_operation_lookup_signature(inverse_rotation, inverse_translation, inverse_spin)
        if signature not in operation_to_index:
            raise ValueError(f"full primitive operation inverse missing from operation table: {signature}")
        operation_inverses.append(operation_to_index[signature] + 1)

    return {
        "direct_rotations": [[list(row) for row in rot] for rot in direct_rotations],
        "reciprocal_rotations": [[list(row) for row in _reciprocal_rotation(rot)] for rot in direct_rotations],
        "point_translations": [[fraction_to_json(value) for value in tau] for tau in point_translations],
        "point_spin_o3": [[list(row) for row in matrix] for matrix in point_spin_o3],
        "magnetic_point_rotations": [[list(row) for row in rot] for rot in magnetic_point_rotations],
        "magnetic_multiplication": magnetic_multiplication,
        "magnetic_inverses": magnetic_inverses,
        "operation_rotations": [[list(row) for row in rotation_key(op["rotation"])] for op in primitive_ops],
        "operation_translations": [[fraction_to_json(value) for value in translation_key(op["translation"])] for op in primitive_ops],
        "operation_spin_o3": [[list(row) for row in spin_o3_key(op["spin_o3"])] for op in primitive_ops],
        "operation_magnetic_k_rotations": [[list(row) for row in rot] for rot in magnetic_reciprocal_rotations],
        "operation_multiplication": operation_multiplication,
        "operation_inverses": operation_inverses,
        "multiplication": multiplication,
        "inverses": inverses,
    }


def _rotation_to_index_from_point_group_data(point_group_data: dict[str, Any]) -> dict[tuple[tuple[int, ...], ...], int]:
    return {
        rotation_key(rotation): idx
        for idx, rotation in enumerate(point_group_data["direct_rotations"])
    }

def rewrite_exported_payload_with_msg_ops(
    payload: dict[str, Any],
    *,
    sgnum: int | None = None,
    msg_label: str | int | None = None,
    msg_pkl: Path | None = None,
) -> dict[str, Any]:
    if "point_group_data" not in payload or "primitive_spacegroup_ops" not in payload or "k_labels" not in payload:
        raise ValueError("primitive export payload is missing required keys")

    sg_number = int(payload["sgnum"] if sgnum is None else sgnum)
    selected_label = msg_label if msg_label is not None else payload.get("metadata", {}).get("msg_label")
    if selected_label is None:
        raise ValueError(
            "primitive payload is missing metadata.msg_label; "
            "strict spin-group input requires an explicit complete ssgNum"
        )
    msg_entry = load_msg_entry_for_label(selected_label, msg_pkl=msg_pkl)
    old_point_group_data = payload["point_group_data"]
    new_primitive_ops = build_msg_primitive_ops_from_entry(msg_entry, sgnum=sg_number)
    new_point_group_data = build_point_group_data_from_ops(new_primitive_ops)
    new_operation_to_index = {
        full_operation_lookup_signature(
            op["rotation"],
            op["translation"],
            op["spin_o3"],
        ): idx
        for idx, op in enumerate(new_primitive_ops)
    }

    old_rotation_to_index = _rotation_to_index_from_point_group_data(old_point_group_data)
    new_rotation_to_index = _rotation_to_index_from_point_group_data(new_point_group_data)
    if set(old_rotation_to_index) != set(new_rotation_to_index):
        raise ValueError(
            "msg-based primitive rotations do not match the exported primitive rotation set "
            f"for SG {sg_number}"
        )
    old_operation_su2_by_signature = None
    if "operation_su2" in old_point_group_data:
        old_operation_su2_by_signature = {
            full_operation_lookup_signature(rotation, translation, spin_o3): copy.deepcopy(su2)
            for rotation, translation, spin_o3, su2 in zip(
                old_point_group_data["operation_rotations"],
                old_point_group_data["operation_translations"],
                old_point_group_data["operation_spin_o3"],
                old_point_group_data["operation_su2"],
            )
        }

    for entry in payload["k_labels"]:
        basis = entry["basis"]
        for op in basis["little_group_ops"]:
            rotation = rotation_key(op["rotation"])
            op_signature = full_operation_lookup_signature(
                rotation,
                op["translation"],
                op["spin_o3"],
            )
            op_index = new_operation_to_index[op_signature]
            global_op = new_primitive_ops[op_index]
            op["rotation"] = copy.deepcopy(global_op["rotation"])
            op["translation"] = copy.deepcopy(global_op["translation"])
            op["spin_o3"] = copy.deepcopy(global_op["spin_o3"])
        basis["little_group_global_indices"] = [
            new_rotation_to_index[rotation_key(op["rotation"])] + 1
            for op in basis["little_group_ops"]
        ]
        basis["little_group_operation_indices"] = [
            new_operation_to_index[
                full_operation_lookup_signature(
                    op["rotation"],
                    op["translation"],
                    op["spin_o3"],
                )
            ] + 1
            for op in basis["little_group_ops"]
        ]

    payload["primitive_spacegroup_ops"] = new_primitive_ops
    if old_operation_su2_by_signature is not None:
        new_point_group_data["operation_su2"] = [
            old_operation_su2_by_signature[
                full_operation_lookup_signature(
                    op["rotation"],
                    op["translation"],
                    op["spin_o3"],
                )
            ]
            for op in new_primitive_ops
        ]
    payload["point_group_data"] = new_point_group_data
    if "metadata" not in payload:
        raise ValueError("primitive export payload is missing metadata")
    metadata = payload["metadata"]
    metadata["operation_source"] = "msg.pkl -> S -> primitive ops"
    metadata["msg_pkl"] = str(resolve_msg_pkl_path(msg_pkl))
    metadata["msg_label"] = str(msg_entry["ssgNum"])
    return payload
