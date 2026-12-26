#!/usr/bin/env python3
"""Site-stabilizer irreps for real-space Wyckoff data."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import pickle
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

import ssg_reps_source as SSG_SOURCE
from msg_ops_source import (
    build_msg_primitive_ops_from_entry,
    build_point_group_data_from_ops,
    full_operation_lookup_signature,
    parse_fraction,
    SPIN_O3_EQUIVALENCE_TOLERANCE,
    spin_o3_equivalence_distance,
    spin_time_reversal_sign,
    translation_key,
)


def _complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _identity_spin_o3() -> tuple[tuple[float, ...], ...]:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _parse_op(
    data: dict[str, Any],
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    rotation = tuple(tuple(int(parse_fraction(value)) for value in row) for row in data["rotation"])
    translation = tuple(parse_fraction(value) for value in data["translation"])
    if "spin_o3" not in data:
        raise ValueError(f"site-irrep operation JSON is missing spin_o3: {data}")
    spin_o3 = tuple(tuple(float(value) for value in row) for row in data["spin_o3"])
    return rotation, translation, spin_o3


def _op_key(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
) -> tuple[Any, ...]:
    return full_operation_lookup_signature(op[0], op[1], op[2])


def _ops_match(
    left: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    right: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
) -> bool:
    return (
        left[0] == right[0]
        and translation_key(left[1]) == translation_key(right[1])
        and spin_o3_equivalence_distance(left[2], right[2]) <= SPIN_O3_EQUIVALENCE_TOLERANCE
    )


def _find_matching_op_index(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
) -> int:
    matches = [idx for idx, candidate in enumerate(ops) if _ops_match(op, candidate)]
    if len(matches) != 1:
        raise ValueError(f"expected a unique matching site operation, found {len(matches)} for {_op_key(op)}")
    return matches[0]


def _is_identity_op(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
) -> bool:
    return _op_key(op) == full_operation_lookup_signature(
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
        _identity_spin_o3(),
    )


def _canonical_site_op_order(
    ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
) -> list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]]:
    unitary = [op for op in ops if spin_time_reversal_sign(op[2]) > 0]
    antiunitary = [op for op in ops if spin_time_reversal_sign(op[2]) < 0]
    unitary = sorted(unitary, key=lambda op: (0 if _is_identity_op(op) else 1, _op_key(op)))
    if not antiunitary:
        return unitary
    if len(unitary) != len(antiunitary):
        raise ValueError(
            "site stabilizer with antiunitary operations must split into equal unitary/antiunitary halves"
        )
    anti_seed = min(antiunitary, key=_op_key)
    anti_ordered = [_compose_ops(anti_seed, op) for op in unitary]
    anti_matches = [_find_matching_op_index(op, antiunitary) for op in anti_ordered]
    if len(set(anti_matches)) != len(antiunitary):
        raise ValueError("antiunitary site stabilizer coset ordering is not a bijection")
    return unitary + anti_ordered


def _matmul_float(
    left: tuple[tuple[float, ...], ...],
    right: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(sum(left[row][mid] * right[mid][col] for mid in range(3)) for col in range(3))
        for row in range(3)
    )


def _compose_ops(
    left: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    right: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    left_rotation, left_translation, left_spin = left
    right_rotation, right_translation, right_spin = right
    rotation = tuple(
        tuple(sum(left_rotation[row][mid] * right_rotation[mid][col] for mid in range(3)) for col in range(3))
        for row in range(3)
    )
    translation = tuple(
        sum(Fraction(left_rotation[row][col], 1) * right_translation[col] for col in range(3))
        + left_translation[row]
        for row in range(3)
    )
    return rotation, translation, _matmul_float(left_spin, right_spin)


def _multiplication_table(
    ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
) -> list[list[int]]:
    table: list[list[int]] = []
    for left in ops:
        row: list[int] = []
        for right in ops:
            product = _compose_ops(left, right)
            row.append(_find_matching_op_index(product, ops))
        table.append(row)
    return table


def _regular_projective_representations(
    multiplication: list[list[int]],
    factor: np.ndarray,
) -> list[np.ndarray]:
    order = len(multiplication)
    reps: list[np.ndarray] = []
    for left in range(order):
        matrix = np.zeros((order, order), dtype=complex)
        for right in range(order):
            matrix[multiplication[left][right], right] = factor[left, right]
        reps.append(matrix)
    return reps


def _deduplicate_characters(characters: list[list[complex]], tolerance: float = 1e-7) -> list[list[complex]]:
    unique: list[list[complex]] = []
    for character in characters:
        if any(np.linalg.norm(np.array(character) - np.array(existing)) <= tolerance for existing in unique):
            continue
        unique.append(character)
    return unique


def _group_real_eigenvalues(values: np.ndarray, tolerance: float = 1e-7) -> list[list[int]]:
    groups: list[list[int]] = []
    for idx, value in enumerate(values):
        if groups and abs(value - values[groups[-1][-1]]) <= tolerance:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


def _generic_commutant_characters(
    regular: list[np.ndarray],
    *,
    tolerance: float = 1e-7,
    max_attempts: int = 32,
) -> list[list[complex]]:
    order = len(regular)
    seed = order * 7919 + int(round(float(np.sum(np.abs(_regular_trace_signature(regular))) * 1000)))
    rng = np.random.default_rng(seed)
    inverses = [np.linalg.inv(rep) for rep in regular]
    for _attempt in range(max_attempts):
        raw = rng.normal(size=(order, order)) + 1j * rng.normal(size=(order, order))
        hermitian = raw + raw.conjugate().T
        commutant = np.zeros((order, order), dtype=complex)
        for rep, inverse in zip(regular, inverses):
            commutant += rep @ hermitian @ inverse
        commutant = commutant + commutant.conjugate().T
        eigenvalues, eigenvectors = np.linalg.eigh(commutant)
        block_characters: list[list[complex]] = []
        for group in _group_real_eigenvalues(eigenvalues, tolerance=tolerance):
            block = eigenvectors[:, group]
            block_characters.append(
                [complex(np.trace(block.conjugate().T @ rep @ block)) for rep in regular]
            )
        characters = _deduplicate_characters(block_characters, tolerance=1e-6)
        if _validate_projective_characters(characters, order, tolerance=1e-5):
            return characters
    raise ValueError("generic commutant splitting did not produce a complete irreducible character table")


def _regular_trace_signature(regular: list[np.ndarray]) -> np.ndarray:
    return np.array([np.trace(rep) for rep in regular], dtype=complex)


def _validate_projective_characters(
    characters: list[list[complex]],
    order: int,
    *,
    tolerance: float,
) -> bool:
    dims = [round(character[0].real) for character in characters]
    if any(dim <= 0 or abs(character[0] - dim) > tolerance for dim, character in zip(dims, characters)):
        return False
    if sum(dim * dim for dim in dims) != order:
        return False
    for left_idx, left in enumerate(characters):
        for right_idx, right in enumerate(characters):
            inner = sum(left[i] * right[i].conjugate() for i in range(order)) / order
            expected = 1 if left_idx == right_idx else 0
            if abs(inner - expected) > tolerance:
                return False
    return True


def decompose_projective_regular_characters(
    multiplication: list[list[int]],
    factor: np.ndarray,
) -> list[list[complex]]:
    """Return projective irreducible characters from the regular representation.

    This is the same finite-group mechanism used by SSGReps: build the
    projective regular representation from the multiplication table and factor
    system, project a generic Hermitian matrix into its commutant, and read the
    irreducible character blocks.  Genericity only chooses a separating element
    of the commutant; the result is accepted only after the regular character
    identities and character orthogonality hold.
    """

    regular = _regular_projective_representations(multiplication, factor)
    order = len(regular)
    characters = _generic_commutant_characters(regular)
    characters.sort(key=lambda row: tuple((round(value.real, 10), round(value.imag, 10)) for value in row))

    dims = [round(character[0].real) for character in characters]
    if sum(dim * dim for dim in dims) != order:
        raise ValueError(f"site irrep decomposition failed dimension check: dims={dims}, order={order}")
    for left_idx, left in enumerate(characters):
        for right_idx, right in enumerate(characters):
            inner = sum(left[i] * right[i].conjugate() for i in range(order)) / order
            expected = 1 if left_idx == right_idx else 0
            if abs(inner - expected) > 1e-6:
                raise ValueError(
                    "site irrep decomposition failed orthogonality check: "
                    f"{left_idx}, {right_idx}, inner={inner}"
                )
    return characters


def _restricted_row_sort_key(row: list[complex]) -> tuple[tuple[float, float], ...]:
    return tuple((round(value.real, 10), round(value.imag, 10)) for value in row)


def _antiunitary_regular_corepresentations(
    multiplication: list[list[int]],
    factor: np.ndarray,
    antiunitary_flags: list[bool],
    *,
    tolerance: float = 1e-7,
    max_attempts: int = 32,
) -> list[dict[str, Any]]:
    order = len(multiplication)
    if len(antiunitary_flags) != order:
        raise ValueError("antiunitary flag count must match multiplication order")
    if not any(antiunitary_flags):
        raise ValueError("_antiunitary_regular_corepresentations requires an antiunitary site stabilizer")
    regular = _regular_projective_representations(multiplication, factor)
    unitary_count = sum(1 for flag in antiunitary_flags if not flag)
    if unitary_count * 2 != order:
        raise ValueError("antiunitary site stabilizer must have an index-two unitary subgroup")
    if antiunitary_flags[:unitary_count] != [False] * unitary_count or antiunitary_flags[unitary_count:] != [True] * unitary_count:
        raise ValueError("antiunitary site stabilizer must be ordered as unitary first, antiunitary second")

    seed = order * 7919 + int(round(float(np.sum(np.abs(_regular_trace_signature(regular))) * 1000)))
    rng = np.random.default_rng(seed)
    inverses = [np.linalg.inv(rep) for rep in regular]
    for _attempt in range(max_attempts):
        raw = rng.normal(size=(order, order)) + 1j * rng.normal(size=(order, order))
        hermitian = raw + raw.conjugate().T
        commutant = np.zeros((order, order), dtype=complex)
        for rep, inverse, antiunitary in zip(regular, inverses, antiunitary_flags):
            commutant += rep @ (hermitian.conjugate() if antiunitary else hermitian) @ inverse
        commutant = commutant + commutant.conjugate().T
        eigenvalues, eigenvectors = np.linalg.eigh(commutant)
        sorted_indices = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[sorted_indices]
        eigenvectors = eigenvectors[:, sorted_indices]
        groups = _group_real_eigenvalues(eigenvalues, tolerance=tolerance)
        inverse_eigenvectors = np.linalg.inv(eigenvectors)
        transformed = [
            inverse_eigenvectors @ rep @ (eigenvectors.conjugate() if antiunitary else eigenvectors)
            for rep, antiunitary in zip(regular, antiunitary_flags)
        ]
        coreps: list[dict[str, Any]] = []
        for group in groups:
            restricted = [
                complex(np.trace(transformed[unitary_idx][np.ix_(group, group)]))
                for unitary_idx in range(unitary_count)
            ]
            if any(
                np.linalg.norm(np.array(restricted) - np.array(existing["unitary_characters"])) <= 1e-6
                for existing in coreps
            ):
                continue
            torsion = int(round(2.0 * sum(abs(value) ** 2 for value in restricted) / order))
            coreps.append(
                {
                    "dimension": len(group),
                    "characters": restricted + [0j] * (order - unitary_count),
                    "unitary_characters": restricted,
                    "torsion": torsion,
                }
            )
        coreps.sort(key=lambda row: _restricted_row_sort_key(row["unitary_characters"]))
        if not coreps:
            continue
        valid = True
        for corep in coreps:
            if corep["torsion"] < 1:
                valid = False
                break
            restricted = corep["unitary_characters"]
            indicator = 0j
            for unitary_idx in range(unitary_count):
                anti_idx = unitary_count + unitary_idx
                square_idx = multiplication[anti_idx][anti_idx]
                if square_idx >= unitary_count:
                    valid = False
                    break
                indicator += (
                    restricted[unitary_idx] * restricted[unitary_idx].conjugate()
                    + factor[anti_idx, anti_idx] * restricted[square_idx]
                ) / (2 * unitary_count)
            if not valid or abs(indicator - 1) > 1e-5:
                valid = False
                break
        if valid:
            return coreps
    raise ValueError("antiunitary site-corepresentation splitting did not produce a complete irreducible table")


def decompose_site_regular_representations(
    multiplication: list[list[int]],
    factor: np.ndarray,
    antiunitary_flags: list[bool],
) -> list[dict[str, Any]]:
    if len(antiunitary_flags) != len(multiplication):
        raise ValueError("antiunitary flag count must match site multiplication order")
    if any(antiunitary_flags):
        return _antiunitary_regular_corepresentations(multiplication, factor, antiunitary_flags)
    characters = decompose_projective_regular_characters(multiplication, factor)
    return [
        {
            "dimension": int(round(character[0].real)),
            "characters": character,
            "unitary_characters": character,
            "torsion": 0,
        }
        for character in characters
    ]


def _load_msg_entry_by_label(ssg_label: str, msg_pkl: Path) -> dict[str, Any]:
    with msg_pkl.open("rb") as handle:
        entries = pickle.load(handle)
    matches = [entry for entry in entries if str(entry.get("ssgNum")) == ssg_label]
    if len(matches) != 1:
        raise ValueError(f"expected one msg.pkl entry for {ssg_label}, found {len(matches)}")
    return matches[0]


def _site_factor_system(
    ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
    multiplication: list[list[int]],
    *,
    group_type: str,
    payload: dict[str, Any],
    msg_pkl: Path,
    ssg_reps: Path,
) -> np.ndarray:
    order = len(ops)
    if group_type == "single":
        return np.ones((order, order), dtype=complex)
    if group_type != "double":
        raise ValueError(f"unsupported group_type: {group_type}")

    sgnum = int(payload["sgnum"])
    msg_entry = _load_msg_entry_by_label(str(payload.get("msg_label", payload["ssg_label"])), msg_pkl)
    primitive_ops = build_msg_primitive_ops_from_entry(msg_entry, sgnum=sgnum)
    point_group_data = build_point_group_data_from_ops(primitive_ops)
    ssg_module = SSG_SOURCE._load_ssg_module(ssg_reps)
    lifts_raw = SSG_SOURCE._global_double_operation_su2(
        ssg_module,
        sgnum,
        msg_entry,
        point_group_data,
        "double",
    )
    if lifts_raw is None:
        raise ValueError("double site-factor system requires full-operation SU2 lifts")
    lifts = [
        np.array([[(entry[0] + 1j * entry[1]) for entry in row] for row in matrix], dtype=complex)
        for matrix in lifts_raw
    ]
    su2_by_signature = {}
    su2_entries = []
    for raw_op, su2 in zip(primitive_ops, lifts):
        candidate = (
            tuple(tuple(int(value) for value in row) for row in raw_op["rotation"]),
            tuple(parse_fraction(value) for value in raw_op["translation"]),
            tuple(tuple(float(value) for value in row) for row in raw_op["spin_o3"]),
        )
        su2_by_signature[_op_key(candidate)] = su2
        su2_entries.append((candidate, su2))

    def _lookup_su2(op):
        signature = _op_key(op)
        if signature in su2_by_signature:
            return su2_by_signature[signature]
        matches = [su2 for candidate, su2 in su2_entries if _ops_match(op, candidate)]
        if len(matches) != 1:
            raise KeyError(signature)
        return matches[0]
    factor = np.ones((order, order), dtype=complex)
    for left_idx, left in enumerate(ops):
        left_lift = _lookup_su2(left)
        left_time_reversal = spin_time_reversal_sign(left[2])
        for right_idx, right in enumerate(ops):
            right_lift = _lookup_su2(right)
            product_idx = multiplication[left_idx][right_idx]
            product_lift = _lookup_su2(ops[product_idx])
            matrix = left_lift @ (right_lift.conjugate() if left_time_reversal < 0 else right_lift) @ product_lift.conjugate().T
            sign = complex(np.trace(matrix) / 2.0)
            if abs(sign - 1) <= 1e-7:
                factor[left_idx, right_idx] = 1
            elif abs(sign + 1) <= 1e-7:
                factor[left_idx, right_idx] = -1
            else:
                raise ValueError(f"double-group SU2 factor is not ±1: {sign}")
    return factor


def _build_site_irrep_entry_worker(payload: tuple[dict[str, Any], str, str, str, dict[str, Any]]) -> dict[str, Any]:
    wyckoff, group_type, msg_pkl_text, ssg_reps_text, real_space_payload = payload
    ops = _canonical_site_op_order([_parse_op(op) for op in wyckoff["stabilizer_ops"]])
    multiplication = _multiplication_table(ops)
    factor = _site_factor_system(
        ops,
        multiplication,
        group_type=group_type,
        payload=real_space_payload,
        msg_pkl=Path(msg_pkl_text),
        ssg_reps=Path(ssg_reps_text),
    )
    antiunitary_flags = [spin_time_reversal_sign(op[2]) < 0 for op in ops]
    corepresentations = decompose_site_regular_representations(multiplication, factor, antiunitary_flags)
    unitary_operation_count = sum(1 for flag in antiunitary_flags if not flag)
    return {
        "letter": wyckoff["letter"],
        "site_symmetry": wyckoff["site_symmetry"],
        "stabilizer_order": len(ops),
        "unitary_stabilizer_order": unitary_operation_count,
        "group_type": group_type,
        "multiplication_table": [[value + 1 for value in row] for row in multiplication],
        "factor_system": [[_complex_pair(value) for value in row] for row in factor],
        "irreps": [
            {
                "label": f"{wyckoff['letter']}_site_irrep_{idx}",
                "dimension": int(corepresentation["dimension"]),
                "torsion": int(corepresentation["torsion"]),
                "unitary_operation_count": unitary_operation_count,
                "characters": [_complex_pair(value) for value in corepresentation["characters"]],
                "unitary_characters": [_complex_pair(value) for value in corepresentation["unitary_characters"]],
            }
            for idx, corepresentation in enumerate(corepresentations, start=1)
        ],
    }


def build_site_irrep_payload(
    real_space_payload: dict[str, Any],
    *,
    group_type: str,
    msg_pkl: Path,
    ssg_reps: Path = SSG_SOURCE.DEFAULT_SSG_REPS,
    workers: int = 1,
) -> dict[str, Any]:
    wyckoffs = list(real_space_payload["wyckoff_positions"])
    worker_count = max(1, int(workers))
    worker_payloads = [
        (wyckoff, group_type, str(msg_pkl), str(ssg_reps), real_space_payload)
        for wyckoff in wyckoffs
    ]
    if worker_count > 1 and len(worker_payloads) > 1:
        with futures.ProcessPoolExecutor(max_workers=min(worker_count, len(worker_payloads))) as executor:
            positions = list(executor.map(_build_site_irrep_entry_worker, worker_payloads))
    else:
        positions = [_build_site_irrep_entry_worker(payload) for payload in worker_payloads]
    return {
        "sgnum": int(real_space_payload["sgnum"]),
        "ssg_label": str(real_space_payload["ssg_label"]),
        "msg_label": str(real_space_payload.get("msg_label", real_space_payload["ssg_label"])),
        "basis": "primitive",
        "source": "finite site-stabilizer projective regular representation / antiunitary corepresentation splitting",
        "group_type": group_type,
        "wyckoff_site_irreps": positions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate site-stabilizer irreps from real-space Wyckoff JSON.")
    parser.add_argument("real_space_wyckoff_json", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--group-type", choices=("single", "double"), default="single")
    parser.add_argument("--msg-pkl", type=Path, default=Path(__file__).resolve().parent / "msg.pkl")
    parser.add_argument("--ssg-reps", type=Path, default=SSG_SOURCE.DEFAULT_SSG_REPS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    real_space_payload = json.loads(args.real_space_wyckoff_json.read_text(encoding="utf-8"))
    payload = build_site_irrep_payload(
        real_space_payload,
        group_type=args.group_type,
        msg_pkl=args.msg_pkl,
        ssg_reps=args.ssg_reps,
        workers=args.workers,
    )
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.group_type} site irreps for SG {payload['sgnum']} "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
