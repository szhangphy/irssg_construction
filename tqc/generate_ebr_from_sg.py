#!/usr/bin/env python3
"""Generate EBR k-manifold multiplicities from site-stabilizer induction."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from exact_affine_core import KVecData
from exact_affine_core import PointGroupData, SymOpData
from generate_c_from_exported_data import (
    BasisData,
    CellData,
    KLabelData,
    apply_symop_to_kvec,
    annotate_cell_canonical_labels,
    build_k_label_arm_entries,
    build_local_cells,
    cell_sample_parameters,
    characters_at_alpha,
    inverse_symop,
    line_cell_contains_parameter,
    normalize_periodic_parameters,
    projective_character_normalization,
    same_affine_kset_mod_reciprocal,
    solve_target_parameters_at_kpoint,
    unique_element,
)
from msg_ops_source import (
    entry_ssgnum,
    load_msg_entry_for_label,
    parse_fraction,
    rewrite_exported_payload_with_msg_ops,
    SPIN_O3_EQUIVALENCE_TOLERANCE,
    spin_o3_equivalence_distance,
    spin_time_reversal_sign,
    translation_key,
)
from real_space_wyckoff_source import build_real_space_wyckoff_payload
from site_irrep_source import (
    _canonical_site_op_order,
    _compose_ops,
    _op_key,
    _parse_op,
    build_site_irrep_payload,
)
from ssg_reps_source import (
    DEFAULT_SSG_MSG_PKL,
    DEFAULT_SSG_REPS,
    _sample_parameters_from_kv,
    build_representations_from_ssg,
)
from swyckoff_manifold_source import require_strict_geometry_payload


def stage_log(message: str) -> None:
    print(f"[generate_ebr] {message}", file=sys.stderr, flush=True)


def resolve_requested_msg_label(ssgnum: str, msg_pkl: Path) -> str:
    return entry_ssgnum(load_msg_entry_for_label(ssgnum, msg_pkl=msg_pkl))


def _complex(value: Any) -> complex:
    return complex(float(value[0]), float(value[1]))


def _complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _matrix_from_complex_pairs(matrix: list[list[list[float]]]) -> np.ndarray:
    return np.array([[(entry[0] + 1j * entry[1]) for entry in row] for row in matrix], dtype=complex)


def _exp2pi(value: Fraction) -> complex:
    import cmath

    return cmath.exp(2j * cmath.pi * float(value))


def _identity_spin_o3() -> tuple[tuple[float, ...], ...]:
    return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _parse_op_json(
    data: dict[str, Any],
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    return _parse_op(data)


def _apply_op_to_point(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    point: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    rotation, translation, _spin_o3 = op
    return tuple(
        sum(Fraction(rotation[row][col], 1) * point[col] for col in range(3)) + translation[row]
        for row in range(3)
    )


def _mod_point(point: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    return tuple(value % 1 for value in point)


def _integer_difference(
    left: tuple[Fraction, Fraction, Fraction],
    right: tuple[Fraction, Fraction, Fraction],
) -> tuple[int, int, int] | None:
    diff = tuple(left[idx] - right[idx] for idx in range(3))
    if not all(value.denominator == 1 for value in diff):
        return None
    return tuple(int(value) for value in diff)


def _inverse_op(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    rotation, translation, spin_o3 = op
    inverse_rotation_matrix = np.rint(np.linalg.inv(np.array(rotation, dtype=int))).astype(int)
    inverse_rotation = tuple(tuple(int(value) for value in row) for row in inverse_rotation_matrix.tolist())
    inverse_translation = tuple(
        -sum(Fraction(inverse_rotation[row][col], 1) * translation[col] for col in range(3))
        for row in range(3)
    )
    inverse_spin = tuple(
        tuple(float(spin_o3[col][row]) for col in range(3))
        for row in range(3)
    )
    return inverse_rotation, inverse_translation, inverse_spin


@lru_cache(maxsize=None)
def _translation_op(
    translation: tuple[int, int, int],
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    return (
        ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        tuple(Fraction(value, 1) for value in translation),
        _identity_spin_o3(),
    )


def _integer_lattice_shift(
    point: tuple[Fraction, Fraction, Fraction],
) -> tuple[int, int, int]:
    modded = _mod_point(point)
    diff = tuple(point[idx] - modded[idx] for idx in range(3))
    if not all(value.denominator == 1 for value in diff):
        raise ValueError(f"unit-cell reduction did not produce an integral shift: {point} -> {modded}")
    return tuple(int(value) for value in diff)


def _exact_site_op_for_point(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    point: tuple[Fraction, Fraction, Fraction],
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]] | None:
    mapped = _apply_op_to_point(op, point)
    lattice_shift = _integer_difference(mapped, point)
    if lattice_shift is None:
        return None
    return _compose_ops(_translation_op(tuple(-value for value in lattice_shift)), op)


def _sample_wyckoff_generic_point(
    wyckoff: dict[str, Any],
    full_ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
    site_ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
) -> tuple[Fraction, Fraction, Fraction]:
    x0 = tuple(parse_fraction(value) for value in wyckoff["x0"])
    basis = [
        tuple(parse_fraction(value) for value in row)
        for row in wyckoff["basis_vecs"]
    ]
    if not basis:
        return x0  # zero-dimensional Wyckoff position; its representative is already fixed.
    def _site_op_matches_target(site_op, exact_op):
        return _op_key(site_op) == _op_key(exact_op)
    for denominator in range(3, 101):
        ranges = [range(1, denominator) for _ in basis]
        for coeffs in __import__("itertools").product(*ranges):
            point = tuple(
                x0[row] + sum(Fraction(coeffs[col], denominator) * basis[col][row] for col in range(len(basis)))
                for row in range(3)
            )
            exact_ops = [
                exact_op
                for op in full_ops
                for exact_op in [_exact_site_op_for_point(op, point)]
                if exact_op is not None
            ]
            if len(exact_ops) != len(site_ops):
                continue
            if all(
                any(_site_op_matches_target(site_op, exact_op) for site_op in site_ops)
                for exact_op in exact_ops
            ):
                return point
    raise ValueError(f"could not find a generic sample point for Wyckoff {wyckoff['letter']}")


def _orbit_witnesses(
    q: tuple[Fraction, Fraction, Fraction],
    full_ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
    expected_multiplicity: int,
) -> list[
    tuple[
        tuple[Fraction, Fraction, Fraction],
        tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    ]
]:
    witnesses: list[
        tuple[
            tuple[Fraction, Fraction, Fraction],
            tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
        ]
    ] = []
    seen: set[tuple[Fraction, Fraction, Fraction]] = set()
    for op in full_ops:
        image_raw = _apply_op_to_point(op, q)
        key = _mod_point(image_raw)
        if key in seen:
            continue
        seen.add(key)
        lattice_shift = _integer_lattice_shift(image_raw)
        witness = _compose_ops(_translation_op(tuple(-value for value in lattice_shift)), op)
        witnesses.append((key, witness))
    if len(witnesses) != expected_multiplicity:
        raise ValueError(
            f"orbit multiplicity mismatch: expected {expected_multiplicity}, got {len(witnesses)}"
        )
    return witnesses


def _basis_sample_alpha(k_label: dict[str, Any], point_group_data: dict[str, Any]) -> list[Fraction]:
    expected = tuple(int(value) for value in k_label["geometry_metadata"]["generic_little_cogroup_indices"]) or None
    return _sample_parameters_from_kv(
        k_label["basis"]["kv"],
        point_group_data,
        expected_generic_global_indices=expected,
    )


def _site_irrep_lookup(site_payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    return {
        str(wp["letter"]): list(wp["irreps"])
        for wp in site_payload["wyckoff_site_irreps"]
    }


def _double_su2_lifts_by_operation(
    point_group_data: dict[str, Any],
) -> list[tuple[Any, tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]], np.ndarray]] | None:
    lifts = point_group_data.get("operation_su2")
    if lifts is None:
        return None
    entries = []
    for rotation, translation, spin_o3, lift in zip(
        point_group_data["operation_rotations"],
        point_group_data["operation_translations"],
        point_group_data["operation_spin_o3"],
        lifts,
    ):
        op = (
            tuple(tuple(int(value) for value in row) for row in rotation),
            tuple(parse_fraction(value) for value in translation),
            tuple(tuple(float(value) for value in row) for row in spin_o3),
        )
        entries.append((_op_key(op), op, _matrix_from_complex_pairs(lift)))
    return entries


def _su2_lift_for_operation(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    su2_lifts_by_operation: list[tuple[Any, tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]], np.ndarray]],
) -> np.ndarray:
    key = _op_key(op)
    for candidate_key, _candidate_op, lift in su2_lifts_by_operation:
        if candidate_key == key:
            return lift
    matches = [lift for _candidate_key, candidate_op, lift in su2_lifts_by_operation if _ops_equivalent(op, candidate_op)]
    if len(matches) != 1:
        raise KeyError(key)
    return matches[0]


def _ops_equivalent(
    left: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    right: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
) -> bool:
    return (
        left[0] == right[0]
        and translation_key(left[1]) == translation_key(right[1])
        and spin_o3_equivalence_distance(left[2], right[2]) <= SPIN_O3_EQUIVALENCE_TOLERANCE
    )


def _find_matching_site_op_index(
    op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    ops: list[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]],
) -> int:
    matches = [idx for idx, candidate in enumerate(ops) if _ops_equivalent(op, candidate)]
    if len(matches) != 1:
        raise ValueError(f"expected a unique matching site operation, found {len(matches)} for {_op_key(op)}")
    return matches[0]


def _antiunitary_matrix_product(left: np.ndarray, left_antiunitary: bool, right: np.ndarray) -> np.ndarray:
    return left @ (right.conjugate() if left_antiunitary else right)


def _double_site_conjugation_factor(
    *,
    inverse_witness: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    lattice_translation: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    little_op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    witness: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    site_element: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    su2_lifts_by_operation: dict[Any, np.ndarray] | None,
) -> complex:
    if su2_lifts_by_operation is None:
        return 1.0 + 0.0j
    first = _compose_ops(inverse_witness, lattice_translation)
    second = _compose_ops(first, little_op)
    third = _compose_ops(second, witness)
    if not _ops_equivalent(third, site_element):
        raise ValueError(
            "double-group site conjugation sequence does not produce the expected site element: "
            f"{_op_key(third)} != {_op_key(site_element)}"
        )
    del inverse_witness, lattice_translation, first, second

    witness_lift = _su2_lift_for_operation(witness, su2_lifts_by_operation)
    little_lift = _su2_lift_for_operation(little_op, su2_lifts_by_operation)
    site_lift = _su2_lift_for_operation(site_element, su2_lifts_by_operation)
    witness_antiunitary = spin_time_reversal_sign(witness[2]) < 0
    little_antiunitary = spin_time_reversal_sign(little_op[2]) < 0
    site_antiunitary = spin_time_reversal_sign(site_element[2]) < 0

    inverse_witness_lift = witness_lift.T if witness_antiunitary else witness_lift.conjugate().T
    framed_lift = _antiunitary_matrix_product(
        inverse_witness_lift,
        witness_antiunitary,
        little_lift,
    )
    framed_antiunitary = witness_antiunitary ^ little_antiunitary
    framed_lift = _antiunitary_matrix_product(
        framed_lift,
        framed_antiunitary,
        witness_lift,
    )
    framed_antiunitary = framed_antiunitary ^ witness_antiunitary
    if framed_antiunitary != site_antiunitary:
        raise ValueError("double-group site conjugation antiunitary parity mismatch")
    phase = complex(np.asarray(np.trace(framed_lift @ site_lift.conjugate().T) / 2.0).item())
    if abs(abs(phase) - 1.0) > 1e-6:
        raise ValueError(f"double-group site conjugation factor is not a phase: {phase}")
    return phase


def _projective_band_character(
    *,
    k_point: tuple[Fraction, Fraction, Fraction],
    little_op: tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
    rotated_k: tuple[Fraction, Fraction, Fraction],
    q_witnesses: list[
        tuple[
            tuple[Fraction, Fraction, Fraction],
            tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
            tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]],
        ]
    ],
    site_ops: list[
        tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]
    ],
    site_op_index_by_key: dict[Any, int],
    site_irrep_character: list[complex],
    su2_lifts_by_operation: dict[Any, np.ndarray] | None,
) -> complex:
    physical_character = 0j
    for q_image, witness, inverse_witness in q_witnesses:
        mapped = _apply_op_to_point(little_op, q_image)
        lattice_shift = _integer_difference(mapped, q_image)
        if lattice_shift is None:
            continue
        lattice_translation = _translation_op(tuple(-value for value in lattice_shift))
        site_element = _compose_ops(
            _compose_ops(
                _compose_ops(inverse_witness, lattice_translation),
                little_op,
            ),
            witness,
        )
        site_key = _op_key(site_element)
        try:
            site_idx = site_op_index_by_key[site_key]
        except KeyError:
            site_idx = _find_matching_site_op_index(site_element, site_ops)
        if site_idx >= len(site_irrep_character):
            raise ValueError(
                f"site irrep character is only defined on the unitary site subgroup, got index {site_idx}"
            )
        local_character = site_irrep_character[site_idx]
        # An antiunitary witness transports the local unitary site irrep to its
        # conjugate representation before inducing back to k space.
        if spin_time_reversal_sign(witness[2]) < 0:
            local_character = local_character.conjugate()
        phase = -sum(rotated_k[idx] * Fraction(lattice_shift[idx], 1) for idx in range(3))
        if su2_lifts_by_operation is None:
            double_factor = 1.0 + 0.0j
        else:
            double_factor = _double_site_conjugation_factor(
                inverse_witness=inverse_witness,
                lattice_translation=lattice_translation,
                little_op=little_op,
                witness=witness,
                site_element=site_element,
                su2_lifts_by_operation=su2_lifts_by_operation,
            )
        physical_character += _exp2pi(phase) * double_factor * local_character
    return physical_character


def _decompose_into_k_irreps(
    basis: BasisData,
    band_projective_character: list[complex],
) -> list[int]:
    multiplicities: list[int] = []
    order = len(basis.little_group_ops)
    for irrep in basis.irreps:
        normalization = (
            projective_character_normalization(irrep)
            if basis.character_mode == "projective_only"
            else 1
        )
        inner = sum(
            irrep.characters_zero[idx].conjugate() * band_projective_character[idx]
            for idx in range(order)
        ) / (order * normalization)
        if abs(inner.imag) > 1e-6:
            raise ValueError(f"EBR multiplicity has nonzero imaginary part: {inner}")
        value = round(inner.real)
        if abs(inner.real - value) > 1e-6:
            raise ValueError(f"EBR multiplicity is nonintegral: {inner}")
        multiplicities.append(int(value))
    return multiplicities


def _character_from_multiplicities(
    basis: BasisData,
    alpha: list[Fraction],
    multiplicities: list[int],
) -> list[complex]:
    values = [0j for _ in basis.little_group_ops]
    for multiplicity, irrep in zip(multiplicities, basis.irreps):
        irrep_values = (
            list(irrep.characters_zero)
            if basis.character_mode == "projective_only"
            else characters_at_alpha(irrep, basis.kv, alpha)
        )
        for idx, value in enumerate(irrep_values):
            values[idx] += int(multiplicity) * value
    return values


def _ebr_entries_for_basis_uncached(
    basis: BasisData,
    alpha: tuple[Fraction, ...],
    k_point: tuple[Fraction, Fraction, Fraction],
    site_orbit_data: list[dict[str, Any]],
    su2_lifts_by_operation: dict[Any, np.ndarray] | None,
) -> list[dict[str, Any]]:
    little_op_data = [
        (
            (op.rotation, op.translation, op.spin_o3),
            tuple(
                sum(
                    Fraction(spin_time_reversal_sign(op.spin_o3) * op.rotation[col][row], 1) * k_point[col]
                    for col in range(3)
                )
                for row in range(3)
            ),
            _exp2pi(sum(k_point[idx] * op.translation[idx] for idx in range(3))),
        )
        for op in basis.little_group_ops
    ]
    entries: list[dict[str, Any]] = []
    for data in site_orbit_data:
        band_character = [
            little_phase
            * _projective_band_character(
                k_point=k_point,
                little_op=little_op,
                rotated_k=rotated_k,
                q_witnesses=data["witnesses"],
                site_ops=data["site_ops"],
                site_op_index_by_key=data["site_op_index_by_key"],
                site_irrep_character=data["site_character"],
                su2_lifts_by_operation=su2_lifts_by_operation,
            )
            for little_op, rotated_k, little_phase in little_op_data
        ]
        entries.append(
            {
                "wyckoff_letter": data["wyckoff_letter"],
                "site_irrep": data["site_irrep"],
                "site_irrep_dimension": data["site_irrep_dimension"],
                "band_projective_character": [_complex_pair(value) for value in band_character],
                "multiplicities": _decompose_into_k_irreps(basis, band_character),
            }
        )
    return entries


def _k_label_ebr_worker(
    payload: tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[Any, np.ndarray] | None],
) -> dict[str, Any]:
    raw_k_label, point_group_data, site_orbit_data, su2_lifts_by_operation = payload
    k_label = KLabelData.from_json(raw_k_label)
    alpha = tuple(_basis_sample_alpha(raw_k_label, point_group_data))
    k_point = tuple(KVecData.from_json(raw_k_label["basis"]["kv"]).sample_point(list(alpha)))
    return {
        "label": k_label.label,
        "nfree": k_label.nfree,
        "sample_alpha": [str(value) for value in alpha],
        "sample_k": [str(value) for value in k_point],
        "irreps": [irrep.label for irrep in k_label.basis.irreps],
        "wyckoff_ebrs": _ebr_entries_for_basis_uncached(
            k_label.basis,
            alpha,
            k_point,
            site_orbit_data,
            su2_lifts_by_operation,
        ),
    }


def _canonical_cell_ebr_worker(
    payload: tuple[CellData, PointGroupData, list[dict[str, Any]], dict[Any, np.ndarray] | None],
) -> tuple[str, list[dict[str, Any]]]:
    cell, point_group, site_orbit_data, su2_lifts_by_operation = payload
    alpha = tuple(cell_sample_parameters(cell, point_group))
    k_point = tuple(cell.kv.sample_point(list(alpha)))
    return (
        cell.label,
        _ebr_entries_for_basis_uncached(
            cell.basis,
            alpha,
            k_point,
            site_orbit_data,
            su2_lifts_by_operation,
        ),
    )


def _parallel_map_ordered(worker, payloads: list[Any], workers: int) -> list[Any]:
    worker_count = max(1, int(workers))
    if worker_count <= 1 or len(payloads) <= 1:
        return [worker(payload) for payload in payloads]
    with futures.ProcessPoolExecutor(max_workers=min(worker_count, len(payloads))) as executor:
        return list(executor.map(worker, payloads))


def build_ebr_payload(
    geometry_payload: dict[str, Any],
    *,
    group_type: str,
    msg_pkl: Path,
    msg_label: str | int | None = None,
    ssg_reps: Path,
    optimize: bool,
    real_space_payload: dict[str, Any] | None = None,
    merged_data: dict[str, Any] | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    total_t0 = time.perf_counter()
    require_strict_geometry_payload(geometry_payload, context="geometry JSON")
    resolved_msg_label = str(msg_label or geometry_payload.get("metadata", {}).get("msg_label"))
    if merged_data is None:
        stage_t0 = time.perf_counter()
        stage_log("building little-group representations from SSGReps")
        merged_data = build_representations_from_ssg(
            geometry_payload,
            ssg_reps_path=ssg_reps,
            msg_pkl=msg_pkl,
            msg_label=msg_label,
            group_type=group_type,
            optimize=optimize,
        )
        stage_log(
            f"built little-group representations for {len(merged_data['k_labels'])} k-labels "
            f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
        )
        stage_t0 = time.perf_counter()
        stage_log("rewriting primitive operations via msg.pkl")
        merged_data = rewrite_exported_payload_with_msg_ops(
            merged_data,
            sgnum=int(geometry_payload["sgnum"]),
            msg_label=msg_label or geometry_payload.get("metadata", {}).get("msg_label"),
            msg_pkl=msg_pkl,
        )
        stage_log(f"rewrote primitive operations (elapsed {time.perf_counter() - stage_t0:.2f}s)")
    else:
        require_strict_geometry_payload(merged_data, context="merged primitive data JSON")
        merged_msg_label = str(merged_data.get("metadata", {}).get("msg_label", ""))
        merged_group_type = str(merged_data.get("metadata", {}).get("representation_group_type", ""))
        if int(merged_data["sgnum"]) != int(geometry_payload["sgnum"]) or merged_msg_label != resolved_msg_label:
            raise ValueError(
                "merged primitive data JSON does not match geometry/request: "
                f"data has sgnum={merged_data['sgnum']}, msg_label={merged_msg_label!r}; "
                f"request has sgnum={geometry_payload['sgnum']}, msg_label={resolved_msg_label!r}"
            )
        if merged_group_type and merged_group_type != group_type:
            raise ValueError(
                "merged primitive data JSON group type does not match request: "
                f"data has {merged_group_type!r}, request has {group_type!r}"
            )
        stage_log(f"using provided merged primitive data for {len(merged_data['k_labels'])} k-labels")
    su2_lifts_by_operation = _double_su2_lifts_by_operation(merged_data["point_group_data"])
    if group_type == "double" and su2_lifts_by_operation is None:
        raise ValueError("double EBR construction requires full-operation SU2 lifts in point_group_data")
    if real_space_payload is None:
        stage_t0 = time.perf_counter()
        stage_log("building real-space Wyckoff payload")
        real_space_payload = build_real_space_wyckoff_payload(
            msg_pkl=msg_pkl,
            msg_label=resolved_msg_label,
        )
        stage_log(
            f"built real-space Wyckoff payload: {len(real_space_payload['wyckoff_positions'])} positions "
            f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
        )
    else:
        real_space_sgnum = int(real_space_payload.get("sgnum", -1))
        real_space_msg_label = str(real_space_payload.get("msg_label", ""))
        if real_space_sgnum != int(geometry_payload["sgnum"]) or real_space_msg_label != resolved_msg_label:
            raise ValueError(
                "real-space Wyckoff payload does not match geometry/request: "
                f"wyckoff has sgnum={real_space_sgnum}, msg_label={real_space_msg_label!r}; "
                f"request has sgnum={geometry_payload['sgnum']}, msg_label={resolved_msg_label!r}"
            )
        stage_log(
            f"using provided real-space Wyckoff payload: {len(real_space_payload['wyckoff_positions'])} positions"
        )
    stage_t0 = time.perf_counter()
    stage_log("building site irreps")
    site_payload = build_site_irrep_payload(
        real_space_payload,
        group_type=group_type,
        msg_pkl=msg_pkl,
        ssg_reps=ssg_reps,
        workers=workers,
    )
    stage_log(
        f"built site irreps for {len(site_payload['wyckoff_site_irreps'])} Wyckoff entries "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    site_irreps_by_letter = _site_irrep_lookup(site_payload)
    full_ops = [_parse_op_json(op) for op in real_space_payload["real_space_ops"]]
    site_orbit_data: list[dict[str, Any]] = []
    stage_t0 = time.perf_counter()
    stage_log("building site orbit data")
    for wyckoff in real_space_payload["wyckoff_positions"]:
        site_ops = _canonical_site_op_order([_parse_op_json(op) for op in wyckoff["stabilizer_ops"]])
        site_op_index_by_key = {_op_key(op): idx for idx, op in enumerate(site_ops)}
        if len(site_op_index_by_key) != len(site_ops):
            raise ValueError(f"duplicate site operation keys for Wyckoff {wyckoff['letter']}")
        q = _sample_wyckoff_generic_point(wyckoff, full_ops, site_ops)
        witnesses = _orbit_witnesses(q, full_ops, int(wyckoff["multiplicity"]))
        inverse_witnesses = [(q_image, witness, _inverse_op(witness)) for q_image, witness in witnesses]
        for site_irrep in site_irreps_by_letter[str(wyckoff["letter"])]:
            site_orbit_data.append(
                {
                    "wyckoff_letter": wyckoff["letter"],
                    "site_irrep": site_irrep["label"],
                    "site_irrep_dimension": site_irrep["dimension"],
                    "site_ops": site_ops,
                    "site_op_index_by_key": site_op_index_by_key,
                    "witnesses": inverse_witnesses,
                    "site_character": [_complex(value) for value in site_irrep.get("unitary_characters", site_irrep["characters"])],
                }
            )
    stage_log(
        f"built site orbit data: {len(site_orbit_data)} site irreps "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )

    ebr_entries_cache: dict[tuple[BasisData, tuple[Fraction, ...], tuple[Fraction, Fraction, Fraction]], list[dict[str, Any]]] = {}

    def ebr_entries_for_basis(
        basis: BasisData,
        alpha: list[Fraction],
        k_point: tuple[Fraction, Fraction, Fraction],
        su2_lifts_by_operation: dict[Any, np.ndarray] | None,
    ) -> list[dict[str, Any]]:
        cache_key = (basis, tuple(alpha), tuple(k_point))
        cached_entries = ebr_entries_cache.get(cache_key)
        if cached_entries is not None:
            return cached_entries
        entries = _ebr_entries_for_basis_uncached(
            basis,
            tuple(alpha),
            tuple(k_point),
            site_orbit_data,
            su2_lifts_by_operation,
        )
        ebr_entries_cache[cache_key] = entries
        return entries

    def transported_ebr_entries_for_basis(
        entries: list[dict[str, Any]],
        basis: BasisData,
        alpha: list[Fraction],
    ) -> list[dict[str, Any]]:
        transported: list[dict[str, Any]] = []
        for entry in entries:
            multiplicities = [int(value) for value in entry["multiplicities"]]
            band_character = _character_from_multiplicities(basis, alpha, multiplicities)
            transported.append(
                {
                    **entry,
                    "band_projective_character": [_complex_pair(value) for value in band_character],
                    "multiplicities": multiplicities,
                }
            )
        return transported

    k_results: list[dict[str, Any]] = []
    stage_t0 = time.perf_counter()
    stage_log("building k-label EBR multiplicities")
    k_label_payloads = [
        (raw_k_label, merged_data["point_group_data"], site_orbit_data, su2_lifts_by_operation)
        for raw_k_label in merged_data["k_labels"]
    ]
    k_results = _parallel_map_ordered(_k_label_ebr_worker, k_label_payloads, workers)
    stage_log(
        f"built k-label EBR multiplicities for {len(k_results)} labels "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )

    point_group = PointGroupData.from_json(merged_data["point_group_data"])
    k_label_data = [KLabelData.from_json(item) for item in merged_data["k_labels"]]
    k_labels_by_label = {item.label: item for item in k_label_data}
    primitive_ops = tuple(SymOpData.from_json(op) for op in merged_data["primitive_spacegroup_ops"])
    stage_t0 = time.perf_counter()
    stage_log("building local cells")
    arms = build_k_label_arm_entries(k_label_data, primitive_ops, point_group)
    canonical_basis_by_k_label = {
        label: unique_element(
            [arm.basis for arm in arm_list if arm.is_canonical],
            context=f"canonical arm basis for {label}",
        )
        for label, arm_list in arms.items()
    }
    cells = annotate_cell_canonical_labels(
        build_local_cells(k_label_data, arms, point_group, workers=workers),
        k_labels_by_label,
        canonical_basis_by_k_label,
        point_group,
    )
    stage_log(f"built and annotated {len(cells)} local cells (elapsed {time.perf_counter() - stage_t0:.2f}s)")

    def canonical_source_cell_for_transport(cell):
        if cell.is_canonical:
            return cell
        alpha = cell_sample_parameters(cell, point_group)
        inverse_op = inverse_symop(cell.k_label_map_operation, point_group)
        canonical_kv = apply_symop_to_kvec(inverse_op, cell.kv, point_group)
        canonical_point = canonical_kv.sample_point(alpha)
        candidates = []
        for candidate in cells:
            if candidate.k_label != cell.k_label or candidate.nfree != cell.nfree or not candidate.is_canonical:
                continue
            if not same_affine_kset_mod_reciprocal(canonical_kv, candidate.kv):
                continue
            solved = solve_target_parameters_at_kpoint(canonical_point, candidate.kv)
            if solved is None:
                continue
            alpha_candidate, reciprocal_shift = normalize_periodic_parameters(
                candidate.kv,
                solved[0],
                solved[1],
            )
            if candidate.nfree == 1 and not line_cell_contains_parameter(candidate, alpha_candidate, interior=True):
                continue
            candidates.append(candidate)
        if len(candidates) == 1:
            return candidates[0]
        return None

    canonical_cell_entries: dict[str, list[dict[str, Any]]] = {}
    stage_t0 = time.perf_counter()
    stage_log("building canonical-cell EBR multiplicities")
    canonical_payloads = [
        (cell, point_group, site_orbit_data, su2_lifts_by_operation)
        for cell in cells
        if cell.is_canonical
    ]
    canonical_cell_entries = dict(
        _parallel_map_ordered(_canonical_cell_ebr_worker, canonical_payloads, workers)
    )
    stage_log(
        f"built canonical-cell EBR multiplicities for {len(canonical_cell_entries)} cells "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )

    local_cell_results: list[dict[str, Any]] = []
    stage_t0 = time.perf_counter()
    stage_log("building local-cell EBR multiplicities")
    for cell in cells:
        alpha = cell_sample_parameters(cell, point_group)
        k_point = tuple(cell.kv.sample_point(alpha))
        source_cell = canonical_source_cell_for_transport(cell)
        if cell.is_canonical:
            entries = canonical_cell_entries[cell.label]
        elif source_cell is not None and source_cell.label in canonical_cell_entries:
            entries = transported_ebr_entries_for_basis(
                canonical_cell_entries[source_cell.label],
                cell.basis,
                alpha,
            )
        else:
            entries = ebr_entries_for_basis(
                cell.basis,
                alpha,
                k_point,
                su2_lifts_by_operation,
            )
        local_cell_results.append(
            {
                "label": cell.label,
                "k_label": cell.k_label,
                "nfree": cell.nfree,
                "sample_alpha": [str(value) for value in alpha],
                "sample_k": [str(value) for value in k_point],
                "irreps": [irrep.label for irrep in cell.basis.irreps],
                "wyckoff_ebrs": entries,
            }
        )
    stage_log(
        f"built local-cell EBR multiplicities for {len(local_cell_results)} cells "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s, total {time.perf_counter() - total_t0:.2f}s)"
    )
    return {
        "sgnum": int(geometry_payload["sgnum"]),
        "basis": "primitive",
        "group_type": group_type,
        "source": "Induced band representations from real-space site-stabilizer irreps",
        "k_labels": k_results,
        "local_cells": local_cell_results,
        "real_space_wyckoff": real_space_payload,
        "site_irreps": site_payload,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EBR multiplicities from primitive-basis geometry.")
    parser.add_argument("ssgnum", help="Complete spin-group ssgNum, e.g. 46.1.338.1000.")
    parser.add_argument("--geometry-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group-type", choices=("single", "double"), default="single")
    parser.add_argument("--msg-pkl", type=Path, default=DEFAULT_SSG_MSG_PKL)
    parser.add_argument("--ssg-reps", type=Path, default=DEFAULT_SSG_REPS)
    parser.add_argument(
        "--data-input",
        type=Path,
        default=None,
        help="Optional merged primitive data JSON already generated by generate_bs_from_sg.py.",
    )
    parser.add_argument(
        "--real-space-wyckoff-input",
        type=Path,
        default=None,
        help="Optional reusable real-space Wyckoff JSON generated for the same MSG.",
    )
    parser.add_argument(
        "--real-space-wyckoff-output",
        type=Path,
        default=None,
        help="Optional path to write the reusable real-space Wyckoff JSON.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for independent EBR-stage tasks.",
    )
    parser.add_argument(
        "--ebr-workers",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--cell-workers",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--optimize", action="store_true")
    args = parser.parse_args()
    geometry_payload = json.loads(args.geometry_input.read_text(encoding="utf-8"))
    requested_msg_label = resolve_requested_msg_label(
        args.ssgnum,
        args.msg_pkl,
    )
    geometry_msg_label = str(geometry_payload.get("metadata", {}).get("msg_label", ""))
    if geometry_msg_label != requested_msg_label:
        raise SystemExit(
            "geometry JSON msg_label does not match the requested group: "
            f"geometry has {geometry_msg_label!r}, request resolved to {requested_msg_label!r}"
        )
    real_space_payload = None
    if args.real_space_wyckoff_input is not None:
        real_space_payload = json.loads(args.real_space_wyckoff_input.read_text(encoding="utf-8"))
    merged_data = None
    if args.data_input is not None:
        merged_data = json.loads(args.data_input.read_text(encoding="utf-8"))
    legacy_worker_values = [
        int(value)
        for value in (args.ebr_workers, args.cell_workers)
        if value is not None
    ]
    if legacy_worker_values:
        if len(set(legacy_worker_values + [int(args.workers)])) != 1 and int(args.workers) != 1:
            raise SystemExit("Use one unified --workers value; separate worker counts are no longer supported.")
        if len(set(legacy_worker_values)) != 1:
            raise SystemExit("Use one unified --workers value; separate worker counts are no longer supported.")
        worker_count = int(args.workers) if int(args.workers) != 1 else legacy_worker_values[0]
    else:
        worker_count = int(args.workers)
    worker_count = max(1, worker_count)
    payload = build_ebr_payload(
        geometry_payload,
        group_type=args.group_type,
        msg_pkl=args.msg_pkl,
        msg_label=requested_msg_label,
        ssg_reps=args.ssg_reps,
        optimize=args.optimize,
        real_space_payload=real_space_payload,
        merged_data=merged_data,
        workers=worker_count,
    )
    if args.real_space_wyckoff_output is not None:
        args.real_space_wyckoff_output.parent.mkdir(parents=True, exist_ok=True)
        args.real_space_wyckoff_output.write_text(
            json.dumps(payload["real_space_wyckoff"], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.group_type} EBR multiplicities for SG {payload['sgnum']} "
        f"({requested_msg_label}) to {args.output}"
    )


if __name__ == "__main__":
    main()
