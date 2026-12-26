#!/usr/bin/env python3
"""
Build the compatibility matrix C on top of the strict paper-layer path families.

The paper layer decides:
  - maximal manifolds
  - direct paths
  - independent paths
  - one vs two compatibility-relation sets in II.C

This module only realizes those paper families as exact local matrices and then
projects them onto the paper-maximal variable layer used by the BS solver.
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Sequence

from exact_affine_core import (
    KVecData,
    PointGroupData,
    SymOpData,
    integer_annihilator_rows,
    integer_kernel_basis,
    kvec_annihilator_rows,
    kvec_from_bandpaths_manifold,
    kvec_from_components,
    primitive_row,
    rational_constant_vector,
    rational_free_parameter_matrix,
    rational_rref,
    rational_nullspace_basis,
    rational_row_to_int,
    solve_integer_shift_from_annihilator,
    solve_rational_linear_or_none,
)
import minimal_kpaths_paper as PAPER_BANDPATHS
import swyckoff_manifold_source as SWYCKOFF_MANIFOLDS
from msg_ops_source import (
    SPIN_O3_EQUIVALENCE_TOLERANCE,
    full_operation_lookup_signature,
    identity_rotation,
    mod_one_fraction,
    parse_fraction,
    rewrite_exported_payload_with_msg_ops,
    spin_o3_equivalence_distance,
    spin_o3_key,
    spin_time_reversal_sign,
    translation_key,
)


def stage_log(message: str) -> None:
    print(f"[generate_c] {message}", file=sys.stderr, flush=True)


def parse_complex_pair(value: Any) -> complex:
    return complex(float(value[0]), float(value[1]))


def solve_rational_linear(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    augmented = [row[:] + [rhs] for row, rhs in zip(A, b)]
    rref, pivots = rational_rref(augmented)
    m = len(rref)
    n = len(rref[0]) - 1 if rref else len(A[0]) if A else 0
    for row in range(m):
        if all(rref[row][col] == 0 for col in range(n)) and rref[row][-1] != 0:
            raise ValueError("inconsistent rational linear system")
    x = [Fraction(0, 1) for _ in range(n)]
    for row_idx, pivot_col in enumerate(pivots):
        if pivot_col >= n:
            raise ValueError("unexpected pivot in augmented column")
        x[pivot_col] = rref[row_idx][-1]
    return x


def inverse_permutation(permutation: list[int]) -> list[int]:
    inv = [0 for _ in permutation]
    for idx, value in enumerate(permutation):
        inv[value] = idx
    return inv


def compose_permutations(first: list[int], second: list[int]) -> list[int]:
    if len(first) != len(second):
        raise ValueError(f"cannot compose permutations with different sizes: {first}, {second}")
    return [second[first[idx]] for idx in range(len(first))]


def unique_element(values: Iterable[Any], *, context: str) -> Any:
    unique = tuple(values)
    if not unique:
        raise ValueError(f"expected a unique value for {context}, but found none")
    if len(unique) != 1:
        raise ValueError(f"expected a unique value for {context}, but found {len(unique)} candidates: {list(unique)}")
    (value,) = unique
    return value


def _dedupe_symops(ops: Iterable[SymOpData]) -> tuple[SymOpData, ...]:
    seen: set[tuple[Any, ...]] = set()
    deduped: list[SymOpData] = []
    for op in ops:
        signature = symop_signature(op)
        if signature in seen:
            continue
        seen.add(signature)
        deduped.append(op)
    return tuple(deduped)


def cispi(value: Fraction | float) -> complex:
    import cmath

    return cmath.exp(1j * float(value) * 3.141592653589793)


def projective_character_normalization(irrep: IrrepData) -> int:
    # SSGReps magnetic corep ``character`` data is restricted to the unitary
    # subgroup. For antiunitary little groups its exact orthogonality norm is
    # the backend torsion (1, 2, or 4), with 0 used by some already unit-norm
    # double-corep cases.
    return max(1, int(irrep.torsion))

@dataclass(frozen=True)
class IrrepData:
    label: str
    characters_zero: tuple[complex, ...]
    translations: tuple[tuple[Fraction, ...], ...]
    torsion: int = 1
    rep_degree: int = 1

    @staticmethod
    def from_json(data: dict[str, Any]) -> "IrrepData":
        return IrrepData(
            label=str(data["label"]),
            characters_zero=tuple(parse_complex_pair(v) for v in data["characters_zero"]),
            translations=tuple(tuple(parse_fraction(x) for x in row) for row in data["translations"]),
            torsion=int(data.get("torsion", 1)),
            rep_degree=int(data.get("rep_degree", 1)),
        )


_BASIS_CACHE_REGISTRY: dict[int, BasisData] = {}
_IRREP_CACHE_REGISTRY: dict[int, IrrepData] = {}
_POINT_GROUP_CACHE_REGISTRY: dict[int, PointGroupData] = {}


def _basis_cache_id(basis: BasisData) -> int:
    key = id(basis)
    _BASIS_CACHE_REGISTRY.setdefault(key, basis)
    return key


def _irrep_cache_id(irrep: IrrepData) -> int:
    key = id(irrep)
    _IRREP_CACHE_REGISTRY.setdefault(key, irrep)
    return key


def _point_group_cache_id(point_group_data: PointGroupData) -> int:
    key = id(point_group_data)
    _POINT_GROUP_CACHE_REGISTRY.setdefault(key, point_group_data)
    return key


@lru_cache(maxsize=200000)
def _basis_sample_point_cached(
    basis_id: int,
    alpha_key: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    basis = _BASIS_CACHE_REGISTRY[basis_id]
    return tuple(basis.kv.sample_point(list(alpha_key)))


@lru_cache(maxsize=200000)
def _little_group_shift_phase_factors_cached(
    basis_id: int,
    reciprocal_shift_key: tuple[int, ...],
) -> tuple[complex, ...]:
    basis = _BASIS_CACHE_REGISTRY[basis_id]
    if all(value == 0 for value in reciprocal_shift_key):
        return tuple(complex(1.0, 0.0) for _ in basis.little_group_ops)
    factors: list[complex] = []
    for op in basis.little_group_ops:
        tau = op.translation
        phase = sum(reciprocal_shift_key[i] * tau[i] for i in range(len(tau)))
        factors.append(cispi(2 * phase))
    return tuple(factors)


@lru_cache(maxsize=200000)
def _section_alignment_data_cached(
    source_basis_id: int,
    target_basis_id: int,
) -> tuple[tuple[int, ...], tuple[tuple[Fraction, ...], ...]]:
    source_basis = _BASIS_CACHE_REGISTRY[source_basis_id]
    target_basis = _BASIS_CACHE_REGISTRY[target_basis_id]
    source_index_by_operation: dict[int, int] = {}
    for source_idx, source_operation_idx in enumerate(source_basis.little_group_operation_indices):
        operation_idx = int(source_operation_idx)
        if operation_idx in source_index_by_operation:
            raise ValueError("source little group has duplicate operation representatives")
        source_index_by_operation[operation_idx] = source_idx
    source_indices: list[int] = []
    section_deltas: list[tuple[Fraction, ...]] = []
    for target_idx, target_op in enumerate(target_basis.little_group_ops):
        source_idx = source_index_by_operation.get(int(target_basis.little_group_operation_indices[target_idx]))
        if source_idx is None:
            raise ValueError("target little-group operation is not a subgroup of source little group")
        source_op = source_basis.little_group_ops[source_idx]
        section_delta = tuple(
            source_op.translation[dim] - target_op.translation[dim]
            for dim in range(len(target_op.translation))
        )
        if any(value.denominator != 1 for value in section_delta):
            raise ValueError(
                "Seitz representatives for rotation differ by a non-lattice translation: "
                f"source={source_op.translation}, target={target_op.translation}"
            )
        source_indices.append(source_idx)
        section_deltas.append(section_delta)
    return tuple(source_indices), tuple(section_deltas)


@dataclass(frozen=True)
class BasisData:
    kv: KVecData
    little_group_ops: tuple[SymOpData, ...]
    little_group_global_indices: tuple[int, ...]
    little_group_operation_indices: tuple[int, ...]
    magnetic_little_group_ops: tuple[SymOpData, ...]
    magnetic_little_group_operation_indices: tuple[int, ...]
    magnetic_little_group_time_reversal: tuple[int, ...]
    irreps: tuple[IrrepData, ...]
    character_mode: str
    double_su2_lifts: tuple[tuple[tuple[complex, ...], ...], ...] | None = None

    @staticmethod
    def from_json(data: dict[str, Any]) -> "BasisData":
        if "character_mode" not in data:
            raise ValueError("basis JSON is missing character_mode")
        if "magnetic_little_group_ops" not in data:
            raise ValueError("basis JSON is missing magnetic_little_group_ops")
        if "magnetic_little_group_operation_indices" not in data:
            raise ValueError("basis JSON is missing magnetic_little_group_operation_indices")
        if "magnetic_little_group_time_reversal" not in data:
            raise ValueError("basis JSON is missing magnetic_little_group_time_reversal")
        raw_double_su2_lifts = data.get("double_su2_lifts")
        double_su2_lifts = (
            None
            if raw_double_su2_lifts is None
            else tuple(
                tuple(
                    tuple(parse_complex_pair(value) for value in row)
                    for row in matrix
                )
                for matrix in raw_double_su2_lifts
            )
        )
        return BasisData(
            kv=KVecData.from_json(data["kv"]),
            little_group_ops=tuple(SymOpData.from_json(op) for op in data["little_group_ops"]),
            little_group_global_indices=tuple(int(v) - 1 for v in data["little_group_global_indices"]),
            little_group_operation_indices=tuple(int(v) - 1 for v in data["little_group_operation_indices"]),
            magnetic_little_group_ops=tuple(SymOpData.from_json(op) for op in data["magnetic_little_group_ops"]),
            magnetic_little_group_operation_indices=tuple(
                int(v) - 1
                for v in data["magnetic_little_group_operation_indices"]
            ),
            magnetic_little_group_time_reversal=tuple(int(v) for v in data["magnetic_little_group_time_reversal"]),
            irreps=tuple(IrrepData.from_json(ir) for ir in data["irreps"]),
            character_mode=str(data["character_mode"]),
            double_su2_lifts=double_su2_lifts,
        )


@dataclass(frozen=True)
class KLabelData:
    label: str
    nfree: int
    basis: BasisData

    @staticmethod
    def from_json(data: dict[str, Any]) -> "KLabelData":
        return KLabelData(
            label=str(data["label"]),
            nfree=int(data["nfree"]),
            basis=BasisData.from_json(data["basis"]),
        )


@dataclass(frozen=True)
class ArmData:
    arm_index: int
    canonical_kv: KVecData
    kv: KVecData
    basis: BasisData
    is_canonical: bool
    k_label_map_operation: SymOpData
    k_label_map_operations: tuple[SymOpData, ...]


@dataclass(frozen=True)
class BranchBasisData:
    operation: SymOpData
    basis: BasisData

    @staticmethod
    def from_json(data: dict[str, Any]) -> "BranchBasisData":
        return BranchBasisData(
            operation=SymOpData.from_json(data["operation"]),
            basis=BasisData.from_json(data["basis"]),
        )


@dataclass(frozen=True)
class CellData:
    label: str
    k_label: str
    arm_index: int
    nfree: int
    is_canonical: bool
    kv: KVecData
    canonical_kv: KVecData
    k_label_map_operation: SymOpData
    k_label_map_operations: tuple[SymOpData, ...]
    basis: BasisData
    branch_bases: tuple[BranchBasisData, ...] = ()
    canonical_irrep_labels: tuple[str, ...] = ()
    canonical_irrep_label_candidates: tuple[tuple[str, ...], ...] = ()
    segment_index: int | None = None
    interval_start: Fraction | None = None
    interval_end: Fraction | None = None
    period: Fraction | None = None
    sample_parameter: Fraction | None = None

    @staticmethod
    def from_json(data: dict[str, Any]) -> "CellData":
        required_keys = (
            "branch_bases",
            "canonical_irrep_labels",
            "canonical_irrep_label_candidates",
        )
        missing = [key for key in required_keys if key not in data]
        if missing:
            raise ValueError(f"cell JSON is missing required keys {missing}")
        return CellData(
            label=str(data["label"]),
            k_label=str(data["k_label"]),
            arm_index=int(data["arm_index"]),
            nfree=int(data["nfree"]),
            is_canonical=bool(data["is_canonical"]),
            kv=KVecData.from_json(data["kv"]),
            canonical_kv=KVecData.from_json(data["canonical_kv"]),
            k_label_map_operation=SymOpData.from_json(data["k_label_map_operation"]),
            k_label_map_operations=tuple(SymOpData.from_json(op) for op in data["k_label_map_operations"]),
            basis=BasisData.from_json(data["basis"]),
            branch_bases=tuple(BranchBasisData.from_json(item) for item in data["branch_bases"]),
            canonical_irrep_labels=tuple(str(v) for v in data["canonical_irrep_labels"]),
            canonical_irrep_label_candidates=tuple(
                tuple(str(x) for x in candidate)
                for candidate in data["canonical_irrep_label_candidates"]
            ),
            segment_index=int(data["segment_index"]) if "segment_index" in data else None,
            interval_start=parse_fraction(data["interval_start"]) if "interval_start" in data else None,
            interval_end=parse_fraction(data["interval_end"]) if "interval_end" in data else None,
            period=parse_fraction(data["period"]) if "period" in data else None,
            sample_parameter=parse_fraction(data["sample_parameter"]) if "sample_parameter" in data else None,
        )


@dataclass(frozen=True)
class RepresentativeManifoldData:
    label: str
    base_label: str
    nfree: int
    kv: KVecData
    equivalent_cell_indices: tuple[int, ...]
    representative_cell_index: int
    k_labels: tuple[str, ...]
    little_group_global_indices: tuple[int, ...]
    canonical_irrep_labels: tuple[str, ...]
    metadata: dict[str, Any]

def is_identity_symop(op: SymOpData) -> bool:
    return (
        op.rotation == identity_rotation(len(op.rotation))
        and all(value == 0 for value in op.translation)
        and spin_time_reversal_sign(op.spin_o3) > 0
        and spin_o3_key(op.spin_o3) == identity_rotation(len(op.spin_o3))
    )


def matmul_complex_matrix(
    left: tuple[tuple[complex, ...], ...],
    right: tuple[tuple[complex, ...], ...],
) -> tuple[tuple[complex, ...], ...]:
    return tuple(
        tuple(
            sum(left[row][mid] * right[mid][col] for mid in range(len(right)))
            for col in range(len(right[0]))
        )
        for row in range(len(left))
    )


def dagger_complex_matrix(matrix: tuple[tuple[complex, ...], ...]) -> tuple[tuple[complex, ...], ...]:
    return tuple(
        tuple(matrix[col][row].conjugate() for col in range(len(matrix)))
        for row in range(len(matrix[0]))
    )


def complex_matrix_distance(
    left: tuple[tuple[complex, ...], ...],
    right: tuple[tuple[complex, ...], ...],
) -> float:
    return max(
        abs(left[row][col] - right[row][col])
        for row in range(len(left))
        for col in range(len(left[row]))
    )


def double_su2_conjugation_sign(
    basis: BasisData,
    transporter_op: SymOpData | None,
    transporter_rotation: tuple[tuple[int, ...], ...],
    source_rotation: tuple[tuple[int, ...], ...],
    target_rotation: tuple[tuple[int, ...], ...],
    point_group_data: PointGroupData,
    *,
    source_op: SymOpData | None = None,
    target_op: SymOpData | None = None,
    transporter_is_antiunitary: bool = False,
) -> int:
    if point_group_data.operation_su2 is None:
        raise ValueError(
            "double-cover transport requires full-operation SSGReps SU2 data; "
            "rotation-level double_su2_lifts fallback is disabled"
        )

    def lift_for_operation_or_rotation(
        op: SymOpData | None,
        rotation: tuple[tuple[int, ...], ...],
        *,
        context: str,
    ) -> tuple[tuple[complex, ...], ...]:
        if op is None:
            raise ValueError(f"{context} double-cover transport requires a full operation, not a rotation-only lift")
        canonical_op = canonical_symop_for_full_operation(op, point_group_data)
        operation_index = point_group_data.operation_to_index[symop_lookup_signature(canonical_op)]
        return point_group_data.operation_su2[operation_index]

    h = lift_for_operation_or_rotation(
        transporter_op,
        transporter_rotation,
        context="transporter",
    )
    g = lift_for_operation_or_rotation(
        source_op,
        source_rotation,
        context="source little-group operation",
    )
    target = lift_for_operation_or_rotation(
        target_op,
        target_rotation,
        context="target little-group operation",
    )
    g_input = (
        tuple(tuple(value.conjugate() for value in row) for row in g)
        if transporter_is_antiunitary
        else g
    )
    transported = matmul_complex_matrix(matmul_complex_matrix(h, g_input), dagger_complex_matrix(h))
    if complex_matrix_distance(transported, target) < 1e-4:
        return 1
    minus_target = tuple(tuple(-value for value in row) for row in target)
    if complex_matrix_distance(transported, minus_target) < 1e-4:
        return -1
    raise ValueError(
        "failed to identify SU2 double-cover center sign for conjugated rotation "
        f"{source_rotation} by {transporter_rotation}"
    )


def symop_signature(
    op: SymOpData,
) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]]:
    return op.rotation, translation_key(op.translation), spin_o3_key(op.spin_o3)


def symop_lookup_signature(
    op: SymOpData,
) -> tuple[
    tuple[tuple[int, ...], ...],
    tuple[Fraction, ...],
    tuple[int, tuple[float, float, float, float]],
]:
    return full_operation_lookup_signature(op.rotation, op.translation, op.spin_o3)


def symop_to_metadata(op: SymOpData) -> dict[str, Any]:
    return {
        "rotation": [list(row) for row in op.rotation],
        "translation": [str(value) for value in op.translation],
        "spin_o3": [list(row) for row in op.spin_o3],
    }


def symop_from_metadata(data: dict[str, Any]) -> SymOpData:
    return SymOpData.from_json(data)


def symop_from_operation_index(operation_index: int, point_group_data: PointGroupData) -> SymOpData:
    return SymOpData(
        rotation=point_group_data.operation_rotations[operation_index],
        translation=point_group_data.operation_translations[operation_index],
        spin_o3=point_group_data.operation_spin_o3[operation_index],
    )


def canonical_symop_for_full_operation(op: SymOpData, point_group_data: PointGroupData) -> SymOpData:
    signature = symop_lookup_signature(op)
    operation_index = point_group_data.operation_to_index.get(signature)
    if operation_index is None:
        target_rotation = op.rotation
        target_translation = translation_key(op.translation)
        matches: list[tuple[int, float]] = []
        for idx, (rotation, translation, spin_o3) in enumerate(
            zip(
                point_group_data.operation_rotations,
                point_group_data.operation_translations,
                point_group_data.operation_spin_o3,
            )
        ):
            if rotation != target_rotation or translation_key(translation) != target_translation:
                continue
            distance = spin_o3_equivalence_distance(op.spin_o3, spin_o3)
            if distance <= SPIN_O3_EQUIVALENCE_TOLERANCE:
                matches.append((idx, distance))
        if len(matches) != 1:
            raise KeyError(signature)
        operation_index = matches[0][0]
    return symop_from_operation_index(operation_index, point_group_data)


def matvec_int_fraction(matrix: tuple[tuple[int, ...], ...], vector: list[Fraction] | tuple[Fraction, ...]) -> list[Fraction]:
    return [
        sum(Fraction(matrix[row][col], 1) * vector[col] for col in range(len(vector)))
        for row in range(len(matrix))
    ]


def matmul_int_matrix(
    left: tuple[tuple[int, ...], ...],
    right: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    dim = len(left)
    return tuple(
        tuple(sum(left[i][k] * right[k][j] for k in range(dim)) for j in range(dim))
        for i in range(dim)
    )


def matmul_float_matrix(
    left: tuple[tuple[float, ...], ...],
    right: tuple[tuple[float, ...], ...],
) -> tuple[tuple[float, ...], ...]:
    dim = len(left)
    return tuple(
        tuple(sum(left[i][k] * right[k][j] for k in range(dim)) for j in range(dim))
        for i in range(dim)
    )


def compose_symops(left: SymOpData, right: SymOpData) -> SymOpData:
    rotation = matmul_int_matrix(left.rotation, right.rotation)
    rotated_translation = matvec_int_fraction(left.rotation, list(right.translation))
    translation = tuple(left.translation[idx] + rotated_translation[idx] for idx in range(len(rotated_translation)))
    spin_o3 = matmul_float_matrix(left.spin_o3, right.spin_o3)
    return SymOpData(rotation, translation, spin_o3)


def inverse_symop(op: SymOpData, point_group_data: PointGroupData) -> SymOpData:
    rot_idx = point_group_data.rotation_to_index[op.rotation]
    inv_rotation = point_group_data.direct_rotations[point_group_data.inverses[rot_idx]]
    rotated = matvec_int_fraction(inv_rotation, list(op.translation))
    translation = tuple(-value for value in rotated)
    spin_o3 = tuple(
        tuple(float(op.spin_o3[col][row]) for col in range(len(op.spin_o3)))
        for row in range(len(op.spin_o3))
    )
    return SymOpData(inv_rotation, translation, spin_o3)


def apply_symop_to_kvec(op: SymOpData, kv: KVecData, point_group_data: PointGroupData) -> KVecData:
    rot_idx = point_group_data.rotation_to_index[op.rotation]
    sign = spin_time_reversal_sign(op.spin_o3)
    reciprocal_rotation = tuple(
        tuple(sign * value for value in row)
        for row in point_group_data.reciprocal_rotations[rot_idx]
    )
    constant_vector = [
        mod_one_fraction(value)
        for value in matvec_int_fraction(reciprocal_rotation, list(kv.constant_vector))
    ]
    free_matrix = [
        [
            sum(Fraction(reciprocal_rotation[row][k], 1) * kv.free_matrix[k][col] for k in range(len(kv.free_matrix)))
            for col in range(len(kv.free_matrix[0]))
        ]
        for row in range(len(kv.free_matrix))
    ]
    return kvec_from_components(constant_vector, free_matrix)


def transport_basis_by_op(
    canonical_basis: BasisData,
    kv_prime: KVecData,
    op: SymOpData,
    point_group_data: PointGroupData,
    *,
    include_normalization_delta: bool | None = None,
    include_reciprocal_shift_phase: bool = True,
    reciprocal_shift_override: Sequence[int | Fraction] | None = None,
) -> BasisData:
    if include_normalization_delta is None:
        include_normalization_delta = True
    transporter_is_antiunitary = spin_time_reversal_sign(op.spin_o3) < 0
    op_rot_idx = point_group_data.rotation_to_index[op.rotation]
    op_reciprocal_sign = spin_time_reversal_sign(op.spin_o3)
    op_reciprocal_rotation = tuple(
        tuple(op_reciprocal_sign * value for value in row)
        for row in point_group_data.reciprocal_rotations[op_rot_idx]
    )
    raw_constant_vector = matvec_int_fraction(
        op_reciprocal_rotation,
        list(canonical_basis.kv.constant_vector),
    )
    if reciprocal_shift_override is None:
        reciprocal_shift_to_kv_prime = [
            raw_constant_vector[dim] - kv_prime.constant_vector[dim]
            for dim in range(len(raw_constant_vector))
        ]
        if any(value.denominator != 1 for value in reciprocal_shift_to_kv_prime):
            raise ValueError(
                f"transported k-vector differs from normalized target by a non-reciprocal shift: "
                f"raw={raw_constant_vector}, target={kv_prime.constant_vector}"
            )
    else:
        reciprocal_shift_to_kv_prime = [parse_fraction(value) for value in reciprocal_shift_override]
        if any(value.denominator != 1 for value in reciprocal_shift_to_kv_prime):
            raise ValueError(
                f"fixed-point transport received a non-reciprocal shift override: "
                f"{reciprocal_shift_override}"
            )
    inv_op = inverse_symop(op, point_group_data)
    transported_ops = [
        compose_symops(op, compose_symops(h, inv_op))
        for h in canonical_basis.little_group_ops
    ]
    transported_magnetic_ops = [
        compose_symops(op, compose_symops(h, inv_op))
        for h in canonical_basis.magnetic_little_group_ops
    ]

    transported_translations = [
        [
            tuple(matvec_int_fraction(op.rotation, list(tau)))
            for tau in irrep.translations
        ]
        for irrep in canonical_basis.irreps
    ]

    normalized_ops: list[SymOpData] = []
    normalized_magnetic_ops: list[SymOpData] = []
    reciprocal_shift_phases: list[complex] = []
    transporter_section_phases: list[complex] = []
    transporter_section_reciprocal_phases: list[complex] = []
    normalization_delta_phases: list[complex] = []
    double_su2_signs: list[int] = []
    normalized_operation_indices: list[int] = []
    normalized_magnetic_operation_indices: list[int] = []
    normalized_magnetic_time_reversal: list[int] = []
    target_zero = kv_prime.sample_point([Fraction(0, 1) for _ in range(3)])
    for idx, lg_op in enumerate(transported_ops):
        canonical_op = canonical_symop_for_full_operation(lg_op, point_group_data)
        normalized_operation_indices.append(point_group_data.operation_to_index[symop_lookup_signature(canonical_op)])
        double_su2_signs.append(
            double_su2_conjugation_sign(
                canonical_basis,
                op,
                op.rotation,
                canonical_basis.little_group_ops[idx].rotation,
                canonical_op.rotation,
                point_group_data,
                source_op=canonical_basis.little_group_ops[idx],
                target_op=canonical_op,
                transporter_is_antiunitary=transporter_is_antiunitary,
            )
        )
        delta = [
            canonical_op.translation[dim] - lg_op.translation[dim]
            for dim in range(len(lg_op.translation))
        ]
        if any(value.denominator != 1 for value in delta):
            raise ValueError(
                "transported little-group operation does not differ from the primitive canonical representative "
                f"by an integer lattice vector: raw={lg_op.translation}, canonical={canonical_op.translation}"
            )
        normalized_ops.append(canonical_op)
        reciprocal_phase = sum(
            reciprocal_shift_to_kv_prime[dim] * canonical_op.translation[dim]
            for dim in range(len(reciprocal_shift_to_kv_prime))
        )
        reciprocal_shift_phases.append(cispi(-2 * reciprocal_phase))
        # Conjugating by h={S|t} gives the raw transporter section shift
        # t - R't for the target rotation R'=SRS^{-1}.  This is part of the
        # same coboundary that converts the conjugated section to the backend
        # canonical section.
        transporter_section_shift = tuple(
            op.translation[dim] - matvec_int_fraction(canonical_op.rotation, list(op.translation))[dim]
            for dim in range(len(op.translation))
        )
        transporter_section_phase = sum(
            target_zero[dim] * transporter_section_shift[dim]
            for dim in range(len(target_zero))
        )
        transporter_section_phases.append(cispi(2 * transporter_section_phase))
        transporter_section_reciprocal_phase = sum(
            reciprocal_shift_to_kv_prime[dim] * transporter_section_shift[dim]
            for dim in range(len(reciprocal_shift_to_kv_prime))
        )
        transporter_section_reciprocal_phases.append(cispi(2 * transporter_section_reciprocal_phase))
        if canonical_basis.character_mode == "projective_only" and any(
            value != 0 for value in transporter_section_shift
        ):
            for irrep_idx in range(len(transported_translations)):
                tau = transported_translations[irrep_idx][idx]
                transported_translations[irrep_idx][idx] = tuple(
                    tau[dim] + transporter_section_shift[dim]
                    for dim in range(len(transporter_section_shift))
                )
        normalization_delta_phase = sum(
            target_zero[dim] * delta[dim]
            for dim in range(len(target_zero))
        )
        normalization_delta_phases.append(
            cispi(2 * normalization_delta_phase)
            if include_normalization_delta
            else 1
        )
        if include_normalization_delta and any(value != 0 for value in delta):
            for irrep_idx in range(len(transported_translations)):
                tau = transported_translations[irrep_idx][idx]
                transported_translations[irrep_idx][idx] = tuple(
                    tau[dim] + delta[dim] for dim in range(len(delta))
                )

    for idx, lg_op in enumerate(transported_magnetic_ops):
        canonical_op = canonical_symop_for_full_operation(lg_op, point_group_data)
        normalized_magnetic_ops.append(canonical_op)
        normalized_magnetic_operation_indices.append(
            point_group_data.operation_to_index[symop_lookup_signature(canonical_op)]
        )
        normalized_magnetic_time_reversal.append(spin_time_reversal_sign(canonical_op.spin_o3))

    selected_phases = (
        [
            reciprocal_shift_phases[idx] * transporter_section_reciprocal_phases[idx]
            for idx in range(len(reciprocal_shift_phases))
        ]
        if include_reciprocal_shift_phase
        else [1 for _ in reciprocal_shift_phases]
    )

    irreps = tuple(
        IrrepData(
            label=irrep.label,
            characters_zero=tuple(
                (
                    irrep.characters_zero[idx].conjugate()
                    if transporter_is_antiunitary
                    else irrep.characters_zero[idx]
                )
                * double_su2_signs[idx]
                * selected_phases[idx]
                for idx in range(len(irrep.characters_zero))
            ),
            translations=tuple(tuple(tau) for tau in transported_translations[irrep_idx]),
            torsion=irrep.torsion,
            rep_degree=irrep.rep_degree,
        )
        for irrep_idx, irrep in enumerate(canonical_basis.irreps)
    )
    return BasisData(
        kv=kv_prime,
        little_group_ops=tuple(normalized_ops),
        little_group_global_indices=tuple(
            point_group_data.rotation_to_index[lg_op.rotation]
            for lg_op in normalized_ops
        ),
        little_group_operation_indices=tuple(normalized_operation_indices),
        magnetic_little_group_ops=tuple(normalized_magnetic_ops),
        magnetic_little_group_operation_indices=tuple(normalized_magnetic_operation_indices),
        magnetic_little_group_time_reversal=tuple(normalized_magnetic_time_reversal),
        irreps=irreps,
        character_mode=canonical_basis.character_mode,
        double_su2_lifts=canonical_basis.double_su2_lifts,
    )


def subgroup_matching_info(source_basis: BasisData, target_basis: BasisData):
    if source_basis.little_group_operation_indices and target_basis.little_group_operation_indices:
        source_index_by_operation = {
            int(operation_idx): source_idx
            for source_idx, operation_idx in enumerate(source_basis.little_group_operation_indices)
        }
        info: list[tuple[int, list[Fraction]]] = []
        for target_idx, operation_idx in enumerate(target_basis.little_group_operation_indices):
            operation_idx_int = int(operation_idx)
            if operation_idx_int not in source_index_by_operation:
                # The target little group is not a subgroup of the source little group
                # in the primitive operation labeling, so this exact realization is
                # group-theoretically incompatible.
                return None
            source_idx = source_index_by_operation[operation_idx_int]
            zero_delta = [Fraction(0, 1) for _ in target_basis.little_group_ops[target_idx].translation]
            info.append((source_idx, zero_delta))
        return info
    info: list[tuple[int, list[Fraction]]] = []
    for h in target_basis.little_group_ops:
        match = None
        for source_idx, g in enumerate(source_basis.little_group_ops):
            if g.rotation != h.rotation:
                continue
            delta = [g.translation[i] - h.translation[i] for i in range(len(h.translation))]
            if all(value.denominator == 1 for value in delta):
                match = (source_idx, delta)
                break
        if match is None:
            # No source little-group representative matches this target operation modulo
            # an integer reciprocal-lattice translation, so the subgroup relation fails.
            return None
        info.append(match)
    return info


def characters_at_alpha(irrep: IrrepData, kv: KVecData, alpha: list[Fraction]) -> list[complex]:
    k = kv.sample_point(alpha)
    out: list[complex] = []
    for char0, tau in zip(irrep.characters_zero, irrep.translations):
        phase = sum(k[i] * tau[i] for i in range(len(k)))
        out.append(char0 * cispi(2 * phase))
    return out


@lru_cache(maxsize=200000)
def _intrinsic_projective_character_tuple_cached_by_id(
    basis_id: int,
    irrep_id: int,
    alpha_key: tuple[Fraction, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    basis = _BASIS_CACHE_REGISTRY[basis_id]
    irrep = _IRREP_CACHE_REGISTRY[irrep_id]
    alpha = list(alpha_key)
    if basis.character_mode == "projective_only":
        # SSGReps ``character`` is already the projective little-representation
        # character.  Ordinary projective-rep label matching must not multiply
        # it by an additional Bloch translation phase; the only reciprocal
        # relabeling phase is the explicit k -> k+G coboundary applied by the
        # shifted/monodromy helpers below.
        return tuple(irrep.characters_zero)
    projective = characters_at_alpha(irrep, basis.kv, alpha)
    k = _basis_sample_point_cached(basis_id, alpha_key)
    out: list[complex] = []
    for idx, op in enumerate(basis.little_group_ops):
        op_idx = basis.little_group_operation_indices[idx]
        tau_global = operation_translations[op_idx]
        phase = sum(k[i] * (tau_global[i] - op.translation[i]) for i in range(len(k)))
        out.append(cispi(2 * phase) * projective[idx])
    return tuple(out)


@lru_cache(maxsize=200000)
def _realized_projective_character_tuple_cached_by_id(
    basis_id: int,
    irrep_id: int,
    alpha_key: tuple[Fraction, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    basis = _BASIS_CACHE_REGISTRY[basis_id]
    irrep = _IRREP_CACHE_REGISTRY[irrep_id]
    alpha = list(alpha_key)
    projective = characters_at_alpha(irrep, basis.kv, alpha)
    k = _basis_sample_point_cached(basis_id, alpha_key)
    out: list[complex] = []
    for idx, op in enumerate(basis.little_group_ops):
        op_idx = basis.little_group_operation_indices[idx]
        tau_global = operation_translations[op_idx]
        phase = sum(k[i] * (tau_global[i] - op.translation[i]) for i in range(len(k)))
        out.append(cispi(2 * phase) * projective[idx])
    return tuple(out)


@lru_cache(maxsize=200000)
def _intrinsic_projective_shifted_character_tuple_cached_by_id(
    basis_id: int,
    irrep_id: int,
    alpha_key: tuple[Fraction, ...],
    reciprocal_shift_key: tuple[int, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    base_values = _intrinsic_projective_character_tuple_cached_by_id(
        basis_id,
        irrep_id,
        alpha_key,
        operation_translations,
    )
    if all(value == 0 for value in reciprocal_shift_key):
        return base_values
    factors = _little_group_shift_phase_factors_cached(basis_id, reciprocal_shift_key)
    return tuple(factor * value for factor, value in zip(factors, base_values))


def _intrinsic_projective_shifted_character_tuple(
    basis: BasisData,
    irrep: IrrepData,
    alpha_key: tuple[Fraction, ...],
    reciprocal_shift_key: tuple[int, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    return _intrinsic_projective_shifted_character_tuple_cached_by_id(
        _basis_cache_id(basis),
        _irrep_cache_id(irrep),
        alpha_key,
        reciprocal_shift_key,
        operation_translations,
    )


@lru_cache(maxsize=200000)
def _realized_projective_character_tuple_cached(
    basis_id: int,
    irrep_id: int,
    alpha_key: tuple[Fraction, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    return _realized_projective_character_tuple_cached_by_id(
        basis_id,
        irrep_id,
        alpha_key,
        operation_translations,
    )


@lru_cache(maxsize=200000)
def _monodromy_projective_shifted_character_tuple_cached_by_id(
    basis_id: int,
    irrep_id: int,
    alpha_key: tuple[Fraction, ...],
    reciprocal_shift_key: tuple[int, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    base_values = _intrinsic_projective_character_tuple_cached_by_id(
        basis_id,
        irrep_id,
        alpha_key,
        operation_translations,
    )
    if all(value == 0 for value in reciprocal_shift_key):
        return base_values
    factors = _little_group_shift_phase_factors_cached(basis_id, reciprocal_shift_key)
    return tuple(factor * value for factor, value in zip(factors, base_values))


def _monodromy_projective_shifted_character_tuple(
    basis: BasisData,
    irrep: IrrepData,
    alpha_key: tuple[Fraction, ...],
    reciprocal_shift_key: tuple[int, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[complex, ...]:
    return _monodromy_projective_shifted_character_tuple_cached_by_id(
        _basis_cache_id(basis),
        _irrep_cache_id(irrep),
        alpha_key,
        reciprocal_shift_key,
        operation_translations,
    )


def realized_projective_character_vector(
    basis: BasisData,
    irrep: IrrepData,
    alpha: list[Fraction],
    point_group_data: PointGroupData,
) -> dict[int, complex]:
    values = _realized_projective_character_tuple_cached(
        _basis_cache_id(basis),
        _irrep_cache_id(irrep),
        tuple(alpha),
        point_group_data.operation_translations,
    )
    return {
        op_idx: value
        for op_idx, value in zip(basis.little_group_operation_indices, values)
    }


def section_aligned_character_pairs(
    source_basis: BasisData,
    source_values: tuple[complex, ...],
    alpha_source: list[Fraction],
    target_basis: BasisData,
    target_values: tuple[complex, ...],
    *,
    context: str,
) -> list[tuple[complex, complex]]:
    """Align Seitz-section choices before taking character inner products.

    The paper works with physical little-group operations. Two charts can store
    the same operation with Seitz representatives {R|tau} and {R|tau+T}. That
    changes the stored character by the lattice-translation phase
    exp(2*pi*i k.T), so the source character must be pulled back to the target
    section before restriction/overlap is computed.
    """

    if len(source_values) != len(source_basis.little_group_ops):
        raise ValueError(f"{context}: source character vector length does not match source little group")
    if len(target_values) != len(target_basis.little_group_ops):
        raise ValueError(f"{context}: target character vector length does not match target little group")
    source_basis_id = _basis_cache_id(source_basis)
    target_basis_id = _basis_cache_id(target_basis)
    if source_basis_id == target_basis_id:
        return list(zip(source_values, target_values))
    try:
        source_indices, section_deltas = _section_alignment_data_cached(source_basis_id, target_basis_id)
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from exc
    source_k = _basis_sample_point_cached(source_basis_id, tuple(alpha_source))
    pairs: list[tuple[complex, complex]] = []
    for target_idx, source_idx in enumerate(source_indices):
        section_delta = section_deltas[target_idx]
        phase = -2 * sum(source_k[dim] * section_delta[dim] for dim in range(len(source_k)))
        pairs.append((source_values[source_idx] * cispi(phase), target_values[target_idx]))
    return pairs


@lru_cache(maxsize=200000)
def _exact_subduction_matrix_projective_cached(
    source_basis_id: int,
    target_basis_id: int,
    alpha_source_key: tuple[Fraction, ...],
    alpha_target_key: tuple[Fraction, ...],
    source_reciprocal_shift_key: tuple[int, ...],
    target_reciprocal_shift_key: tuple[int, ...],
    use_reciprocal_monodromy_phase: bool,
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    source_basis = _BASIS_CACHE_REGISTRY[source_basis_id]
    target_basis = _BASIS_CACHE_REGISTRY[target_basis_id]
    alpha_source = list(alpha_source_key)
    alpha_target = list(alpha_target_key)
    if source_basis.character_mode == target_basis.character_mode == "projective_only":
        character_tuple = (
            _monodromy_projective_shifted_character_tuple
            if use_reciprocal_monodromy_phase
            else _intrinsic_projective_shifted_character_tuple
        )
        source_values_by_irrep = [
            character_tuple(
                source_basis,
                source_irrep,
                alpha_source_key,
                source_reciprocal_shift_key,
                operation_translations,
            )
            for source_irrep in source_basis.irreps
        ]
        target_values_by_irrep = [
            character_tuple(
                target_basis,
                target_irrep,
                alpha_target_key,
                target_reciprocal_shift_key,
                operation_translations,
            )
            for target_irrep in target_basis.irreps
        ]
        if len(source_values_by_irrep) == 0 or len(target_values_by_irrep) == 0:
            return ()
        if len(source_values_by_irrep[0]) != len(source_basis.little_group_ops):
            raise ValueError("projective compatibility count: source character vector length does not match source little group")
        if len(target_values_by_irrep[0]) != len(target_basis.little_group_ops):
            raise ValueError("projective compatibility count: target character vector length does not match target little group")
        if source_basis_id == target_basis_id:
            source_indices = tuple(range(len(target_basis.little_group_ops)))
            phase_factors = tuple(1.0 + 0.0j for _ in target_basis.little_group_ops)
        else:
            try:
                source_indices, section_deltas = _section_alignment_data_cached(
                    source_basis_id,
                    target_basis_id,
                )
            except ValueError as exc:
                raise ValueError(f"projective compatibility count: {exc}") from exc
            source_k = _basis_sample_point_cached(source_basis_id, alpha_source_key)
            phase_factors = tuple(
                cispi(
                    -2
                    * sum(source_k[dim] * section_delta[dim] for dim in range(len(source_k)))
                )
                for section_delta in section_deltas
            )
        count = len(source_indices)
        rows: list[tuple[int, ...]] = []
        for target_values in target_values_by_irrep:
            row: list[int] = []
            for source_values in source_values_by_irrep:
                s = sum(
                    source_values[source_idx] * phase_factors[target_idx] * target_values[target_idx].conjugate()
                    for target_idx, source_idx in enumerate(source_indices)
                )
                if abs(s.imag) > 1e-8:
                    raise ValueError(f"unexpected imaginary part in projective compatibility count: {s}")
                n_float = s.real / count
                n = round(n_float)
                if abs(n_float - n) > 1e-8:
                    raise ValueError(f"unexpected non-integral projective compatibility count: {n_float}")
                row.append(int(n))
            rows.append(tuple(row))
        return tuple(rows)

    source_character_vectors = [
        realized_projective_character_vector(
            source_basis,
            source_irrep,
            alpha_source,
            PointGroupData(
                direct_rotations=(),
                reciprocal_rotations=(),
                point_translations=(),
                point_spin_o3=(),
                operation_rotations=(),
                operation_translations=operation_translations,
                operation_spin_o3=(),
                operation_multiplication=(),
                operation_inverses=(),
                multiplication=(),
                inverses=(),
                rotation_to_index={},
                operation_to_index={},
            ),
        )
        for source_irrep in source_basis.irreps
    ]
    target_character_vectors = [
        realized_projective_character_vector(
            target_basis,
            target_irrep,
            alpha_target,
            PointGroupData(
                direct_rotations=(),
                reciprocal_rotations=(),
                point_translations=(),
                point_spin_o3=(),
                operation_rotations=(),
                operation_translations=operation_translations,
                operation_spin_o3=(),
                operation_multiplication=(),
                operation_inverses=(),
                multiplication=(),
                inverses=(),
                rotation_to_index={},
                operation_to_index={},
            ),
        )
        for target_irrep in target_basis.irreps
    ]
    rows = []
    for chi_target in target_character_vectors:
        row = []
        for chi_source in source_character_vectors:
            s = 0j
            count = 0
            for operation_idx in target_basis.little_group_operation_indices:
                if int(operation_idx) not in chi_source:
                    raise ValueError("target little-group operation is not a subgroup of source little group")
                s += chi_source[int(operation_idx)] * chi_target[int(operation_idx)].conjugate()
                count += 1
            if abs(s.imag) > 1e-8:
                raise ValueError(f"unexpected imaginary part in projective compatibility count: {s}")
            n_float = s.real / count
            n = round(n_float)
            if abs(n_float - n) > 1e-8:
                raise ValueError(f"unexpected non-integral projective compatibility count: {n_float}")
            row.append(int(n))
        rows.append(tuple(row))
    return tuple(rows)


def exact_subduction_matrix_projective(
    source_basis: BasisData,
    target_basis: BasisData,
    alpha_source: list[Fraction],
    alpha_target: list[Fraction],
    point_group_data: PointGroupData,
    *,
    source_reciprocal_shift: list[int] | None = None,
    target_reciprocal_shift: list[int] | None = None,
    use_reciprocal_monodromy_phase: bool = False,
) -> list[list[int]]:
    if source_reciprocal_shift is None:
        source_reciprocal_shift = [0 for _ in range(len(alpha_source))]
    if target_reciprocal_shift is None:
        target_reciprocal_shift = [0 for _ in range(len(alpha_target))]
    return [
        [int(value) for value in row]
        for row in _exact_subduction_matrix_projective_cached(
            _basis_cache_id(source_basis),
            _basis_cache_id(target_basis),
            tuple(alpha_source),
            tuple(alpha_target),
            tuple(int(value) for value in source_reciprocal_shift),
            tuple(int(value) for value in target_reciprocal_shift),
            bool(use_reciprocal_monodromy_phase),
            point_group_data.operation_translations,
        )
    ]


@lru_cache(maxsize=200000)
def _projective_common_point_overlap_cached(
    from_basis_id: int,
    from_irrep_id: int,
    alpha_from_key: tuple[Fraction, ...],
    reciprocal_shift_from_key: tuple[int, ...],
    to_basis_id: int,
    to_irrep_id: int,
    alpha_to_key: tuple[Fraction, ...],
    reciprocal_shift_to_key: tuple[int, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> int:
    from_basis = _BASIS_CACHE_REGISTRY[from_basis_id]
    from_irrep = _IRREP_CACHE_REGISTRY[from_irrep_id]
    to_basis = _BASIS_CACHE_REGISTRY[to_basis_id]
    to_irrep = _IRREP_CACHE_REGISTRY[to_irrep_id]
    alpha_from = list(alpha_from_key)
    reciprocal_shift_from = list(reciprocal_shift_from_key)
    alpha_to = list(alpha_to_key)
    reciprocal_shift_to = list(reciprocal_shift_to_key)
    if from_basis.character_mode == to_basis.character_mode == "projective_only":
        # Common-point comparisons are ordinary representation-name matching.
        # They intentionally do not include the reciprocal-lattice monodromy
        # phase; explicit monodromy rows use monodromy_projective_* below.
        from_values = _intrinsic_projective_shifted_character_tuple(
            from_basis,
            from_irrep,
            tuple(alpha_from),
            tuple(int(value) for value in reciprocal_shift_from),
            operation_translations,
        )
        to_values = _intrinsic_projective_shifted_character_tuple(
            to_basis,
            to_irrep,
            tuple(alpha_to),
            tuple(int(value) for value in reciprocal_shift_to),
            operation_translations,
        )
        if tuple(from_basis.little_group_operation_indices) != tuple(to_basis.little_group_operation_indices):
            raise ValueError("projective common-point overlap requires identical little-group operations")
        aligned_pairs = section_aligned_character_pairs(
            from_basis,
            from_values,
            alpha_from,
            to_basis,
            to_values,
            context="projective common-point overlap",
        )
        s = sum(from_value * to_value.conjugate() for from_value, to_value in aligned_pairs)
        count = len(aligned_pairs)
    else:
        chi_from = realized_projective_character_vector(
            from_basis,
            from_irrep,
            alpha_from,
            PointGroupData(
                direct_rotations=(),
                reciprocal_rotations=(),
                point_translations=(),
                point_spin_o3=(),
                operation_rotations=(),
                operation_translations=operation_translations,
                operation_spin_o3=(),
                operation_multiplication=(),
                operation_inverses=(),
                multiplication=(),
                inverses=(),
                rotation_to_index={},
                operation_to_index={},
            ),
        )
        chi_to = realized_projective_character_vector(
            to_basis,
            to_irrep,
            alpha_to,
            PointGroupData(
                direct_rotations=(),
                reciprocal_rotations=(),
                point_translations=(),
                point_spin_o3=(),
                operation_rotations=(),
                operation_translations=operation_translations,
                operation_spin_o3=(),
                operation_multiplication=(),
                operation_inverses=(),
                multiplication=(),
                inverses=(),
                rotation_to_index={},
                operation_to_index={},
            ),
        )
        if set(chi_from) != set(chi_to):
            raise ValueError("projective common-point overlap requires identical little-group operations")
        s = 0j
        count = 0
        for operation_idx in sorted(chi_from):
            s += chi_from[operation_idx] * chi_to[operation_idx].conjugate()
            count += 1
    if abs(s.imag) > 1e-8:
        raise ValueError(f"unexpected imaginary part in projective common-point overlap: {s}")
    normalization = (
        projective_character_normalization(to_irrep)
        if from_basis.character_mode == to_basis.character_mode == "projective_only"
        else 1
    )
    n_float = s.real / (count * normalization)
    n = round(n_float)
    if abs(n_float - n) > 1e-8:
        raise ValueError(f"unexpected non-integral projective common-point overlap: {n_float}")
    return int(n)


def projective_common_point_overlap(
    from_basis: BasisData,
    from_irrep: IrrepData,
    alpha_from: list[Fraction],
    reciprocal_shift_from: list[int],
    to_basis: BasisData,
    to_irrep: IrrepData,
    alpha_to: list[Fraction],
    reciprocal_shift_to: list[int],
    point_group_data: PointGroupData,
) -> int:
    return _projective_common_point_overlap_cached(
        _basis_cache_id(from_basis),
        _irrep_cache_id(from_irrep),
        tuple(alpha_from),
        tuple(int(value) for value in reciprocal_shift_from),
        _basis_cache_id(to_basis),
        _irrep_cache_id(to_irrep),
        tuple(alpha_to),
        tuple(int(value) for value in reciprocal_shift_to),
        point_group_data.operation_translations,
    )


@lru_cache(maxsize=200000)
def _monodromy_projective_common_point_overlap_cached(
    from_basis_id: int,
    from_irrep_id: int,
    alpha_from_key: tuple[Fraction, ...],
    reciprocal_shift_from_key: tuple[int, ...],
    to_basis_id: int,
    to_irrep_id: int,
    alpha_to_key: tuple[Fraction, ...],
    reciprocal_shift_to_key: tuple[int, ...],
    operation_translations: tuple[tuple[Fraction, ...], ...],
) -> int:
    from_basis = _BASIS_CACHE_REGISTRY[from_basis_id]
    from_irrep = _IRREP_CACHE_REGISTRY[from_irrep_id]
    to_basis = _BASIS_CACHE_REGISTRY[to_basis_id]
    to_irrep = _IRREP_CACHE_REGISTRY[to_irrep_id]
    alpha_from = list(alpha_from_key)
    reciprocal_shift_from = list(reciprocal_shift_from_key)
    alpha_to = list(alpha_to_key)
    reciprocal_shift_to = list(reciprocal_shift_to_key)
    from_values = _monodromy_projective_shifted_character_tuple(
        from_basis,
        from_irrep,
        tuple(alpha_from),
        tuple(int(value) for value in reciprocal_shift_from),
        operation_translations,
    )
    to_values = _monodromy_projective_shifted_character_tuple(
        to_basis,
        to_irrep,
        tuple(alpha_to),
        tuple(int(value) for value in reciprocal_shift_to),
        operation_translations,
    )
    if tuple(from_basis.little_group_operation_indices) != tuple(to_basis.little_group_operation_indices):
        raise ValueError("projective monodromy overlap requires identical little-group operations")
    if from_basis_id == to_basis_id and alpha_from_key == alpha_to_key:
        s = sum(from_value * to_value.conjugate() for from_value, to_value in zip(from_values, to_values))
        count = len(from_values)
    else:
        aligned_pairs = section_aligned_character_pairs(
            from_basis,
            from_values,
            alpha_from,
            to_basis,
            to_values,
            context="projective monodromy overlap",
        )
        s = sum(from_value * to_value.conjugate() for from_value, to_value in aligned_pairs)
        count = len(aligned_pairs)
    if abs(s.imag) > 1e-8:
        raise ValueError(f"unexpected imaginary part in projective monodromy overlap: {s}")
    normalization = projective_character_normalization(to_irrep)
    n_float = s.real / (count * normalization)
    n = round(n_float)
    if abs(n_float - n) > 1e-8:
        raise ValueError(f"unexpected non-integral projective monodromy overlap: {n_float}")
    return int(n)


def monodromy_projective_common_point_overlap(
    from_basis: BasisData,
    from_irrep: IrrepData,
    alpha_from: list[Fraction],
    reciprocal_shift_from: list[int],
    to_basis: BasisData,
    to_irrep: IrrepData,
    alpha_to: list[Fraction],
    reciprocal_shift_to: list[int],
    point_group_data: PointGroupData,
) -> int:
    return _monodromy_projective_common_point_overlap_cached(
        _basis_cache_id(from_basis),
        _irrep_cache_id(from_irrep),
        tuple(alpha_from),
        tuple(int(value) for value in reciprocal_shift_from),
        _basis_cache_id(to_basis),
        _irrep_cache_id(to_irrep),
        tuple(alpha_to),
        tuple(int(value) for value in reciprocal_shift_to),
        point_group_data.operation_translations,
    )


def projective_label_transport_common_point_overlap(
    from_basis: BasisData,
    from_irrep: IrrepData,
    alpha_from: list[Fraction],
    reciprocal_shift_from: list[int],
    to_basis: BasisData,
    to_irrep: IrrepData,
    alpha_to: list[Fraction],
    reciprocal_shift_to: list[int],
    point_group_data: PointGroupData,
) -> int:
    # This is ordinary irrep-name transport after a symmetry conjugation or a
    # common-point comparison. It uses the backend projective characters
    # directly; reciprocal-lattice coboundary phases are only part of explicit
    # monodromy constraints.
    return projective_common_point_overlap(
        from_basis,
        from_irrep,
        alpha_from,
        reciprocal_shift_from,
        to_basis,
        to_irrep,
        alpha_to,
        reciprocal_shift_to,
        point_group_data,
    )


def fixed_symop_projective_transport_overlap(
    from_basis: BasisData,
    from_irrep: IrrepData,
    alpha_from: list[Fraction],
    reciprocal_shift_from: list[int],
    to_basis: BasisData,
    to_irrep: IrrepData,
    alpha_to: list[Fraction],
    op_from_to: SymOpData,
    point_group_data: PointGroupData,
) -> int:
    # Final label matching stays on the unitary-subgroup character table.
    # Full magnetic correp matrices are transport metadata and must not
    # automatically replace the label-level comparison score.
    if from_basis.character_mode != "projective_only" or to_basis.character_mode != "projective_only":
        raise ValueError("fixed Seitz projective transport expects projective-only character tables")

    op_rot_idx = point_group_data.rotation_to_index[op_from_to.rotation]
    transporter_is_antiunitary = spin_time_reversal_sign(op_from_to.spin_o3) < 0
    reciprocal_sign = spin_time_reversal_sign(op_from_to.spin_o3)
    reciprocal_rotation = tuple(
        tuple(reciprocal_sign * value for value in row)
        for row in point_group_data.reciprocal_rotations[op_rot_idx]
    )
    from_point = from_basis.kv.sample_point(alpha_from)
    shifted_from_point = [
        from_point[dim] + Fraction(int(reciprocal_shift_from[dim]), 1)
        for dim in range(len(from_point))
    ]
    mapped_from_point = matvec_int_fraction(reciprocal_rotation, shifted_from_point)
    target_point = to_basis.kv.sample_point(alpha_to)
    reciprocal_shift_at_common_point = [
        mapped_from_point[dim] - target_point[dim]
        for dim in range(len(target_point))
    ]
    if any(value.denominator != 1 for value in reciprocal_shift_at_common_point):
        raise ValueError(
            "fixed Seitz transport does not map the selected source point to the "
            f"selected target point modulo a reciprocal vector: shift={reciprocal_shift_at_common_point}"
        )
    inv_op = inverse_symop(op_from_to, point_group_data)
    source_by_target_operation: dict[int, tuple[int, SymOpData]] = {}
    for source_idx, source_op in enumerate(from_basis.little_group_ops):
        raw_target_op = compose_symops(
            op_from_to,
            compose_symops(source_op, inv_op),
        )
        canonical_target_op = canonical_symop_for_full_operation(raw_target_op, point_group_data)
        target_operation_idx = point_group_data.operation_to_index[symop_lookup_signature(canonical_target_op)]
        if target_operation_idx in source_by_target_operation:
            raise ValueError("fixed Seitz transport produced duplicate target little-group operations")
        source_by_target_operation[target_operation_idx] = (source_idx, raw_target_op)

    transported_values: list[complex] = []
    target_values: list[complex] = []
    for target_idx, target_op in enumerate(to_basis.little_group_ops):
        match = source_by_target_operation.get(int(to_basis.little_group_operation_indices[target_idx]))
        if match is None:
            raise ValueError("fixed Seitz transport target little-group operation is not the transported source little group")
        source_idx, raw_target_op = match
        source_op = from_basis.little_group_ops[source_idx]
        # Antiunitary transport conjugates the source character first, so the
        # Bloch phase contribution must be combined with the same sign as the
        # target phase. For unitary transport we keep the usual source-vs-target
        # difference.
        source_phase_sign = 1 if transporter_is_antiunitary else -1
        phase = sum(
            target_point[dim] * raw_target_op.translation[dim]
            + source_phase_sign * from_point[dim] * source_op.translation[dim]
            for dim in range(len(target_point))
        )
        double_su2_sign = double_su2_conjugation_sign(
            from_basis,
            op_from_to,
            op_from_to.rotation,
            source_op.rotation,
            target_op.rotation,
            point_group_data,
            source_op=source_op,
            target_op=target_op,
            transporter_is_antiunitary=transporter_is_antiunitary,
        )
        source_character = (
            from_irrep.characters_zero[source_idx].conjugate()
            if transporter_is_antiunitary
            else from_irrep.characters_zero[source_idx]
        )
        transported_values.append(source_character * double_su2_sign * cispi(2 * phase))
        target_values.append(to_irrep.characters_zero[target_idx])

    s = sum(from_value * to_value.conjugate() for from_value, to_value in zip(transported_values, target_values))
    count = len(target_values)
    if abs(s.imag) > 1e-8:
        raise ValueError(f"unexpected imaginary part in fixed Seitz projective transport overlap: {s}")
    normalization = projective_character_normalization(to_irrep)
    n_float = s.real / (count * normalization)
    n = round(n_float)
    if abs(n_float - n) > 1e-8:
        raise ValueError(f"unexpected non-integral fixed Seitz projective transport overlap: {n_float}")
    return int(n)


def exact_manifold_transport_basis(basis: BasisData) -> BasisData:
    # SSGReps ``character`` values are characters of the chosen full Seitz
    # representatives.  Uniform translation entries introduced while transporting
    # a basis are the coboundary that converts the raw conjugated section back to
    # the backend canonical section, so they remain part of character matching.
    return basis


def exact_manifold_common_point_overlap(
    from_basis: BasisData,
    from_irrep: IrrepData,
    alpha_from: list[Fraction],
    reciprocal_shift_from: list[int],
    to_basis: BasisData,
    to_irrep: IrrepData,
    alpha_to: list[Fraction],
    reciprocal_shift_to: list[int],
    point_group_data: PointGroupData,
) -> int:
    normalized_from_basis = exact_manifold_transport_basis(from_basis)
    normalized_to_basis = exact_manifold_transport_basis(to_basis)
    normalized_from_irrep = unique_element(
        [irrep for irrep in normalized_from_basis.irreps if irrep.label == from_irrep.label],
        context=f"normalized irrep {from_irrep.label} in exact-manifold source basis",
    )
    normalized_to_irrep = unique_element(
        [irrep for irrep in normalized_to_basis.irreps if irrep.label == to_irrep.label],
        context=f"normalized irrep {to_irrep.label} in exact-manifold target basis",
    )
    return projective_label_transport_common_point_overlap(
        normalized_from_basis,
        normalized_from_irrep,
        alpha_from,
        reciprocal_shift_from,
        normalized_to_basis,
        normalized_to_irrep,
        alpha_to,
        reciprocal_shift_to,
        point_group_data,
    )


def exact_manifold_canonical_label_permutation(
    representative_cell: CellData,
    cell: CellData,
    *,
    require_same_affine_set: bool = True,
) -> list[int]:
    if cell.label == representative_cell.label:
        return list(range(len(cell.basis.irreps)))
    if require_same_affine_set and not same_affine_kset_mod_reciprocal(cell.kv, representative_cell.kv):
        raise ValueError(
            f"exact manifold label transport requires the same affine set, got "
            f"{cell.label}={canonical_affine_uid_from_kv(cell.kv)} and "
            f"{representative_cell.label}={canonical_affine_uid_from_kv(representative_cell.kv)}"
        )
    if normalized_operation_index_tuple(cell.basis.little_group_operation_indices) != normalized_operation_index_tuple(
        representative_cell.basis.little_group_operation_indices
    ):
        raise ValueError(
            f"exact manifold label transport requires the same generic little group, got "
            f"{cell.label}:{cell.basis.little_group_operation_indices} and "
            f"{representative_cell.label}:{representative_cell.basis.little_group_operation_indices}"
        )
    target_index_by_label = {
        label: idx
        for idx, label in enumerate(cell_projection_irrep_labels(representative_cell))
    }
    permutation: list[int] = []
    for label in cell_projection_irrep_labels(cell):
        if label not in target_index_by_label:
            raise ValueError(
                f"canonical exact irrep label {label} of {cell.label} is missing from "
                f"representative {representative_cell.label} labels {list(target_index_by_label)}"
            )
        permutation.append(target_index_by_label[label])
    if sorted(permutation) != list(range(len(target_index_by_label))):
        raise ValueError(
            f"canonical exact irrep labels do not define a permutation from {cell.label} "
            f"to {representative_cell.label}: {permutation}"
        )
    return permutation


def _same_affine_kset_mod_reciprocal_uncached(kv_left: KVecData, kv_right: KVecData) -> bool:
    if kv_left.nfree != kv_right.nfree:
        return False
    left_rows = kvec_annihilator_rows(kv_left)
    right_rows = kvec_annihilator_rows(kv_right)
    if left_rows != right_rows:
        return False
    displacement = [kv_left.constant_vector[idx] - kv_right.constant_vector[idx] for idx in range(3)]
    for row in left_rows:
        value = sum(Fraction(row[idx], 1) * displacement[idx] for idx in range(3))
        if value.denominator != 1:
            return False
    return True


@lru_cache(maxsize=200000)
def _same_affine_kset_mod_reciprocal_cached(kv_left: KVecData, kv_right: KVecData) -> bool:
    return _same_affine_kset_mod_reciprocal_uncached(kv_left, kv_right)


def same_affine_kset_mod_reciprocal(kv_left: KVecData, kv_right: KVecData) -> bool:
    return _same_affine_kset_mod_reciprocal_cached(kv_left, kv_right)


@lru_cache(maxsize=200000)
def _same_star_as_shifted_partner_kvec_cached(
    kv: KVecData,
    reciprocal_shift: tuple[int, ...],
    point_group_id: int,
) -> bool:
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    constant = list(kv.constant_vector)
    free_matrix = kv.free_matrix
    ncols = len(free_matrix[0]) if free_matrix and free_matrix[0] else 0
    shift = [Fraction(int(value), 1) for value in reciprocal_shift]
    for rotation in point_group_data.reciprocal_rotations:
        linear_matches = True
        for row in range(3):
            for col in range(ncols):
                lhs = sum(
                    Fraction(rotation[row][inner], 1) * free_matrix[inner][col]
                    for inner in range(3)
                )
                if lhs != -free_matrix[row][col]:
                    linear_matches = False
                    break
            if not linear_matches:
                break
        if not linear_matches:
            continue
        offset_matches = True
        for row in range(3):
            lhs = sum(
                Fraction(rotation[row][inner], 1) * constant[inner]
                for inner in range(3)
            )
            if (lhs - shift[row] - constant[row]).denominator != 1:
                offset_matches = False
                break
        if offset_matches:
            return True
    return False


def same_star_as_shifted_partner_kvec(
    kv: KVecData,
    reciprocal_shift: Sequence[int],
    point_group_data: PointGroupData,
) -> bool:
    return _same_star_as_shifted_partner_kvec_cached(
        kv,
        tuple(int(value) for value in reciprocal_shift),
        _point_group_cache_id(point_group_data),
    )


def affine_uid_same_star_as_shifted_partner(
    path_affine_uid: str,
    reciprocal_shift: Sequence[int],
    point_group_data: PointGroupData,
) -> bool:
    """Paper II.C test for whether k(t) and K+k(-t) are symmetry-related."""
    path_kv = kvec_from_affine_uid(path_affine_uid)
    if path_kv.nfree == 0:
        return same_star_as_shifted_partner_kvec(
            path_kv,
            reciprocal_shift,
            point_group_data,
        )
    return same_star_as_shifted_partner_kvec(
        path_kv,
        reciprocal_shift,
        point_group_data,
    )


def _affine_kset_subset_mod_reciprocal_uncached(sub_kv: KVecData, container_kv: KVecData) -> bool:
    if sub_kv.nfree > container_kv.nfree:
        return False
    container_rows = kvec_annihilator_rows(container_kv)
    displacement = [
        sub_kv.constant_vector[idx] - container_kv.constant_vector[idx]
        for idx in range(3)
    ]
    _sub_free_indices, sub_free_matrix = rational_free_parameter_matrix(sub_kv)
    sub_ncols = len(sub_free_matrix[0]) if sub_free_matrix else 0
    for row in container_rows:
        constant_value = sum(Fraction(row[idx], 1) * displacement[idx] for idx in range(3))
        if constant_value.denominator != 1:
            return False
        for col in range(sub_ncols):
            direction_value = sum(
                Fraction(row[idx], 1) * sub_free_matrix[idx][col]
                for idx in range(3)
            )
            if direction_value != 0:
                return False
    return True


@lru_cache(maxsize=200000)
def _affine_kset_subset_mod_reciprocal_cached(sub_kv: KVecData, container_kv: KVecData) -> bool:
    return _affine_kset_subset_mod_reciprocal_uncached(sub_kv, container_kv)


def affine_kset_subset_mod_reciprocal(sub_kv: KVecData, container_kv: KVecData) -> bool:
    return _affine_kset_subset_mod_reciprocal_cached(sub_kv, container_kv)


@lru_cache(maxsize=200000)
def _periodic_parameter_generators_cached(kv: KVecData) -> tuple[dict[str, Any], ...]:
    free_indices, Fr = rational_free_parameter_matrix(kv)
    if not free_indices:
        return tuple()
    transposed = [[Fr[row][col] for row in range(len(Fr))] for col in range(len(Fr[0]))]
    null_basis = rational_nullspace_basis(transposed)
    if not null_basis:
        reciprocal_basis = [primitive_row([1 if row == col else 0 for row in range(3)]) for col in range(3)]
    else:
        reciprocal_basis = integer_kernel_basis([rational_row_to_int(vector) for vector in null_basis], 3)
    generators = []
    for reciprocal_shift in reciprocal_basis:
        rhs = [Fraction(value, 1) for value in reciprocal_shift]
        delta_free = solve_rational_linear(Fr, rhs)
        delta_full = [Fraction(0, 1) for _ in range(3)]
        for idx, free_idx in enumerate(free_indices):
            delta_full[free_idx] = delta_free[idx]
        generators.append(
            {
                "parameter_shift": delta_full,
                "reciprocal_shift": reciprocal_shift[:],
            }
        )
    return tuple(generators)


def periodic_parameter_generators(kv: KVecData) -> list[dict[str, Any]]:
    return list(_periodic_parameter_generators_cached(kv))


@lru_cache(maxsize=200000)
def _reciprocal_shift_lies_in_kv_period_cached(
    kv: KVecData,
    reciprocal_shift: tuple[int, ...],
) -> bool:
    free_indices, free_matrix = rational_free_parameter_matrix(kv)
    if not free_indices:
        return all(int(value) == 0 for value in reciprocal_shift)
    rhs = [Fraction(int(value), 1) for value in reciprocal_shift]
    return solve_rational_linear_or_none(free_matrix, rhs) is not None


def reciprocal_shift_lies_in_kv_period(kv: KVecData, reciprocal_shift: Sequence[int]) -> bool:
    return _reciprocal_shift_lies_in_kv_period_cached(kv, tuple(int(value) for value in reciprocal_shift))


@lru_cache(maxsize=200000)
def _parameter_shift_for_reciprocal_shift_cached(
    kv: KVecData,
    reciprocal_shift: tuple[int, ...],
) -> tuple[Fraction, ...]:
    free_indices, free_matrix = rational_free_parameter_matrix(kv)
    rhs = [Fraction(int(value), 1) for value in reciprocal_shift]
    if not free_indices:
        if any(value != 0 for value in rhs):
            raise ValueError(f"point manifold has no parameter period for shift {reciprocal_shift}")
        return tuple(Fraction(0, 1) for _ in range(3))
    delta_free = solve_rational_linear_or_none(free_matrix, rhs)
    if delta_free is None:
        raise ValueError(
            f"reciprocal shift {reciprocal_shift} is not a period of "
            f"{canonical_affine_uid_from_kv(kv)}"
        )
    delta_full = [Fraction(0, 1) for _ in range(3)]
    for idx, free_idx in enumerate(free_indices):
        delta_full[free_idx] = delta_free[idx]
    return tuple(delta_full)


def parameter_shift_for_reciprocal_shift(
    kv: KVecData,
    reciprocal_shift: Sequence[int],
    *,
    context: str,
) -> list[Fraction]:
    try:
        return list(_parameter_shift_for_reciprocal_shift_cached(kv, tuple(int(value) for value in reciprocal_shift)))
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from exc


def solve_target_parameters_at_kpoint(k_source: list[Fraction], target_kv: KVecData):
    return _solve_target_parameters_at_kpoint_cached(tuple(k_source), target_kv)


@lru_cache(maxsize=200000)
def _solve_target_parameters_at_kpoint_cached(
    k_source: tuple[Fraction, ...],
    target_kv: KVecData,
):
    target_free_indices, Fr = rational_free_parameter_matrix(target_kv)
    c_target = rational_constant_vector(target_kv)
    displacement = [k_source[idx] - c_target[idx] for idx in range(3)]
    reciprocal_shift = solve_integer_shift_from_annihilator(integer_annihilator_rows(Fr), displacement)
    if reciprocal_shift is None:
        # No reciprocal-lattice translate of the target affine set contains this exact point.
        return None

    if not target_free_indices:
        if any(displacement[idx] - Fraction(reciprocal_shift[idx], 1) != 0 for idx in range(3)):
            # The target is a point affine set, but the lifted reciprocal shift still does
            # not place the source point on it exactly.
            return None
        return [Fraction(0, 1) for _ in range(3)], reciprocal_shift

    rhs = [displacement[idx] - Fraction(reciprocal_shift[idx], 1) for idx in range(3)]
    alpha_target_free = solve_rational_linear_or_none(Fr, rhs)
    if alpha_target_free is None:
        # The point lies on no parameter value of the target affine set after the
        # reciprocal-lattice lift, so there is no exact realization here.
        return None

    alpha_target = [Fraction(0, 1) for _ in range(3)]
    for idx, free_idx in enumerate(target_free_indices):
        alpha_target[free_idx] = alpha_target_free[idx]
    k_target = target_kv.sample_point(alpha_target)
    check = [k_source[idx] - k_target[idx] - Fraction(reciprocal_shift[idx], 1) for idx in range(3)]
    if any(value != 0 for value in check):
        raise ValueError("exact k-point lift failed to reconstruct the common point")
    return alpha_target, reciprocal_shift


def mod_period_scalar(value: Fraction, period: Fraction) -> Fraction:
    quotient = value // period
    reduced = value - quotient * period
    while reduced < 0:
        reduced += period
    if reduced == period:
        return Fraction(0, 1)
    return reduced


def normalize_periodic_parameters(kv: KVecData, alpha: list[Fraction], reciprocal_shift: list[int]):
    alpha_from = [parse_fraction(v) for v in alpha]
    free_indices = rational_free_parameter_matrix(kv)[0]
    if not free_indices:
        return alpha_from, reciprocal_shift[:]

    if kv.nfree == 1:
        alpha_to = alpha_from[:]
        period = line_period_scalar(kv)
        free_idx = only_free_parameter_index(kv)
        alpha_to[free_idx] = mod_period_scalar(alpha_to[free_idx], period)
        if alpha_from == alpha_to:
            return alpha_to, reciprocal_shift[:]
        shift = integer_parameter_transport_shift(kv, alpha_from, alpha_to)
        updated_shift = reciprocal_shift[:]
        for idx in range(len(updated_shift)):
            updated_shift[idx] += shift[idx]
        return alpha_to, updated_shift

    generators = periodic_parameter_generators(kv)
    if not generators:
        return alpha_from, reciprocal_shift[:]

    P = [[generator["parameter_shift"][free_idx] for generator in generators] for free_idx in free_indices]
    alpha_free = [alpha_from[idx] for idx in free_indices]
    u = solve_rational_linear(P, alpha_free)

    u_norm: list[Fraction] = []
    coeffs: list[int] = []
    for value in u:
        q = value.numerator // value.denominator
        u_reduced = value - q
        if u_reduced == 1:
            u_reduced = Fraction(0, 1)
            q += 1
        u_norm.append(u_reduced)
        coeffs.append(int(q))

    alpha_to = alpha_from[:]
    alpha_norm_free = [
        sum(P[row][col] * u_norm[col] for col in range(len(u_norm)))
        for row in range(len(P))
    ]
    for row, free_idx in enumerate(free_indices):
        alpha_to[free_idx] = alpha_norm_free[row]
    if alpha_from == alpha_to:
        return alpha_to, reciprocal_shift[:]

    updated_shift = reciprocal_shift[:]
    for coeff, generator in zip(coeffs, generators):
        if coeff == 0:
            continue
        for idx in range(len(updated_shift)):
            updated_shift[idx] += coeff * generator["reciprocal_shift"][idx]
    return alpha_to, updated_shift

def only_free_parameter_index(kv: KVecData) -> int:
    indices = list(kv.free_parameter_indices)
    if len(indices) != 1:
        raise ValueError(f"expected exactly one free parameter, got {indices}")
    return unique_element(indices, context=f"the unique free-parameter index of {kv}")


def line_period_scalar(kv: KVecData) -> Fraction:
    idx = only_free_parameter_index(kv)
    periods: list[Fraction] = []
    for generator in periodic_parameter_generators(kv):
        shift = generator["parameter_shift"][idx]
        if shift == 0:
            continue
        periods.append(abs(shift))
    if not periods:
        raise ValueError("failed to infer line period")
    return min(periods)


def integer_parameter_transport_shift(kv: KVecData, alpha_from: list[Fraction], alpha_to: list[Fraction]) -> list[int]:
    k_from = kv.sample_point(alpha_from)
    k_to = kv.sample_point(alpha_to)
    shift: list[int] = []
    for value in [k_from[idx] - k_to[idx] for idx in range(3)]:
        if value.denominator != 1:
            raise ValueError("parameter transport is not a reciprocal-lattice shift")
        shift.append(int(value.numerator))
    return shift


def cell_sample_parameters(cell: CellData, point_group_data: PointGroupData) -> list[Fraction]:
    return list(_cell_sample_parameters_cached(cell, _point_group_cache_id(point_group_data)))


@lru_cache(maxsize=100000)
def _cell_sample_parameters_cached(
    cell: CellData,
    point_group_id: int,
) -> tuple[Fraction, ...]:
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    if cell.nfree == 0:
        return (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1))
    if cell.nfree == 1:
        if cell.sample_parameter is None:
            raise ValueError(f"line cell {cell.label} has no interior sample parameter")
        free_idx = only_free_parameter_index(cell.kv)
        alpha = [Fraction(0, 1) for _ in range(3)]
        alpha[free_idx] = cell.sample_parameter
        return tuple(alpha)
    expected = normalized_operation_index_tuple(cell.basis.little_group_operation_indices)
    return _generic_sample_parameters_for_kv_cached(
        cell.kv,
        expected,
        basis_expected_magnetic_stabilizer_actions(cell.basis, point_group_data),
        point_group_id,
        cell,
    )


@lru_cache(maxsize=200000)
def _unitary_stabilizer_operation_indices_at_fractional_kpoint_cached(
    point_key: tuple[Fraction, ...],
    operation_magnetic_k_rotations: tuple[tuple[tuple[int, ...], ...], ...],
    operation_time_reversal_signs: tuple[int, ...],
) -> tuple[int, ...]:
    indices: list[int] = []
    for op_idx, (magnetic_k_rotation, time_reversal_sign) in enumerate(
        zip(operation_magnetic_k_rotations, operation_time_reversal_signs)
    ):
        if time_reversal_sign < 0:
            continue
        mapped = [
            sum(Fraction(magnetic_k_rotation[row][col], 1) * point_key[col] for col in range(3))
            for row in range(3)
        ]
        diff = [mapped[idx] - point_key[idx] for idx in range(3)]
        if all(value.denominator == 1 for value in diff):
            indices.append(op_idx)
    return tuple(indices)


def unitary_stabilizer_operation_indices_at_fractional_kpoint(
    point: list[Fraction],
    point_group_data: PointGroupData,
) -> tuple[int, ...]:
    return _unitary_stabilizer_operation_indices_at_fractional_kpoint_cached(
        tuple(point),
        point_group_data.operation_magnetic_k_rotations,
        tuple(spin_time_reversal_sign(spin) for spin in point_group_data.operation_spin_o3),
    )


@lru_cache(maxsize=200000)
def _magnetic_stabilizer_action_at_fractional_kpoint_cached(
    point_key: tuple[Fraction, ...],
    magnetic_point_rotations: tuple[tuple[tuple[int, ...], ...], ...],
    _point_time_reversal_signs: tuple[int, ...],
) -> tuple[int, ...]:
    actions: list[int] = []
    for rot_idx, magnetic_rotation in enumerate(magnetic_point_rotations):
        mapped = [
            sum(Fraction(magnetic_rotation[row][col], 1) * point_key[col] for col in range(3))
            for row in range(3)
        ]
        diff = [mapped[idx] - point_key[idx] for idx in range(3)]
        if all(value.denominator == 1 for value in diff):
            actions.append(rot_idx)
    return tuple(actions)


def magnetic_stabilizer_action_at_fractional_kpoint(
    point: list[Fraction],
    point_group_data: PointGroupData,
) -> tuple[int, ...]:
    return _magnetic_stabilizer_action_at_fractional_kpoint_cached(
        tuple(point),
        point_group_data.magnetic_point_rotations,
        tuple(spin_time_reversal_sign(spin) for spin in point_group_data.point_spin_o3),
    )


@lru_cache(maxsize=200000)
def _magnetic_op_fixes_kv_pointwise_cached(
    kv: KVecData,
    op: SymOpData,
    point_group_id: int,
) -> bool:
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    mapped_kv = apply_symop_to_kvec(op, kv, point_group_data)
    if mapped_kv.free_matrix != kv.free_matrix:
        return False
    constant_delta = [
        mapped_kv.constant_vector[idx] - kv.constant_vector[idx]
        for idx in range(len(kv.constant_vector))
    ]
    return all(value.denominator == 1 for value in constant_delta)


def basis_expected_magnetic_stabilizer_actions(
    basis: BasisData,
    point_group_data: PointGroupData,
) -> tuple[int, ...]:
    actions: set[int] = set()
    point_group_id = _point_group_cache_id(point_group_data)
    for op, time_reversal in zip(
        basis.magnetic_little_group_ops,
        basis.magnetic_little_group_time_reversal,
    ):
        if not _magnetic_op_fixes_kv_pointwise_cached(basis.kv, op, point_group_id):
            continue
        op_time_reversal = spin_time_reversal_sign(op.spin_o3)
        if op_time_reversal != time_reversal:
            raise ValueError(
                f"magnetic little-group op time-reversal mismatch: basis stores {time_reversal}, "
                f"spin_o3 gives {op_time_reversal}"
            )
        rot_idx = point_group_data.rotation_to_index[op.rotation]
        magnetic_rotation = tuple(
            tuple(op_time_reversal * point_group_data.reciprocal_rotations[rot_idx][row][col] for col in range(3))
            for row in range(3)
        )
        actions.add(point_group_data.magnetic_rotation_to_index[magnetic_rotation])
    return tuple(sorted(actions))


def normalized_global_index_tuple(indices: Iterable[int]) -> tuple[int, ...]:
    return tuple(sorted(int(value) for value in indices))


def normalized_operation_index_tuple(indices: Iterable[int]) -> tuple[int, ...]:
    return tuple(sorted(int(value) for value in indices))


@lru_cache(maxsize=100000)
def _generic_sample_parameters_for_kv_cached(
    kv: KVecData,
    expected_operation_indices: tuple[int, ...],
    expected_magnetic_actions: tuple[int, ...] | None,
    point_group_id: int,
    line_cell: CellData | None,
) -> tuple[Fraction, ...]:
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    free_indices = list(kv.free_parameter_indices)

    def candidate_matches(alpha: list[Fraction]) -> bool:
        if line_cell is not None and line_cell.nfree == 1 and not line_cell_contains_parameter(
            line_cell,
            alpha,
            interior=True,
        ):
            return False
        point = kv.sample_point(alpha)
        stabilizer = unitary_stabilizer_operation_indices_at_fractional_kpoint(
            point,
            point_group_data,
        )
        if normalized_operation_index_tuple(stabilizer) != expected_operation_indices:
            return False
        if expected_magnetic_actions is not None:
            magnetic_stabilizer = magnetic_stabilizer_action_at_fractional_kpoint(
                point,
                point_group_data,
            )
            if tuple(sorted(magnetic_stabilizer)) != expected_magnetic_actions:
                return False
        return True

    if len(free_indices) >= 2 and line_cell is None:
        # For planes/volumes the nongeneric locus is a finite union of proper
        # affine hyperplanes in free-parameter space. A rational moment-curve
        # family is not contained in any such hyperplane unless the condition is
        # identically true on the whole manifold, so exact stabilizer checks
        # below must succeed for all but finitely many denominators.
        denominator = 2
        while True:
            alpha = [Fraction(0, 1) for _ in range(3)]
            for n, free_idx in enumerate(free_indices):
                alpha[free_idx] = Fraction(1, denominator ** (n + 1))
            if candidate_matches(alpha):
                return tuple(alpha)
            denominator += 1

    denominator = 2
    while True:
        ranges = [range(1, denominator) for _ in free_indices]
        for candidate in product(*ranges):
            alpha = [Fraction(0, 1) for _ in range(3)]
            for n, free_idx in enumerate(free_indices):
                alpha[free_idx] = Fraction(candidate[n], denominator)
            if candidate_matches(alpha):
                return tuple(alpha)
        denominator += 1


def generic_sample_parameters_for_kv(
    kv: KVecData,
    expected_operation_indices: tuple[int, ...],
    point_group_data: PointGroupData,
    *,
    expected_magnetic_actions: tuple[int, ...] | None = None,
    line_cell: CellData | None = None,
) -> list[Fraction]:
    expected_operation_indices = normalized_operation_index_tuple(expected_operation_indices)
    if kv.nfree == 0:
        return [Fraction(0, 1) for _ in range(3)]
    return list(
        _generic_sample_parameters_for_kv_cached(
            kv,
            expected_operation_indices,
            expected_magnetic_actions,
            _point_group_cache_id(point_group_data),
            line_cell,
        )
    )


def unique_representative_cell_for_exact_manifold(
    manifold_label: str,
    equivalent_cells: list[CellData],
    point_group_data: PointGroupData,
) -> CellData:
    return _unique_representative_cell_for_exact_manifold_cached(
        manifold_label,
        tuple(equivalent_cells),
        _point_group_cache_id(point_group_data),
    )


@lru_cache(maxsize=10000)
def _unique_representative_cell_for_exact_manifold_cached(
    manifold_label: str,
    equivalent_cells: tuple[CellData, ...],
    point_group_id: int,
) -> CellData:
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    # This is an exact-layer uniqueness rule, not a paper rule.
    # The paper determines which manifold families must exist; this helper only
    # chooses one concrete local cell to represent an already-fixed exact
    # manifold family. The exact-layer rule is geometric:
    # 1. If the exact manifold has exactly one local cell, use it.
    # 2. For zero- and higher-dimensional manifolds, require exactly one
    #    canonical local cell.
    # 3. For one-dimensional manifolds, require a unique canonical affine-line
    #    parameterization, then choose the unique distinct local segment that
    #    contains a generic point on that line.
    if not equivalent_cells:
        raise ValueError(f"exact manifold {manifold_label} has no local cells")
    if len(equivalent_cells) == 1:
        return unique_element(
            equivalent_cells,
            context=f"representative manifold {manifold_label} unique exact local cell",
        )
    canonical_representatives = [cell for cell in equivalent_cells if cell.is_canonical]
    nfree_values = {cell.nfree for cell in equivalent_cells}
    if len(nfree_values) != 1:
        raise ValueError(
            f"exact manifold {manifold_label} mixes local cells of different dimensions: "
            f"{sorted(nfree_values)}"
        )
    nfree = unique_element(
        nfree_values,
        context=f"representative manifold {manifold_label} local-cell dimension",
    )
    if nfree != 1:
        if len(canonical_representatives) != 1:
            raise ValueError(
                f"exact manifold {manifold_label} has {len(equivalent_cells)} local cells and "
                f"{len(canonical_representatives)} canonical local cells; exact representative selection "
                "requires a unique canonical local cell away from one-dimensional segment geometry"
            )
        return unique_element(
            canonical_representatives,
            context=f"representative manifold {manifold_label} unique canonical exact local cell",
        )

    little_groups = {
        normalized_operation_index_tuple(cell.basis.little_group_operation_indices)
        for cell in equivalent_cells
    }
    if len(little_groups) != 1:
        raise ValueError(
            f"exact manifold {manifold_label} line segments do not share a unique generic unitary little group"
        )
    expected = unique_element(
        little_groups,
        context=f"representative manifold {manifold_label} generic unitary little group",
    )
    magnetic_little_groups = {
        basis_expected_magnetic_stabilizer_actions(cell.basis, point_group_data)
        for cell in equivalent_cells
    }
    expected_magnetic = unique_element(
        magnetic_little_groups,
        context=f"representative manifold {manifold_label} generic magnetic little group",
    )
    if not canonical_representatives:
        raise ValueError(
            f"exact manifold {manifold_label} line family has no canonical local cell; "
            "one-dimensional representative selection requires a canonical affine-line parameterization"
        )
    parameterization_cells = canonical_representatives
    periods = {
        cell.period
        for cell in parameterization_cells
        if cell.period is not None
    }
    period = unique_element(
        periods,
        context=f"representative manifold {manifold_label} line period",
    )
    canonical_line_kvs = sorted(
        {
            cell.kv
            for cell in parameterization_cells
        },
        key=canonical_affine_uid_from_kv,
    )
    if len(canonical_line_kvs) != 1:
        raise ValueError(
            f"exact manifold {manifold_label} must have a unique affine-line parameterization "
            f"for representative selection; found "
            f"{[canonical_affine_uid_from_kv(kv) for kv in canonical_line_kvs]}"
        )
    denominator = 2
    alpha: list[Fraction] | None = None
    distinct_containing_cells: list[CellData] = []
    sampled_kv: KVecData | None = None
    while alpha is None:
        for kv in canonical_line_kvs:
            free_idx = only_free_parameter_index(kv)
            for numerator in range(1, denominator):
                candidate_alpha = [Fraction(0, 1) for _ in range(3)]
                candidate_alpha[free_idx] = period * Fraction(numerator, denominator)
                point = kv.sample_point(candidate_alpha)
                stabilizer = unitary_stabilizer_operation_indices_at_fractional_kpoint(
                    point,
                    point_group_data,
                )
                if normalized_operation_index_tuple(stabilizer) != expected:
                    continue
                magnetic_stabilizer = magnetic_stabilizer_action_at_fractional_kpoint(
                    point,
                    point_group_data,
                )
                if tuple(sorted(magnetic_stabilizer)) != expected_magnetic:
                    continue
                containing_cells = []
                for cell in parameterization_cells:
                    solved = solve_target_parameters_at_kpoint(point, cell.kv)
                    if solved is None:
                        continue
                    alpha_cell, _reciprocal_shift_cell = normalize_periodic_parameters(
                        cell.kv,
                        solved[0],
                        solved[1],
                    )
                    if line_cell_contains_parameter(cell, alpha_cell, interior=True):
                        containing_cells.append(cell)
                same_parameterization_cells = [
                    cell
                    for cell in containing_cells
                    if cell.kv == kv
                ]
                if len(same_parameterization_cells) != 1:
                    continue
                distinct = []
                for cell in containing_cells:
                    if any(same_exact_local_cell_geometry(cell, existing) for existing in distinct):
                        continue
                    distinct.append(cell)
                if len(distinct) > 1:
                    raise ValueError(
                        f"exact manifold {manifold_label} canonical generic line point alpha={candidate_alpha} "
                        f"on {canonical_affine_uid_from_kv(kv)} belongs to multiple distinct local segments: "
                        f"{[cell.label for cell in distinct]}"
                    )
                alpha = candidate_alpha
                sampled_kv = kv
                distinct_containing_cells = same_parameterization_cells
                break
            if alpha is not None:
                break
        denominator += 1
    if sampled_kv is None:
        raise ValueError(f"exact manifold {manifold_label} failed to select a canonical line parameterization")
    return unique_element(
        distinct_containing_cells,
        context=f"representative manifold {manifold_label} unique generic-point-containing line segment",
    )


def cell_sort_key(cell: CellData):
    return (
        cell.nfree,
        cell.k_label,
        0 if cell.is_canonical else 1,
        cell.arm_index,
        0 if cell.segment_index is None else cell.segment_index,
        canonical_affine_uid_from_kv(cell.kv),
    )

def raw_has_ssg_backend(raw: dict[str, Any] | None) -> bool:
    if not raw:
        return False
    if "metadata" not in raw:
        return False
    metadata = raw["metadata"]
    has_backend = "representation_backend" in metadata
    has_operation_table = (
        "representation_operation_table" in metadata
        or "representation_msg_pkl" in metadata
    )
    if has_backend != has_operation_table:
        raise ValueError(
            "representation backend metadata is incomplete; expected both "
            "'representation_backend' and 'representation_operation_table'"
        )
    return has_backend and has_operation_table

def build_k_label_arm_entries(
    k_labels: list[KLabelData],
    primitive_ops: tuple[SymOpData, ...],
    point_group_data: PointGroupData,
) -> dict[str, list[ArmData]]:
    arms_by_k_label: dict[str, list[ArmData]] = {}
    basis_cache: dict[tuple[Any, ...], BasisData] = {}

    def basis_for_kv(
        k_label: str,
        kv: KVecData,
        canonical_basis: BasisData,
        op: SymOpData,
    ) -> BasisData:
        key = (
            k_label,
            kv.constant_vector,
            kv.free_matrix,
            kv.free_parameter_indices,
        )
        if key in basis_cache:
            return basis_cache[key]
        basis = transport_basis_by_op(
            canonical_basis,
            kv,
            op,
            point_group_data,
            include_normalization_delta=True,
        )
        basis_cache[key] = basis
        return basis

    for k_label_entry in k_labels:
        canonical_kv = k_label_entry.basis.kv
        grouped_arms: list[dict[str, Any]] = []
        for op in primitive_ops:
            kv = apply_symop_to_kvec(op, canonical_kv, point_group_data)
            basis = basis_for_kv(k_label_entry.label, kv, k_label_entry.basis, op)
            matching_groups = [
                group
                for group in grouped_arms
                if same_affine_kset_mod_reciprocal(kv, group["kv"])
            ]
            if len(matching_groups) > 1:
                raise ValueError(
                    f"k-label {k_label_entry.label} has multiple arm groups with the same affine image at {kv}"
                )
            matched_group = (
                unique_element(
                    matching_groups,
                    context=f"k-label {k_label_entry.label} arm group for affine image {kv}",
                )
                if matching_groups
                else None
            )
            if matched_group is None:
                grouped_arms.append(
                    {
                        "canonical_kv": canonical_kv,
                        "kv": kv,
                        "basis": basis,
                        "is_canonical": same_affine_kset_mod_reciprocal(kv, canonical_kv),
                        "k_label_map_operation": op,
                        "k_label_map_operations": [op],
                    }
                )
            else:
                matched_group["k_label_map_operations"].append(op)

        for group in grouped_arms:
            full_ops: list[SymOpData] = []
            seen: set[tuple[Any, ...]] = set()
            for op in primitive_ops:
                mapped_kv = apply_symop_to_kvec(op, canonical_kv, point_group_data)
                if not same_affine_kset_mod_reciprocal(mapped_kv, group["kv"]):
                    continue
                signature = symop_signature(op)
                if signature in seen:
                    continue
                seen.add(signature)
                full_ops.append(op)
            if not full_ops:
                raise ValueError(f"failed to recover primitive k-label map operations for {k_label_entry.label}")
            full_ops.sort(key=lambda op: (0 if is_identity_symop(op) else 1, symop_signature(op)))
            if group["is_canonical"]:
                identity_ops = [op for op in full_ops if is_identity_symop(op)]
                if len(identity_ops) != 1:
                    raise ValueError(
                        f"k-label {k_label_entry.label} canonical arm has {len(identity_ops)} identity maps; "
                        "expected exactly one"
                    )
                group["k_label_map_operation"] = identity_ops[0]
            else:
                representative_sig = symop_signature(group["k_label_map_operation"])
                for op in full_ops:
                    if symop_signature(op) == representative_sig:
                        group["k_label_map_operation"] = op
                        break
                else:
                    raise ValueError(
                        f"failed to recover the representative primitive k-label map operation for {k_label_entry.label}"
                    )
            group["k_label_map_operations"] = full_ops

        arms = [
            ArmData(
                arm_index=0,
                canonical_kv=group["canonical_kv"],
                kv=group["kv"],
                basis=group["basis"],
                is_canonical=group["is_canonical"],
                k_label_map_operation=group["k_label_map_operation"],
                k_label_map_operations=tuple(group["k_label_map_operations"]),
            )
            for group in grouped_arms
        ]
        arms.sort(
            key=lambda arm: (
                0 if arm.is_canonical else 1,
                canonical_affine_uid_from_kv(arm.kv),
                symop_signature(arm.k_label_map_operation),
            )
        )
        indexed_arms = [
            ArmData(
                arm_index=idx + 1,
                canonical_kv=arm.canonical_kv,
                kv=arm.kv,
                basis=arm.basis,
                is_canonical=arm.is_canonical,
                k_label_map_operation=arm.k_label_map_operation,
                k_label_map_operations=arm.k_label_map_operations,
            )
            for idx, arm in enumerate(arms)
        ]
        arms_by_k_label[k_label_entry.label] = indexed_arms
    return arms_by_k_label


def line_boundary_parameters(
    entry: KLabelData,
    arm: ArmData,
    point_entries: list[KLabelData],
    arms_by_k_label: dict[str, list[ArmData]],
    point_group_data: PointGroupData,
):
    period = line_period_scalar(arm.kv)
    parameters: list[Fraction] = []
    branch_kvs: list[KVecData] = []
    seen_branch_kvs: set[tuple[Any, ...]] = set()
    for op in arm.k_label_map_operations:
        branch_kv = apply_symop_to_kvec(op, entry.basis.kv, point_group_data)
        signature = (
            tuple(mod_one_fraction(value) for value in branch_kv.constant_vector),
            branch_kv.free_matrix,
            branch_kv.free_parameter_indices,
        )
        if signature in seen_branch_kvs:
            continue
        seen_branch_kvs.add(signature)
        branch_kvs.append(branch_kv)
    for point_entry in point_entries:
        for point_arm in arms_by_k_label[point_entry.label]:
            k_point = rational_constant_vector(point_arm.kv)
            for branch_kv in branch_kvs:
                solved = solve_target_parameters_at_kpoint(k_point, branch_kv)
                if solved is None:
                    continue
                alpha_target_raw, reciprocal_shift_raw = solved
                alpha_target = normalize_periodic_parameters(branch_kv, alpha_target_raw, reciprocal_shift_raw)[0]
                t = mod_period_scalar(line_parameter_scalar(branch_kv, alpha_target), period)
                parameters.append(t)
    unique = sorted(set(parameters))
    return unique, period


def _build_local_cells_for_entry_worker(
    payload: tuple[
        KLabelData,
        tuple[ArmData, ...],
        tuple[KLabelData, ...],
        dict[str, tuple[ArmData, ...]],
        PointGroupData,
    ],
) -> list[CellData]:
    entry, entry_arms, point_entries, arms_by_k_label, point_group_data = payload
    arms_by_label_lists = {label: list(arms) for label, arms in arms_by_k_label.items()}
    cells: list[CellData] = []
    for arm in entry_arms:
        branch_basis_items: list[BranchBasisData] = []
        seen_branch_bases: set[BasisData] = set()
        for op in arm.k_label_map_operations:
            branch_basis = transport_basis_by_op(
                entry.basis,
                apply_symop_to_kvec(op, entry.basis.kv, point_group_data),
                op,
                point_group_data,
                include_normalization_delta=True,
            )
            if branch_basis in seen_branch_bases:
                continue
            seen_branch_bases.add(branch_basis)
            branch_basis_items.append(
                BranchBasisData(
                    operation=op,
                    basis=branch_basis,
                )
            )
        branch_bases = tuple(branch_basis_items)
        if entry.nfree == 1:
            boundaries, period = line_boundary_parameters(
                entry,
                arm,
                list(point_entries),
                arms_by_label_lists,
                point_group_data,
            )
            if not boundaries:
                cells.append(
                    CellData(
                        label=f"{entry.label}#{arm.arm_index}@1",
                        k_label=entry.label,
                        arm_index=arm.arm_index,
                        nfree=entry.nfree,
                        is_canonical=arm.is_canonical,
                        kv=arm.kv,
                        canonical_kv=arm.canonical_kv,
                        k_label_map_operation=arm.k_label_map_operation,
                        k_label_map_operations=arm.k_label_map_operations,
                        basis=arm.basis,
                        branch_bases=branch_bases,
                        segment_index=1,
                        interval_start=Fraction(0, 1),
                        interval_end=Fraction(0, 1),
                        period=period,
                        sample_parameter=period / 2,
                    )
                )
            else:
                for segment_index, left in enumerate(boundaries, start=1):
                    right = boundaries[segment_index % len(boundaries)]
                    cells.append(
                        CellData(
                            label=f"{entry.label}#{arm.arm_index}@{segment_index}",
                            k_label=entry.label,
                            arm_index=arm.arm_index,
                            nfree=entry.nfree,
                            is_canonical=arm.is_canonical,
                            kv=arm.kv,
                            canonical_kv=arm.canonical_kv,
                            k_label_map_operation=arm.k_label_map_operation,
                            k_label_map_operations=arm.k_label_map_operations,
                            basis=arm.basis,
                            branch_bases=branch_bases,
                            segment_index=segment_index,
                            interval_start=left,
                            interval_end=right,
                            period=period,
                            sample_parameter=circular_midpoint(left, right, period),
                        )
                    )
        else:
            cells.append(
                CellData(
                    label=f"{entry.label}#{arm.arm_index}",
                    k_label=entry.label,
                    arm_index=arm.arm_index,
                    nfree=entry.nfree,
                    is_canonical=arm.is_canonical,
                    kv=arm.kv,
                    canonical_kv=arm.canonical_kv,
                    k_label_map_operation=arm.k_label_map_operation,
                    k_label_map_operations=arm.k_label_map_operations,
                    basis=arm.basis,
                    branch_bases=branch_bases,
                )
            )
    return cells


def build_local_cells(
    k_labels: list[KLabelData],
    arms_by_k_label: dict[str, list[ArmData]],
    point_group_data: PointGroupData,
    *,
    workers: int = 1,
) -> list[CellData]:
    point_entries = tuple(entry for entry in k_labels if entry.nfree == 0)
    arms_tuple_by_label = {
        label: tuple(arms)
        for label, arms in arms_by_k_label.items()
    }
    payloads = [
        (
            entry,
            arms_tuple_by_label[entry.label],
            point_entries,
            arms_tuple_by_label,
            point_group_data,
        )
        for entry in k_labels
    ]
    worker_count = max(1, int(workers))
    if worker_count > 1 and len(payloads) > 1:
        with futures.ProcessPoolExecutor(max_workers=min(worker_count, len(payloads))) as executor:
            chunks = list(executor.map(_build_local_cells_for_entry_worker, payloads))
    else:
        chunks = [_build_local_cells_for_entry_worker(payload) for payload in payloads]
    cells = [cell for chunk in chunks for cell in chunk]
    cells.sort(key=cell_sort_key)
    return cells


def line_parameter_scalar(kv: KVecData, alpha: list[Fraction]) -> Fraction:
    return alpha[only_free_parameter_index(kv)]


def circular_midpoint(left: Fraction, right: Fraction, period: Fraction) -> Fraction:
    if left < right:
        return (left + right) / 2
    return mod_period_scalar((left + right + period) / 2, period)


def _line_cell_contains_parameter_uncached(cell: CellData, alpha: tuple[Fraction, ...], interior: bool) -> bool:
    if cell.nfree != 1 or cell.period is None:
        return True
    t = mod_period_scalar(line_parameter_scalar(cell.kv, list(alpha)), cell.period)
    left = cell.interval_start
    right = cell.interval_end
    if left == right:
        return True
    if left < right:
        if not interior:
            return left <= t <= right
        return left < t < right
    if not interior:
        return t >= left or t <= right
    return t > left or t < right


@lru_cache(maxsize=200000)
def _line_cell_contains_parameter_cached(
    cell: CellData,
    alpha: tuple[Fraction, ...],
    interior: bool,
) -> bool:
    return _line_cell_contains_parameter_uncached(cell, alpha, interior)


def line_cell_contains_parameter(cell: CellData, alpha: list[Fraction], interior: bool) -> bool:
    return _line_cell_contains_parameter_cached(cell, tuple(alpha), interior)


def _same_exact_local_cell_geometry_uncached(left: CellData, right: CellData) -> bool:
    if left.nfree != right.nfree:
        return False
    if normalized_operation_index_tuple(left.basis.little_group_operation_indices) != normalized_operation_index_tuple(
        right.basis.little_group_operation_indices
    ):
        return False
    if tuple(cell_projection_irrep_labels(left)) != tuple(cell_projection_irrep_labels(right)):
        return False
    if not same_affine_kset_mod_reciprocal(left.kv, right.kv):
        return False
    if left.nfree != 1:
        return True
    if left.period != right.period:
        return False
    if left.interval_start is None or left.interval_end is None:
        return False
    if right.interval_start is None or right.interval_end is None:
        return False

    def boundary_points(cell: CellData) -> list[tuple[Fraction, ...]]:
        left_alpha = [Fraction(0, 1) for _ in range(3)]
        right_alpha = list(left_alpha)
        free_idx = only_free_parameter_index(cell.kv)
        left_alpha[free_idx] = cell.interval_start
        right_alpha[free_idx] = cell.interval_end
        return [
            tuple(mod_one_fraction(value) for value in cell.kv.sample_point(left_alpha)),
            tuple(mod_one_fraction(value) for value in cell.kv.sample_point(right_alpha)),
        ]

    left_bounds = sorted(boundary_points(left))
    right_bounds = sorted(boundary_points(right))
    if left_bounds != right_bounds:
        return False
    if left.sample_parameter is None or right.sample_parameter is None:
        return False

    def sample_point(cell: CellData) -> tuple[Fraction, ...]:
        alpha = [Fraction(0, 1) for _ in range(3)]
        alpha[only_free_parameter_index(cell.kv)] = cell.sample_parameter
        return tuple(mod_one_fraction(value) for value in cell.kv.sample_point(alpha))

    return sample_point(left) == sample_point(right)


@lru_cache(maxsize=200000)
def _same_exact_local_cell_geometry_cached(left: CellData, right: CellData) -> bool:
    return _same_exact_local_cell_geometry_uncached(left, right)


def same_exact_local_cell_geometry(left: CellData, right: CellData) -> bool:
    return _same_exact_local_cell_geometry_cached(left, right)


def cell_canonical_index_permutation(
    canonical_basis: BasisData,
    cell: CellData,
    point_group_data: PointGroupData,
) -> list[int]:
    if canonical_basis == cell.basis:
        return list(range(len(canonical_basis.irreps)))
    alpha = cell_sample_parameters(cell, point_group_data)
    k_cell = cell.kv.sample_point(alpha)
    composite_op = cell.k_label_map_operation
    mapped_kv = apply_symop_to_kvec(composite_op, canonical_basis.kv, point_group_data)
    solved = solve_target_parameters_at_kpoint(k_cell, mapped_kv)
    if solved is None:
        raise ValueError(f"failed to lift canonical basis onto cell {cell.label}")
    transported = transport_basis_by_op(
        canonical_basis,
        mapped_kv,
        composite_op,
        point_group_data,
        include_normalization_delta=True,
    )
    alpha_mapped, reciprocal_shift_mapped = solved
    permutation = [0 for _ in cell.basis.irreps]
    for cell_idx, cell_irrep in enumerate(cell.basis.irreps):
        matches = []
        for canonical_idx, canonical_irrep in enumerate(transported.irreps):
            overlap = projective_label_transport_common_point_overlap(
                transported,
                canonical_irrep,
                alpha_mapped,
                reciprocal_shift_mapped,
                cell.basis,
                cell_irrep,
                alpha,
                [0, 0, 0],
                point_group_data,
            )
            if overlap == 1:
                matches.append(canonical_idx)
        if len(matches) != 1:
            raise ValueError(
                f"failed to find a unique canonical-arm irrep match for {cell.label}"
            )
        permutation[cell_idx] = unique_element(
            matches,
            context=f"canonical-arm irrep match for {cell.label}",
        )
    if sorted(permutation) != list(range(len(canonical_basis.irreps))):
        raise ValueError(f"canonical-arm irrep map is not a permutation for {cell.label}")
    return permutation


def cell_canonical_irrep_labels(
    canonical_basis: BasisData,
    cell: CellData,
    point_group_data: PointGroupData,
) -> list[str]:
    canonical_labels = [ir.label for ir in canonical_basis.irreps]
    permutation = cell_canonical_index_permutation(
        canonical_basis,
        cell,
        point_group_data,
    )
    return [canonical_labels[idx] for idx in permutation]


def point_cell_canonical_label_candidates(
    canonical_basis: BasisData,
    cell: CellData,
    point_group_data: PointGroupData,
) -> list[list[str]]:
    if cell.nfree != 0:
        raise ValueError("point_cell_canonical_label_candidates expects a point cell")
    canonical_labels = [ir.label for ir in canonical_basis.irreps]
    alpha_zero = [Fraction(0, 1) for _ in range(3)]
    candidates: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    canonical_kv = canonical_basis.kv

    for op in (cell.k_label_map_operation,):
        mapped_kv = apply_symop_to_kvec(op, canonical_kv, point_group_data)
        if not same_affine_kset_mod_reciprocal(mapped_kv, cell.kv):
            continue
        transported = transport_basis_by_op(
            canonical_basis,
            mapped_kv,
            op,
            point_group_data,
            include_normalization_delta=True,
        )
        k_cell = rational_constant_vector(cell.kv)
        solved = solve_target_parameters_at_kpoint(k_cell, mapped_kv)
        if solved is None:
            raise ValueError(
                f"canonical point-arm transport for {cell.label} maps onto the same affine point set, "
                f"but failed to solve the exact parameter lift back to the cell basis"
            )
        alpha_mapped, reciprocal_shift_mapped = solved
        permutation = [0 for _ in cell.basis.irreps]
        for cell_idx, cell_irrep in enumerate(cell.basis.irreps):
            matches = []
            for canonical_idx, canonical_irrep in enumerate(transported.irreps):
                overlap = projective_label_transport_common_point_overlap(
                    transported,
                    canonical_irrep,
                    alpha_mapped,
                    reciprocal_shift_mapped,
                    cell.basis,
                    cell_irrep,
                    alpha_zero,
                    [0, 0, 0],
                    point_group_data,
                )
                if overlap == 1:
                    matches.append(canonical_idx)
            if len(matches) != 1:
                raise ValueError(
                    f"canonical point-arm transport for {cell.label} reaches the same exact affine point set, "
                    f"but irrep {cell_irrep.label} does not have a unique transported partner "
                    f"(found {len(matches)} matches)"
                )
            permutation[cell_idx] = unique_element(
                matches,
                context=f"canonical point-arm irrep match for {cell.label}",
            )
        if sorted(permutation) != list(range(len(canonical_basis.irreps))):
            raise ValueError(
                f"canonical point-arm irrep map for {cell.label} is not a permutation after unique overlaps"
            )
        labels = [canonical_labels[idx] for idx in permutation]
        key = tuple(labels)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(labels)
    return candidates


def annotate_cell_canonical_labels(
    cells: list[CellData],
    k_labels_by_label: dict[str, KLabelData],
    canonical_basis_by_k_label: dict[str, BasisData],
    point_group_data: PointGroupData,
) -> list[CellData]:
    annotated: list[CellData] = []
    for cell in cells:
        canonical_basis = k_labels_by_label[cell.k_label].basis
        canonical_labels_from_basis = [ir.label for ir in canonical_basis.irreps]
        transported_labels = [ir.label for ir in cell.basis.irreps]
        if transported_labels == canonical_labels_from_basis:
            canonical_labels = transported_labels
            annotated.append(
                replace(
                    cell,
                    canonical_irrep_labels=tuple(canonical_labels),
                    canonical_irrep_label_candidates=(tuple(canonical_labels),),
                )
            )
            continue
        if cell.nfree == 0:
            if canonical_basis == cell.basis and is_identity_symop(cell.k_label_map_operation):
                candidates = [canonical_labels_from_basis]
            else:
                candidates = point_cell_canonical_label_candidates(canonical_basis, cell, point_group_data)
            if not candidates:
                raise ValueError(f"failed to find any canonical point-arm partner for {cell.label}")
            if len(candidates) != 1:
                raise ValueError(
                    f"failed to find a unique canonical point-arm partner for {cell.label}; "
                    f"found {len(candidates)} symmetry-related label candidates"
                )
            canonical_labels = list(
                unique_element(
                    candidates,
                    context=f"canonical point-arm labels for {cell.label}",
                )
            )
            annotated.append(
                replace(
                    cell,
                    canonical_irrep_labels=tuple(canonical_labels),
                    canonical_irrep_label_candidates=tuple(tuple(candidate) for candidate in candidates),
                )
            )
        else:
            if cell.k_label not in canonical_basis_by_k_label:
                raise ValueError(
                    f"k-label {cell.k_label} is missing a unique canonical arm basis"
                )
            canonical_basis = canonical_basis_by_k_label[cell.k_label]
            canonical_labels = cell_canonical_irrep_labels(
                canonical_basis,
                cell,
                point_group_data,
            )
            annotated.append(
                replace(
                    cell,
                    canonical_irrep_labels=tuple(canonical_labels),
                    canonical_irrep_label_candidates=(tuple(canonical_labels),),
                )
            )
    return annotated


def exact_manifold_generic_point_permutation(
    representative_cell: CellData,
    cell: CellData,
    point_group_data: PointGroupData,
) -> list[int]:
    if representative_cell.nfree != cell.nfree:
        raise ValueError(
            f"exact-manifold generic-point transport requires equal dimensions, got "
            f"{representative_cell.label} ({representative_cell.nfree}) and {cell.label} ({cell.nfree})"
        )
    if not same_affine_kset_mod_reciprocal(representative_cell.kv, cell.kv):
        raise ValueError(
            f"exact-manifold generic-point transport requires a shared affine set, got "
            f"{representative_cell.label} and {cell.label}"
        )
    representative_little_group = normalized_operation_index_tuple(
        representative_cell.basis.little_group_operation_indices
    )
    cell_little_group = normalized_operation_index_tuple(cell.basis.little_group_operation_indices)
    if representative_little_group != cell_little_group:
        raise ValueError(
            f"exact-manifold generic-point transport requires a shared generic unitary little group, got "
            f"{representative_cell.label}: {representative_little_group} and {cell.label}: {cell_little_group}"
        )
    alpha_rep = generic_sample_parameters_for_kv(
        representative_cell.kv,
        representative_little_group,
        point_group_data,
        expected_magnetic_actions=basis_expected_magnetic_stabilizer_actions(
            representative_cell.basis,
            point_group_data,
        ),
    )
    k_common = representative_cell.kv.sample_point(alpha_rep)
    solved = solve_target_parameters_at_kpoint(k_common, cell.kv)
    if solved is None:
        raise ValueError(
            f"exact-manifold generic-point transport could not place shared generic point "
            f"{k_common} on {cell.label}"
        )
    alpha_cell_raw, reciprocal_shift_raw = solved
    alpha_cell, reciprocal_shift = normalize_periodic_parameters(
        cell.kv,
        alpha_cell_raw,
        reciprocal_shift_raw,
    )
    permutation = [0 for _ in cell.basis.irreps]
    for cell_idx, cell_irrep in enumerate(cell.basis.irreps):
        matches: list[int] = []
        for rep_idx, rep_irrep in enumerate(representative_cell.basis.irreps):
            overlap = exact_manifold_common_point_overlap(
                representative_cell.basis,
                rep_irrep,
                alpha_rep,
                [0, 0, 0],
                cell.basis,
                cell_irrep,
                alpha_cell,
                reciprocal_shift,
                point_group_data,
            )
            if overlap == 1:
                matches.append(rep_idx)
        if len(matches) != 1:
            raise ValueError(
                f"exact-manifold generic-point transport for {cell.label} against representative "
                f"{representative_cell.label} does not give a unique irrep match for {cell_irrep.label} "
                f"(found {len(matches)})"
            )
        permutation[cell_idx] = unique_element(
            matches,
            context=f"exact-manifold generic-point irrep match for {cell.label}",
        )
    if sorted(permutation) != list(range(len(representative_cell.basis.irreps))):
        raise ValueError(
            f"exact-manifold generic-point transport for {cell.label} is not a permutation"
        )
    return permutation


def cell_transport_permutation_by_fixed_op(
    representative_cell: CellData,
    cell: CellData,
    op_cell_to_representative: SymOpData,
    point_group_data: PointGroupData,
    *,
    context: str,
    require_representative_line_interval: bool = True,
) -> list[int]:
    try:
        return list(
            _cell_transport_permutation_by_fixed_op_cached(
                representative_cell,
                cell,
                op_cell_to_representative,
                _point_group_cache_id(point_group_data),
                require_representative_line_interval,
            )
        )
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from exc


@lru_cache(maxsize=200000)
def _cell_transport_permutation_by_fixed_op_cached(
    representative_cell: CellData,
    cell: CellData,
    op_cell_to_representative: SymOpData,
    point_group_id: int,
    require_representative_line_interval: bool,
) -> tuple[int, ...]:
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    if representative_cell.nfree != cell.nfree:
        raise ValueError(
            f"fixed-R transport requires equal dimensions, got "
            f"{cell.label} ({cell.nfree}) and {representative_cell.label} ({representative_cell.nfree})"
        )
    if cell.label == representative_cell.label and is_identity_symop(op_cell_to_representative):
        return tuple(range(len(cell.basis.irreps)))
    mapped_kv = apply_symop_to_kvec(op_cell_to_representative, cell.kv, point_group_data)
    if not same_affine_kset_mod_reciprocal(mapped_kv, representative_cell.kv):
        raise ValueError(
            f"fixed paper witness {symop_signature(op_cell_to_representative)} maps "
            f"{cell.label} to {canonical_affine_uid_from_kv(mapped_kv)}, not to representative "
            f"{representative_cell.label} ({canonical_affine_uid_from_kv(representative_cell.kv)})"
        )

    alpha_cell = cell_sample_parameters(cell, point_group_data)
    if cell.nfree == 1 and not line_cell_contains_parameter(cell, alpha_cell, interior=True):
        raise ValueError(
            f"line cell {cell.label} sample parameter {alpha_cell} is not an interior point"
        )
    k_cell = cell.kv.sample_point(alpha_cell)
    k_mapped = apply_symop_to_kvec(
        op_cell_to_representative,
        point_kv_from_fractional_coords(k_cell),
        point_group_data,
    ).constant_vector

    solved_mapped = solve_target_parameters_at_kpoint(k_mapped, mapped_kv)
    solved_representative = solve_target_parameters_at_kpoint(k_mapped, representative_cell.kv)
    if solved_mapped is None or solved_representative is None:
        raise ValueError(
            f"fixed paper witness {symop_signature(op_cell_to_representative)} maps "
            f"{cell.label} onto {representative_cell.label}, but the transported generic point "
            "cannot be solved in both parameterizations"
        )
    alpha_mapped, reciprocal_shift_mapped = normalize_periodic_parameters(
        mapped_kv,
        *solved_mapped,
    )
    alpha_representative, reciprocal_shift_representative = normalize_periodic_parameters(
        representative_cell.kv,
        *solved_representative,
    )
    if require_representative_line_interval and representative_cell.nfree == 1 and not line_cell_contains_parameter(
        representative_cell,
        alpha_representative,
        interior=True,
    ):
        raise ValueError(
            f"fixed paper witness lands outside representative line segment "
            f"{representative_cell.label} at alpha={alpha_representative}"
        )

    mapped_little_group_indices = tuple(
        point_group_data.operation_to_index[
            symop_lookup_signature(
                canonical_symop_for_full_operation(
                    compose_symops(
                        op_cell_to_representative,
                        compose_symops(op, inverse_symop(op_cell_to_representative, point_group_data)),
                    ),
                    point_group_data,
                )
            )
        ]
        for op in cell.basis.little_group_ops
    )
    if normalized_operation_index_tuple(mapped_little_group_indices) != normalized_operation_index_tuple(
        representative_cell.basis.little_group_operation_indices
    ):
        raise ValueError(
            f"fixed paper witness transports unitary little group operations "
            f"{mapped_little_group_indices} but representative "
            f"{representative_cell.label} has {representative_cell.basis.little_group_operation_indices}"
        )
    mapped_magnetic_operation_indices = tuple(
        point_group_data.operation_to_index[
            symop_lookup_signature(
                canonical_symop_for_full_operation(
                    compose_symops(
                        op_cell_to_representative,
                        compose_symops(op, inverse_symop(op_cell_to_representative, point_group_data)),
                    ),
                    point_group_data,
                )
            )
        ]
        for op in cell.basis.magnetic_little_group_ops
    )
    if normalized_operation_index_tuple(mapped_magnetic_operation_indices) != normalized_operation_index_tuple(
        representative_cell.basis.magnetic_little_group_operation_indices
    ):
        raise ValueError(
            f"fixed paper witness transports magnetic little group operations "
            f"{mapped_magnetic_operation_indices} but representative "
            f"{representative_cell.label} has "
            f"{representative_cell.basis.magnetic_little_group_operation_indices}"
        )
    mapped_magnetic_time_reversal = tuple(
        spin_time_reversal_sign(
            canonical_symop_for_full_operation(
                compose_symops(
                    op_cell_to_representative,
                    compose_symops(op, inverse_symop(op_cell_to_representative, point_group_data)),
                ),
                point_group_data,
            ).spin_o3
        )
        for op in cell.basis.magnetic_little_group_ops
    )
    if tuple(sorted(mapped_magnetic_time_reversal)) != tuple(sorted(representative_cell.basis.magnetic_little_group_time_reversal)):
        raise ValueError(
            f"fixed paper witness transports magnetic little-group time-reversal signs "
            f"{mapped_magnetic_time_reversal} but representative "
            f"{representative_cell.label} has {representative_cell.basis.magnetic_little_group_time_reversal}"
        )

    permutation: list[int] = []
    for local_idx, cell_irrep in enumerate(cell.basis.irreps):
        matches: list[int] = []
        for rep_idx, rep_irrep in enumerate(representative_cell.basis.irreps):
            try:
                overlap = fixed_symop_projective_transport_overlap(
                    cell.basis,
                    cell_irrep,
                    alpha_cell,
                    [0, 0, 0],
                    representative_cell.basis,
                    rep_irrep,
                    alpha_representative,
                    op_cell_to_representative,
                    point_group_data,
                )
            except ValueError as exc:
                raise ValueError(
                    f"fixed paper witness {symop_signature(op_cell_to_representative)} "
                    f"failed character transport from {cell.label} irrep "
                    f"{cell.basis.irreps[local_idx].label} to representative "
                    f"{representative_cell.label} irrep {rep_irrep.label}; "
                    f"mapped_kv={canonical_affine_uid_from_kv(mapped_kv)}, "
                    f"alpha_mapped={alpha_mapped}, reciprocal_shift_mapped={reciprocal_shift_mapped}, "
                    f"alpha_representative={alpha_representative}, "
                    f"reciprocal_shift_representative={reciprocal_shift_representative}: {exc}"
                ) from exc
            if overlap == 1:
                matches.append(rep_idx)
        if len(matches) != 1:
            raise ValueError(
                f"fixed paper witness {symop_signature(op_cell_to_representative)} "
                f"does not give a unique irrep match for {cell.label} irrep "
                f"{cell.basis.irreps[local_idx].label} against {representative_cell.label}; "
                f"found {len(matches)} matches"
            )
        permutation.append(
            unique_element(
                matches,
                context=f"fixed-R irrep match for local index {local_idx}",
            )
        )
    if sorted(permutation) != list(range(len(representative_cell.basis.irreps))):
        raise ValueError(
            f"fixed paper witness does not induce a permutation: {permutation}"
        )
    return tuple(permutation)


def source_anchored_irrep_naming_permutations_to_manifold_basis(
    source_rep_cell: CellData,
    target_rep_cell: CellData,
    source_cell: CellData,
    target_cell: CellData,
) -> tuple[list[int], list[int]]:
    # Exact-manifold variables are already named by the canonical irrep labels
    # transported across the star of the affine manifold.  Re-comparing
    # projective characters at a common point not anchored by the same group
    # operation would compare section gauges rather than the representation
    # name fixed by the exact layer.
    return (
        exact_manifold_canonical_label_permutation(
            source_rep_cell,
            source_cell,
        ),
        exact_manifold_canonical_label_permutation(
            target_rep_cell,
            target_cell,
        ),
    )


def refine_nonpoint_canonical_labels_within_groups(
    cells: list[CellData],
    grouped_cell_indices: list[list[int]],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
) -> list[CellData]:
    refined = list(cells)
    for group_indices in grouped_cell_indices:
        equivalent_cells = [cells[idx] for idx in group_indices]
        nfree_values = {cell.nfree for cell in equivalent_cells}
        if len(nfree_values) != 1:
            raise ValueError(
                f"exact-manifold provisional group {group_indices} mixes dimensions {sorted(nfree_values)}"
            )
        nfree = unique_element(
            nfree_values,
            context=f"exact-manifold provisional group {group_indices} dimension",
        )
        if nfree == 0:
            continue
        provisional_label = " / ".join(sorted(cell.label for cell in equivalent_cells))
        representative_cell = unique_representative_cell_for_exact_manifold(
            provisional_label,
            equivalent_cells,
            point_group_data,
        )
        representative_labels = list(cell_projection_irrep_labels(representative_cell))
        for idx in group_indices:
            cell = cells[idx]
            permutation = exact_manifold_canonical_label_permutation(
                representative_cell,
                cell,
            )
            canonical_labels = [representative_labels[rep_idx] for rep_idx in permutation]
            refined[idx] = replace(
                cell,
                canonical_irrep_labels=tuple(canonical_labels),
                canonical_irrep_label_candidates=(tuple(canonical_labels),),
            )
    return refined


def serialize_cell_for_output(cell: CellData) -> dict[str, Any]:
    return {
        "label": cell.label,
        "k_label": cell.k_label,
        "arm_index": cell.arm_index,
        "nfree": cell.nfree,
        "irreps": [ir.label for ir in cell.basis.irreps],
        "canonical_irrep_labels": list(cell.canonical_irrep_labels),
        "canonical_irrep_label_candidates": [list(candidate) for candidate in cell.canonical_irrep_label_candidates],
        "is_canonical_arm": cell.is_canonical,
        "segment_index": cell.segment_index,
        "interval_start": None if cell.interval_start is None else str(cell.interval_start),
        "interval_end": None if cell.interval_end is None else str(cell.interval_end),
        "period": None if cell.period is None else str(cell.period),
        "sample_parameter": None if cell.sample_parameter is None else str(cell.sample_parameter),
        "little_group_global_indices": list(cell.basis.little_group_global_indices),
        "little_group_operation_indices": list(cell.basis.little_group_operation_indices),
        "little_group_ops": [symop_to_metadata(op) for op in cell.basis.little_group_ops],
    }


def branch_to_cell_index_permutation(
    branch_basis: BasisData,
    alpha_branch: list[Fraction],
    reciprocal_shift_branch: list[int],
    cell: CellData,
    alpha_cell: list[Fraction],
    reciprocal_shift_cell: list[int],
    op_branch_to_cell: SymOpData | None,
    point_group_data: PointGroupData,
) -> list[int]:
    if op_branch_to_cell is not None:
        mapped_branch_kv = apply_symop_to_kvec(op_branch_to_cell, branch_basis.kv, point_group_data)
        if not same_affine_kset_mod_reciprocal(mapped_branch_kv, cell.kv):
            raise ValueError(
                f"branch-to-cell transporter {symop_signature(op_branch_to_cell)} maps "
                f"{canonical_affine_uid_from_kv(branch_basis.kv)} to "
                f"{canonical_affine_uid_from_kv(mapped_branch_kv)}, not to cell {cell.label} "
                f"({canonical_affine_uid_from_kv(cell.kv)})"
            )
    cell_to_branch = [0 for _ in cell.basis.irreps]
    for cell_idx, cell_irrep in enumerate(cell.basis.irreps):
        matches: list[int] = []
        for branch_idx, branch_irrep in enumerate(branch_basis.irreps):
            try:
                if op_branch_to_cell is not None and branch_basis.character_mode == cell.basis.character_mode == "projective_only":
                    overlap = fixed_symop_projective_transport_overlap(
                        branch_basis,
                        branch_irrep,
                        alpha_branch,
                        reciprocal_shift_branch,
                        cell.basis,
                        cell_irrep,
                        alpha_cell,
                        op_branch_to_cell,
                        point_group_data,
                    )
                else:
                    overlap = projective_label_transport_common_point_overlap(
                        branch_basis,
                        branch_irrep,
                        alpha_branch,
                        reciprocal_shift_branch,
                        cell.basis,
                        cell_irrep,
                        alpha_cell,
                        reciprocal_shift_cell,
                        point_group_data,
                    )
            except ValueError as exc:
                raise ValueError(
                    f"failed branch-to-cell label transport for cell {cell.label} irrep {cell_irrep.label}; "
                    f"op={'common-point' if op_branch_to_cell is None else symop_signature(op_branch_to_cell)}, "
                    f"branch_affine={canonical_affine_uid_from_kv(branch_basis.kv)}, "
                    f"branch_irrep={branch_irrep.label}, alpha_branch={alpha_branch}, "
                    f"shift_branch={reciprocal_shift_branch}, alpha_cell={alpha_cell}, "
                    f"shift_cell={reciprocal_shift_cell}: {exc}"
                ) from exc
            if overlap == 1:
                matches.append(branch_idx)
        if len(matches) != 1:
            raise ValueError(
                f"branch basis {canonical_affine_uid_from_kv(branch_basis.kv)} reaches cell {cell.label} "
                "at the same exact affine point, "
                f"but irrep {cell_irrep.label} does not have a unique transported partner "
                f"(found {len(matches)} matches)"
            )
        cell_to_branch[cell_idx] = unique_element(
            matches,
            context=f"branch-to-cell irrep match for {cell.label}",
        )
    if sorted(cell_to_branch) != list(range(len(branch_basis.irreps))):
        raise ValueError("branch-to-cell canonical label map is not a permutation")
    return cell_to_branch


def common_point_shifted_overlap(
    basis: BasisData,
    from_irrep: IrrepData,
    alpha_from: list[Fraction],
    reciprocal_shift_from: list[int],
    to_irrep: IrrepData,
    alpha_to: list[Fraction],
    reciprocal_shift_to: list[int],
    point_group_data: PointGroupData,
) -> int:
    return projective_label_transport_common_point_overlap(
        basis,
        from_irrep,
        alpha_from,
        reciprocal_shift_from,
        basis,
        to_irrep,
        alpha_to,
        reciprocal_shift_to,
        point_group_data,
    )


def irrep_shift_permutation_at_kpoint(
    basis: BasisData,
    alpha_shifted: list[Fraction],
    alpha_base: list[Fraction],
    point_group_data: PointGroupData,
) -> list[int]:
    reciprocal_shift_base = integer_parameter_transport_shift(basis.kv, alpha_shifted, alpha_base)
    permutation = [0 for _ in basis.irreps]
    for shifted_idx, shifted_irrep in enumerate(basis.irreps):
        matches: list[int] = []
        for base_idx, base_irrep in enumerate(basis.irreps):
            overlap = common_point_shifted_overlap(
                basis,
                shifted_irrep,
                alpha_shifted,
                [0 for _ in reciprocal_shift_base],
                base_irrep,
                alpha_base,
                reciprocal_shift_base,
                point_group_data,
            )
            if overlap == 1:
                matches.append(base_idx)
        if len(matches) != 1:
            raise ValueError(
                f"failed to find a unique shifted-irrep partner for {shifted_irrep.label} "
                f"at α_shifted={alpha_shifted}, α_base={alpha_base}"
            )
        permutation[shifted_idx] = unique_element(
            matches,
            context=f"shifted-irrep partner for {shifted_irrep.label}",
        )
    if sorted(permutation) != list(range(len(basis.irreps))):
        raise ValueError("shifted-irrep map is not a permutation")
    return permutation


def irrep_monodromy_shift_permutation_at_kpoint(
    basis: BasisData,
    alpha_shifted: list[Fraction],
    alpha_base: list[Fraction],
    point_group_data: PointGroupData,
) -> list[int]:
    reciprocal_shift_base = integer_parameter_transport_shift(basis.kv, alpha_shifted, alpha_base)
    permutation = [0 for _ in basis.irreps]
    for shifted_idx, shifted_irrep in enumerate(basis.irreps):
        matches: list[int] = []
        for base_idx, base_irrep in enumerate(basis.irreps):
            overlap = monodromy_projective_common_point_overlap(
                basis,
                shifted_irrep,
                alpha_shifted,
                [0 for _ in reciprocal_shift_base],
                basis,
                base_irrep,
                alpha_base,
                reciprocal_shift_base,
                point_group_data,
            )
            if overlap == 1:
                matches.append(base_idx)
        if len(matches) != 1:
            raise ValueError(
                f"failed to find a unique monodromy irrep partner for {shifted_irrep.label} "
                f"at alpha_shifted={alpha_shifted}, alpha_base={alpha_base}, "
                f"reciprocal_shift_base={reciprocal_shift_base}"
            )
        permutation[shifted_idx] = unique_element(
            matches,
            context=f"monodromy irrep partner for {shifted_irrep.label}",
        )
    if sorted(permutation) != list(range(len(basis.irreps))):
        raise ValueError("monodromy irrep map is not a permutation")
    return permutation


def irrep_reciprocal_monodromy_permutation_at_same_kpoint(
    basis: BasisData,
    alpha: list[Fraction],
    reciprocal_shift: list[int],
    point_group_data: PointGroupData,
    *,
    context: str,
) -> list[int]:
    try:
        return list(
            _irrep_reciprocal_monodromy_permutation_at_same_kpoint_cached(
                _basis_cache_id(basis),
                tuple(alpha),
                tuple(int(value) for value in reciprocal_shift),
                _point_group_cache_id(point_group_data),
            )
        )
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from exc


@lru_cache(maxsize=200000)
def _irrep_reciprocal_monodromy_permutation_at_same_kpoint_cached(
    basis_id: int,
    alpha: tuple[Fraction, ...],
    reciprocal_shift: tuple[int, ...],
    point_group_id: int,
) -> tuple[int, ...]:
    basis = _BASIS_CACHE_REGISTRY[basis_id]
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    permutation = [0 for _ in basis.irreps]
    zero_shift = [0 for _ in reciprocal_shift]
    for source_idx, source_irrep in enumerate(basis.irreps):
        matches: list[int] = []
        for target_idx, target_irrep in enumerate(basis.irreps):
            try:
                overlap = monodromy_projective_common_point_overlap(
                    basis,
                    source_irrep,
                    alpha,
                    zero_shift,
                    basis,
                    target_irrep,
                    alpha,
                    reciprocal_shift,
                    point_group_data,
                )
            except ValueError as exc:
                raise ValueError(
                    f"failed reciprocal-shift monodromy comparison "
                    f"{source_irrep.label} -> {target_irrep.label}; "
                    f"alpha={alpha}, reciprocal_shift={reciprocal_shift}: {exc}"
                ) from exc
            if overlap == 1:
                matches.append(target_idx)
        if len(matches) != 1:
            raise ValueError(
                f"reciprocal shift {reciprocal_shift} does not induce a unique "
                f"projective irrep-label image for {source_irrep.label}; found {len(matches)} matches"
            )
        permutation[source_idx] = unique_element(
            matches,
            context=f"reciprocal-shift monodromy image for {source_irrep.label}",
        )
    if sorted(permutation) != list(range(len(basis.irreps))):
        raise ValueError(
            f"reciprocal shift {reciprocal_shift} does not induce a permutation: "
            f"{permutation}"
        )
    return tuple(permutation)


def reciprocal_shift_twist_is_little_group_character(
    basis: BasisData,
    reciprocal_shift: list[int],
    point_group_data: PointGroupData,
) -> bool:
    return _reciprocal_shift_twist_is_little_group_character_cached(
        _basis_cache_id(basis),
        tuple(int(value) for value in reciprocal_shift),
        _point_group_cache_id(point_group_data),
    )


@lru_cache(maxsize=200000)
def _reciprocal_shift_twist_is_little_group_character_cached(
    basis_id: int,
    reciprocal_shift: tuple[int, ...],
    point_group_id: int,
) -> bool:
    basis = _BASIS_CACHE_REGISTRY[basis_id]
    point_group_data = _POINT_GROUP_CACHE_REGISTRY[point_group_id]
    local_by_global = {
        int(global_idx): (op, int(time_reversal))
        for global_idx, op, time_reversal in zip(
            basis.magnetic_little_group_operation_indices,
            basis.magnetic_little_group_ops,
            basis.magnetic_little_group_time_reversal,
        )
    }
    for left_global_idx, left_op, left_time_reversal in zip(
        basis.magnetic_little_group_operation_indices,
        basis.magnetic_little_group_ops,
        basis.magnetic_little_group_time_reversal,
    ):
        for right_global_idx, right_op in zip(
            basis.magnetic_little_group_operation_indices,
            basis.magnetic_little_group_ops,
        ):
            product_global_idx = point_group_data.operation_multiplication[left_global_idx][right_global_idx]
            product_entry = local_by_global.get(product_global_idx)
            if product_entry is None:
                raise ValueError(
                    "magnetic little-group global-index set is not closed under multiplication: "
                    f"{left_global_idx}, {right_global_idx} -> {product_global_idx}"
                )
            product_op, _product_time_reversal = product_entry
            translation_delta = [
                left_op.translation[idx]
                + left_time_reversal * right_op.translation[idx]
                - product_op.translation[idx]
                for idx in range(len(left_op.translation))
            ]
            exponent = sum(
                Fraction(reciprocal_shift[idx], 1) * translation_delta[idx]
                for idx in range(len(reciprocal_shift))
            )
            if exponent.denominator != 1:
                return False
    return True


def permutation_cycles(permutation: list[int]) -> list[list[int]]:
    visited = [False for _ in permutation]
    cycles: list[list[int]] = []
    for start in range(len(permutation)):
        if visited[start]:
            continue
        current = start
        cycle: list[int] = []
        while not visited[current]:
            visited[current] = True
            cycle.append(current)
            current = permutation[current]
        cycles.append(cycle)
    return cycles


def target_branch_candidates(
    k_source: list[Fraction],
    source_cell: CellData,
    target_cell: CellData,
):
    candidates = []
    for branch in target_cell.branch_bases:
        solved = solve_target_parameters_at_kpoint(k_source, branch.basis.kv)
        if solved is None:
            # This branch affine set does not pass through the common point at all.
            continue
        if subgroup_matching_info(source_cell.basis, branch.basis) is None:
            # The branch reaches the point geometrically but is not group-theoretically
            # compatible with the source little group, so it is not a realization of
            # the paper family.
            continue
        candidates.append(branch)
    return candidates


def cell_branch_candidates_at_common_point(
    k_common: list[Fraction],
    cell: CellData,
    alpha_cell: list[Fraction],
    reciprocal_shift_cell: list[int],
    point_group_data: PointGroupData,
):
    candidates = []
    for branch in cell.branch_bases:
        solved = solve_target_parameters_at_kpoint(k_common, branch.basis.kv)
        if solved is None:
            # This branch does not contain the common point geometrically.
            continue
        alpha_branch_raw, reciprocal_shift_branch_raw = solved
        alpha_branch_norm, reciprocal_shift_branch_norm = normalize_periodic_parameters(
            branch.basis.kv,
            alpha_branch_raw,
            reciprocal_shift_branch_raw,
        )
        raw_to_norm = irrep_shift_permutation_at_kpoint(
            branch.basis,
            alpha_branch_raw,
            alpha_branch_norm,
            point_group_data,
        )
        branch_to_cell_op = compose_symops(
            cell.k_label_map_operation,
            inverse_symop(branch.operation, point_group_data),
        )
        basis_to_cell = branch_to_cell_index_permutation(
            branch.basis,
            alpha_branch_norm,
            reciprocal_shift_branch_norm,
            cell,
            alpha_cell,
            reciprocal_shift_cell,
            branch_to_cell_op,
            point_group_data,
        )
        candidates.append(
            {
                "operation": branch.operation,
                "basis": branch.basis,
                "kv": branch.basis.kv,
                "alpha_raw": alpha_branch_raw,
                "reciprocal_shift_raw": reciprocal_shift_branch_raw,
                "alpha_norm": alpha_branch_norm,
                "reciprocal_shift_norm": reciprocal_shift_branch_norm,
                "raw_to_norm": raw_to_norm,
                "basis_to_cell": basis_to_cell,
            }
        )
    return candidates


def common_point_branch_payload(
    source_cell: CellData,
    target_cell: CellData,
    point_group_data: PointGroupData,
    *,
    k_common: list[Fraction],
    alpha_source: list[Fraction],
    reciprocal_shift_source: list[int],
    alpha_target: list[Fraction],
    reciprocal_shift_target: list[int],
    use_reciprocal_monodromy_phase: bool = False,
) -> dict[str, Any]:
    source_candidates = cell_branch_candidates_at_common_point(
        k_common,
        source_cell,
        alpha_source,
        reciprocal_shift_source,
        point_group_data,
    )
    if not source_candidates:
        raise ValueError(
            f"failed to construct any common-point source branch candidate for "
            f"{source_cell.label} -> {target_cell.label}"
        )
    target_candidates = cell_branch_candidates_at_common_point(
        k_common,
        target_cell,
        alpha_target,
        reciprocal_shift_target,
        point_group_data,
    )
    if not target_candidates:
        raise ValueError(
            f"failed to construct any common-point target branch candidate for "
            f"{source_cell.label} -> {target_cell.label}"
        )
    selected_matrix_records = []
    candidate_pair_errors: list[str] = []
    for source_candidate in source_candidates:
        for target_candidate in target_candidates:
            if subgroup_matching_info(source_candidate["basis"], target_candidate["basis"]) is None:
                continue
            try:
                candidate_rows = exact_subduction_matrix_projective(
                    source_candidate["basis"],
                    target_candidate["basis"],
                    source_candidate["alpha_raw"],
                    target_candidate["alpha_raw"],
                    point_group_data,
                    source_reciprocal_shift=source_candidate["reciprocal_shift_raw"],
                    target_reciprocal_shift=target_candidate["reciprocal_shift_raw"],
                    use_reciprocal_monodromy_phase=use_reciprocal_monodromy_phase,
                )
            except ValueError as exc:
                message = str(exc)
                if not (
                    message.startswith("unexpected imaginary part in projective compatibility count")
                    or message.startswith("unexpected non-integral projective compatibility count")
                    or message.startswith("target little-group operation is not a subgroup of source little group")
                ):
                    raise
                candidate_pair_errors.append(
                    f"source_op={symop_signature(source_candidate['operation'])}, "
                    f"target_op={symop_signature(target_candidate['operation'])}: {message}"
                )
                continue
            candidate_rows = [candidate_rows[idx] for idx in inverse_permutation(target_candidate["raw_to_norm"])]
            candidate_rows = [
                [row[idx] for idx in inverse_permutation(source_candidate["raw_to_norm"])]
                for row in candidate_rows
            ]
            candidate_rows = [
                [row[idx] for idx in source_candidate["basis_to_cell"]]
                for row in candidate_rows
            ]
            matrix_in_cell_basis = [candidate_rows[idx] for idx in target_candidate["basis_to_cell"]]
            selected_matrix_records.append(
                {
                    "matrix": matrix_in_cell_basis,
                    "source_branch_metadata": {
                        "branch_k_label": source_cell.k_label,
                        "branch_alpha_raw": [str(value) for value in source_candidate["alpha_raw"]],
                        "branch_reciprocal_shift_raw": [int(value) for value in source_candidate["reciprocal_shift_raw"]],
                    },
                    "target_branch_metadata": {
                        "branch_k_label": target_cell.k_label,
                        "branch_alpha_raw": [str(value) for value in target_candidate["alpha_raw"]],
                        "branch_reciprocal_shift_raw": [int(value) for value in target_candidate["reciprocal_shift_raw"]],
                    },
                }
            )
    if not selected_matrix_records:
        raise ValueError(
            f"common-point source/target branch candidates exist for {source_cell.label} -> {target_cell.label}, "
            f"but no compatible branch pair survives subgroup matching; "
            f"the current exact realization is inconsistent; candidate errors={candidate_pair_errors[:8]}"
        )
    distinct_matrix_keys = tuple(
        dict.fromkeys(
            tuple(tuple(int(value) for value in row) for row in record["matrix"])
            for record in selected_matrix_records
        )
    )
    if len(distinct_matrix_keys) != 1:
        raise ValueError(
            f"multiple common-point branches induce different compatibility matrices for "
            f"{source_cell.label} -> {target_cell.label}; "
            f"the current exact manifold object or canonical ordering is inconsistent"
        )
    reference_matrix_key = unique_element(
        distinct_matrix_keys,
        context=f"the unique common-point compatibility matrix for {source_cell.label} -> {target_cell.label}",
    )
    reference_record = min(
        selected_matrix_records,
        key=lambda record: (
            str(record["source_branch_metadata"]["branch_k_label"]),
            tuple(record["source_branch_metadata"]["branch_alpha_raw"]),
            tuple(int(value) for value in record["source_branch_metadata"]["branch_reciprocal_shift_raw"]),
            str(record["target_branch_metadata"]["branch_k_label"]),
            tuple(record["target_branch_metadata"]["branch_alpha_raw"]),
            tuple(int(value) for value in record["target_branch_metadata"]["branch_reciprocal_shift_raw"]),
        ),
    )
    reference_matrix = [list(row) for row in reference_matrix_key]
    equivalent_pairs = []
    for record in selected_matrix_records[1:]:
        pair_meta = {
            "source_branch_metadata": record["source_branch_metadata"],
            "target_branch_metadata": record["target_branch_metadata"],
        }
        if pair_meta != {
            "source_branch_metadata": reference_record["source_branch_metadata"],
            "target_branch_metadata": reference_record["target_branch_metadata"],
        } and pair_meta not in equivalent_pairs:
            equivalent_pairs.append(pair_meta)
    return {
        "source_cell": source_cell.label,
        "target_cell": target_cell.label,
        "source_k_label": source_cell.k_label,
        "target_k_label": target_cell.k_label,
        "alpha_source": alpha_source,
        "alpha_target": alpha_target,
        "reciprocal_shift": reciprocal_shift_target,
        "source_irreps": [ir.label for ir in source_cell.basis.irreps],
        "target_irreps": [ir.label for ir in target_cell.basis.irreps],
        "target_basis": "shared_common_point_branch",
        "matrix": reference_matrix,
        "branch_candidate_metadata": None,
        "equivalent_branch_candidates": [],
        "common_point_branch_pair_metadata": {
            "source_branch_metadata": reference_record["source_branch_metadata"],
            "target_branch_metadata": reference_record["target_branch_metadata"],
        },
        "equivalent_common_point_branch_pairs": equivalent_pairs,
        "equivalent_local_realizations": [],
    }

def cell_subduction_payload(
    source_cell: CellData,
    target_cell: CellData,
    point_group_data: PointGroupData,
) -> dict[str, Any] | None:
    if target_cell.nfree <= source_cell.nfree:
        # This helper only realizes lower->higher-dimensional local cover relations.
        # Equal- or lower-dimensional cases are handled elsewhere and are not failures.
        return None
    alpha_source = cell_sample_parameters(source_cell, point_group_data)
    k_source = source_cell.kv.sample_point(alpha_source)
    solved = solve_target_parameters_at_kpoint(k_source, target_cell.kv)
    if solved is None:
        # The exact source cell does not lie on this target affine set.
        return None
    alpha_target_raw, reciprocal_shift_raw = solved
    alpha_target, reciprocal_shift = normalize_periodic_parameters(
        target_cell.kv,
        alpha_target_raw,
        reciprocal_shift_raw,
    )

    if target_cell.nfree == 1:
        if source_cell.nfree != 0:
            raise ValueError(
                f"line target cell should only be matched from a point source in the local cover: "
                f"{source_cell.label} -> {target_cell.label}"
            )
        if not line_cell_contains_parameter(target_cell, alpha_target, interior=False):
            # The lifted point lands outside the closed segment of this exact line copy.
            return None

    if source_cell.nfree == 0 and target_cell.nfree > 0:
        payloads = point_nonpoint_subduction_payloads(
            source_cell,
            target_cell,
            point_group_data,
            alpha_source,
            k_source,
            source_shifts=((0, 0, 0),),
        )
        if not payloads:
            raise ValueError(
                f"failed to build any branch-resolved compatibility matrix for "
                f"{source_cell.label} -> {target_cell.label}"
            )
        distinct_matrix_keys = tuple(
            dict.fromkeys(
                tuple(tuple(int(value) for value in row) for row in payload["matrix"])
                for payload in payloads
            )
        )
        if len(distinct_matrix_keys) != 1:
            raise ValueError(
                f"multiple point-nonpoint branches induce different compatibility matrices for "
                f"{source_cell.label} -> {target_cell.label}; "
                f"the current exact manifold object or canonical ordering is inconsistent"
            )
        if len(payloads) != 1:
            raise ValueError(
                f"point-nonpoint single-family subduction {source_cell.label} -> {target_cell.label} "
                f"produced {len(payloads)} payload representatives after exact-family dedup"
            )
        selected_payload = unique_element(
            payloads,
            context=f"the unique point-nonpoint payload for {source_cell.label} -> {target_cell.label}",
        )
        return normalize_exact_payload_provenance(selected_payload)

    if source_cell.nfree > 0 and target_cell.nfree > 0:
        payload = common_point_branch_payload(
            source_cell,
            target_cell,
            point_group_data,
            k_common=k_source,
            alpha_source=alpha_source,
            reciprocal_shift_source=[0, 0, 0],
            alpha_target=alpha_target,
            reciprocal_shift_target=reciprocal_shift,
            use_reciprocal_monodromy_phase=False,
        )
        return normalize_exact_payload_provenance(payload)

    raise RuntimeError(
        f"unreachable cell_subduction_payload branch for {source_cell.label} -> {target_cell.label}"
    )


def nonpoint_nonpoint_iic_subduction_payloads(
    source_cell: CellData,
    target_cell: CellData,
    point_group_data: PointGroupData,
    *,
    source_shifts: Iterable[tuple[int, int, int]],
) -> list[dict[str, Any]]:
    if source_cell.nfree <= 0 or target_cell.nfree <= source_cell.nfree:
        raise ValueError(
            "nonpoint_nonpoint_iic_subduction_payloads realizes only positive-dimensional "
            f"source->higher-dimensional target relations, got {source_cell.label} -> {target_cell.label}"
        )
    alpha_source_base = cell_sample_parameters(source_cell, point_group_data)
    k_source_base = source_cell.kv.sample_point(alpha_source_base)
    payloads: list[dict[str, Any]] = []
    seen: dict[tuple[tuple[tuple[int, ...], ...], tuple[Any, ...]], int] = {}
    for source_shift in sorted(source_shifts):
        shifted_k_source = [
            k_source_base[idx] + Fraction(int(source_shift[idx]), 1)
            for idx in range(3)
        ]
        solved_source = solve_target_parameters_at_kpoint(shifted_k_source, source_cell.kv)
        if solved_source is None:
            continue
        alpha_source_shifted, reciprocal_shift_source = normalize_periodic_parameters(
            source_cell.kv,
            *solved_source,
        )
        if source_cell.nfree == 1 and not line_cell_contains_parameter(
            source_cell,
            alpha_source_shifted,
            interior=False,
        ):
            continue
        solved_target = solve_target_parameters_at_kpoint(shifted_k_source, target_cell.kv)
        if solved_target is None:
            continue
        alpha_target_shifted, reciprocal_shift_target = normalize_periodic_parameters(
            target_cell.kv,
            *solved_target,
        )
        if target_cell.nfree == 1 and not line_cell_contains_parameter(
            target_cell,
            alpha_target_shifted,
            interior=False,
        ):
            continue
        payload = common_point_branch_payload(
            source_cell,
            target_cell,
            point_group_data,
            k_common=shifted_k_source,
            alpha_source=alpha_source_shifted,
            reciprocal_shift_source=reciprocal_shift_source,
            alpha_target=alpha_target_shifted,
            reciprocal_shift_target=reciprocal_shift_target,
            use_reciprocal_monodromy_phase=any(int(value) != 0 for value in source_shift),
        )
        payload = {
            **payload,
            "alpha_source": alpha_source_shifted,
            "alpha_target": alpha_target_shifted,
            "reciprocal_shift": reciprocal_shift_target,
            "iic_source_shift": [int(value) for value in source_shift],
            "source_reciprocal_shift_raw": [int(value) for value in reciprocal_shift_source],
            "target_reciprocal_shift_raw": [int(value) for value in reciprocal_shift_target],
            "matrix": [list(row) for row in payload["matrix"]],
        }
        payload = normalize_exact_payload_provenance(payload)
        key = (
            tuple(tuple(int(value) for value in row) for row in payload["matrix"]),
            exact_payload_local_realization_key(payload),
        )
        if key in seen:
            merge_exact_payload_provenance(payloads[seen[key]], payload)
            continue
        seen[key] = len(payloads)
        payloads.append(payload)
    if not payloads:
        raise ValueError(
            f"paper II.C source shifts {list(source_shifts)} do not realize any "
            f"nonpoint compatibility payload for {source_cell.label} -> {target_cell.label}"
        )
    return payloads


def point_nonpoint_subduction_payloads(
    source_cell: CellData,
    target_cell: CellData,
    point_group_data: PointGroupData,
    alpha_source: list[Fraction],
    k_source: list[Fraction],
    *,
    source_shifts: Iterable[tuple[int, int, int]],
):
    payloads = []
    seen: dict[tuple[tuple[tuple[int, ...], ...], tuple[Any, ...]], int] = {}
    candidate_infos = []
    if source_cell.nfree != 0:
        raise ValueError(
            f"point_nonpoint_subduction_payloads should only be used for a point source, got {source_cell.label}"
        )
    any_candidate = False
    for source_shift in sorted(source_shifts):
        shifted_k_source = [k_source[idx] + source_shift[idx] for idx in range(3)]
        solved_target = solve_target_parameters_at_kpoint(shifted_k_source, target_cell.kv)
        if solved_target is None:
            # This source-shift family simply does not realize the target affine set.
            continue
        alpha_target_shifted_raw, reciprocal_shift_shifted_raw = solved_target
        alpha_target_shifted, reciprocal_shift_shifted = normalize_periodic_parameters(
            target_cell.kv,
            alpha_target_shifted_raw,
            reciprocal_shift_shifted_raw,
        )
        if target_cell.nfree == 1 and not line_cell_contains_parameter(target_cell, alpha_target_shifted, interior=False):
            # The lifted point lands outside the closed line segment for this exact line copy.
            continue
        branch_candidates = target_branch_candidates(shifted_k_source, source_cell, target_cell)
        if not branch_candidates:
            raise ValueError(
                f"point-nonpoint family with source_shift={list(source_shift)} reaches target cell "
                f"{target_cell.label} geometrically from {source_cell.label}, but no branch candidate was found"
            )
        realized_candidates_for_shift = 0
        candidate_errors: list[str] = []
        for candidate in branch_candidates:
            solved_candidate = solve_target_parameters_at_kpoint(shifted_k_source, candidate.basis.kv)
            if solved_candidate is None:
                raise ValueError(
                    f"failed to lift the common point onto branch for {source_cell.label} -> {target_cell.label}"
                )
            alpha_target_candidate_raw, reciprocal_shift_candidate_raw = solved_candidate
            alpha_target_candidate_norm, reciprocal_shift_candidate_norm = normalize_periodic_parameters(
                candidate.basis.kv,
                alpha_target_candidate_raw,
                reciprocal_shift_candidate_raw,
            )
            alpha_for_subduction = alpha_target_candidate_raw
            reciprocal_shift_for_subduction = reciprocal_shift_candidate_raw
            try:
                if candidate.basis.kv.nfree == 1:
                    # Point-line compatibility is taken at the endpoint as seen
                    # from the selected local line segment.  An equivalent
                    # parameter outside the segment differs by reciprocal
                    # monodromy and would relabel the line irreps incorrectly.
                    raw_to_norm = list(range(len(candidate.basis.irreps)))
                    alpha_for_subduction = alpha_target_candidate_norm
                    reciprocal_shift_for_subduction = reciprocal_shift_candidate_norm
                else:
                    raw_to_norm = irrep_shift_permutation_at_kpoint(
                        candidate.basis,
                        alpha_target_candidate_raw,
                        alpha_target_candidate_norm,
                        point_group_data,
                    )
                basis_to_cell = branch_to_cell_index_permutation(
                    candidate.basis,
                    alpha_target_candidate_norm,
                    reciprocal_shift_candidate_norm,
                    target_cell,
                    alpha_target_shifted,
                    reciprocal_shift_shifted,
                    None,
                    point_group_data,
                )
            except ValueError as exc:
                candidate_errors.append(
                    f"op={symop_signature(candidate.operation)}: {exc}"
                )
                continue
            realized_candidates_for_shift += 1
            candidate_infos.append(
                {
                    "candidate": candidate,
                    "source_shift": list(source_shift),
                    "alpha_target_shifted": alpha_target_shifted,
                    "reciprocal_shift_shifted": reciprocal_shift_shifted,
                    "alpha_target_candidate_raw": alpha_for_subduction,
                    "reciprocal_shift_candidate_raw": reciprocal_shift_for_subduction,
                    "raw_to_norm": raw_to_norm,
                    "basis_to_cell": basis_to_cell,
                }
            )
        if realized_candidates_for_shift == 0:
            raise ValueError(
                f"point-nonpoint family with source_shift={list(source_shift)} reaches target cell "
                f"{target_cell.label}, but no branch candidate yields a valid branch-to-cell irrep permutation; "
                f"errors={candidate_errors[:5]}"
            )
        any_candidate = True
    if not any_candidate:
        raise ValueError(
            f"failed to construct any point-nonpoint branch candidate for the geometrically valid pair "
            f"{source_cell.label} -> {target_cell.label}"
        )
    matrix_errors: list[str] = []
    for info in candidate_infos:
        candidate = info["candidate"]
        try:
            # A reciprocal lift of the target point is just the coordinate
            # realization of the same incidence.  The extra
            # exp(-2*pi*i G.tau) twist belongs only to an explicit
            # paper-II.C source shift, i.e. a real monodromy relation.
            use_monodromy_phase = any(int(value) != 0 for value in info["source_shift"])
            candidate_rows = exact_subduction_matrix_projective(
                source_cell.basis,
                candidate.basis,
                alpha_source,
                info["alpha_target_candidate_raw"],
                point_group_data,
                source_reciprocal_shift=info["source_shift"],
                target_reciprocal_shift=info["reciprocal_shift_candidate_raw"],
                use_reciprocal_monodromy_phase=use_monodromy_phase,
            )
        except ValueError as exc:
            matrix_errors.append(
                f"point-nonpoint compatibility {source_cell.label} -> {target_cell.label} "
                f"via branch {canonical_affine_uid_from_kv(candidate.basis.kv)} "
                f"op={symop_signature(candidate.operation)}: source_shift={info['source_shift']}, "
                f"target_alpha_raw={info['alpha_target_candidate_raw']}, "
                f"target_reciprocal_shift_raw={info['reciprocal_shift_candidate_raw']}: {exc}"
            )
            continue
        candidate_rows = [candidate_rows[idx] for idx in inverse_permutation(info["raw_to_norm"])]
        matrix_in_cell_basis = [candidate_rows[idx] for idx in info["basis_to_cell"]]
        matrix_key = tuple(tuple(int(value) for value in row) for row in matrix_in_cell_basis)
        payload = {
            "source_cell": source_cell.label,
            "target_cell": target_cell.label,
            "source_k_label": source_cell.k_label,
            "target_k_label": target_cell.k_label,
            "alpha_source": alpha_source,
            "alpha_target": info["alpha_target_shifted"],
            "reciprocal_shift": info["reciprocal_shift_shifted"],
            "source_shift": info["source_shift"],
            "target_reciprocal_shift_raw": info["reciprocal_shift_candidate_raw"],
            "source_irreps": [ir.label for ir in source_cell.basis.irreps],
            "target_irreps": [ir.label for ir in target_cell.basis.irreps],
            "target_basis": "shared_branch",
            "matrix": matrix_in_cell_basis,
            "branch_candidate_metadata": {
                "source_shift": [int(value) for value in info["source_shift"]],
                "branch_k_label": target_cell.k_label,
                "branch_alpha_raw": [str(value) for value in info["alpha_target_candidate_raw"]],
                "branch_reciprocal_shift_raw": [int(value) for value in info["reciprocal_shift_candidate_raw"]],
            },
            "equivalent_branch_candidates": [],
            "common_point_branch_pair_metadata": None,
            "equivalent_common_point_branch_pairs": [],
            "equivalent_local_realizations": [],
        }
        payload = normalize_exact_payload_provenance(payload)
        local_realization_key = exact_payload_local_realization_key(payload)
        dedup_key = (matrix_key, local_realization_key)
        if dedup_key in seen:
            # Same paper family + same exact-family matrix: keep one row and merge
            # exact provenance; this is payload dedup, not family deletion.
            existing = payloads[seen[dedup_key]]
            merge_exact_payload_provenance(existing, payload)
            continue
        seen[dedup_key] = len(payloads)
        payloads.append(payload)
    if not payloads and matrix_errors:
        # The caller may still have other exact local realizations for the same
        # paper family.  Returning an empty list here marks this particular
        # source/target cell pair as not carrying a valid projective subduction.
        return []
    return payloads


@lru_cache(maxsize=200000)
def canonical_affine_uid_from_kv(kv: KVecData) -> str:
    constant_vector = rational_constant_vector(kv)
    _, free_matrix = rational_free_parameter_matrix(kv)
    matrix_part = ";".join(
        ",".join(str(value) for value in row)
        for row in free_matrix
    )
    offset_part = ",".join(str(value) for value in constant_vector)
    return f"{offset_part}|{matrix_part}"


@lru_cache(maxsize=200000)
def kvec_from_affine_uid(affine_uid: str) -> KVecData:
    if "|" not in affine_uid:
        raise ValueError(f"malformed affine uid without separator: {affine_uid}")
    offset_part, matrix_part = affine_uid.split("|", 1)
    constant_vector = [parse_fraction(value) for value in offset_part.split(",")]
    if len(constant_vector) != 3:
        raise ValueError(f"affine uid {affine_uid} does not encode a 3-vector offset")
    row_strings = matrix_part.split(";") if matrix_part else []
    if len(row_strings) != 3:
        raise ValueError(f"affine uid {affine_uid} does not encode 3 matrix rows")
    parsed_rows = [
        [parse_fraction(value) for value in row.split(",")] if row else []
        for row in row_strings
    ]
    widths = {len(row) for row in parsed_rows}
    if len(widths) != 1:
        raise ValueError(f"affine uid {affine_uid} has inconsistent row widths")
    nfree = unique_element(widths, context=f"affine uid {affine_uid} free-dimension width")
    free_matrix = [[Fraction(0, 1) for _ in range(3)] for _ in range(3)]
    for row_idx in range(3):
        for col_idx in range(nfree):
            free_matrix[row_idx][col_idx] = parsed_rows[row_idx][col_idx]
    return kvec_from_components(constant_vector, free_matrix)


def affine_uid_rational_sort_key(affine_uid: str) -> tuple[tuple[int, int], ...]:
    kv = kvec_from_affine_uid(affine_uid)
    _, free_matrix = rational_free_parameter_matrix(kv)
    values = rational_constant_vector(kv) + [
        value
        for row in free_matrix
        for value in row
    ]
    return tuple((value.numerator, value.denominator) for value in values)


@lru_cache(maxsize=200000)
def _affine_uid_translation_shift_cached(
    source_affine_uid: str,
    target_affine_uid: str,
) -> tuple[int, int, int]:
    source_kv = kvec_from_affine_uid(source_affine_uid)
    target_kv = kvec_from_affine_uid(target_affine_uid)
    source_free_indices, source_free_matrix = rational_free_parameter_matrix(source_kv)
    target_free_indices, target_free_matrix = rational_free_parameter_matrix(target_kv)
    if source_free_indices != target_free_indices or source_free_matrix != target_free_matrix:
        raise ValueError(
            f"affine copies have different linear parts: "
            f"{source_affine_uid} vs {target_affine_uid}"
        )
    source_offset = rational_constant_vector(source_kv)
    target_offset = rational_constant_vector(target_kv)
    shift: list[int] = []
    for value in [target_offset[idx] - source_offset[idx] for idx in range(3)]:
        if value.denominator != 1:
            raise ValueError(
                f"affine-copy translation is not a reciprocal-lattice vector: "
                f"{source_affine_uid} -> {target_affine_uid}"
            )
        shift.append(int(value))
    return tuple(shift)


def affine_uid_translation_shift(
    source_affine_uid: str,
    target_affine_uid: str,
    *,
    context: str,
) -> tuple[int, int, int]:
    try:
        return _affine_uid_translation_shift_cached(source_affine_uid, target_affine_uid)
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from exc


@lru_cache(maxsize=200000)
def _unique_affine_uid_translation_shift_cached(
    source_affine_uids: tuple[str, ...],
    target_affine_uids: tuple[str, ...],
) -> tuple[int, int, int]:
    if len(source_affine_uids) != len(target_affine_uids):
        raise ValueError(
            f"source/target paper-copy lists have different lengths: "
            f"{source_affine_uids} vs {target_affine_uids}"
        )
    shifts = {
        _affine_uid_translation_shift_cached(str(source), str(target))
        for source, target in zip(source_affine_uids, target_affine_uids)
    }
    return unique_element(sorted(shifts), context="unique paper-copy translation")


def unique_affine_uid_translation_shift(
    source_affine_uids: Sequence[str],
    target_affine_uids: Sequence[str],
    *,
    context: str,
) -> tuple[int, int, int]:
    try:
        return _unique_affine_uid_translation_shift_cached(
            tuple(str(value) for value in source_affine_uids),
            tuple(str(value) for value in target_affine_uids),
        )
    except ValueError as exc:
        raise ValueError(f"{context}: {exc}") from exc


@lru_cache(maxsize=200000)
def _point_kv_from_fractional_coords_cached(coords: tuple[Fraction, ...]) -> KVecData:
    return kvec_from_components(
        [Fraction(value) for value in coords],
        [[Fraction(0, 1) for _ in range(3)] for _ in range(3)],
    )


def point_kv_from_fractional_coords(coords: list[Fraction] | tuple[Fraction, ...]) -> KVecData:
    return _point_kv_from_fractional_coords_cached(tuple(coords))


def _compatibility_family_descriptor(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_left_maximal": meta["paper_left_maximal"],
        "paper_right_maximal": meta["paper_right_maximal"],
        "paper_path_label": meta["paper_path_label"],
        "paper_path_uid": meta["paper_path_uid"],
        "paper_path_dim": meta["paper_path_dim"],
        "paper_path_shared_copy_indices": meta["paper_path_shared_copy_indices"],
        "paper_path_shared_copy_affine_uids": meta["paper_path_shared_copy_affine_uids"],
        "paper_left_endpoint_copy_indices": meta["paper_left_endpoint_copy_indices"],
        "paper_left_endpoint_copy_affine_uids": meta["paper_left_endpoint_copy_affine_uids"],
        "paper_right_endpoint_copy_indices": meta["paper_right_endpoint_copy_indices"],
        "paper_right_endpoint_copy_affine_uids": meta["paper_right_endpoint_copy_affine_uids"],
        "paper_compatibility_relation_set_count": meta["paper_compatibility_relation_set_count"],
        "paper_endpoint_side": meta["paper_endpoint_side"],
        "source_manifold": meta["source_manifold"],
        "target_manifold": meta["target_manifold"],
        "source_cell": meta["source_cell"],
        "target_cell": meta["target_cell"],
        "source_k_label": meta["source_k_label"],
        "target_k_label": meta["target_k_label"],
        "exact_payload_family_key": list(meta["exact_payload_family_key"]),
        "irrep": meta["irrep"],
    }


def _merge_duplicate_row_meta(existing: dict[str, Any], meta: dict[str, Any]) -> None:
    if existing["constraint"] != "compatibility" or meta["constraint"] != "compatibility":
        return
    if (
        "equivalent_compatibility_families" not in existing
        or "paper_left_maximal" not in meta
    ):
        return
    family = _compatibility_family_descriptor(meta)
    families = existing["equivalent_compatibility_families"]
    if family not in families:
        families.append(family)
    merge_exact_payload_provenance(existing, meta)


def normalize_exact_payload_provenance(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    required_keys = (
        "branch_candidate_metadata",
        "equivalent_branch_candidates",
        "common_point_branch_pair_metadata",
        "equivalent_common_point_branch_pairs",
        "equivalent_local_realizations",
    )
    missing = [key for key in required_keys if key not in normalized]
    if missing:
        raise ValueError(
            f"exact payload provenance schema is incomplete; missing keys {missing} in payload {payload}"
        )
    normalized["equivalent_branch_candidates"] = list(normalized["equivalent_branch_candidates"])
    normalized["equivalent_common_point_branch_pairs"] = list(
        normalized["equivalent_common_point_branch_pairs"]
    )
    normalized["equivalent_local_realizations"] = list(normalized["equivalent_local_realizations"])
    return normalized


def _exact_local_realization_descriptor(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_cell": payload["source_cell"],
        "target_cell": payload["target_cell"],
        "source_k_label": payload["source_k_label"],
        "target_k_label": payload["target_k_label"],
        "branch_candidate_metadata": payload["branch_candidate_metadata"],
        "equivalent_branch_candidates": list(payload["equivalent_branch_candidates"]),
        "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
        "equivalent_common_point_branch_pairs": list(payload["equivalent_common_point_branch_pairs"]),
    }


def _append_unique_metadata_entry(entries: list[Any], entry: Any) -> None:
    if entry is None:
        return
    if entry not in entries:
        entries.append(entry)


def merge_exact_payload_provenance(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    _append_unique_metadata_entry(
        existing["equivalent_branch_candidates"],
        incoming["branch_candidate_metadata"],
    )
    for candidate in incoming["equivalent_branch_candidates"]:
        _append_unique_metadata_entry(existing["equivalent_branch_candidates"], candidate)

    _append_unique_metadata_entry(
        existing["equivalent_common_point_branch_pairs"],
        incoming["common_point_branch_pair_metadata"],
    )
    for pair_meta in incoming["equivalent_common_point_branch_pairs"]:
        _append_unique_metadata_entry(existing["equivalent_common_point_branch_pairs"], pair_meta)

    existing_primary = _exact_local_realization_descriptor(existing)
    incoming_locals = [_exact_local_realization_descriptor(incoming)] + list(
        incoming["equivalent_local_realizations"]
    )
    for local_realization in incoming_locals:
        if local_realization == existing_primary:
            continue
        if local_realization not in existing["equivalent_local_realizations"]:
            existing["equivalent_local_realizations"].append(local_realization)


def exact_payload_family_key(payload: dict[str, Any]) -> tuple[Any, ...]:
    if "iic_source_shift" in payload:
        return (
            "iic_source_shift",
            tuple(int(value) for value in payload["iic_source_shift"]),
        )
    branch_meta = payload["branch_candidate_metadata"]
    if branch_meta is not None:
        return (
            "point_nonpoint_source_shift",
            tuple(int(value) for value in branch_meta["source_shift"]),
        )
    return ("direct_subduction",)


def exact_payload_local_realization_key(payload: dict[str, Any]) -> tuple[Any, ...]:
    iic_source_shift = tuple(int(value) for value in payload.get("iic_source_shift", ()))
    branch_meta = payload["branch_candidate_metadata"]
    pair_meta = payload["common_point_branch_pair_metadata"]
    if branch_meta is not None:
        return (
            "point_nonpoint_local_realization",
            str(payload["source_cell"]),
            str(payload["target_cell"]),
            tuple(int(value) for value in branch_meta["source_shift"]),
        )
    if pair_meta is not None:
        return (
            "common_point_local_realization",
            str(payload["source_cell"]),
            str(payload["target_cell"]),
            iic_source_shift,
            stable_metadata_key(pair_meta["source_branch_metadata"]),
            stable_metadata_key(pair_meta["target_branch_metadata"]),
        )
    return (
        "direct_subduction_local_realization",
        str(payload["source_cell"]),
        str(payload["target_cell"]),
    )


def push_unique_row(rows, row_meta, seen_rows, row, meta):
    if all(value == 0 for value in row):
        return
    row = primitive_row(row)
    key = tuple(row)
    key_neg = tuple(-value for value in row)
    existing_idx = None
    if key in seen_rows:
        existing_idx = seen_rows[key]
    elif key_neg in seen_rows:
        existing_idx = seen_rows[key_neg]
    if existing_idx is not None:
        _merge_duplicate_row_meta(row_meta[existing_idx], meta)
        return
    seen_rows[key] = len(rows)
    rows.append(row)
    row_meta.append(meta)


def _cell_projection_irrep_labels_uncached(cell: CellData) -> list[str]:
    if cell.nfree == 0:
        if len(cell.canonical_irrep_label_candidates) != 1:
            raise ValueError(
                f"point cell {cell.label} must have exactly one canonical irrep-label candidate, "
                f"found {len(cell.canonical_irrep_label_candidates)}"
            )
        return list(
            unique_element(
                cell.canonical_irrep_label_candidates,
                context=f"point cell {cell.label} canonical irrep-label candidates",
            )
        )
    if not cell.canonical_irrep_labels:
        raise ValueError(
            f"nonpoint cell {cell.label} is missing canonical_irrep_labels; "
            f"strict exact realization no longer falls back to backend irrep labels"
        )
    return list(cell.canonical_irrep_labels)


@lru_cache(maxsize=200000)
def _cell_projection_irrep_labels_cached(cell: CellData) -> tuple[str, ...]:
    return tuple(_cell_projection_irrep_labels_uncached(cell))


def cell_projection_irrep_labels(cell: CellData) -> list[str]:
    return list(_cell_projection_irrep_labels_cached(cell))


def manifold_representative_irrep_labels(
    manifold: RepresentativeManifoldData,
    representative_cell: CellData,
) -> list[str]:
    if manifold.metadata.get("representative_irrep_label_mode") == "local_branch":
        return [irrep.label for irrep in representative_cell.basis.irreps]
    return list(_cell_projection_irrep_labels_cached(representative_cell))


def serialize_manifold_for_output(manifold: RepresentativeManifoldData, cells: list[CellData]) -> dict[str, Any]:
    representative_cell = cells[manifold.representative_cell_index]
    return {
        "label": manifold.label,
        "base_label": manifold.base_label,
        "nfree": manifold.nfree,
        "k_labels": list(manifold.k_labels),
        "representative_cell": representative_cell.label,
        "representative_k_label": representative_cell.k_label,
        "representative_irreps": list(manifold.canonical_irrep_labels),
        "little_group_global_indices": [idx + 1 for idx in manifold.little_group_global_indices],
        "equivalent_cells": [cells[idx].label for idx in manifold.equivalent_cell_indices],
        "metadata": dict(manifold.metadata),
    }


def build_paper_bandpaths_from_raw(raw: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    SWYCKOFF_MANIFOLDS.require_strict_geometry_payload(
        raw,
        context="paper bandpaths construction payload",
    )
    coarse_group = SWYCKOFF_MANIFOLDS.build_swyckoff_group_dict(raw)
    paper_group = PAPER_BANDPATHS.CORE.SpaceGroupData.from_dict(coarse_group)
    return coarse_group, PAPER_BANDPATHS.run(paper_group)


def _point_lies_in_exact_cell_closure_uncached(point: tuple[Fraction, ...], cell: CellData) -> bool:
    solved = solve_target_parameters_at_kpoint(list(point), cell.kv)
    if solved is None:
        return False
    alpha, _reciprocal_shift = solved
    if cell.nfree == 1 and not line_cell_contains_parameter(cell, alpha, interior=False):
        return False
    return True


@lru_cache(maxsize=200000)
def _point_lies_in_exact_cell_closure_cached(point: tuple[Fraction, ...], cell: CellData) -> bool:
    return _point_lies_in_exact_cell_closure_uncached(point, cell)


def point_lies_in_exact_cell_closure(point: list[Fraction], cell: CellData) -> bool:
    return _point_lies_in_exact_cell_closure_cached(tuple(point), cell)


def source_orbit_labels_containing_point(
    coarse_group: dict[str, Any],
    *,
    source_uid: str,
    point: list[Fraction],
) -> tuple[str, ...]:
    labels: list[str] = []
    for orbit_manifold in coarse_group["orbit_manifolds"]:
        metadata = dict(orbit_manifold.get("metadata", {}))
        if str(metadata.get("uid")) != source_uid:
            continue
        source_kv = kvec_from_bandpaths_manifold(orbit_manifold)
        if solve_target_parameters_at_kpoint(point, source_kv) is not None:
            labels.append(str(orbit_manifold["label"]))
    return tuple(sorted(labels))


def boundary_source_exact_matches(
    coarse_group: dict[str, Any],
    orbit_manifold: dict[str, Any],
    target_kv: KVecData,
    manifolds: list["RepresentativeManifoldData"],
    cells: list[CellData],
    ) -> list[str]:
    metadata = dict(orbit_manifold["metadata"])
    if metadata.get("source") != "representation-domain boundary point of a maximal k-vector line":
        return []
    if "boundary_source_uid" not in metadata:
        return []
    if target_kv.nfree != 0:
        raise ValueError(
            f"boundary representative {orbit_manifold['label']} must be a point, "
            f"but has nfree={target_kv.nfree}"
        )
    source_uid = str(metadata["boundary_source_uid"])
    source_labels = {
        str(label)
        for label in metadata.get("boundary_source_labels", ())
    }
    if "boundary_source_label" in metadata:
        source_labels.add(str(metadata["boundary_source_label"]))
    if not source_labels:
        raise ValueError(
            f"boundary representative {orbit_manifold['label']} is missing boundary source labels"
        )
    point = list(target_kv.constant_vector)
    source_orbit_labels = source_orbit_labels_containing_point(
        coarse_group,
        source_uid=source_uid,
        point=point,
    )
    if not source_orbit_labels:
        raise ValueError(
            f"boundary representative {orbit_manifold['label']} does not lie on any "
            f"source orbit copy of {sorted(source_labels)} (uid={source_uid})"
        )
    source_dimensions = {
        int(kvec_from_bandpaths_manifold(source_orbit).nfree)
        for source_orbit in coarse_group["orbit_manifolds"]
        if str(dict(source_orbit.get("metadata", {})).get("uid")) == source_uid
    }
    source_nfree = unique_element(
        source_dimensions,
        context=f"boundary source dimension for {sorted(source_labels)} (uid={source_uid})",
    )
    source_orbit_label_set = set(source_orbit_labels)
    matches: list[str] = []
    for manifold in manifolds:
        if int(manifold.nfree) != source_nfree:
            continue
        geometry_metadata = dict(manifold.metadata["geometry_metadata"])
        if not (source_labels & set(geometry_metadata["seed_base_labels"])):
            continue
        if not (set(geometry_metadata["seed_orbit_labels"]) & source_orbit_label_set):
            continue
        if any(
            point_lies_in_exact_cell_closure(point, cells[cell_idx])
            for cell_idx in manifold.equivalent_cell_indices
        ):
            matches.append(manifold.label)
    return matches


def build_exact_orbit_copy_mapping(
    coarse_group: dict[str, Any],
    manifolds: list["RepresentativeManifoldData"],
    cells: list[CellData],
) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    exact_by_label = {manifold.label: manifold for manifold in manifolds}
    for orbit_manifold in coarse_group["orbit_manifolds"]:
        if "metadata" not in orbit_manifold:
            raise ValueError(f"coarse orbit manifold is missing metadata: {orbit_manifold}")
        metadata = dict(orbit_manifold["metadata"])
        if "uid" not in metadata:
            raise ValueError(f"coarse orbit manifold is missing uid: {orbit_manifold}")
        if "label" not in orbit_manifold:
            raise ValueError(f"coarse orbit manifold is missing label: {orbit_manifold}")
        if "base_label" not in orbit_manifold:
            raise ValueError(f"coarse orbit manifold is missing base_label: {orbit_manifold}")
        uid = metadata["uid"]
        orbit_label = str(orbit_manifold["label"])
        target_kv = kvec_from_bandpaths_manifold(orbit_manifold)
        orbit_affine_uid = canonical_affine_uid_from_kv(target_kv)
        affine_matches = [
            manifold.label
            for manifold in exact_by_label.values()
            if any(
                same_affine_kset_mod_reciprocal(target_kv, cells[cell_idx].kv)
                for cell_idx in manifold.equivalent_cell_indices
            )
        ]
        if not affine_matches:
            boundary_matches = boundary_source_exact_matches(
                coarse_group,
                orbit_manifold,
                target_kv,
                manifolds,
                cells,
            )
            if boundary_matches:
                mapping[(str(uid), orbit_affine_uid)] = unique_element(
                    boundary_matches,
                    context=f"boundary representative {orbit_label} source-line exact match",
                )
                continue
            raise ValueError(
                f"coarse orbit copy {orbit_label} (uid={uid}) does not map "
                f"onto any exact representative manifold"
            )
        seed_matches = [
            label
            for label in affine_matches
            if orbit_label in exact_by_label[label].metadata["geometry_metadata"]["seed_orbit_labels"]
        ]
        if len(seed_matches) != 1:
            raise ValueError(
                f"coarse orbit copy {orbit_label} (uid={uid}) "
                f"has seed-aware exact matches {seed_matches}; "
                f"affine matches were {affine_matches}"
            )
        mapping[(str(uid), orbit_affine_uid)] = unique_element(
            seed_matches,
            context=f"coarse orbit copy {orbit_label} seed-aware exact match",
        )
    return mapping


def refined_geometry_metadata_for_exact_manifold(
    raw: dict[str, Any],
    coarse_group: dict[str, Any],
    representative_cell: CellData,
    equivalent_cells: list[CellData],
) -> dict[str, Any]:
    raw_entries_by_label = {
        str(entry["label"]): entry
        for entry in raw["k_labels"]
    }
    source_labels = sorted({str(cell.k_label) for cell in equivalent_cells})
    if not source_labels:
        raise ValueError("exact representative manifold has no source k-labels")
    source_geometry_metadata = [
        dict(raw_entries_by_label[label]["geometry_metadata"])
        for label in source_labels
    ]
    derivation_depths = {
        int(raw_entries_by_label[label]["geometry_metadata"]["derivation_depth"])
        for label in source_labels
    }
    matched_orbits = [
        orbit_manifold
        for orbit_manifold in coarse_group["orbit_manifolds"]
        if same_affine_kset_mod_reciprocal(
            representative_cell.kv,
            kvec_from_bandpaths_manifold(orbit_manifold),
        )
    ]
    if not matched_orbits:
        raise ValueError(
            f"exact representative cell {representative_cell.label} does not match any coarse orbit manifold"
        )
    seed_orbit_labels = sorted({str(manifold["label"]) for manifold in matched_orbits})
    seed_base_labels = sorted({str(manifold["base_label"]) for manifold in matched_orbits})
    boundary_source_manifold_labels = sorted(
        {
            str(label)
            for manifold in matched_orbits
            for label in dict(manifold.get("metadata", {})).get("boundary_source_labels", ())
        }
        | {
            str(dict(manifold.get("metadata", {}))["boundary_source_label"])
            for manifold in matched_orbits
            if "boundary_source_label" in dict(manifold.get("metadata", {}))
        }
    )
    return {
        "generic_little_cogroup_indices": [
            int(value) + 1 for value in normalized_global_index_tuple(
                representative_cell.basis.little_group_global_indices
            )
        ],
        "seed_base_labels": seed_base_labels,
        "seed_orbit_labels": seed_orbit_labels,
        "source_seed_base_labels": sorted(
            {
                str(seed_label)
                for metadata in source_geometry_metadata
                for seed_label in metadata.get("seed_base_labels", ())
            }
        ),
        "boundary_source_labels": sorted(
            {
                str(seed_label)
                for metadata in source_geometry_metadata
                for seed_label in metadata.get("boundary_source_labels", ())
            }
        ),
        "boundary_source_manifold_labels": boundary_source_manifold_labels,
        "maximal_line_boundary_seed_labels": sorted(
            {
                str(seed_label)
                for metadata in source_geometry_metadata
                for seed_label in metadata.get("maximal_line_boundary_seed_labels", ())
            }
        ),
        "boundary_point_kinds": sorted(
            {
                str(kind)
                for metadata in source_geometry_metadata
                for kind in metadata.get("boundary_point_kinds", ())
            }
        ),
        "derivation_depth": min(derivation_depths),
        "source_k_labels": source_labels,
    }


def group_cells_by_exact_manifold_identity(cells: list[CellData]) -> list[list[int]]:
    grouped: list[dict[str, Any]] = []
    for cell_idx, cell in enumerate(cells):
        candidate_groups = [
            group
            for group in grouped
            if int(cell.nfree) == group["nfree"]
            and same_affine_kset_mod_reciprocal(cell.kv, group["kv"])
            and normalized_operation_index_tuple(cell.basis.little_group_operation_indices) == group["little_group"]
            and tuple(cell_projection_irrep_labels(cell)) == group["canonical_labels"]
        ]
        if len(candidate_groups) > 1:
            raise ValueError(
                f"local cell {cell.label} matches multiple exact-manifold identity groups"
            )
        matched_group = (
            unique_element(
                candidate_groups,
                context=f"exact-manifold identity group for local cell {cell.label}",
            )
            if candidate_groups
            else None
        )
        if matched_group is None:
            grouped.append(
                {
                    "nfree": int(cell.nfree),
                    "kv": cell.kv,
                    "little_group": normalized_operation_index_tuple(cell.basis.little_group_operation_indices),
                    "canonical_labels": tuple(cell_projection_irrep_labels(cell)),
                    "indices": [cell_idx],
                }
            )
        else:
            matched_group["indices"].append(cell_idx)
    return [list(group["indices"]) for group in grouped]


def paper_maximal_exact_label_map(
    coarse_group: dict[str, Any],
    paper_minimal_graph: dict[str, Any],
    manifolds: list["RepresentativeManifoldData"],
    cells: list[CellData],
) -> dict[str, str]:
    exact_by_label = {manifold.label: manifold for manifold in manifolds}
    orbit_mapping = build_exact_orbit_copy_mapping(coarse_group, manifolds, cells)
    coarse_manifold_by_label = {
        str(manifold["label"]): manifold
        for manifold in coarse_group["manifolds"]
    }
    orbit_manifolds_by_base_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for orbit_manifold in coarse_group["orbit_manifolds"]:
        orbit_manifolds_by_base_label[str(orbit_manifold["base_label"])].append(orbit_manifold)
    mapped: dict[str, str] = {}
    for record in paper_minimal_graph["maximal_manifolds"]:
        coarse_label = str(record["label"])
        if coarse_label not in coarse_manifold_by_label:
            raise ValueError(f"paper maximal manifold {coarse_label} missing from coarse manifold data")
        target_kv = kvec_from_bandpaths_manifold(coarse_manifold_by_label[coarse_label])
        orbit_matches = [
            orbit_manifold
            for orbit_manifold in orbit_manifolds_by_base_label.get(coarse_label, [])
            if same_affine_kset_mod_reciprocal(target_kv, kvec_from_bandpaths_manifold(orbit_manifold))
        ]
        if len(orbit_matches) != 1:
            if not orbit_matches:
                raise ValueError(
                    f"paper maximal manifold {coarse_label} has no canonical orbit matches"
                )
        exact_matches: list[str] = []
        for orbit_match in orbit_matches:
            orbit_uid = str(orbit_match["metadata"]["uid"])
            orbit_affine_uid = canonical_affine_uid_from_kv(
                kvec_from_bandpaths_manifold(orbit_match)
            )
            key = (orbit_uid, orbit_affine_uid)
            if key not in orbit_mapping:
                raise ValueError(
                    f"paper maximal manifold {coarse_label} canonical orbit copy "
                    f"{orbit_match['label']} does not map onto any exact representative manifold"
                )
            exact_matches.append(str(orbit_mapping[key]))
        exact_label = unique_element(
            sorted(set(exact_matches)),
            context=f"paper maximal manifold {coarse_label} exact representative",
        )
        if exact_label not in exact_by_label:
            raise ValueError(
                f"paper maximal manifold {coarse_label} maps to missing exact manifold {exact_label}"
            )
        mapped[coarse_label] = exact_label
    return mapped


def exact_manifold_group_from_raw(raw: dict[str, Any]) -> dict[str, Any]:
    SWYCKOFF_MANIFOLDS.require_strict_geometry_payload(
        raw,
        context="exact manifold construction payload",
    )
    point_group_json = raw["point_group_data"]
    reciprocal_rotations = point_group_json["reciprocal_rotations"]
    magnetic_point_rotations = point_group_json.get("magnetic_point_rotations")
    if magnetic_point_rotations is None:
        point_spin_o3 = point_group_json.get("point_spin_o3", ())
        magnetic_point_rotations = []
        for reciprocal_rotation, spin_o3 in zip(reciprocal_rotations, point_spin_o3):
            if spin_time_reversal_sign(spin_o3) > 0:
                magnetic_point_rotations.append(reciprocal_rotation)
            else:
                magnetic_point_rotations.append([[-int(value) for value in row] for row in reciprocal_rotation])
        if not magnetic_point_rotations:
            magnetic_point_rotations = reciprocal_rotations
    operation_magnetic_k_rotations = point_group_json.get("operation_magnetic_k_rotations")
    if operation_magnetic_k_rotations is None:
        operation_magnetic_k_rotations = []
        for op in raw["primitive_spacegroup_ops"]:
            rotation = tuple(tuple(int(value) for value in row) for row in op["rotation"])
            reciprocal_rotation = None
            for direct_rotation, candidate in zip(point_group_json["direct_rotations"], reciprocal_rotations):
                if tuple(tuple(int(value) for value in row) for row in direct_rotation) == rotation:
                    reciprocal_rotation = candidate
                    break
            if reciprocal_rotation is None:
                raise ValueError(f"missing reciprocal rotation for primitive op rotation {rotation}")
            if spin_time_reversal_sign(op["spin_o3"]) > 0:
                operation_magnetic_k_rotations.append(reciprocal_rotation)
            else:
                operation_magnetic_k_rotations.append([[-int(value) for value in row] for row in reciprocal_rotation])

    manifolds: list[dict[str, Any]] = []
    for entry in raw["k_labels"]:
        basis = entry["basis"]
        if "little_group_global_indices" not in basis:
            raise ValueError(
                f"exact primitive k-manifold entry {entry['label']} is missing little_group_global_indices"
            )
        if "geometry_metadata" not in entry:
            raise ValueError(
                f"exact primitive k-manifold entry {entry['label']} is missing geometry_metadata"
            )
        kv_json = dict(basis["kv"])
        free_indices = [int(index) - 1 for index in kv_json["free_parameter_indices"]]
        manifold_dict = {
            "label": str(entry["label"]),
            "A": [
                [kv_json["free_matrix"][row][col] for col in free_indices]
                for row in range(3)
            ],
            "b": list(kv_json["constant_vector"]),
            "C": [],
            "d": [],
            "little_cogroup_ops": [f"R{int(idx)}" for idx in basis["little_group_global_indices"]],
            "little_group_ops": [],
            "metadata": {
                "uid": str(entry["label"]),
                "source": "exact primitive k-manifold export",
                "raw_kv": kv_json,
                "geometry_metadata": dict(entry["geometry_metadata"]),
            },
        }
        manifolds.append(manifold_dict)

    point_ops = [
        {"name": f"R{idx}", "R": reciprocal_rotation}
        for idx, reciprocal_rotation in enumerate(magnetic_point_rotations, start=1)
    ]
    space_ops = []
    for idx, op in enumerate(raw["primitive_spacegroup_ops"], start=1):
        reciprocal_rotation = operation_magnetic_k_rotations[idx - 1]
        space_ops.append(
            {
                "name": f"g{idx}",
                "R": reciprocal_rotation,
                "t": list(op["translation"]),
            }
        )

    return {
        "number": int(raw["sgnum"]),
        "has_time_reversal": any(
            spin_time_reversal_sign(op["spin_o3"]) < 0
            for op in raw["primitive_spacegroup_ops"]
        ),
        "point_ops": point_ops,
        "space_ops": space_ops,
        "manifolds": manifolds,
        "metadata": {
            "source": "exact primitive k-manifold export",
            "basis": "primitive reciprocal basis",
        },
    }


def primitive_ops_for_paper_copy(
    source_kv: KVecData,
    target_kv: KVecData,
    primitive_ops: tuple[SymOpData, ...],
    point_group_data: PointGroupData,
    *,
    context: str,
) -> list[SymOpData]:
    matches: list[SymOpData] = []
    seen: set[tuple[Any, ...]] = set()
    for op in primitive_ops:
        mapped_kv = apply_symop_to_kvec(op, source_kv, point_group_data)
        if not same_affine_kset_mod_reciprocal(mapped_kv, target_kv):
            continue
        signature = symop_signature(op)
        if signature in seen:
            continue
        seen.add(signature)
        matches.append(op)
    if not matches:
        raise ValueError(
            f"{context} has no primitive full operation mapping "
            f"{canonical_affine_uid_from_kv(source_kv)} -> {canonical_affine_uid_from_kv(target_kv)}"
        )
    matches.sort(key=symop_signature)
    return matches


def build_exact_manifold_group(raw: dict[str, Any]) -> dict[str, Any]:
    primitive_group = exact_manifold_group_from_raw(raw)
    for manifold in primitive_group["manifolds"]:
        metadata = dict(manifold["metadata"])
        if "uid" not in metadata:
            raise ValueError(f"exact primitive manifold {manifold['label']} is missing uid metadata")
        metadata["source"] = "exact primitive k-manifold export"
        manifold["metadata"] = metadata
    primitive_group["metadata"] = {
        "source": "exact primitive k-manifold export",
        "basis": "primitive reciprocal basis",
    }
    return primitive_group


def build_representative_manifolds(
    raw: dict[str, Any],
    cells: list[CellData],
    point_group_data: PointGroupData,
    grouped_cell_indices: list[list[int]] | None = None,
) -> tuple[list[RepresentativeManifoldData], dict[str, Any]]:
    manifold_group = build_exact_manifold_group(raw)
    coarse_group = SWYCKOFF_MANIFOLDS.build_swyckoff_group_dict(raw)
    manifolds: list[RepresentativeManifoldData] = []
    seen_manifold_labels: set[str] = set()
    if grouped_cell_indices is None:
        grouped_cell_indices = group_cells_by_exact_manifold_identity(cells)
    grouped_cell_indices.sort(
        key=lambda indices: (
            unique_element(
                {int(cells[idx].nfree) for idx in indices},
                context=f"exact-manifold grouped cells {indices} dimension",
            ),
            min(cell_sort_key(cells[idx]) for idx in indices),
        )
    )
    for group_indices in grouped_cell_indices:
        equivalent_cell_indices = tuple(sorted(group_indices))
        equivalent_cells = [cells[idx] for idx in equivalent_cell_indices]
        provisional_label = " / ".join(sorted({cell.label for cell in equivalent_cells}))
        representative_cell = unique_representative_cell_for_exact_manifold(
            provisional_label,
            equivalent_cells,
            point_group_data,
        )
        manifold_label = (
            representative_cell.label
            if representative_cell.nfree == 0
            else f"{representative_cell.k_label}#arm{representative_cell.arm_index}"
        )
        if manifold_label in seen_manifold_labels:
            raise ValueError(
                f"exact representative manifold label {manifold_label} is not unique after exact identity merging"
            )
        seen_manifold_labels.add(manifold_label)
        representative_idx = cells.index(representative_cell)
        representative_labels = tuple(cell_projection_irrep_labels(representative_cell))
        canonical_label_sets = {
            tuple(sorted(cell_projection_irrep_labels(cell)))
            for cell in equivalent_cells
        }
        if len(canonical_label_sets) != 1:
            raise ValueError(
                f"representative manifold {manifold_label} mixes incompatible canonical irrep label sets"
            )
        if unique_element(
            canonical_label_sets,
            context=f"representative manifold {manifold_label} canonical irrep label set",
        ) != tuple(sorted(representative_labels)):
            raise ValueError(
                f"representative manifold {manifold_label} representative labels {representative_labels} "
                "do not match the exact-manifold-global label set"
            )
        canonical_labels = representative_labels
        little_group_index_sets = {
            normalized_operation_index_tuple(cell.basis.little_group_operation_indices)
            for cell in equivalent_cells
        }
        if len(little_group_index_sets) != 1:
            raise ValueError(
                f"representative manifold {manifold_label} mixes incompatible little-group operation sets"
            )
        little_group_global_indices = tuple(
            int(value) for value in representative_cell.basis.little_group_global_indices
        )
        geometry_metadata = refined_geometry_metadata_for_exact_manifold(
            raw,
            coarse_group,
            representative_cell,
            equivalent_cells,
        )
        base_label = representative_cell.k_label
        manifolds.append(
            RepresentativeManifoldData(
                label=manifold_label,
                base_label=base_label,
                nfree=int(representative_cell.nfree),
                kv=representative_cell.kv,
                equivalent_cell_indices=tuple(sorted(equivalent_cell_indices)),
                representative_cell_index=representative_idx,
                k_labels=tuple(sorted({cell.k_label for cell in equivalent_cells})),
                little_group_global_indices=little_group_global_indices,
                canonical_irrep_labels=canonical_labels,
                metadata={
                    "uid": manifold_label,
                    "base_label": base_label,
                    "source": "exact representative manifold",
                    "affine_uid": canonical_affine_uid_from_kv(representative_cell.kv),
                    "geometry_metadata": geometry_metadata,
                },
            )
        )
    manifolds.sort(key=lambda manifold: (manifold.nfree, manifold.label))

    return manifolds, manifold_group


def manifold_ordered_irrep_dimensions(
    manifold: RepresentativeManifoldData,
    cells: list[CellData],
) -> list[int]:
    representative_cell = cells[manifold.representative_cell_index]
    local_labels = manifold_representative_irrep_labels(manifold, representative_cell)
    dims_by_label = {
        label: irrep_dimension(representative_cell.basis, irrep)
        for label, irrep in zip(local_labels, representative_cell.basis.irreps)
    }
    return [dims_by_label[label] for label in manifold.canonical_irrep_labels]


def reorder_payload_matrix_to_manifold_basis(
    payload: dict[str, Any],
    source_cell: CellData,
    target_cell: CellData,
    source_manifold: RepresentativeManifoldData,
    target_manifold: RepresentativeManifoldData,
    cells: list[CellData],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
    source_to_rep_transport_op: SymOpData | None = None,
    target_to_rep_transport_op: SymOpData | None = None,
) -> list[list[int]]:
    source_rep_cell = cells[source_manifold.representative_cell_index]
    target_rep_cell = cells[target_manifold.representative_cell_index]
    source_mode = str(source_manifold.metadata.get("representative_irrep_label_mode", ""))
    target_mode = str(target_manifold.metadata.get("representative_irrep_label_mode", ""))
    branch_modes = {"local_branch", "exact_branch", "exact_full_period_branch"}
    source_is_local_branch = source_mode in branch_modes
    target_is_local_branch = target_mode in branch_modes
    if source_is_local_branch or target_is_local_branch or source_to_rep_transport_op is not None or target_to_rep_transport_op is not None:
        def branch_transport_op_for(
            cell: CellData,
            manifold: RepresentativeManifoldData,
            *,
            is_local_branch: bool,
        ) -> SymOpData | None:
            if not is_local_branch:
                return None
            if manifold.metadata.get("representative_irrep_label_mode") == "exact_full_period_branch":
                return None
            op_map = manifold.metadata.get("paper_branch_cell_to_representative_ops", {})
            if cell.label not in op_map:
                return None
            return symop_from_metadata(op_map[cell.label])

        def local_or_exact_permutation(
            representative_cell: CellData,
            cell: CellData,
            manifold: RepresentativeManifoldData,
            *,
            is_local_branch: bool,
            side: str,
        ) -> list[int]:
            if cell.label == representative_cell.label:
                return list(range(len(cell.basis.irreps)))
            fixed_endpoint_op = (
                source_to_rep_transport_op
                if side == "source"
                else target_to_rep_transport_op
            )
            if fixed_endpoint_op is not None:
                fixed_context = (
                    f"paper endpoint witness {side} transport for payload "
                    f"{source_cell.label} -> {target_cell.label}"
                )
                mapped_by_fixed_endpoint = apply_symop_to_kvec(
                    fixed_endpoint_op,
                    cell.kv,
                    point_group_data,
                )
                if same_affine_kset_mod_reciprocal(mapped_by_fixed_endpoint, representative_cell.kv):
                    return cell_transport_permutation_by_fixed_op(
                        representative_cell,
                        cell,
                        fixed_endpoint_op,
                        point_group_data,
                        context=fixed_context,
                        require_representative_line_interval=False,
                    )
                mapped_cell_indices = [
                    int(idx)
                    for idx in manifold.equivalent_cell_indices
                    if same_affine_kset_mod_reciprocal(cells[int(idx)].kv, mapped_by_fixed_endpoint)
                ]
                if mapped_cell_indices:
                    mapped_cell = unique_element(
                        [cells[idx] for idx in mapped_cell_indices],
                        context=f"{fixed_context}: fixed witness mapped exact cell",
                    )
                    fixed_to_mapped = cell_transport_permutation_by_fixed_op(
                        mapped_cell,
                        cell,
                        fixed_endpoint_op,
                        point_group_data,
                        context=f"{fixed_context} to mapped copy {mapped_cell.label}",
                        require_representative_line_interval=False,
                    )
                    mapped_to_representative = exact_manifold_canonical_label_permutation(
                        representative_cell,
                        mapped_cell,
                    )
                    return compose_permutations(fixed_to_mapped, mapped_to_representative)
            branch_transport_op = branch_transport_op_for(
                cell,
                manifold,
                is_local_branch=is_local_branch,
            )
            if branch_transport_op is not None:
                return cell_transport_permutation_by_fixed_op(
                    representative_cell,
                    cell,
                    branch_transport_op,
                    point_group_data,
                    context=(
                        f"paper branch witness {side} transport for payload "
                        f"{source_cell.label} -> {target_cell.label}"
                    ),
                    require_representative_line_interval=False,
                )
            if is_local_branch:
                if manifold.metadata.get("representative_irrep_label_mode") in (
                    "exact_full_period_branch",
                    "exact_branch",
                ):
                    return exact_manifold_canonical_label_permutation(
                        representative_cell,
                        cell,
                        require_same_affine_set=False,
                    )
                raise ValueError(
                    f"paper branch witness {side} transport for payload "
                    f"{source_cell.label} -> {target_cell.label}: local branch cell "
                    f"{cell.label} has no recorded paper-copy witness to representative "
                    f"{representative_cell.label}"
                )
            return exact_manifold_canonical_label_permutation(
                representative_cell,
                cell,
            )

        source_cell_to_rep = local_or_exact_permutation(
            source_rep_cell,
            source_cell,
            source_manifold,
            is_local_branch=source_is_local_branch,
            side="source",
        )
        target_cell_to_rep = local_or_exact_permutation(
            target_rep_cell,
            target_cell,
            target_manifold,
            is_local_branch=target_is_local_branch,
            side="target",
        )
    else:
        source_cell_to_rep, target_cell_to_rep = source_anchored_irrep_naming_permutations_to_manifold_basis(
            source_rep_cell,
            target_rep_cell,
            source_cell,
            target_cell,
        )
    source_rep_to_local = inverse_permutation(source_cell_to_rep)
    # The local compatibility table is already fixed by exact incidence.
    # R-conjugation only renames source/path irreps into representative
    # coordinates before reading the matrix rows and columns.
    target_rep_to_local = inverse_permutation(target_cell_to_rep)

    source_rep_labels = manifold_representative_irrep_labels(source_manifold, source_rep_cell)
    target_rep_labels = manifold_representative_irrep_labels(target_manifold, target_rep_cell)
    if tuple(source_rep_labels) != tuple(source_manifold.canonical_irrep_labels):
        raise ValueError(
            f"representative cell {source_rep_cell.label} does not realize the canonical irrep labels of "
            f"source manifold {source_manifold.label}"
        )
    if tuple(target_rep_labels) != tuple(target_manifold.canonical_irrep_labels):
        raise ValueError(
            f"representative cell {target_rep_cell.label} does not realize the canonical irrep labels of "
            f"target manifold {target_manifold.label}"
        )
    reordered: list[list[int]] = []
    for rep_target_idx, _target_label in enumerate(target_manifold.canonical_irrep_labels):
        local_target_idx = target_rep_to_local[rep_target_idx]
        row: list[int] = []
        for rep_source_idx, _source_label in enumerate(source_manifold.canonical_irrep_labels):
            local_source_idx = source_rep_to_local[rep_source_idx]
            row.append(int(payload["matrix"][local_target_idx][local_source_idx]))
        reordered.append(row)
    return reordered


def build_manifold_pair_subduction_payloads(
    source_manifold: RepresentativeManifoldData,
    target_manifold: RepresentativeManifoldData,
    cells: list[CellData],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
    *,
    source_shift_candidates: Iterable[tuple[int, int, int]] | None = None,
    source_cell_indices: Iterable[int] | None = None,
    target_cell_indices: Iterable[int] | None = None,
    source_to_rep_transport_op_by_target_cell_label: dict[str, SymOpData] | None = None,
    source_to_rep_transport_op_by_source_cell_label: dict[str, SymOpData] | None = None,
    target_to_rep_transport_op_by_target_cell_label: dict[str, SymOpData] | None = None,
) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    seen_payloads: dict[tuple[tuple[tuple[int, ...], ...], tuple[Any, ...]], int] = {}
    expected_family_keys = None
    source_shift_candidates_tuple = (
        tuple(tuple(int(value) for value in shift) for shift in source_shift_candidates)
        if source_shift_candidates is not None
        else None
    )
    if source_shift_candidates_tuple is not None and source_manifold.nfree == 0:
        expected_family_keys = {
            ("point_nonpoint_source_shift", tuple(int(value) for value in shift))
            for shift in source_shift_candidates_tuple
        }
    elif (
        source_shift_candidates_tuple is not None
        and source_manifold.nfree > 0
        and source_shift_candidates_tuple != ((0, 0, 0),)
    ):
        expected_family_keys = {
            ("iic_source_shift", tuple(int(value) for value in shift))
            for shift in source_shift_candidates_tuple
        }

    source_indices = tuple(
        int(index)
        for index in (
            source_cell_indices
            if source_cell_indices is not None
            else source_manifold.equivalent_cell_indices
        )
    )
    target_indices = tuple(
        int(index)
        for index in (
            target_cell_indices
            if target_cell_indices is not None
            else target_manifold.equivalent_cell_indices
        )
    )

    for source_idx in source_indices:
        for target_idx in target_indices:
            source_cell = cells[source_idx]
            target_cell = cells[target_idx]
            if target_cell.nfree < source_cell.nfree:
                # This exact pair has the wrong dimension ordering and cannot realize a
                # paper compatibility table.
                continue

            local_payloads: list[dict[str, Any]] = []
            if source_cell.nfree == 0 and target_cell.nfree > 0:
                if source_shift_candidates is None:
                    raise ValueError(
                        f"point-nonpoint compatibility family for {source_manifold.label} -> {target_manifold.label} "
                        f"requires explicit source_shift_candidates from the paper layer"
                    )
                alpha_source = cell_sample_parameters(source_cell, point_group_data)
                k_source = source_cell.kv.sample_point(alpha_source)
                solved = solve_target_parameters_at_kpoint(k_source, target_cell.kv)
                if solved is None:
                    # This exact source/target pair is geometrically disjoint.
                    continue
                alpha_target_raw, reciprocal_shift_raw = solved
                alpha_target = normalize_periodic_parameters(
                    target_cell.kv,
                    alpha_target_raw,
                    reciprocal_shift_raw,
                )[0]
                if target_cell.nfree == 1 and not line_cell_contains_parameter(target_cell, alpha_target, interior=False):
                    # The common point lies outside the closed line segment of this exact target.
                    continue
                local_payloads = point_nonpoint_subduction_payloads(
                    source_cell,
                    target_cell,
                    point_group_data,
                    alpha_source,
                    k_source,
                    source_shifts=source_shift_candidates_tuple,
                )
            else:
                if target_cell.nfree > source_cell.nfree:
                    if source_shift_candidates_tuple is None:
                        raise ValueError(
                            f"nonpoint compatibility family for {source_manifold.label} -> {target_manifold.label} "
                            f"requires explicit source_shift_candidates from the paper layer; pass ((0, 0, 0),) "
                            "when the ordinary unshifted compatibility relation has been selected"
                        )
                    if (
                        source_shift_candidates_tuple is not None
                        and source_shift_candidates_tuple != ((0, 0, 0),)
                    ):
                        local_payloads = nonpoint_nonpoint_iic_subduction_payloads(
                            source_cell,
                            target_cell,
                            point_group_data,
                            source_shifts=source_shift_candidates_tuple,
                        )
                    else:
                        try:
                            payload = cell_subduction_payload(source_cell, target_cell, point_group_data)
                        except ValueError as exc:
                            raise ValueError(
                                f"failed cell subduction {source_cell.label} (dim={source_cell.nfree}, "
                                f"affine={canonical_affine_uid_from_kv(source_cell.kv)}) -> "
                                f"{target_cell.label} (dim={target_cell.nfree}, "
                                f"affine={canonical_affine_uid_from_kv(target_cell.kv)}): {exc}"
                            ) from exc
                        if payload is not None:
                            local_payloads = [payload]

            for payload in local_payloads:
                matrix = reorder_payload_matrix_to_manifold_basis(
                    payload,
                    source_cell,
                    target_cell,
                    source_manifold,
                    target_manifold,
                    cells,
                    point_group_data,
                    primitive_ops,
                    source_to_rep_transport_op=(
                        source_to_rep_transport_op_by_target_cell_label.get(target_cell.label)
                        if (
                            source_to_rep_transport_op_by_target_cell_label is not None
                            and target_cell.label in source_to_rep_transport_op_by_target_cell_label
                        )
                        else (
                            source_to_rep_transport_op_by_source_cell_label.get(source_cell.label)
                            if (
                                source_to_rep_transport_op_by_source_cell_label is not None
                                and source_cell.label in source_to_rep_transport_op_by_source_cell_label
                            )
                            else None
                        )
                    ),
                    target_to_rep_transport_op=(
                        target_to_rep_transport_op_by_target_cell_label.get(target_cell.label)
                        if (
                            target_to_rep_transport_op_by_target_cell_label is not None
                            and target_cell.label in target_to_rep_transport_op_by_target_cell_label
                        )
                        else None
                    ),
                )
                key = tuple(tuple(int(value) for value in row) for row in matrix)
                local_realization_key = exact_payload_local_realization_key(payload)
                dedup_key = (key, local_realization_key)
                if dedup_key in seen_payloads:
                    # Another exact local realization of the same paper family produced
                    # the same manifold-basis matrix; merge provenance into the retained payload.
                    existing = payloads[seen_payloads[dedup_key]]
                    merge_exact_payload_provenance(existing, payload)
                    continue
                seen_payloads[dedup_key] = len(payloads)
                source_irrep_order = list(source_manifold.canonical_irrep_labels)
                target_irrep_order = list(target_manifold.canonical_irrep_labels)
                payloads.append(
                    {
                        "source_manifold": source_manifold.label,
                        "target_manifold": target_manifold.label,
                        "source_cell": source_cell.label,
                        "target_cell": target_cell.label,
                        "source_k_label": source_cell.k_label,
                        "target_k_label": target_cell.k_label,
                        "source_irreps": source_irrep_order,
                        "target_irreps": target_irrep_order,
                        "branch_candidate_metadata": payload["branch_candidate_metadata"],
                        "equivalent_branch_candidates": list(payload["equivalent_branch_candidates"]),
                        "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
                        "equivalent_common_point_branch_pairs": list(payload["equivalent_common_point_branch_pairs"]),
                        "equivalent_local_realizations": list(payload["equivalent_local_realizations"]),
                        "matrix": matrix,
                        **(
                            {"iic_source_shift": list(payload["iic_source_shift"])}
                            if "iic_source_shift" in payload
                            else {}
                        ),
                    }
                )

    if expected_family_keys is not None and payloads:
        observed_family_keys = {
            exact_payload_family_key(payload)
            for payload in payloads
        }
        if observed_family_keys != expected_family_keys:
            raise ValueError(
                f"point-nonpoint exact manifold pair {source_manifold.label} -> {target_manifold.label} "
                f"realizes compatibility families {sorted(observed_family_keys)} but paper II.C requires "
                f"{sorted(expected_family_keys)}"
            )

    return payloads


def build_selected_minimal_manifold_payloads(
    raw: dict[str, Any],
    manifolds: list[RepresentativeManifoldData],
    cells: list[CellData],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
    paper_minimal_graph: dict[str, Any],
    coarse_group: dict[str, Any],
    paper_exact_maximal_labels: list[str],
    *,
    include_direct_display: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[RepresentativeManifoldData]]:
    manifold_by_label = {manifold.label: manifold for manifold in manifolds}
    k_label_by_label = {
        str(item["label"]): KLabelData.from_json(item)
        for item in raw["k_labels"]
    }
    k_label_geometry_metadata_by_label = {
        str(item["label"]): dict(item.get("geometry_metadata", {}))
        for item in raw["k_labels"]
    }
    augmented_manifolds = list(manifolds)
    orbit_mapping = build_exact_orbit_copy_mapping(coarse_group, manifolds, cells)
    maximal_label_map = paper_maximal_exact_label_map(
        coarse_group,
        paper_minimal_graph,
        manifolds,
        cells,
    )
    maximal_uid_by_label = {
        str(entry["label"]): str(entry["uid"])
        for entry in paper_minimal_graph["maximal_manifolds"]
    }
    orbit_manifolds_by_uid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for orbit_manifold in coarse_group["orbit_manifolds"]:
        orbit_uid = str(orbit_manifold["metadata"]["uid"])
        orbit_manifolds_by_uid[orbit_uid].append(orbit_manifold)
    coarse_manifold_by_label = {
        str(manifold["label"]): manifold
        for manifold in coarse_group["manifolds"]
    }
    paper_group = PAPER_BANDPATHS.CORE.SpaceGroupData.from_dict(coarse_group)
    paper_manifold_by_uid = {
        manifold.uid: manifold
        for manifold in paper_group.manifolds
    }
    paper_orbit_copy_cache: dict[str, list[Any]] = {
        uid: PAPER_BANDPATHS._paper_orbit_copies(paper_group, manifold)
        for uid, manifold in paper_manifold_by_uid.items()
    }
    paper_orbit_copy_witness_cache: dict[str, list[dict[str, Any]]] = {}
    for uid, manifold in paper_manifold_by_uid.items():
        witnesses: list[dict[str, Any]] = []
        seen_raw: list[dict[str, Any]] = []
        for op_name, paper_op in paper_group.point_ops.items():
            transformed = PAPER_BANDPATHS._paper_transform_manifold(manifold, paper_op)
            transformed_raw = PAPER_BANDPATHS.CORE._raw_kv(transformed)
            if any(
                PAPER_BANDPATHS.CORE._same_affine_raw_kv_mod_integer(transformed_raw, existing)
                for existing in seen_raw
            ):
                continue
            seen_raw.append(transformed_raw)
            source_kv = kvec_from_affine_uid(PAPER_BANDPATHS._paper_affine_uid(manifold))
            transformed_kv = kvec_from_affine_uid(PAPER_BANDPATHS._paper_affine_uid(transformed))
            candidate_ops = primitive_ops_for_paper_copy(
                source_kv,
                transformed_kv,
                primitive_ops,
                point_group_data,
                context=f"paper orbit copy witness {uid}:{len(witnesses)} ({op_name})",
            )
            if not candidate_ops:
                raise ValueError(
                    f"paper orbit witness {uid}:{len(witnesses)} ({op_name}) has no primitive candidates"
                )
            witnesses.append(
                {
                    "copy_index": len(witnesses),
                    "paper_point_op_name": str(op_name),
                    "affine_uid": PAPER_BANDPATHS._paper_affine_uid(transformed),
                    "candidate_symops": tuple(candidate_ops),
                    "candidate_symop_metadata": [symop_to_metadata(op) for op in candidate_ops],
                }
            )
        paper_orbit_copy_witness_cache[uid] = witnesses
        if len(witnesses) != len(paper_orbit_copy_cache[uid]):
            raise ValueError(
                f"paper orbit copy cache for {uid} has {len(paper_orbit_copy_cache[uid])} copies "
                f"but witness cache has {len(witnesses)} entries"
            )
    maximal_label_set = set(paper_exact_maximal_labels)
    selected_payloads: list[dict[str, Any]] = []
    display_payloads: list[dict[str, Any]] = []
    synthetic_paper_branch_manifold_cache: dict[tuple[str, str, str], RepresentativeManifoldData] = {}
    exact_label_by_cell_index: dict[int, str] = {}
    for manifold in manifolds:
        for idx in manifold.equivalent_cell_indices:
            if int(idx) in exact_label_by_cell_index:
                raise ValueError(
                    f"cell index {idx} belongs to multiple exact representative manifolds: "
                    f"{exact_label_by_cell_index[int(idx)]} and {manifold.label}"
                )
            exact_label_by_cell_index[int(idx)] = manifold.label
    seen_payload_keys: dict[
        tuple[
            str,
            str,
            str | None,
            str | None,
            str | None,
            str | None,
            str | None,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[Any, ...],
            tuple[tuple[int, ...], ...],
        ],
        int,
    ] = {}
    seen_display_payload_keys: dict[
        tuple[
            str,
            str,
            str | None,
            str | None,
            str | None,
            str | None,
            str | None,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[Any, ...],
            tuple[tuple[int, ...], ...],
        ],
        int,
    ] = {}

    def matrix_key(payload: dict[str, Any]) -> tuple[tuple[int, ...], ...]:
        return tuple(tuple(int(value) for value in row) for row in payload["matrix"])

    def synthetic_paper_branch_manifold(
        base_manifold: RepresentativeManifoldData,
        record: dict[str, Any],
        branch_key: str,
        allowed_cell_indices: list[int],
        *,
        representative_cell_index: int | None = None,
        metadata_extra: dict[str, Any] | None = None,
    ) -> RepresentativeManifoldData:
        incoming_metadata_extra = metadata_extra or {}
        is_full_period_branch = bool(incoming_metadata_extra.get("paper_branch_full_period", False))
        cache_base_label = (
            f"paper_family:{record['uid']}"
            if bool(record.get("paper_family_shared_branch", False))
            else base_manifold.label
        )
        representative_key = (
            str(int(representative_cell_index))
            if representative_cell_index is not None
            else "none"
        )
        cache_key = (cache_base_label, str(record["uid"]), f"{branch_key}|rep={representative_key}")
        incoming_monodromy_shifts = {
            tuple(int(component) for component in shift)
            for shift in (metadata_extra or {}).get("paper_branch_monodromy_reciprocal_shifts", ())
        }
        if cache_key in synthetic_paper_branch_manifold_cache:
            existing = synthetic_paper_branch_manifold_cache[cache_key]
            merged_indices = tuple(
                sorted({*existing.equivalent_cell_indices, *(int(idx) for idx in allowed_cell_indices)})
            )
            parent_labels = set(existing.metadata.get("paper_branch_parent_exact_labels", ()))
            parent_labels.add(str(existing.metadata.get("parent_exact_label", base_manifold.label)))
            parent_labels.add(base_manifold.label)
            existing_ops = dict(existing.metadata.get("paper_branch_cell_to_representative_ops", {}))
            incoming_ops: dict[str, dict[str, Any]] = {}
            for cell_label, op_metadata in incoming_ops.items():
                if cell_label in existing_ops and existing_ops[cell_label] != op_metadata:
                    raise ValueError(
                        f"paper branch {existing.label} cell {cell_label} has inconsistent "
                        "copy-to-representative witness operations"
                    )
                existing_ops[cell_label] = op_metadata
            existing_monodromy_shifts = {
                tuple(int(component) for component in shift)
                for shift in existing.metadata.get("paper_branch_monodromy_reciprocal_shifts", ())
            }
            merged_monodromy_shifts = sorted(existing_monodromy_shifts | incoming_monodromy_shifts)
            if merged_indices == existing.equivalent_cell_indices and parent_labels == set(
                existing.metadata.get("paper_branch_parent_exact_labels", parent_labels)
            ) and existing_ops == dict(
                existing.metadata.get("paper_branch_cell_to_representative_ops", {})
            ) and merged_monodromy_shifts == sorted(existing_monodromy_shifts):
                return existing
            merged = replace(
                existing,
                equivalent_cell_indices=merged_indices,
                k_labels=tuple(sorted({cells[int(idx)].k_label for idx in merged_indices})),
                metadata={
                    **existing.metadata,
                    "paper_branch_parent_exact_labels": sorted(parent_labels),
                    "paper_branch_cell_to_representative_ops": existing_ops,
                    "paper_branch_monodromy_reciprocal_shifts": [
                        [int(component) for component in shift]
                        for shift in merged_monodromy_shifts
                    ],
                },
            )
            synthetic_paper_branch_manifold_cache[cache_key] = merged
            for idx, manifold in enumerate(augmented_manifolds):
                if manifold.label == existing.label:
                    augmented_manifolds[idx] = merged
                    break
            manifold_by_label[merged.label] = merged
            return merged
        if representative_cell_index is None:
            raise ValueError(
                "synthetic paper-path branches require an explicit representative cell "
                "fixed by the paper copy and boundary data"
            )
        representative_idx = int(representative_cell_index)
        if representative_idx not in {int(idx) for idx in allowed_cell_indices}:
            raise ValueError(
                f"paper-path branch representative index {representative_idx} is not in "
                f"allowed cells {allowed_cell_indices}"
            )
        representative_cell = cells[representative_idx]
        # A paper branch selects a subset of an exact manifold, but it does not
        # introduce a new group-theoretic irrep naming scheme.  Once the
        # branch-local representative cell is fixed, the branch irrep
        # coordinates are the exact-manifold canonical labels as realized on
        # that representative cell.  Paper witness operations are still used to
        # identify the branch copy/interval, but not to relabel irreps inside
        # the exact manifold.
        branch_cell_to_representative_ops: dict[str, dict[str, Any]] = {}
        branch_canonical_irrep_labels = (
            tuple(base_manifold.canonical_irrep_labels)
            if is_full_period_branch
            else tuple(cell_projection_irrep_labels(representative_cell))
        )
        representative_irrep_label_mode = (
            "exact_full_period_branch" if is_full_period_branch else "exact_branch"
        )
        synthetic = replace(
            base_manifold,
            label=(
                f"{base_manifold.label}|paper_path={record['uid']}|{branch_key}"
            ),
            equivalent_cell_indices=tuple(sorted(int(idx) for idx in allowed_cell_indices)),
            representative_cell_index=representative_idx,
            k_labels=tuple(sorted({cells[int(idx)].k_label for idx in allowed_cell_indices})),
            little_group_global_indices=tuple(
                int(value) for value in representative_cell.basis.little_group_global_indices
            ),
            canonical_irrep_labels=branch_canonical_irrep_labels,
            metadata={
                **base_manifold.metadata,
                "parent_exact_label": base_manifold.label,
                "paper_path_label": str(record["label"]),
                "paper_path_uid": str(record["uid"]),
                "paper_branch_key": branch_key,
                "paper_path_shared_copy_count": len(record["shared_copy_affine_uids"]),
                "paper_path_monodromy_required": bool(record.get("monodromy_constraint_required", False)),
                "paper_compatibility_relation_set_count": int(record["compatibility_relation_set_count"]),
                "representative_irrep_label_mode": representative_irrep_label_mode,
                **incoming_metadata_extra,
                "paper_branch_cell_to_representative_ops": branch_cell_to_representative_ops,
            },
        )
        synthetic_paper_branch_manifold_cache[cache_key] = synthetic
        augmented_manifolds.append(synthetic)
        manifold_by_label[synthetic.label] = synthetic
        return synthetic

    def paper_record_monodromy_metadata(record: dict[str, Any]) -> dict[str, Any]:
        if not bool(record.get("monodromy_constraint_required", False)):
            return {}
        reciprocal_shift = unique_affine_uid_translation_shift(
            [str(value) for value in record["left_endpoint_copy_affine_uids"]],
            [str(value) for value in record["right_endpoint_copy_affine_uids"]],
            context=f"paper path {record['label']} monodromy endpoint translation",
        )
        return {
            "paper_branch_monodromy_reciprocal_shifts": [
                [int(component) for component in reciprocal_shift]
            ],
            "paper_monodromy_source_endpoint_affine_uids": [
                str(value) for value in record["left_endpoint_copy_affine_uids"]
            ],
            "paper_monodromy_target_endpoint_affine_uids": [
                str(value) for value in record["right_endpoint_copy_affine_uids"]
            ],
        }

    def add_payloads_to(
        payloads: list[dict[str, Any]],
        destination: list[dict[str, Any]],
        seen_keys: dict[
            tuple[
                str,
                str,
                str | None,
                str | None,
                str | None,
                str | None,
                str | None,
                tuple[str, ...],
                tuple[str, ...],
                tuple[str, ...],
                tuple[Any, ...],
                tuple[tuple[int, ...], ...],
            ],
            int,
        ],
    ) -> None:
        for payload in payloads:
            key = (
                str(payload["source_manifold"]),
                str(payload["target_manifold"]),
                str(payload["paper_left_maximal"]),
                str(payload["paper_right_maximal"]),
                str(payload["paper_path_label"]),
                str(payload["paper_path_uid"]),
                str(payload["paper_endpoint_side"]),
                tuple(str(value) for value in payload["paper_path_shared_copy_affine_uids"]),
                tuple(str(value) for value in payload["paper_left_endpoint_copy_affine_uids"]),
                tuple(str(value) for value in payload["paper_right_endpoint_copy_affine_uids"]),
                exact_payload_family_key(payload),
                matrix_key(payload),
            )
            if key in seen_keys:
                # Multiple exact local realizations of the same paper compatibility
                # family are provenance, not additional paper constraints.
                merge_exact_payload_provenance(destination[seen_keys[key]], payload)
                continue
            seen_keys[key] = len(destination)
            destination.append(payload)

    def add_payloads(payloads: list[dict[str, Any]]) -> None:
        add_payloads_to(payloads, selected_payloads, seen_payload_keys)

    def paper_path_family_member_records(record: dict[str, Any]) -> list[dict[str, Any]]:
        members = record.get("family_member_records")
        if members is None:
            return [dict(record)]
        return [dict(member) for member in members]

    def paper_path_effective_member_records(
        record: dict[str, Any],
    ) -> list[dict[str, Any]]:
        family_records = paper_path_family_member_records(record)
        monodromy_records = [
            member
            for member in family_records
            if bool(member.get("monodromy_constraint_required", False))
        ]
        if monodromy_records:
            return [
                {
                    **member,
                    "family_member_records": family_records,
                    "paper_family_branch_key": paper_record_branch_key(
                        member,
                        f"copy={';'.join(str(value) for value in member['shared_copy_affine_uids'])}",
                    ),
                    "paper_family_shared_branch": False,
                }
                for member in monodromy_records
            ]
        # The reduced paper graph is the constraint set. Family members are
        # provenance for records merged by paper II.B and must not be resurrected
        # as extra C rows here.
        return [
            {
                **record,
                "family_member_records": family_records,
                "paper_family_branch_key": None,
                "paper_family_shared_branch": False,
            }
        ]

    def paper_endpoint_has_immediate_boundary_carrier(
        record: dict[str, Any],
        *,
        endpoint_side: str,
        endpoint_dim: int,
    ) -> bool:
        if endpoint_side == "left":
            endpoint_key = "left_endpoint_copy_affine_uids"
        elif endpoint_side == "right":
            endpoint_key = "right_endpoint_copy_affine_uids"
        else:
            raise ValueError(f"unknown paper endpoint side {endpoint_side}")
        endpoint_affines = tuple(str(value) for value in record[endpoint_key])
        for member in paper_path_family_member_records(record):
            if int(member["dim"]) != int(endpoint_dim) + 1:
                continue
            if tuple(str(value) for value in member[endpoint_key]) != endpoint_affines:
                continue
            return True
        return False

    def annotate_paper_payloads(
        payloads: list[dict[str, Any]],
        *,
        left_label: str,
        right_label: str,
        record: dict[str, Any],
        endpoint_side: str,
    ) -> list[dict[str, Any]]:
        annotated: list[dict[str, Any]] = []
        path_witnesses = [
            paper_copy_witness_entry(
                str(record["uid"]),
                int(copy_index),
                str(affine_uid),
                context=f"paper path {record['label']} shared copy",
            )
            for copy_index, affine_uid in zip(
                record["shared_copy_indices"],
                record["shared_copy_affine_uids"],
            )
        ]
        path_orbit_witnesses = paper_orbit_copy_witness_cache[str(record["uid"])]
        left_witnesses = [
            paper_copy_witness_entry(
                maximal_uid_by_label[left_label],
                int(copy_index),
                str(affine_uid),
                context=f"paper left endpoint {left_label}",
            )
            for copy_index, affine_uid in zip(
                record["left_endpoint_copy_indices"],
                record["left_endpoint_copy_affine_uids"],
            )
        ]
        right_witnesses = [
            paper_copy_witness_entry(
                maximal_uid_by_label[right_label],
                int(copy_index),
                str(affine_uid),
                context=f"paper right endpoint {right_label}",
            )
            for copy_index, affine_uid in zip(
                record["right_endpoint_copy_indices"],
                record["right_endpoint_copy_affine_uids"],
            )
        ]
        def solver_orbit_witnesses_for_maximal_label(label: str) -> list[dict[str, Any]]:
            metadata = dict(coarse_manifold_by_label[label]["metadata"])
            if metadata.get("source") == "representation-domain boundary point of a maximal k-vector line" and "boundary_source_uid" in metadata:
                return paper_orbit_copy_witness_cache[str(metadata["boundary_source_uid"])]
            return paper_orbit_copy_witness_cache[maximal_uid_by_label[label]]

        left_orbit_witnesses = solver_orbit_witnesses_for_maximal_label(left_label)
        right_orbit_witnesses = solver_orbit_witnesses_for_maximal_label(right_label)
        left_representation_witnesses = paper_orbit_copy_witness_cache[maximal_uid_by_label[left_label]]
        right_representation_witnesses = paper_orbit_copy_witness_cache[maximal_uid_by_label[right_label]]
        endpoint_label = left_label if endpoint_side == "left" else right_label
        endpoint_exact_label = maximal_label_map[endpoint_label]
        endpoint_dim = int(manifold_by_label[endpoint_exact_label].nfree)
        endpoint_metadata = dict(coarse_manifold_by_label[endpoint_label]["metadata"])
        endpoint_k_label_geometry_metadata = dict(
            k_label_geometry_metadata_by_label.get(endpoint_label, {})
        )
        family_member_records = paper_path_family_member_records(record)
        has_immediate_boundary_carrier = paper_endpoint_has_immediate_boundary_carrier(
            record,
            endpoint_side=endpoint_side,
            endpoint_dim=endpoint_dim,
        )
        for payload in payloads:
            payload_source_manifold = manifold_by_label[str(payload["source_manifold"])]
            default_source_normalization_witness_scope = (
                "boundary_carrier_orbit"
                if endpoint_metadata.get("source") == "representation-domain boundary point of a maximal k-vector line" and int(payload_source_manifold.nfree) > 0
                else "endpoint_copy"
            )
            annotated.append(
                {
                    **payload,
                    "paper_left_maximal": left_label,
                    "paper_right_maximal": right_label,
                    "paper_path_label": str(record["label"]),
                    "paper_path_uid": str(record["uid"]),
                    "paper_path_dim": int(record["dim"]),
                    "paper_path_family_member_records": family_member_records,
                    "paper_path_shared_copy_indices": list(record["shared_copy_indices"]),
                    "paper_path_shared_copy_affine_uids": list(record["shared_copy_affine_uids"]),
                    "paper_path_shared_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in path_witnesses
                    ],
                    "paper_path_orbit_copy_affine_uids": [
                        str(witness["affine_uid"]) for witness in path_orbit_witnesses
                    ],
                    "paper_path_orbit_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in path_orbit_witnesses
                    ],
                    "paper_left_endpoint_copy_indices": list(record["left_endpoint_copy_indices"]),
                    "paper_left_endpoint_copy_affine_uids": list(record["left_endpoint_copy_affine_uids"]),
                    "paper_left_endpoint_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in left_witnesses
                    ],
                    "paper_left_maximal_orbit_copy_affine_uids": [
                        str(witness["affine_uid"]) for witness in left_orbit_witnesses
                    ],
                    "paper_left_maximal_orbit_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in left_orbit_witnesses
                    ],
                    "paper_left_representation_orbit_copy_affine_uids": [
                        str(witness["affine_uid"]) for witness in left_representation_witnesses
                    ],
                    "paper_left_representation_orbit_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in left_representation_witnesses
                    ],
                    "paper_right_endpoint_copy_indices": list(record["right_endpoint_copy_indices"]),
                    "paper_right_endpoint_copy_affine_uids": list(record["right_endpoint_copy_affine_uids"]),
                    "paper_right_endpoint_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in right_witnesses
                    ],
                    "paper_right_maximal_orbit_copy_affine_uids": [
                        str(witness["affine_uid"]) for witness in right_orbit_witnesses
                    ],
                    "paper_right_maximal_orbit_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in right_orbit_witnesses
                    ],
                    "paper_right_representation_orbit_copy_affine_uids": [
                        str(witness["affine_uid"]) for witness in right_representation_witnesses
                    ],
                    "paper_right_representation_orbit_copy_witness_op_candidates": [
                        list(witness["candidate_symop_metadata"]) for witness in right_representation_witnesses
                    ],
                    "paper_compatibility_relation_set_count": int(record["compatibility_relation_set_count"]),
                    "paper_path_monodromy_required": bool(record.get("monodromy_constraint_required", False)),
                    **paper_record_monodromy_metadata(record),
                    "paper_endpoint_side": endpoint_side,
                    "paper_endpoint_boundary_point_kinds": list(
                        endpoint_k_label_geometry_metadata.get("boundary_point_kinds", ())
                    ),
                    "source_normalization_witness_scope": payload.get(
                        "source_normalization_witness_scope",
                        default_source_normalization_witness_scope,
                    ),
                    "paper_endpoint_has_immediate_boundary_carrier": has_immediate_boundary_carrier,
                    "paper_endpoint_boundary_relabeling_required": not has_immediate_boundary_carrier,
                }
            )
        return annotated

    def paper_copy_witness_entry(
        coarse_uid: str,
        copy_index: int,
        affine_uid: str,
        *,
        context: str,
    ) -> dict[str, Any]:
        if coarse_uid not in paper_orbit_copy_witness_cache:
            raise ValueError(f"{context} uid {coarse_uid} is missing from paper orbit-copy witness cache")
        witnesses = paper_orbit_copy_witness_cache[coarse_uid]
        if int(copy_index) < 0 or int(copy_index) >= len(witnesses):
            raise ValueError(
                f"{context} copy index {copy_index} lies outside the paper orbit-copy witness cache "
                f"(size={len(witnesses)})"
            )
        witness = witnesses[int(copy_index)]
        witness_kv = kvec_from_affine_uid(str(witness["affine_uid"]))
        requested_kv = kvec_from_affine_uid(str(affine_uid))
        if not same_affine_kset_mod_reciprocal(witness_kv, requested_kv):
            raise ValueError(
                f"{context} copy index {copy_index} affine uid {affine_uid} is inconsistent with "
                f"witness affine uid {witness['affine_uid']}"
            )
        return witness

    def paper_copy_candidate_witness_ops(
        coarse_uid: str,
        copy_index: int,
        affine_uid: str,
        *,
        context: str,
    ) -> tuple[SymOpData, ...]:
        witness = paper_copy_witness_entry(
            coarse_uid,
            copy_index,
            affine_uid,
            context=context,
        )
        candidates = tuple(witness.get("candidate_symops", ()))
        if not candidates:
            raise ValueError(
                f"{context} copy witness cache for uid={coarse_uid}, copy={copy_index} "
                "is missing candidate full operations"
            )
        return candidates

    def exact_manifold_specs_for_paper_copy(
        coarse_uid: str,
        copy_index: int,
        affine_uid: str,
        *,
        context: str,
    ) -> list[dict[str, Any]]:
        if coarse_uid not in orbit_manifolds_by_uid:
            raise ValueError(f"{context} uid {coarse_uid} is missing from coarse orbit-manifold data")
        target_kv = kvec_from_affine_uid(str(affine_uid))
        if coarse_uid not in paper_orbit_copy_cache:
            raise ValueError(f"{context} uid {coarse_uid} is missing from paper orbit-copy cache")
        paper_copies = paper_orbit_copy_cache[coarse_uid]
        if int(copy_index) < 0 or int(copy_index) >= len(paper_copies):
            raise ValueError(
                f"{context} copy index {copy_index} lies outside the paper orbit-copy cache "
                f"(size={len(paper_copies)})"
            )
        paper_copy = paper_copies[int(copy_index)]
        paper_copy_affine_uid = PAPER_BANDPATHS._paper_affine_uid(paper_copy)
        paper_copy_kv = kvec_from_affine_uid(paper_copy_affine_uid)
        if not same_affine_kset_mod_reciprocal(target_kv, paper_copy_kv):
            raise ValueError(
                f"{context} copy index {copy_index} affine uid {affine_uid} is inconsistent with paper orbit-cache "
                f"affine uid {paper_copy_affine_uid}"
            )
        orbit_matches = [
            orbit_manifold
            for orbit_manifold in orbit_manifolds_by_uid[coarse_uid]
            if same_affine_kset_mod_reciprocal(
                paper_copy_kv,
                kvec_from_bandpaths_manifold(orbit_manifold),
            )
        ]
        if not orbit_matches:
            raise ValueError(
                f"{context} copy index {copy_index} (uid={coarse_uid}) does not identify any coarse orbit manifold "
                f"via paper orbit-cache affine uid {paper_copy_affine_uid}"
            )
        manifold_specs_by_label: dict[str, dict[str, Any]] = {}
        for orbit_manifold in orbit_matches:
            orbit_affine_uid = canonical_affine_uid_from_kv(
                kvec_from_bandpaths_manifold(orbit_manifold)
            )
            key = (coarse_uid, orbit_affine_uid)
            if key not in orbit_mapping:
                raise ValueError(
                    f"{context} copy index {copy_index} coarse orbit {orbit_manifold['label']} "
                    f"(uid={coarse_uid}) does not map onto any exact representative manifold"
                )
            exact_label = str(orbit_mapping[key])
            if exact_label in manifold_specs_by_label:
                manifold_specs_by_label[exact_label]["orbit_labels"].add(str(orbit_manifold["label"]))
            else:
                manifold_specs_by_label[exact_label] = {
                    "exact_label": exact_label,
                    "orbit_labels": {str(orbit_manifold["label"])},
                }
        exact_labels = sorted(manifold_specs_by_label)
        if len(exact_labels) != 1:
            raise ValueError(
                f"{context} copy index {copy_index} (uid={coarse_uid}) maps onto multiple exact representative manifolds: "
                f"{exact_labels}"
            )
        exact_label = unique_element(
            exact_labels,
            context=f"{context} copy index {copy_index} exact representative",
        )
        spec = manifold_specs_by_label[exact_label]
        return [
            {
                "exact_label": exact_label,
                "orbit_labels": sorted(spec["orbit_labels"]),
                "copy_coarse_uid": str(coarse_uid),
                "copy_index": int(copy_index),
                "copy_affine_uid": str(affine_uid),
            }
        ]

    def unique_candidate_symops(
        ops: Iterable[SymOpData],
    ) -> tuple[SymOpData, ...]:
        unique: list[SymOpData] = []
        seen: set[tuple[Any, ...]] = set()
        for op in ops:
            signature = symop_signature(op)
            if signature in seen:
                continue
            seen.add(signature)
            unique.append(op)
        unique.sort(key=lambda op: (0 if is_identity_symop(op) else 1, symop_signature(op)))
        return tuple(unique)

    def paper_path_candidate_witness_ops_for_cell(
        record: dict[str, Any],
        cell: CellData,
        *,
        context: str,
    ) -> tuple[SymOpData, ...]:
        matches: list[SymOpData] = []
        seen_copy_keys: set[tuple[str, int, str]] = set()
        for member in paper_path_family_member_records(record):
            record_uid = str(member["uid"])
            for copy_index, affine_uid in zip(
                member["shared_copy_indices"],
                member["shared_copy_affine_uids"],
            ):
                copy_key = (record_uid, int(copy_index), str(affine_uid))
                if copy_key in seen_copy_keys:
                    continue
                seen_copy_keys.add(copy_key)
                if not same_affine_kset_mod_reciprocal(cell.kv, kvec_from_affine_uid(str(affine_uid))):
                    continue
                matches.extend(
                    paper_copy_candidate_witness_ops(
                        record_uid,
                        int(copy_index),
                        str(affine_uid),
                        context=context,
                    )
                )
        candidates = unique_candidate_symops(matches)
        if not candidates:
            raise ValueError(
                f"{context} must realize at least one shared-copy witness; found none"
            )
        return candidates

    def paper_maximal_orbit_candidate_witness_ops_for_cell(
        maximal_label: str,
        cell: CellData,
        *,
        context: str,
    ) -> tuple[SymOpData, ...]:
        metadata = dict(coarse_manifold_by_label[maximal_label]["metadata"])
        coarse_uid = str(metadata["boundary_source_uid"]) if metadata.get("source") == "representation-domain boundary point of a maximal k-vector line" and "boundary_source_uid" in metadata else maximal_uid_by_label[maximal_label]
        matches: list[SymOpData] = []
        for witness in paper_orbit_copy_witness_cache[coarse_uid]:
            affine_uid = str(witness["affine_uid"])
            if not affine_kset_subset_mod_reciprocal(
                cell.kv,
                kvec_from_affine_uid(affine_uid),
            ):
                continue
            matches.extend(tuple(witness["candidate_symops"]))
        candidates = unique_candidate_symops(matches)
        if not candidates:
            raise ValueError(
                f"{context}: paper maximal {maximal_label} cell {cell.label} has no orbit-copy witnesses"
            )
        return candidates

    def witness_transport_data_from_candidates(
        source_cell: CellData,
        target_cell: CellData,
        source_candidates: Iterable[SymOpData],
        target_candidates: Iterable[SymOpData],
        *,
        context: str,
        require_representative_line_interval: bool,
    ) -> dict[str, Any]:
        valid_transports: list[dict[str, Any]] = []
        transport_errors: list[str] = []
        for source_witness in unique_candidate_symops(source_candidates):
            for target_witness in unique_candidate_symops(target_candidates):
                op_source_to_target = compose_symops(
                    target_witness,
                    inverse_symop(source_witness, point_group_data),
                )
                mapped_source_kv = apply_symop_to_kvec(
                    op_source_to_target,
                    source_cell.kv,
                    point_group_data,
                )
                if not same_affine_kset_mod_reciprocal(mapped_source_kv, target_cell.kv):
                    continue
                try:
                    fixed_permutation = cell_transport_permutation_by_fixed_op(
                        target_cell,
                        source_cell,
                        op_source_to_target,
                        point_group_data,
                        context=context,
                        require_representative_line_interval=require_representative_line_interval,
                    )
                except ValueError as exc:
                    transport_errors.append(
                        f"source={symop_signature(source_witness)}, "
                        f"target={symop_signature(target_witness)}: {exc}"
                    )
                    continue
                valid_transports.append(
                    {
                        "source_witness": source_witness,
                        "target_witness": target_witness,
                        "op": op_source_to_target,
                        "fixed_permutation": tuple(int(value) for value in fixed_permutation),
                    }
                )
        if not valid_transports:
            raise ValueError(
                f"{context}: no valid witness transport from {source_cell.label} to {target_cell.label}; "
                f"candidate_errors={transport_errors[:8]}"
            )
        distinct_permutations = tuple(
            dict.fromkeys(record["fixed_permutation"] for record in valid_transports)
        )
        if len(distinct_permutations) != 1:
            raise ValueError(
                f"{context}: witness transport from {source_cell.label} to {target_cell.label} "
                f"is not uniquely determined on irrep labels; permutations={list(distinct_permutations)}"
            )
        fixed_permutation = list(
            unique_element(
                list(distinct_permutations),
                context=f"{context}: unique witness-induced permutation",
            )
        )
        valid_transports.sort(
            key=lambda record: (
                0 if is_identity_symop(record["op"]) else 1,
                symop_signature(record["op"]),
                symop_signature(record["source_witness"]),
                symop_signature(record["target_witness"]),
            )
        )
        representative_record = valid_transports[0]
        return {
            "representative_op": representative_record["op"],
            "fixed_permutation": fixed_permutation,
            "candidate_ops": tuple(record["op"] for record in valid_transports),
        }

    def same_dimensional_transport_matrix_from_permutation(
        source_cell: CellData,
        target_cell: CellData,
        permutation: list[int] | tuple[int, ...],
    ) -> list[list[int]]:
        matrix = [
            [0 for _ in source_cell.basis.irreps]
            for _ in target_cell.basis.irreps
        ]
        for source_idx, target_idx in enumerate(permutation):
            matrix[int(target_idx)][int(source_idx)] = 1
        return matrix

    def build_boundary_same_dimensional_transport_payloads(
        source_manifold: RepresentativeManifoldData,
        target_manifold: RepresentativeManifoldData,
        source_cell_indices: Iterable[int],
        target_cell_indices: Iterable[int],
        *,
        endpoint_label: str,
        record: dict[str, Any],
        endpoint_side: str,
    ) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        seen_payloads: dict[tuple[tuple[tuple[int, ...], ...], tuple[Any, ...]], int] = {}
        for source_idx in source_cell_indices:
            source_cell = cells[int(source_idx)]
            source_candidates = paper_maximal_orbit_candidate_witness_ops_for_cell(
                endpoint_label,
                source_cell,
                context=(
                    f"paper boundary same-dimensional {endpoint_side} endpoint "
                    f"{endpoint_label} for path {record['label']}"
                ),
            )
            for target_idx in target_cell_indices:
                target_cell = cells[int(target_idx)]
                target_candidates = paper_path_candidate_witness_ops_for_cell(
                    record,
                    target_cell,
                    context=f"paper path {record['label']} cell {target_cell.label}",
                )
                context = (
                    f"paper boundary same-dimensional {endpoint_side} transport "
                    f"{endpoint_label}:{source_cell.label} -> {record['label']}:{target_cell.label}"
                )
                transport_data = witness_transport_data_from_candidates(
                    source_cell,
                    target_cell,
                    source_candidates,
                    target_candidates,
                    context=context,
                    require_representative_line_interval=True,
                )
                op_source_to_target = transport_data["representative_op"]
                matrix_local = same_dimensional_transport_matrix_from_permutation(
                    source_cell,
                    target_cell,
                    transport_data["fixed_permutation"],
                )
                payload = normalize_exact_payload_provenance(
                    {
                        "source_cell": source_cell.label,
                        "target_cell": target_cell.label,
                        "source_k_label": source_cell.k_label,
                        "target_k_label": target_cell.k_label,
                        "source_irreps": [ir.label for ir in source_cell.basis.irreps],
                        "target_irreps": [ir.label for ir in target_cell.basis.irreps],
                        "target_basis": "same_dimensional_boundary_transport",
                        "matrix": matrix_local,
                        "branch_candidate_metadata": None,
                        "equivalent_branch_candidates": [],
                        "common_point_branch_pair_metadata": {
                            "source_branch_metadata": {
                                "branch_k_label": source_cell.k_label,
                                "transport_witness_role": "paper_maximal_boundary_source",
                                "transport_witness_op": symop_to_metadata(op_source_to_target),
                            },
                            "target_branch_metadata": {
                                "branch_k_label": target_cell.k_label,
                                "transport_witness_role": "paper_path_branch",
                                "transport_witness_op": symop_to_metadata(op_source_to_target),
                            },
                        },
                        "equivalent_common_point_branch_pairs": [],
                        "equivalent_local_realizations": [],
                    }
                )
                matrix = reorder_payload_matrix_to_manifold_basis(
                    payload,
                    source_cell,
                    target_cell,
                    source_manifold,
                    target_manifold,
                    cells,
                    point_group_data,
                    primitive_ops,
                )
                key = (
                    tuple(tuple(int(value) for value in row) for row in matrix),
                    exact_payload_local_realization_key(payload),
                )
                if key in seen_payloads:
                    existing = payloads[seen_payloads[key]]
                    merge_exact_payload_provenance(existing, payload)
                    continue
                seen_payloads[key] = len(payloads)
                payloads.append(
                    {
                        "source_manifold": source_manifold.label,
                        "target_manifold": target_manifold.label,
                        "source_cell": source_cell.label,
                        "target_cell": target_cell.label,
                        "source_k_label": source_cell.k_label,
                        "target_k_label": target_cell.k_label,
                        "source_irreps": list(source_manifold.canonical_irrep_labels),
                        "target_irreps": list(target_manifold.canonical_irrep_labels),
                        "source_normalization_witness_scope": "boundary_carrier_orbit",
                        "branch_candidate_metadata": payload["branch_candidate_metadata"],
                        "equivalent_branch_candidates": list(payload["equivalent_branch_candidates"]),
                        "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
                        "equivalent_common_point_branch_pairs": list(payload["equivalent_common_point_branch_pairs"]),
                        "equivalent_local_realizations": list(payload["equivalent_local_realizations"]),
                        "matrix": matrix,
                    }
                )
        if not payloads:
            raise ValueError(
                f"paper boundary same-dimensional {endpoint_side} endpoint {endpoint_label} for path "
                f"{record['label']} did not produce any source->path transport payload"
            )
        return payloads

    def iic_source_shift_candidates(
        target_manifold: RepresentativeManifoldData,
        relation_set_count: int,
        *,
        source_cell_indices: Iterable[int] | None = None,
    ) -> list[tuple[int, int, int]]:
        shifts: list[tuple[int, int, int]] = [(0, 0, 0)]
        if relation_set_count not in (1, 2):
            raise ValueError(
                f"paper II.C expects one or two compatibility-relation sets, got {relation_set_count} "
                f"for exact manifold {target_manifold.label}"
            )
        if relation_set_count == 1:
            return shifts
        target_cell = cells[target_manifold.representative_cell_index]
        star_test_kv = target_cell.kv
        branch_copy_affine_uid = target_manifold.metadata.get("paper_branch_copy_affine_uid")
        if branch_copy_affine_uid is not None:
            star_test_kv = kvec_from_affine_uid(str(branch_copy_affine_uid))
            if not same_affine_kset_mod_reciprocal(target_cell.kv, star_test_kv):
                raise ValueError(
                    f"paper II.C branch copy {branch_copy_affine_uid} is not in the same exact affine family "
                    f"as representative cell {target_cell.label}"
                )
        alpha_base = cell_sample_parameters(target_cell, point_group_data)
        quotient_period_candidates: list[tuple[tuple[int, int, int], tuple[int, ...]]] = []
        source_indices = tuple(int(idx) for idx in source_cell_indices or ())
        for generator in periodic_parameter_generators(target_cell.kv):
            reciprocal_shift = tuple(int(value) for value in generator["reciprocal_shift"])
            if source_indices:
                source_period_flags = {
                    reciprocal_shift_lies_in_kv_period(cells[idx].kv, reciprocal_shift)
                    for idx in source_indices
                }
                if len(source_period_flags) != 1:
                    raise ValueError(
                        f"paper II.C source cells {[cells[idx].label for idx in source_indices]} disagree on "
                        f"whether shift {reciprocal_shift} is an endpoint-period shift"
                    )
            if any(source_period_flags):
                # A path-period that is also an endpoint period only relabels
                # the same endpoint copy.  It is not the second II.C
                # compatibility family between endpoint and path.
                continue
            if not reciprocal_shift_twist_is_little_group_character(
                target_cell.basis,
                list(reciprocal_shift),
                point_group_data,
            ):
                continue
            if same_star_as_shifted_partner_kvec(
                star_test_kv,
                reciprocal_shift,
                point_group_data,
            ):
                continue
            parameter_shift = parameter_shift_for_reciprocal_shift(
                target_cell.kv,
                reciprocal_shift,
                context=f"paper II.C reciprocal shift for {target_manifold.label}",
            )
            alpha_shifted = alpha_base[:]
            for idx, value in enumerate(parameter_shift):
                alpha_shifted[idx] += value
            permutation = irrep_monodromy_shift_permutation_at_kpoint(
                target_cell.basis,
                alpha_shifted,
                alpha_base,
                point_group_data,
            )
            permutation_key = tuple(int(value) for value in permutation)
            # Paper II.C decides that two compatibility-relation sets exist
            # from the geometry of k_t versus K+k_-t.  The induced path-irrep
            # monodromy P_e may be the identity; in that case the second
            # K-shifted compatibility family can still be needed through the
            # endpoint transport, and the matrix rank will remove it if it is
            # redundant.  Therefore identity permutations are valid here.
            quotient_period_candidates.append((reciprocal_shift, permutation_key))
        if not quotient_period_candidates:
            raise ValueError(
                f"paper II.C requires two compatibility-relation sets for {target_manifold.label}, "
                "but no path-period generator simultaneously satisfies the paper star test "
                "and induces a valid projective irrep relabeling"
            )
        # The second II.C family is generated by reciprocal periods of the
        # target manifold that are not already periods of the source manifold.
        # For a plane this quotient can have rank two.  Distinct generators may
        # induce distinct irrep relabelings; both are part of the quotient
        # period action, not an ambiguity to resolve by choosing one.
        shifts.extend(
            sorted({
                tuple(int(value) for value in shift)
                for shift, _permutation in quotient_period_candidates
            })
        )
        return shifts

    def line_cell_boundary_matches_record(
        cell: CellData,
        *,
        left_endpoint_copy_affine_uids: list[str] | tuple[str, ...],
        right_endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> bool:
        descriptor = line_record_direct_branch_interval_descriptor(
            cell,
            left_endpoint_copy_affine_uids=left_endpoint_copy_affine_uids,
            right_endpoint_copy_affine_uids=right_endpoint_copy_affine_uids,
        )
        if descriptor is None:
            return False
        start, end = descriptor
        period = line_period_scalar(cell.kv)
        raw_length = end - start
        length = mod_period_scalar(raw_length, period)
        if length == 0 and raw_length == 0:
            raise ValueError(
                f"paper path endpoints determine a zero-length interval on line cell {cell.label}"
            )
        if cell.interval_start is None or cell.interval_end is None:
            raise ValueError(f"line cell {cell.label} is missing interval metadata")
        return line_cell_intersects_copy_interval(
            cell,
            cell.kv,
            (start, end),
            period,
        )

    def line_endpoint_parameters_on_cell(
        cell: CellData,
        endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> list[Fraction]:
        if cell.nfree != 1:
            raise ValueError(
                f"line endpoint parameters require a one-dimensional cell, got {cell.label}"
            )
        affine_period = line_period_scalar(cell.kv)
        parameters: list[Fraction] = []
        for uid in endpoint_copy_affine_uids:
            endpoint_kv = kvec_from_affine_uid(str(uid))
            parameters.extend(
                norm
                for _raw, norm in line_endpoint_parameter_lifts_for_endpoint(
                    cell.kv,
                    affine_period,
                    endpoint_kv,
                )
            )
        return sorted(set(parameters))

    @lru_cache(maxsize=200000)
    def _line_endpoint_parameter_lifts_for_endpoint_cached(
        line_kv: KVecData,
        period: Fraction,
        endpoint_kv: KVecData,
    ) -> tuple[tuple[Fraction, Fraction], ...]:
        if line_kv.nfree != 1:
            raise ValueError("line endpoint parameter lifts require a one-dimensional k-vector")
        _free_indices, free_matrix = rational_free_parameter_matrix(line_kv)
        direction = [free_matrix[row][0] for row in range(3)]
        line_constant = rational_constant_vector(line_kv)
        endpoint_constant = rational_constant_vector(endpoint_kv)
        candidate_raws: set[Fraction] | None = None
        for row in kvec_annihilator_rows(endpoint_kv):
            slope = sum(Fraction(row[idx], 1) * direction[idx] for idx in range(3))
            offset = sum(
                Fraction(row[idx], 1) * (line_constant[idx] - endpoint_constant[idx])
                for idx in range(3)
            )
            if slope == 0:
                if offset.denominator != 1:
                    return []
                continue
            winding = slope * period
            if winding.denominator != 1:
                raise ValueError(
                    f"line period {period} is inconsistent with endpoint congruence slope {slope}"
                )
            count = abs(winding.numerator)
            generated = {
                period * (Fraction(m, 1) - offset) / winding
                for m in range(count)
            }
            if candidate_raws is None:
                candidate_raws = generated
            else:
                candidate_raws = {
                    raw
                    for raw in candidate_raws
                    if any(mod_period_scalar(raw - other, period) == 0 for other in generated)
                }
        if candidate_raws is None:
            return []
        free_idx = only_free_parameter_index(line_kv)
        lifts: set[tuple[Fraction, Fraction]] = set()
        for raw in candidate_raws:
            alpha = [Fraction(0, 1) for _ in range(3)]
            alpha[free_idx] = raw
            if solve_target_parameters_at_kpoint(line_kv.sample_point(alpha), endpoint_kv) is None:
                continue
            lifts.add((raw, mod_period_scalar(raw, period)))
        return tuple(sorted(lifts))

    def line_endpoint_parameter_lifts_for_endpoint(
        line_kv: KVecData,
        period: Fraction,
        endpoint_kv: KVecData,
    ) -> list[tuple[Fraction, Fraction]]:
        return list(_line_endpoint_parameter_lifts_for_endpoint_cached(line_kv, period, endpoint_kv))

    def line_endpoint_parameters_on_kv(
        kv: KVecData,
        period: Fraction,
        endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> list[Fraction]:
        if kv.nfree != 1:
            raise ValueError("line endpoint parameters require a one-dimensional k-vector")
        parameters: list[Fraction] = []
        for uid in endpoint_copy_affine_uids:
            endpoint_kv = kvec_from_affine_uid(str(uid))
            parameters.extend(
                norm
                for _raw, norm in line_endpoint_parameter_lifts_for_endpoint(
                    kv,
                    period,
                    endpoint_kv,
                )
            )
        return sorted(set(parameters))

    def line_endpoint_parameter_lifts_on_cell(
        cell: CellData,
        endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> list[tuple[Fraction, Fraction]]:
        if cell.nfree != 1:
            raise ValueError(
                f"line endpoint parameter lifts require a one-dimensional cell, got {cell.label}"
            )
        affine_period = line_period_scalar(cell.kv)
        lifts: list[tuple[Fraction, Fraction]] = []
        for uid in endpoint_copy_affine_uids:
            endpoint_kv = kvec_from_affine_uid(str(uid))
            lifts.extend(
                line_endpoint_parameter_lifts_for_endpoint(
                    cell.kv,
                    affine_period,
                    endpoint_kv,
                )
            )
        return sorted(set(lifts))

    def line_endpoint_parameter_lifts_on_kv(
        kv: KVecData,
        period: Fraction,
        endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> list[tuple[Fraction, Fraction]]:
        if kv.nfree != 1:
            raise ValueError("line endpoint parameter lifts require a one-dimensional k-vector")
        lifts: list[tuple[Fraction, Fraction]] = []
        for uid in endpoint_copy_affine_uids:
            endpoint_kv = kvec_from_affine_uid(str(uid))
            lifts.extend(
                line_endpoint_parameter_lifts_for_endpoint(
                    kv,
                    period,
                    endpoint_kv,
                )
            )
        return sorted(set(lifts))

    def line_record_direct_branch_interval_descriptor_on_kv(
        kv: KVecData,
        period: Fraction,
        *,
        left_endpoint_copy_affine_uids: list[str] | tuple[str, ...],
        right_endpoint_copy_affine_uids: list[str] | tuple[str, ...],
        context: str,
    ) -> tuple[tuple[Fraction, Fraction], ...]:
        if kv.nfree != 1:
            raise ValueError(f"{context} expects a one-dimensional k-vector")
        left_parameters = line_endpoint_parameters_on_kv(
            kv,
            period,
            left_endpoint_copy_affine_uids,
        )
        right_parameters = line_endpoint_parameters_on_kv(
            kv,
            period,
            right_endpoint_copy_affine_uids,
        )
        if not left_parameters or not right_parameters:
            return ()
        candidates: list[tuple[Fraction, Fraction, Fraction]] = []
        for left in left_parameters:
            for right in right_parameters:
                length = mod_period_scalar(right - left, period)
                if length != 0:
                    candidates.append((length, left, right))
        if not candidates:
            left_lifts = line_endpoint_parameter_lifts_on_kv(
                kv,
                period,
                left_endpoint_copy_affine_uids,
            )
            right_lifts = line_endpoint_parameter_lifts_on_kv(
                kv,
                period,
                right_endpoint_copy_affine_uids,
            )
            full_period_candidates = {
                (Fraction(0, 1), period)
                for left_raw, left_norm in left_lifts
                for right_raw, right_norm in right_lifts
                if mod_period_scalar(right_norm - left_norm, period) == 0
                if right_raw != left_raw
                if mod_period_scalar(right_raw - left_raw, period) == 0
            }
            if full_period_candidates:
                return tuple(sorted(full_period_candidates))
            return ()
        min_length = min(length for length, _left, _right in candidates)
        direct = sorted(
            {
                (left, right)
                for length, left, right in candidates
                if length == min_length
            }
        )
        return tuple(direct)

    def open_periodic_interval_segments(
        start: Fraction,
        end: Fraction,
        period: Fraction,
    ) -> list[tuple[Fraction, Fraction]]:
        start = mod_period_scalar(start, period)
        end = mod_period_scalar(end, period)
        if start == end:
            return [(Fraction(0, 1), period)]
        if start < end:
            return [(start, end)]
        segments = [(start, period)]
        if end != 0:
            segments.append((Fraction(0, 1), end))
        return segments

    def open_periodic_interval_intersects(
        left_start: Fraction,
        left_end: Fraction,
        right_start: Fraction,
        right_end: Fraction,
        period: Fraction,
    ) -> bool:
        for left_a, left_b in open_periodic_interval_segments(left_start, left_end, period):
            for right_a, right_b in open_periodic_interval_segments(right_start, right_end, period):
                if max(left_a, right_a) < min(left_b, right_b):
                    return True
        return False

    def line_record_direct_branch_interval_descriptor(
        cell: CellData,
        *,
        left_endpoint_copy_affine_uids: list[str] | tuple[str, ...],
        right_endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> tuple[Fraction, Fraction] | None:
        if cell.nfree != 1:
            raise ValueError(
                f"line_record_direct_branch_interval_descriptor expects a one-dimensional cell, got {cell.label}"
            )
        period = line_period_scalar(cell.kv)
        left_parameters = line_endpoint_parameters_on_cell(
            cell,
            left_endpoint_copy_affine_uids,
        )
        right_parameters = line_endpoint_parameters_on_cell(
            cell,
            right_endpoint_copy_affine_uids,
        )
        if not left_parameters or not right_parameters:
            return None
        candidates: list[tuple[Fraction, Fraction, Fraction]] = []
        for left in left_parameters:
            for right in right_parameters:
                length = mod_period_scalar(right - left, period)
                if length != 0:
                    candidates.append((length, left, right))
        if not candidates:
            left_lifts = line_endpoint_parameter_lifts_on_cell(
                cell,
                left_endpoint_copy_affine_uids,
            )
            right_lifts = line_endpoint_parameter_lifts_on_cell(
                cell,
                right_endpoint_copy_affine_uids,
            )
            full_period_candidates = {
                (Fraction(0, 1), period)
                for left_raw, left_norm in left_lifts
                for right_raw, right_norm in right_lifts
                if mod_period_scalar(right_norm - left_norm, period) == 0
                if right_raw != left_raw
                if mod_period_scalar(right_raw - left_raw, period) == 0
            }
            if full_period_candidates:
                return unique_element(
                    sorted(full_period_candidates),
                    context=f"paper path full-period interval on {cell.label}",
                )
            return None
        min_length = min(length for length, _left, _right in candidates)
        direct = sorted(
            {
                (left, right)
                for length, left, right in candidates
                if length == min_length
            }
        )
        if len(direct) != 1:
            if cell.interval_start is not None and cell.interval_end is not None:
                matching_direct = [
                    interval
                    for interval in direct
                    if line_cell_intersects_copy_interval(
                        cell,
                        cell.kv,
                        interval,
                        period,
                    )
                ]
                if len(matching_direct) == 1:
                    return unique_element(
                        matching_direct,
                        context=f"paper path direct interval intersecting exact local segment {cell.label}",
                    )
                if not matching_direct:
                    return None
            raise ValueError(
                f"paper path endpoints determine multiple shortest direct intervals on line cell {cell.label}: "
                f"{direct}"
            )
        return unique_element(
            direct,
            context=f"paper path shortest direct interval on {cell.label}",
        )

    def line_cell_intervals_on_copy_parameter(
        cell: CellData,
        copy_kv: KVecData,
        period: Fraction,
    ) -> list[tuple[Fraction, Fraction]]:
        if cell.nfree != 1 or copy_kv.nfree != 1:
            raise ValueError(
                f"line-cell copy interval requires one-dimensional cell/copy, got {cell.label}"
            )
        if cell.interval_start is None or cell.interval_end is None:
            raise ValueError(f"line cell {cell.label} is missing interval metadata")
        copy_free_idx = only_free_parameter_index(copy_kv)
        cell_free_idx = only_free_parameter_index(cell.kv)
        intervals: list[tuple[Fraction, Fraction]] = []

        def raw_copy_parameter(value: Fraction) -> Fraction:
            alpha_cell = [Fraction(0, 1) for _ in range(3)]
            alpha_cell[cell_free_idx] = value
            point = cell.kv.sample_point(alpha_cell)
            solved = solve_target_parameters_at_kpoint(point, copy_kv)
            if solved is None:
                raise ValueError(
                    f"line cell {cell.label} endpoint {value} does not lie on copy "
                    f"{canonical_affine_uid_from_kv(copy_kv)}"
                )
            alpha_copy_raw, _reciprocal_shift_copy = solved
            return alpha_copy_raw[copy_free_idx]

        for local_start, local_end in open_periodic_interval_segments(
            cell.interval_start,
            cell.interval_end,
            cell.period,
        ):
            start_raw = raw_copy_parameter(local_start)
            end_raw = raw_copy_parameter(local_end)
            if end_raw >= start_raw:
                intervals.append(
                    (
                        mod_period_scalar(start_raw, period),
                        mod_period_scalar(end_raw, period),
                    )
                )
            else:
                intervals.append(
                    (
                        mod_period_scalar(end_raw, period),
                        mod_period_scalar(start_raw, period),
                    )
                )
        return intervals

    def line_cell_intersects_copy_interval(
        cell: CellData,
        copy_kv: KVecData,
        selected_descriptor: tuple[Fraction, Fraction],
        period: Fraction,
    ) -> bool:
        start, end = selected_descriptor
        return any(
            open_periodic_interval_intersects(
                cell_start,
                cell_end,
                start,
                end,
                period,
            )
            for cell_start, cell_end in line_cell_intervals_on_copy_parameter(cell, copy_kv, period)
        )

    def unique_physical_local_cell_indices(
        indices: list[int],
        *,
        context: str,
        target_exact_label: str,
    ) -> list[int]:
        return [
            physical_local_cell_chart_representative(
                group,
                context=context,
                target_exact_label=target_exact_label,
            )
            for group in physical_local_cell_geometry_groups([int(idx) for idx in indices])
        ]

    def physical_local_cell_geometry_groups(indices: list[int]) -> list[list[int]]:
        groups: list[list[int]] = []
        for idx in indices:
            for group in groups:
                if same_exact_local_cell_geometry(cells[int(idx)], cells[int(group[0])]):
                    group.append(int(idx))
                    break
            else:
                groups.append([int(idx)])
        return groups

    def physical_local_cell_chart_representative(
        indices: list[int],
        *,
        context: str,
        target_exact_label: str,
    ) -> int:
        groups = physical_local_cell_geometry_groups([int(idx) for idx in indices])
        if len(groups) != 1:
            raise ValueError(
                f"{context} does not identify one physical local-cell geometry: "
                f"{[[cells[int(idx)].label for idx in group] for group in groups]}"
            )
        group = unique_element(groups, context=f"{context} physical local-cell quotient class")
        same_exact_chart = [
            int(idx)
            for idx in group
            if exact_label_by_cell_index[int(idx)] == str(target_exact_label)
        ]
        if len(same_exact_chart) > 1:
            canonical_same_exact_chart = [
                int(idx)
                for idx in same_exact_chart
                if cells[int(idx)].is_canonical
            ]
            if len(canonical_same_exact_chart) == 1:
                same_exact_chart = canonical_same_exact_chart
        if len(same_exact_chart) > 1:
            # At this point the candidates are in one exact family and one
            # physical local-cell geometry class.  Multiple entries are only
            # duplicate storage charts for the same Eq. (2) affine set and the
            # same little-group operation set, not extra paper paths. Character
            # comparison later aligns Seitz-section choices, so this choice is a
            # storage quotient, not a compatibility constraint.
            reference_idx = int(same_exact_chart[0])
            reference_labels = tuple(cell_projection_irrep_labels(cells[reference_idx]))
            for idx in same_exact_chart:
                if not same_exact_local_cell_geometry(cells[int(idx)], cells[reference_idx]):
                    raise ValueError(
                        f"{context} physical local-cell quotient mixed distinct geometries inside "
                        f"exact family {target_exact_label}: "
                        f"{cells[int(idx)].label} vs {cells[reference_idx].label}"
                    )
                if tuple(cell_projection_irrep_labels(cells[int(idx)])) != reference_labels:
                    raise ValueError(
                        f"{context} physical local-cell quotient mixed irrep-label orders inside "
                        f"exact family {target_exact_label}: "
                        f"{cells[int(idx)].label} vs {cells[reference_idx].label}"
                    )
            same_exact_chart = [
                min(
                    same_exact_chart,
                    key=lambda idx: cell_sort_key(cells[int(idx)]),
                )
            ]
        if len(same_exact_chart) != 1:
            raise ValueError(
                f"{context} physical local-cell quotient class must contain exactly one chart "
                "from the selected exact representative family; "
                f"exact family is {target_exact_label}, "
                f"candidates are {[cells[int(idx)].label for idx in group]}, "
                f"matching candidates are {[cells[int(idx)].label for idx in same_exact_chart]}"
            )
        return unique_element(
            same_exact_chart,
            context=f"{context} exact-family local chart",
        )

    def representative_line_cell_for_interval(
        record_label: str,
        exact_label: str,
        copy_kv: KVecData,
        selected_cell_indices: list[int],
        selected_descriptor: tuple[Fraction, Fraction],
        period: Fraction,
    ) -> tuple[int, list[int]]:
        start, end = selected_descriptor
        raw_length = end - start
        length = mod_period_scalar(raw_length, period)
        if length == 0 and raw_length != 0:
            length = period
        if length == 0:
            raise ValueError(
                f"paper path {record_label} exact line manifold {exact_label} has zero interval {selected_descriptor}"
            )
        selected_little_groups = {
            normalized_operation_index_tuple(cells[int(idx)].basis.little_group_operation_indices)
            for idx in selected_cell_indices
        }
        expected_little_group = unique_element(
            selected_little_groups,
            context=f"paper path {record_label} selected interval line unitary little group",
        )
        free_idx = only_free_parameter_index(copy_kv)

        def copy_interval_contains_parameter(parameter: Fraction, *, interior: bool) -> bool:
            t = mod_period_scalar(parameter, period)
            if start == end:
                return True
            if start < end:
                if not interior:
                    return start <= t <= end
                return start < t < end
            if not interior:
                return t >= start or t <= end
            return t > start or t < end

        def try_point_as_representative(point: list[Fraction]) -> tuple[int, list[int]] | None:
            stabilizer = unitary_stabilizer_operation_indices_at_fractional_kpoint(
                point,
                point_group_data,
            )
            if normalized_operation_index_tuple(stabilizer) != expected_little_group:
                return None
            containing: list[int] = []
            for idx in selected_cell_indices:
                cell = cells[int(idx)]
                solved = solve_target_parameters_at_kpoint(point, cell.kv)
                if solved is None:
                    continue
                alpha_cell, _reciprocal_shift_cell = normalize_periodic_parameters(
                    cell.kv,
                    solved[0],
                    solved[1],
                )
                if line_cell_contains_parameter(cell, alpha_cell, interior=True):
                    containing.append(int(idx))
            distinct: list[int] = []
            for idx in containing:
                if any(same_exact_local_cell_geometry(cells[idx], cells[existing]) for existing in distinct):
                    continue
                distinct.append(idx)
            if len(distinct) != 1:
                return None
            representative_idx = physical_local_cell_chart_representative(
                containing,
                context=(
                    f"paper path {record_label} interval generic point {point} "
                    "unique physical local-segment geometry"
                ),
                target_exact_label=exact_label,
            )
            return representative_idx, sorted(containing)

        # Fast path: selected local line cells already carry an interior generic
        # sample point. Reusing those avoids a global rational sweep when the
        # chosen paper interval is already realized by one of the exact local
        # cells on that branch.
        for idx in selected_cell_indices:
            cell = cells[int(idx)]
            alpha_cell = cell_sample_parameters(cell, point_group_data)
            point = cell.kv.sample_point(alpha_cell)
            solved_copy = solve_target_parameters_at_kpoint(point, copy_kv)
            if solved_copy is None:
                continue
            alpha_copy, _reciprocal_shift_copy = normalize_periodic_parameters(
                copy_kv,
                solved_copy[0],
                solved_copy[1],
            )
            if not copy_interval_contains_parameter(alpha_copy[free_idx], interior=True):
                continue
            representative = try_point_as_representative(point)
            if representative is not None:
                return unique_element(
                    [representative],
                    context=f"paper path {record_label} interval local segment realization",
                )

        denominator = 2
        diagnostic_rejections: list[dict[str, Any]] = []
        while True:
            for numerator in range(1, denominator):
                alpha_copy = [Fraction(0, 1) for _ in range(3)]
                alpha_copy[free_idx] = mod_period_scalar(
                    start + length * Fraction(numerator, denominator),
                    period,
                )
                point = copy_kv.sample_point(alpha_copy)
                representative = try_point_as_representative(point)
                if representative is None:
                    stabilizer = unitary_stabilizer_operation_indices_at_fractional_kpoint(
                        point,
                        point_group_data,
                    )
                    containing: list[int] = []
                    for idx in selected_cell_indices:
                        cell = cells[int(idx)]
                        solved = solve_target_parameters_at_kpoint(point, cell.kv)
                        if solved is None:
                            continue
                        alpha_cell, _reciprocal_shift_cell = normalize_periodic_parameters(
                            cell.kv,
                            solved[0],
                            solved[1],
                        )
                        if line_cell_contains_parameter(cell, alpha_cell, interior=True):
                            containing.append(int(idx))
                    distinct: list[int] = []
                    for idx in containing:
                        if any(same_exact_local_cell_geometry(cells[idx], cells[existing]) for existing in distinct):
                            continue
                        distinct.append(idx)
                    if len(diagnostic_rejections) < 12:
                        diagnostic_rejections.append(
                            {
                                "denominator": denominator,
                                "numerator": numerator,
                                "alpha": [str(value) for value in alpha_copy],
                                "stabilizer": list(stabilizer),
                                "containing": [cells[idx].label for idx in containing],
                                "distinct": [cells[idx].label for idx in distinct],
                            }
                        )
                    continue
                return unique_element(
                    [representative],
                    context=f"paper path {record_label} interval local segment realization",
                )
            denominator += 1

    def paper_branch_representative_cell_index(
        record: dict[str, Any],
        allowed_cell_indices: list[int],
        selected_affine_uid: str,
    ) -> int:
        selected_affine_uid = unique_element(
            [str(selected_affine_uid)],
            context=f"paper path {record['label']} selected shared copy affine uid",
        )
        selected_kv = kvec_from_affine_uid(str(selected_affine_uid))
        selected = [
            int(idx)
            for idx in allowed_cell_indices
            if same_affine_kset_mod_reciprocal(cells[int(idx)].kv, selected_kv)
        ]
        if not selected:
            raise ValueError(
                f"paper path {record['label']} has no local cell for selected shared copy "
                f"{selected_affine_uid}"
            )
        nfree_values = {cells[idx].nfree for idx in selected}
        if len(nfree_values) != 1:
            raise ValueError(
                f"paper path {record['label']} selected shared copy {selected_affine_uid} "
                f"matches mixed-dimensional local cells: {[cells[idx].label for idx in selected]}"
            )
        nfree = unique_element(
            nfree_values,
            context=f"paper path {record['label']} selected-copy local dimension",
        )
        if nfree == 1:
            branch_cells = [
                idx
                for idx in selected
                if line_cell_boundary_matches_record(
                    cells[idx],
                    left_endpoint_copy_affine_uids=record["left_endpoint_copy_affine_uids"],
                    right_endpoint_copy_affine_uids=record["right_endpoint_copy_affine_uids"],
                )
            ]
            if len(branch_cells) == 1:
                return unique_element(
                    branch_cells,
                    context=f"paper path {record['label']} unique endpoint-selected line segment",
                )
            selected_copy_indices = [
                int(copy_index)
                for copy_index, affine_uid in zip(
                    record["shared_copy_indices"],
                    record["shared_copy_affine_uids"],
                )
                if str(affine_uid) == selected_affine_uid
            ]
            selected_copy_index = unique_element(
                selected_copy_indices,
                context=f"paper path {record['label']} selected shared copy index for {selected_affine_uid}",
            )
            selected_witness_signatures = {
                symop_signature(op)
                for op in paper_copy_candidate_witness_ops(
                    str(record["uid"]),
                    selected_copy_index,
                    selected_affine_uid,
                    context=f"paper path {record['label']} selected line copy",
                )
            }
            selected_provenance_branch_cells = [
                idx
                for idx in branch_cells
                if any(
                    symop_signature(op) in selected_witness_signatures
                    for op in cells[int(idx)].k_label_map_operations
                )
            ]
            if len(selected_provenance_branch_cells) == 1:
                return unique_element(
                    selected_provenance_branch_cells,
                    context=f"paper path {record['label']} selected-copy-provenance local interval representative",
                )
            canonical_branch_cells = [
                idx
                for idx in branch_cells
                if cells[int(idx)].is_canonical
            ]
            if len(canonical_branch_cells) == 1:
                return unique_element(
                    canonical_branch_cells,
                    context=f"paper path {record['label']} canonical local interval representative",
                )
            raise ValueError(
                f"paper path {record['label']} selected line copy {selected_affine_uid} "
                "must determine one local interval representative by paper-copy provenance or canonical cell; "
                f"provenance candidates are {[cells[idx].label for idx in selected_provenance_branch_cells]}, "
                f"canonical candidates are {[cells[idx].label for idx in canonical_branch_cells]}, "
                f"branch cells are {[cells[idx].label for idx in branch_cells]}"
            )
        exact_labels = {
            exact_label_by_cell_index[int(idx)]
            for idx in selected
        }
        if len(exact_labels) != 1:
            raise ValueError(
                f"paper path {record['label']} selected shared copy {selected_affine_uid} "
                f"must determine exactly one exact manifold; found "
                f"{sorted(exact_labels)} from local cells {[cells[idx].label for idx in selected]}"
            )
        exact_label = unique_element(
            exact_labels,
            context=f"paper path {record['label']} selected-copy exact manifold",
        )
        representative_idx = int(manifold_by_label[exact_label].representative_cell_index)
        if representative_idx not in selected:
            raise ValueError(
                f"paper path {record['label']} selected shared copy {selected_affine_uid} "
                f"maps to exact manifold {exact_label}, whose representative cell "
                f"{cells[representative_idx].label} is not one of the selected local charts "
                f"{[cells[idx].label for idx in selected]}"
            )
        if nfree == 0:
            representative_idx = physical_local_cell_chart_representative(
                selected,
                context=(
                    f"paper path {record['label']} selected point copy {selected_affine_uid}"
                ),
                target_exact_label=exact_label,
            )
        return unique_element(
            [representative_idx],
            context=f"paper path {record['label']} exact-manifold representative cell",
        )

    def paper_record_branch_key(record: dict[str, Any], copy_key: str) -> str:
        left_key = ";".join(str(uid) for uid in record["left_endpoint_copy_affine_uids"])
        right_key = ";".join(str(uid) for uid in record["right_endpoint_copy_affine_uids"])
        monodromy_key = "mono=1" if bool(record.get("monodromy_constraint_required", False)) else "mono=0"
        return f"left={left_key}|right={right_key}|{copy_key}|{monodromy_key}"

    def paper_manifold_copy_branch_key(record: dict[str, Any], copy_key: str) -> str:
        monodromy_key = "mono=1" if bool(record.get("monodromy_constraint_required", False)) else "mono=0"
        return f"{copy_key}|{monodromy_key}"

    def paper_star_quotient_representative_copy_affine_uid(
        record: dict[str, Any],
        copy_specs: list[dict[str, Any]],
    ) -> str | None:
        record_label = str(record["label"])
        distinct_copy_affine_uids = sorted(
            {str(spec["copy_affine_uid"]) for spec in copy_specs},
            key=affine_uid_rational_sort_key,
        )
        if len(distinct_copy_affine_uids) == 1:
            return unique_element(
                distinct_copy_affine_uids,
                context=f"paper path {record_label} unique shared copy",
            )

        if record_label not in k_label_by_label:
            raise ValueError(f"paper path {record_label} is missing from k-label data")
        representative_record_kv = k_label_by_label[record_label].basis.kv
        representative_copy_affine_uids = sorted(
            {
                str(spec["copy_affine_uid"])
                for spec in copy_specs
                if same_affine_kset_mod_reciprocal(
                    kvec_from_affine_uid(str(spec["copy_affine_uid"])),
                    representative_record_kv,
                )
            },
            key=affine_uid_rational_sort_key,
        )
        if len(representative_copy_affine_uids) > 1:
            raise ValueError(
                f"paper path {record_label} has {len(distinct_copy_affine_uids)} shared copies "
                "and its representative k-manifold basis matches more than one shared copy; "
                f"representative shared copies are {representative_copy_affine_uids}"
            )
        if representative_copy_affine_uids:
            return unique_element(
                representative_copy_affine_uids,
                context=f"paper path {record_label} representative shared copy",
            )

        return None

    def coalesce_target_specs(
        target_specs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for spec in target_specs:
            manifold = spec["manifold"]
            label = str(manifold.label)
            if label not in merged:
                merged[label] = {
                    "manifold": manifold,
                    "allowed_cell_indices": sorted(int(idx) for idx in spec["allowed_cell_indices"]),
                }
                continue
            existing = merged[label]
            existing["allowed_cell_indices"] = sorted(
                {
                    *(int(idx) for idx in existing["allowed_cell_indices"]),
                    *(int(idx) for idx in spec["allowed_cell_indices"]),
                }
            )
            existing["manifold"] = manifold_by_label.get(label, manifold)
        return [merged[label] for label in sorted(merged)]

    def target_manifolds_for_record(record: dict[str, Any]) -> list[dict[str, Any]]:
        record_label = str(record["label"])
        record_dim = int(record["dim"])
        record_uid = str(record["uid"])
        copy_affine_uids = list(record["shared_copy_affine_uids"])
        copy_indices = list(record["shared_copy_indices"])
        if not copy_affine_uids:
            raise ValueError(
                f"paper path {record_label} (uid={record_uid}) is missing affine copy identities"
            )
        if len(copy_indices) != len(copy_affine_uids):
            raise ValueError(
                f"paper path {record_label} carries inconsistent copy indices / affine uids"
            )
        copy_specs: list[dict[str, Any]] = []
        for copy_index, affine_uid in zip(copy_indices, copy_affine_uids):
            for spec in exact_manifold_specs_for_paper_copy(
                record_uid,
                int(copy_index),
                str(affine_uid),
                context=f"paper path {record_label}",
            ):
                copy_specs.append(spec)
        if not copy_specs:
            raise ValueError(f"paper path {record_label} did not map any shared copy into exact manifolds")
        representative_copy_affine_uid = paper_star_quotient_representative_copy_affine_uid(record, copy_specs)
        shared_family_without_representative = representative_copy_affine_uid is None
        shared_branch_record = (
            {
                **record,
                "paper_family_shared_branch": True,
                "paper_family_branch_key": paper_record_branch_key(
                    record,
                    "shared-copy-family",
                ),
            }
            if shared_family_without_representative
            else record
        )
        if representative_copy_affine_uid is not None:
            copy_specs = [
                spec
                for spec in copy_specs
                if str(spec["copy_affine_uid"]) == representative_copy_affine_uid
            ]
        targets_for_record: list[dict[str, Any]] = []
        if record_dim != 1:
            for spec in copy_specs:
                exact_label = str(spec["exact_label"])
                if exact_label not in manifold_by_label:
                    raise ValueError(
                        f"paper path {record_label} maps to exact label {exact_label}, but that label is missing from representative manifolds"
                    )
                manifold = manifold_by_label[exact_label]
                if manifold.nfree != record_dim:
                    raise ValueError(
                        f"minimal-graph path {record_label} maps to representative manifold {exact_label} "
                        f"with inconsistent dimension {manifold.nfree} != {record_dim}"
                    )
                copy_kv = kvec_from_affine_uid(str(spec["copy_affine_uid"]))
                allowed_cell_indices = [
                    int(idx)
                    for idx in manifold.equivalent_cell_indices
                    if same_affine_kset_mod_reciprocal(cells[int(idx)].kv, copy_kv)
                ]
                if not allowed_cell_indices:
                    raise ValueError(
                        f"paper path {record_label} exact manifold {exact_label} has no local cells "
                        f"matching shared copy affine {spec['copy_affine_uid']}"
                    )
                canonical_allowed_cell_indices = [
                    int(idx)
                    for idx in allowed_cell_indices
                    if cells[int(idx)].is_canonical
                ]
                if canonical_allowed_cell_indices:
                    allowed_cell_indices = canonical_allowed_cell_indices
                elif len(allowed_cell_indices) != 1:
                    raise ValueError(
                        f"paper path {record_label} exact manifold {exact_label} copy "
                        f"{spec['copy_affine_uid']} does not determine a unique local chart; "
                        f"local cells are {[cells[int(idx)].label for idx in allowed_cell_indices]}"
                    )
                representative_idx = paper_branch_representative_cell_index(
                    record,
                    allowed_cell_indices,
                    str(spec["copy_affine_uid"]),
                )
                branch_key = str(
                    shared_branch_record.get("paper_family_branch_key")
                    or paper_manifold_copy_branch_key(
                        shared_branch_record,
                        f"copy={spec['copy_affine_uid']}",
                    )
                )
                solver_manifold = synthetic_paper_branch_manifold(
                    manifold,
                    shared_branch_record,
                    branch_key,
                    allowed_cell_indices,
                    representative_cell_index=representative_idx,
                    metadata_extra={
                        **paper_record_monodromy_metadata(shared_branch_record),
                        "paper_branch_parent_exact_labels": [exact_label],
                        "paper_branch_star_copy_affine_uids": [
                            str(value) for value in shared_branch_record["shared_copy_affine_uids"]
                        ],
                        **(
                            {"paper_branch_copy_affine_uid": str(spec["copy_affine_uid"])}
                            if not shared_family_without_representative
                            else {}
                        ),
                        **(
                            {"paper_branch_representative_copy_affine_uid": representative_copy_affine_uid}
                            if representative_copy_affine_uid is not None
                            else {}
                        ),
                        **(
                            {
                                "paper_branch_shared_family_copy_affine_uids": [
                                    str(spec_item["copy_affine_uid"])
                                    for spec_item in copy_specs
                                ],
                            }
                            if shared_family_without_representative
                            else {}
                        ),
                    },
                )
                targets_for_record.append(
                    {
                        "manifold": solver_manifold,
                        "allowed_cell_indices": allowed_cell_indices,
                    }
                )
            return coalesce_target_specs(targets_for_record)
        for spec in copy_specs:
            exact_label = str(spec["exact_label"])
            if exact_label not in manifold_by_label:
                raise ValueError(
                    f"paper path {record_label} maps to exact label {exact_label}, but that label is missing from representative manifolds"
                )
            manifold = manifold_by_label[exact_label]
            if manifold.nfree != record_dim:
                raise ValueError(
                    f"minimal-graph path {record_label} maps to representative manifold {exact_label} "
                    f"with inconsistent dimension {manifold.nfree} != {record_dim}"
                )
            copy_kv = kvec_from_affine_uid(str(spec["copy_affine_uid"]))
            if manifold.nfree == 1:
                copy_cell_indices = [
                    int(idx)
                    for idx in manifold.equivalent_cell_indices
                    if same_affine_kset_mod_reciprocal(cells[int(idx)].kv, copy_kv)
                ]
                allowed_cell_indices = list(copy_cell_indices)
                if not copy_cell_indices:
                    raise ValueError(
                        f"paper path {record_label} exact line manifold {exact_label} has no local cells "
                        f"matching copy {spec['copy_affine_uid']}"
                    )
                period = line_period_scalar(copy_kv)
                selected_descriptors = line_record_direct_branch_interval_descriptor_on_kv(
                    copy_kv,
                    period,
                    left_endpoint_copy_affine_uids=record["left_endpoint_copy_affine_uids"],
                    right_endpoint_copy_affine_uids=record["right_endpoint_copy_affine_uids"],
                    context=f"paper path {record_label} copy {spec['copy_affine_uid']}",
                )
                if not selected_descriptors:
                    raise ValueError(
                        f"paper path {record_label} exact line manifold {exact_label} copy "
                        f"{spec['copy_affine_uid']} does not determine a nonzero realized interval"
                    )
                branch_key_base = str(
                    shared_branch_record.get("paper_family_branch_key")
                    or paper_record_branch_key(
                        shared_branch_record,
                        f"copy={spec['copy_affine_uid']}",
                    )
                )
                realized_descriptor_count = 0
                for selected_descriptor in selected_descriptors:
                    selected_cell_indices = list(copy_cell_indices)
                    selected_cell_indices = [
                        int(idx)
                        for idx in selected_cell_indices
                        if line_cell_intersects_copy_interval(
                            cells[int(idx)],
                            copy_kv,
                            selected_descriptor,
                            period,
                        )
                    ]
                    selected_cell_indices = unique_physical_local_cell_indices(
                        selected_cell_indices,
                        context=(
                            f"paper path {record_label} exact line manifold {exact_label} "
                            f"copy {spec['copy_affine_uid']} interval {selected_descriptor}"
                        ),
                        target_exact_label=exact_label,
                    )
                    if not selected_cell_indices:
                        continue
                    realized_descriptor_count += 1
                    start, end = selected_descriptor
                    branch_key = f"{branch_key_base}|interval={start}->{end}"
                    raw_length = end - start
                    selected_length = mod_period_scalar(raw_length, period)
                    if selected_length == 0 and raw_length != 0:
                        selected_length = period
                    if selected_length == period:
                        representative_idx, generic_point_cell_indices = representative_line_cell_for_interval(
                            record_label,
                            exact_label,
                            copy_kv,
                            selected_cell_indices,
                            selected_descriptor,
                            period,
                        )
                        solver_manifold = synthetic_paper_branch_manifold(
                            manifold,
                            shared_branch_record,
                            branch_key,
                            selected_cell_indices,
                            representative_cell_index=representative_idx,
                            metadata_extra={
                                **paper_record_monodromy_metadata(shared_branch_record),
                                "paper_branch_full_period": True,
                                "paper_branch_interval_descriptor": [str(start), str(end)],
                                "segment_descriptor": [str(start), str(end)],
                                "paper_branch_generic_cell_labels": [
                                    cells[int(idx)].label for idx in generic_point_cell_indices
                                ],
                                "paper_branch_parent_exact_labels": [exact_label],
                                "paper_branch_star_copy_affine_uids": [
                                    str(value) for value in shared_branch_record["shared_copy_affine_uids"]
                                ],
                                **(
                                    {"paper_branch_copy_affine_uid": str(spec["copy_affine_uid"])}
                                    if not shared_family_without_representative
                                    else {}
                                ),
                                **(
                                    {"paper_branch_representative_copy_affine_uid": representative_copy_affine_uid}
                                    if representative_copy_affine_uid is not None
                                    else {}
                                ),
                                **(
                                    {
                                        "paper_branch_shared_family_copy_affine_uids": [
                                            str(spec_item["copy_affine_uid"])
                                            for spec_item in copy_specs
                                        ],
                                    }
                                    if shared_family_without_representative
                                    else {}
                                ),
                            },
                        )
                        targets_for_record.append(
                            {
                                "manifold": solver_manifold,
                                "allowed_cell_indices": selected_cell_indices,
                            }
                        )
                        continue
                    stage_log(
                        f"selecting line representative for {record_label}: "
                        f"exact={exact_label}, copy={spec['copy_affine_uid']}, "
                        f"interval={selected_descriptor}, "
                        f"cells={[cells[int(idx)].label for idx in selected_cell_indices]}"
                    )
                    representative_idx, _generic_point_cell_indices = representative_line_cell_for_interval(
                        record_label,
                        exact_label,
                        copy_kv,
                        selected_cell_indices,
                        selected_descriptor,
                        period,
                    )
                    solver_manifold = synthetic_paper_branch_manifold(
                        manifold,
                        shared_branch_record,
                        branch_key,
                        selected_cell_indices,
                        representative_cell_index=representative_idx,
                        metadata_extra={
                            **paper_record_monodromy_metadata(shared_branch_record),
                            "paper_branch_interval_descriptor": [str(start), str(end)],
                            "segment_descriptor": [str(start), str(end)],
                            "paper_branch_parent_exact_labels": [exact_label],
                            "paper_branch_star_copy_affine_uids": [
                                str(value) for value in shared_branch_record["shared_copy_affine_uids"]
                            ],
                            **(
                                {"paper_branch_copy_affine_uid": str(spec["copy_affine_uid"])}
                                if not shared_family_without_representative
                                else {}
                            ),
                            **(
                                {"paper_branch_representative_copy_affine_uid": representative_copy_affine_uid}
                                if representative_copy_affine_uid is not None
                                else {}
                            ),
                            **(
                                {
                                    "paper_branch_shared_family_copy_affine_uids": [
                                        str(spec_item["copy_affine_uid"])
                                        for spec_item in copy_specs
                                    ],
                                }
                                if shared_family_without_representative
                                else {}
                            ),
                        },
                    )
                    targets_for_record.append(
                        {
                            "manifold": solver_manifold,
                            "allowed_cell_indices": selected_cell_indices,
                        }
                    )
                if realized_descriptor_count == 0:
                    raise ValueError(
                        f"paper path {record_label} exact line manifold {exact_label} has no local cells "
                        f"with any selected interval descriptor {selected_descriptors}"
                    )
                continue
        return targets_for_record

    def endpoint_manifolds_for_record(
        coarse_label: str,
        endpoint_copy_indices: list[int] | tuple[int, ...],
        endpoint_copy_affine_uids: list[str] | tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if coarse_label not in maximal_uid_by_label:
            raise ValueError(f"paper maximal endpoint {coarse_label} is missing from maximal uid map")
        if coarse_label not in maximal_label_map:
            raise ValueError(f"paper maximal endpoint {coarse_label} is missing from the exact maximal map")
        coarse_uid = maximal_uid_by_label[coarse_label]
        selected_exact_label = str(maximal_label_map[coarse_label])
        if not endpoint_copy_affine_uids:
            raise ValueError(
                f"paper maximal endpoint {coarse_label} is missing affine copy identities"
            )
        if len(endpoint_copy_indices) != len(endpoint_copy_affine_uids):
            raise ValueError(
                f"paper maximal endpoint {coarse_label} carries inconsistent copy indices / affine uids"
            )
        if selected_exact_label not in manifold_by_label:
            raise ValueError(
                f"paper maximal endpoint {coarse_label} maps to selected exact label "
                f"{selected_exact_label}, but that label is missing from representative manifolds"
        )
        coarse_metadata = dict(coarse_manifold_by_label[coarse_label]["metadata"])
        endpoint_is_boundary_representative = coarse_metadata.get("source") == "representation-domain boundary point of a maximal k-vector line"
        selected_manifold = manifold_by_label[selected_exact_label]
        selected_representative_cell = cells[int(selected_manifold.representative_cell_index)]
        selected_representative_witness_candidates: tuple[SymOpData, ...] = ()
        if not endpoint_is_boundary_representative:
            selected_representative_witness_candidates = paper_maximal_orbit_candidate_witness_ops_for_cell(
                coarse_label,
                selected_representative_cell,
                context=(
                    f"paper maximal endpoint {coarse_label} selected representative cell "
                    f"{selected_representative_cell.label}"
                ),
            )
        endpoint_specs: list[dict[str, Any]] = []
        for copy_index, affine_uid in zip(endpoint_copy_indices, endpoint_copy_affine_uids):
            target_kv = kvec_from_affine_uid(str(affine_uid))
            for spec in exact_manifold_specs_for_paper_copy(
                coarse_uid,
                int(copy_index),
                str(affine_uid),
                context=f"paper maximal endpoint {coarse_label}",
            ):
                exact_label = str(spec["exact_label"])
                if exact_label not in manifold_by_label:
                    raise ValueError(
                        f"paper maximal endpoint {coarse_label} maps to exact label {exact_label}, but that label is missing from representative manifolds"
                    )
                local_manifold = manifold_by_label[exact_label]
                if endpoint_is_boundary_representative:
                    if target_kv.nfree != 0:
                        raise ValueError(
                            f"paper maximal boundary endpoint {coarse_label} copy {copy_index} "
                            f"affine uid {affine_uid} is not a point"
                        )
                    local_cell_indices = tuple(
                        sorted(
                            int(idx)
                            for idx in local_manifold.equivalent_cell_indices
                            if point_lies_in_exact_cell_closure(
                                list(target_kv.constant_vector),
                                cells[int(idx)],
                            )
                        )
                    )
                else:
                    local_cell_indices = tuple(
                        sorted(
                            int(idx)
                            for idx in local_manifold.equivalent_cell_indices
                            if same_affine_kset_mod_reciprocal(cells[int(idx)].kv, target_kv)
                        )
                    )
                if not local_cell_indices:
                    raise ValueError(
                        f"paper maximal endpoint {coarse_label} copy {copy_index} affine uid {affine_uid} "
                        f"does not identify any local cells inside exact manifold {exact_label}"
                    )
                canonical_local_cell_indices = tuple(
                    idx for idx in local_cell_indices if cells[int(idx)].is_canonical
                )
                if canonical_local_cell_indices:
                    local_cell_indices = canonical_local_cell_indices
                elif len(local_cell_indices) != 1:
                    raise ValueError(
                        f"paper maximal endpoint {coarse_label} copy {copy_index} affine uid {affine_uid} "
                        "does not determine a unique canonical local endpoint chart; "
                        f"local cells are {[cells[idx].label for idx in local_cell_indices]}, "
                        f"canonical candidates are {[cells[idx].label for idx in canonical_local_cell_indices]}"
                    )
                if target_kv.nfree == 0:
                    local_cell_indices = [
                        physical_local_cell_chart_representative(
                            list(local_cell_indices),
                            context=(
                                f"paper maximal endpoint {coarse_label} copy {copy_index} "
                                f"affine uid {affine_uid}"
                            ),
                            target_exact_label=exact_label,
                        )
                    ]
                copy_origin = target_kv.sample_point([Fraction(0, 1) for _ in range(3)])
                copy_reciprocal_shifts = set()
                for idx in local_cell_indices:
                    solved = solve_target_parameters_at_kpoint(copy_origin, cells[int(idx)].kv)
                    if solved is None:
                        raise ValueError(
                            f"paper maximal endpoint {coarse_label} copy {copy_index} affine uid {affine_uid} "
                            f"does not lift onto selected local endpoint chart {cells[int(idx)].label}"
                        )
                    _alpha, reciprocal_shift = solved
                    copy_reciprocal_shifts.add(tuple(int(value) for value in reciprocal_shift))
                endpoint_copy_reciprocal_shift = unique_element(
                    sorted(copy_reciprocal_shifts),
                    context=f"paper maximal endpoint {coarse_label} copy {copy_index} reciprocal shift",
                )
                cell_to_representative_ops: dict[str, SymOpData] = {}
                if target_kv.nfree > 0 and selected_representative_witness_candidates:
                    for idx in local_cell_indices:
                        cell = cells[int(idx)]
                        copy_witness_candidates = paper_copy_candidate_witness_ops(
                            str(spec["copy_coarse_uid"]),
                            int(spec["copy_index"]),
                            str(spec["copy_affine_uid"]),
                            context=(
                                f"paper maximal endpoint {coarse_label} copy {copy_index} "
                                f"local cell {cell.label}"
                            ),
                        )
                        transport_data = witness_transport_data_from_candidates(
                            cell,
                            selected_representative_cell,
                            copy_witness_candidates,
                            selected_representative_witness_candidates,
                            context=(
                                f"paper maximal endpoint {coarse_label} copy {copy_index} "
                                f"cell {cell.label} -> representative "
                                f"{selected_representative_cell.label}"
                            ),
                            require_representative_line_interval=False,
                        )
                        op_cell_to_representative = transport_data["representative_op"]
                        mapped_cell_kv = apply_symop_to_kvec(
                            op_cell_to_representative,
                            cell.kv,
                            point_group_data,
                        )
                        if same_affine_kset_mod_reciprocal(
                            mapped_cell_kv,
                            selected_representative_cell.kv,
                        ):
                            cell_to_representative_ops[cell.label] = op_cell_to_representative
                endpoint_specs.append(
                    {
                        "manifold": local_manifold,
                        "allowed_cell_indices": sorted(int(idx) for idx in local_cell_indices),
                        "cell_to_representative_ops": cell_to_representative_ops,
                        "endpoint_is_boundary_representative": endpoint_is_boundary_representative,
                        "endpoint_copy_reciprocal_shift": endpoint_copy_reciprocal_shift,
                    }
                )
        if not endpoint_specs:
            raise ValueError(
                f"paper maximal endpoint {coarse_label} with copies {list(endpoint_copy_affine_uids)} "
                f"does not realize any local cells that can be transported to selected exact representative "
                f"{selected_exact_label}"
            )
        return endpoint_specs

    def endpoint_shifted_source_candidates(
        source_shift_candidates: Iterable[tuple[int, int, int]],
        endpoint_spec: dict[str, Any],
    ) -> tuple[tuple[int, int, int], ...]:
        endpoint_shift = tuple(
            int(value)
            for value in endpoint_spec.get("endpoint_copy_reciprocal_shift", (0, 0, 0))
        )
        return tuple(
            tuple(int(shift[idx]) + endpoint_shift[idx] for idx in range(3))
            for shift in source_shift_candidates
        )

    def point_manifold_specs_on_two_line_cell_sets(
        left_cell_indices: Iterable[int],
        right_cell_indices: Iterable[int],
    ) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        left_indices = tuple(int(idx) for idx in left_cell_indices)
        right_indices = tuple(int(idx) for idx in right_cell_indices)
        for manifold in manifolds:
            if manifold.nfree != 0:
                continue
            matching_point_indices: list[int] = []
            for point_idx in manifold.equivalent_cell_indices:
                point_cell = cells[int(point_idx)]
                point = list(point_cell.kv.constant_vector)
                if not any(point_lies_in_exact_cell_closure(point, cells[idx]) for idx in left_indices):
                    continue
                if not any(point_lies_in_exact_cell_closure(point, cells[idx]) for idx in right_indices):
                    continue
                matching_point_indices.append(int(point_idx))
            if not matching_point_indices:
                continue
            canonical = [idx for idx in matching_point_indices if cells[idx].is_canonical]
            specs.append(
                {
                    "manifold": manifold,
                    "allowed_cell_indices": sorted(canonical or matching_point_indices),
                }
            )
        return specs

    def mark_auxiliary_intersection_source(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                **payload,
                "source_normalization": "identity",
            }
            for payload in payloads
        ]

    def build_line_line_intersection_payloads(
        endpoint_manifold: RepresentativeManifoldData,
        path_manifold: RepresentativeManifoldData,
        endpoint_cell_indices: Iterable[int],
        path_cell_indices: Iterable[int],
        *,
        relation_set_count: int,
    ) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        point_specs = point_manifold_specs_on_two_line_cell_sets(
            endpoint_cell_indices,
            path_cell_indices,
        )
        if not point_specs:
            raise ValueError(
                f"line-line paper endpoint relation between {endpoint_manifold.label} and "
                f"{path_manifold.label} has no exact point intersection"
            )
        for point_spec in point_specs:
            point_manifold = point_spec["manifold"]
            point_cell_indices = point_spec["allowed_cell_indices"]
            endpoint_shifts = iic_source_shift_candidates(
                endpoint_manifold,
                relation_set_count,
                source_cell_indices=point_cell_indices,
            )
            path_shifts = iic_source_shift_candidates(
                path_manifold,
                relation_set_count,
                source_cell_indices=point_cell_indices,
            )
            payloads.extend(
                mark_auxiliary_intersection_source(
                    build_manifold_pair_subduction_payloads(
                        point_manifold,
                        endpoint_manifold,
                        cells,
                        point_group_data,
                        primitive_ops,
                        source_shift_candidates=endpoint_shifts,
                        source_cell_indices=point_cell_indices,
                        target_cell_indices=endpoint_cell_indices,
                    )
                )
            )
            payloads.extend(
                mark_auxiliary_intersection_source(
                    build_manifold_pair_subduction_payloads(
                        point_manifold,
                        path_manifold,
                        cells,
                        point_group_data,
                        primitive_ops,
                        source_shift_candidates=path_shifts,
                        source_cell_indices=point_cell_indices,
                        target_cell_indices=path_cell_indices,
                    )
                )
            )
        return payloads

    def paper_branch_cell_to_representative_ops(
        target_manifold: RepresentativeManifoldData,
    ) -> dict[str, SymOpData]:
        return {
            str(cell_label): symop_from_metadata(op_metadata)
            for cell_label, op_metadata in dict(
                target_manifold.metadata.get("paper_branch_cell_to_representative_ops", {})
            ).items()
        }

    def line_cells_touching_selected_path_segment(
        endpoint_cell_indices: Iterable[int],
        path_cell_indices: Iterable[int],
    ) -> list[int]:
        touching: list[int] = []
        path_indices = tuple(int(idx) for idx in path_cell_indices)
        for endpoint_idx in tuple(int(idx) for idx in endpoint_cell_indices):
            if point_manifold_specs_on_two_line_cell_sets((endpoint_idx,), path_indices):
                touching.append(endpoint_idx)
        return touching

    def filter_full_period_payloads_to_representative_branch(
        payloads: list[dict[str, Any]],
        *,
        context: str,
    ) -> list[dict[str, Any]]:
        # The paper branch representative is already chosen upstream from
        # witness data. A second label-based post-filter is not general and can
        # only delete valid payloads from a different local chart of the same
        # exact line, so keep the payloads unchanged here.
        return payloads

    def c_connection_records(pair_key: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Sec. II.C monodromy data are determined by the carrier manifold and
        # the reciprocal endpoint translation G.  Two records with the same
        # carrier but different endpoint affine lifts are different quotient
        # paths: the ordinary endpoint connection and the full-period
        # monodromy connection are both constraints.  Therefore the connection
        # record identity must retain the endpoint lifts and the monodromy
        # flag; row-level deduplication later removes only genuinely identical
        # equations.
        _left_label, _right_label = pair_key.split("--", 1)
        kept: dict[tuple[Any, ...], dict[str, Any]] = {}
        seen_members: dict[tuple[Any, ...], set[tuple[Any, ...]]] = defaultdict(set)

        def member_record_key(member: dict[str, Any]) -> tuple[Any, ...]:
            return (
                str(member["label"]),
                str(member["uid"]),
                int(member["dim"]),
                int(member["compatibility_relation_set_count"]),
                tuple(str(value) for value in member["left_endpoint_copy_affine_uids"]),
                tuple(str(value) for value in member["right_endpoint_copy_affine_uids"]),
                tuple(str(value) for value in member["shared_copy_affine_uids"]),
                bool(member.get("monodromy_constraint_required", False)),
            )

        def stripped_member(member: dict[str, Any]) -> dict[str, Any]:
            return {
                member_key: member_value
                for member_key, member_value in member.items()
                if member_key != "family_member_records"
            }

        for record in records:
            key = member_record_key(record)
            if key not in kept:
                kept[key] = dict(record)
                kept[key]["family_member_records"] = []
            family_records = record.get("family_member_records") or [record]
            for member in family_records:
                full_key = member_record_key(member)
                if full_key != key:
                    continue
                if full_key in seen_members[key]:
                    continue
                kept[key]["family_member_records"].append(stripped_member(member))
                seen_members[key].add(full_key)
            if not kept[key]["family_member_records"]:
                kept[key]["family_member_records"].append(stripped_member(record))
                seen_members[key].add(key)
        return [kept[key] for key in sorted(kept)]

    paper_record_sources = list(paper_minimal_graph["independent_paths"].items())
    paper_record_sources.extend(
        (key, c_connection_records(key, records))
        for key, records in paper_minimal_graph.get("independent_connections", {}).items()
    )

    for key, records in paper_record_sources:
        left_label, right_label = key.split("--", 1)
        if left_label not in maximal_label_map or right_label not in maximal_label_map:
            raise ValueError(f"minimal-graph endpoint {key} does not map onto representative maximal manifolds")
        left_exact_label = maximal_label_map[left_label]
        right_exact_label = maximal_label_map[right_label]
        if left_exact_label not in maximal_label_set or right_exact_label not in maximal_label_set:
            raise ValueError(
                f"paper maximal pair {key} maps outside the paper exact maximal set: {left_exact_label}, {right_exact_label}"
            )

        for paper_record in records:
            for record in paper_path_effective_member_records(paper_record):
                record_label = str(record["label"])
                stage_log(
                    f"lifting paper family {key}:{record_label} "
                    f"(dim={record['dim']}, relation_sets={record['compatibility_relation_set_count']})"
                )
                target_manifolds = target_manifolds_for_record(record)
                if not target_manifolds:
                    raise ValueError(
                        f"paper path {record_label} has no realized exact target manifold"
                    )
                left_manifolds = endpoint_manifolds_for_record(
                    left_label,
                    record["left_endpoint_copy_indices"],
                    record["left_endpoint_copy_affine_uids"],
                )
                right_manifolds = endpoint_manifolds_for_record(
                    right_label,
                    record["right_endpoint_copy_indices"],
                    record["right_endpoint_copy_affine_uids"],
                )
                relation_set_count = int(record["compatibility_relation_set_count"])
                if relation_set_count not in (1, 2):
                    raise ValueError(
                        f"paper path {key}:{record_label} carries unsupported "
                        f"compatibility_relation_set_count={relation_set_count}"
                )
                left_payloads: list[dict[str, Any]] = []
                right_payloads: list[dict[str, Any]] = []
                for target_spec in target_manifolds:
                    target_manifold = target_spec["manifold"]
                    target_cell_indices = target_spec["allowed_cell_indices"]
                    for left_spec in left_manifolds:
                        left_manifold = left_spec["manifold"]
                        left_cell_indices = left_spec["allowed_cell_indices"]
                        if target_manifold.nfree == left_manifold.nfree:
                            if bool(left_spec.get("endpoint_is_boundary_representative", False)):
                                left_payloads.extend(
                                    build_boundary_same_dimensional_transport_payloads(
                                        left_manifold,
                                        target_manifold,
                                        left_cell_indices,
                                        target_cell_indices,
                                        endpoint_label=left_label,
                                        record=record,
                                        endpoint_side="left",
                                    )
                                )
                                continue
                            if target_manifold.nfree == 1:
                                left_cell_indices = line_cells_touching_selected_path_segment(
                                    left_cell_indices,
                                    target_cell_indices,
                                )
                                if not left_cell_indices:
                                    continue
                                left_payloads.extend(
                                    build_line_line_intersection_payloads(
                                        left_manifold,
                                        target_manifold,
                                        left_cell_indices,
                                        target_cell_indices,
                                        relation_set_count=relation_set_count,
                                    )
                                )
                                continue
                            raise ValueError(
                                f"minimal path {key}:{record_label} violates the paper compatibility-table structure "
                                f"on the left endpoint: endpoint {left_manifold.label} (dim={left_manifold.nfree}) "
                                f"cannot subduce directly onto path {target_manifold.label} (dim={target_manifold.nfree})"
                            )
                        if target_manifold.nfree < left_manifold.nfree:
                            left_payloads.extend(
                                build_manifold_pair_subduction_payloads(
                                    target_manifold,
                                    left_manifold,
                                    cells,
                                    point_group_data,
                                    primitive_ops,
                                    source_shift_candidates=((0, 0, 0),),
                                    source_cell_indices=target_cell_indices,
                                    target_cell_indices=left_cell_indices,
                                    target_to_rep_transport_op_by_target_cell_label=left_spec["cell_to_representative_ops"],
                                )
                            )
                        else:
                            source_shift_candidates = iic_source_shift_candidates(
                                target_manifold,
                                relation_set_count,
                                source_cell_indices=left_cell_indices,
                            )
                            source_shift_candidates = endpoint_shifted_source_candidates(
                                source_shift_candidates,
                                left_spec,
                            )
                            left_payloads.extend(
                                build_manifold_pair_subduction_payloads(
                                    left_manifold,
                                    target_manifold,
                                    cells,
                                    point_group_data,
                                    primitive_ops,
                                    source_shift_candidates=source_shift_candidates,
                                    source_cell_indices=left_cell_indices,
                                    target_cell_indices=target_cell_indices,
                                    source_to_rep_transport_op_by_target_cell_label=paper_branch_cell_to_representative_ops(
                                        target_manifold
                                    ),
                                    source_to_rep_transport_op_by_source_cell_label=left_spec["cell_to_representative_ops"],
                                )
                            )
                    for right_spec in right_manifolds:
                        right_manifold = right_spec["manifold"]
                        right_cell_indices = right_spec["allowed_cell_indices"]
                        if target_manifold.nfree == right_manifold.nfree:
                            if bool(right_spec.get("endpoint_is_boundary_representative", False)):
                                right_payloads.extend(
                                    build_boundary_same_dimensional_transport_payloads(
                                        right_manifold,
                                        target_manifold,
                                        right_cell_indices,
                                        target_cell_indices,
                                        endpoint_label=right_label,
                                        record=record,
                                        endpoint_side="right",
                                    )
                                )
                                continue
                            if target_manifold.nfree == 1:
                                right_cell_indices = line_cells_touching_selected_path_segment(
                                    right_cell_indices,
                                    target_cell_indices,
                                )
                                if not right_cell_indices:
                                    continue
                                right_payloads.extend(
                                    build_line_line_intersection_payloads(
                                        right_manifold,
                                        target_manifold,
                                        right_cell_indices,
                                        target_cell_indices,
                                        relation_set_count=relation_set_count,
                                    )
                                )
                                continue
                            raise ValueError(
                                f"minimal path {key}:{record_label} violates the paper compatibility-table structure "
                                f"on the right endpoint: endpoint {right_manifold.label} (dim={right_manifold.nfree}) "
                                f"cannot subduce directly onto path {target_manifold.label} (dim={target_manifold.nfree})"
                            )
                        if target_manifold.nfree < right_manifold.nfree:
                            right_payloads.extend(
                                build_manifold_pair_subduction_payloads(
                                    target_manifold,
                                    right_manifold,
                                    cells,
                                    point_group_data,
                                    primitive_ops,
                                    source_shift_candidates=((0, 0, 0),),
                                    source_cell_indices=target_cell_indices,
                                    target_cell_indices=right_cell_indices,
                                    target_to_rep_transport_op_by_target_cell_label=right_spec["cell_to_representative_ops"],
                                )
                            )
                        else:
                            source_shift_candidates = iic_source_shift_candidates(
                                target_manifold,
                                relation_set_count,
                                source_cell_indices=right_cell_indices,
                            )
                            source_shift_candidates = endpoint_shifted_source_candidates(
                                source_shift_candidates,
                                right_spec,
                            )
                            right_payloads.extend(
                                build_manifold_pair_subduction_payloads(
                                    right_manifold,
                                    target_manifold,
                                    cells,
                                    point_group_data,
                                    primitive_ops,
                                    source_shift_candidates=source_shift_candidates,
                                    source_cell_indices=right_cell_indices,
                                    target_cell_indices=target_cell_indices,
                                    source_to_rep_transport_op_by_target_cell_label=paper_branch_cell_to_representative_ops(
                                        target_manifold
                                    ),
                                    source_to_rep_transport_op_by_source_cell_label=right_spec["cell_to_representative_ops"],
                                )
                            )
                left_payloads = filter_full_period_payloads_to_representative_branch(
                    left_payloads,
                    context=f"minimal path {key}:{record_label} left endpoint",
                )
                right_payloads = filter_full_period_payloads_to_representative_branch(
                    right_payloads,
                    context=f"minimal path {key}:{record_label} right endpoint",
                )
                if not left_payloads:
                    raise ValueError(
                        f"minimal path {key}:{record['label']} does not map onto any left representative manifold pair "
                        f"(left_payloads={len(left_payloads)})"
                    )
                if not right_payloads:
                    raise ValueError(
                        f"minimal path {key}:{record['label']} does not map onto any right representative manifold pair "
                        f"(right_payloads={len(right_payloads)})"
                    )
                stage_log(
                    f"lifted paper family {key}:{record_label}: "
                    f"left_payloads={len(left_payloads)}, right_payloads={len(right_payloads)}"
                )
                add_payloads(
                    annotate_paper_payloads(
                        left_payloads,
                        left_label=left_label,
                        right_label=right_label,
                        record=record,
                        endpoint_side="left",
                    )
                )
                add_payloads(
                    annotate_paper_payloads(
                        right_payloads,
                        left_label=left_label,
                        right_label=right_label,
                        record=record,
                        endpoint_side="right",
                    )
                )

    if include_direct_display:
        display_graph = {
            **paper_minimal_graph,
            "independent_paths": dict(paper_minimal_graph["direct_paths"]),
            "independent_connections": {},
        }
        display_payloads, _nested_display_payloads, _display_graph, _display_manifolds = (
            build_selected_minimal_manifold_payloads(
                raw,
                manifolds,
                cells,
                point_group_data,
                primitive_ops,
                display_graph,
                coarse_group,
                paper_exact_maximal_labels,
                include_direct_display=False,
            )
        )

    return selected_payloads, display_payloads, paper_minimal_graph, augmented_manifolds


def build_generic_top_dimensional_compatibility_payloads(
    manifolds: list[RepresentativeManifoldData],
    cells: list[CellData],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
    paper_exact_maximal_labels: list[str],
) -> list[dict[str, Any]]:
    if not manifolds:
        return []
    ambient_dimension = len(manifolds[0].kv.constant_vector)
    top_manifolds = [
        manifold
        for manifold in manifolds
        if int(manifold.nfree) == ambient_dimension
    ]
    if not top_manifolds:
        raise ValueError(
            "exact manifold layer has no top-dimensional generic reciprocal stratum"
        )
    maximal_manifolds = [
        manifold
        for manifold in manifolds
        if manifold.label in set(paper_exact_maximal_labels)
    ]
    payloads: list[dict[str, Any]] = []
    seen_payloads: set[tuple[Any, ...]] = set()
    for source_manifold in sorted(maximal_manifolds, key=lambda manifold: manifold.label):
        for target_manifold in sorted(top_manifolds, key=lambda manifold: manifold.label):
            if int(source_manifold.nfree) >= int(target_manifold.nfree):
                continue
            local_payloads = build_manifold_pair_subduction_payloads(
                source_manifold,
                target_manifold,
                cells,
                point_group_data,
                primitive_ops,
                source_shift_candidates=((0, 0, 0),),
                source_cell_indices=(source_manifold.representative_cell_index,),
                target_cell_indices=(target_manifold.representative_cell_index,),
            )
            for payload in local_payloads:
                key = (
                    str(payload["source_manifold"]),
                    str(payload["target_manifold"]),
                    tuple(tuple(int(value) for value in row) for row in payload["matrix"]),
                    exact_payload_family_key(payload),
                )
                if key in seen_payloads:
                    continue
                seen_payloads.add(key)
                payloads.append(
                    {
                        **payload,
                        "source_normalization": "identity",
                        "compatibility_constraint_kind": "generic_top_dimensional_compatibility",
                        "paper_compatibility_relation_set_count": 1,
                    }
                )
    return payloads


def _identity_symop_data() -> SymOpData:
    return SymOpData(
        rotation=identity_rotation(3),
        translation=(Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
        spin_o3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )


def _solver_normalized_source_label(
    payload: dict[str, Any],
    paper_to_exact_maximal_label: dict[str, str],
) -> str:
    if payload.get("source_normalization") == "identity":
        return str(payload["source_manifold"])
    side = str(payload["paper_endpoint_side"])
    if side == "left":
        paper_label = str(payload["paper_left_maximal"])
    elif side == "right":
        paper_label = str(payload["paper_right_maximal"])
    else:
        raise ValueError(f"unknown paper endpoint side {side}")
    if paper_label not in paper_to_exact_maximal_label:
        raise ValueError(
            f"paper maximal manifold {paper_label} is missing from the paper->exact maximal map"
        )
    return str(paper_to_exact_maximal_label[paper_label])


def _solver_source_payload_to_normalization_data(
    payload: dict[str, Any],
    source_solver_cell: CellData,
    source_payload_rep_cell: CellData,
    point_group_data: PointGroupData,
) -> dict[str, Any]:
    identity_op = _identity_symop_data()
    if payload.get("source_normalization") == "identity":
        if source_solver_cell.label != source_payload_rep_cell.label:
            raise ValueError(
                f"identity source-normalization expected the same source cell, got "
                f"{source_payload_rep_cell.label} -> {source_solver_cell.label}"
            )
        return {
            "representative_op": identity_op,
            "fixed_permutation": list(range(len(source_solver_cell.basis.irreps))),
            "candidate_ops": (identity_op,),
        }
    side = str(payload["paper_endpoint_side"])
    witness_scope = str(payload.get("source_normalization_witness_scope", "endpoint_representation_orbit"))
    if side == "left":
        if witness_scope == "boundary_carrier_orbit":
            affine_uids = payload["paper_left_maximal_orbit_copy_affine_uids"]
            witness_op_candidates = payload["paper_left_maximal_orbit_copy_witness_op_candidates"]
            solver_affine_uids = payload["paper_left_maximal_orbit_copy_affine_uids"]
            solver_witness_op_candidates = payload["paper_left_maximal_orbit_copy_witness_op_candidates"]
        elif witness_scope == "endpoint_copy":
            affine_uids = payload["paper_left_endpoint_copy_affine_uids"]
            witness_op_candidates = payload["paper_left_endpoint_copy_witness_op_candidates"]
            solver_affine_uids = payload["paper_left_representation_orbit_copy_affine_uids"]
            solver_witness_op_candidates = payload["paper_left_representation_orbit_copy_witness_op_candidates"]
        elif witness_scope == "endpoint_representation_orbit":
            affine_uids = payload["paper_left_representation_orbit_copy_affine_uids"]
            witness_op_candidates = payload["paper_left_representation_orbit_copy_witness_op_candidates"]
            solver_affine_uids = payload["paper_left_representation_orbit_copy_affine_uids"]
            solver_witness_op_candidates = payload["paper_left_representation_orbit_copy_witness_op_candidates"]
        else:
            raise ValueError(f"unknown source-normalization witness scope {witness_scope}")
    elif side == "right":
        if witness_scope == "boundary_carrier_orbit":
            affine_uids = payload["paper_right_maximal_orbit_copy_affine_uids"]
            witness_op_candidates = payload["paper_right_maximal_orbit_copy_witness_op_candidates"]
            solver_affine_uids = payload["paper_right_maximal_orbit_copy_affine_uids"]
            solver_witness_op_candidates = payload["paper_right_maximal_orbit_copy_witness_op_candidates"]
        elif witness_scope == "endpoint_copy":
            affine_uids = payload["paper_right_endpoint_copy_affine_uids"]
            witness_op_candidates = payload["paper_right_endpoint_copy_witness_op_candidates"]
            solver_affine_uids = payload["paper_right_representation_orbit_copy_affine_uids"]
            solver_witness_op_candidates = payload["paper_right_representation_orbit_copy_witness_op_candidates"]
        elif witness_scope == "endpoint_representation_orbit":
            affine_uids = payload["paper_right_representation_orbit_copy_affine_uids"]
            witness_op_candidates = payload["paper_right_representation_orbit_copy_witness_op_candidates"]
            solver_affine_uids = payload["paper_right_representation_orbit_copy_affine_uids"]
            solver_witness_op_candidates = payload["paper_right_representation_orbit_copy_witness_op_candidates"]
        else:
            raise ValueError(f"unknown source-normalization witness scope {witness_scope}")
    else:
        raise ValueError(f"unknown paper endpoint side {side}")

    payload_matches = []
    for affine_uid, witness_meta_list in zip(affine_uids, witness_op_candidates):
        if affine_kset_subset_mod_reciprocal(
            source_payload_rep_cell.kv,
            kvec_from_affine_uid(str(affine_uid)),
        ):
            for witness_meta in witness_meta_list:
                payload_matches.append(symop_from_metadata(witness_meta))
    payload_matches = list(_dedupe_symops(payload_matches))
    solver_matches = []
    for affine_uid, witness_meta_list in zip(solver_affine_uids, solver_witness_op_candidates):
        if not affine_kset_subset_mod_reciprocal(
            source_solver_cell.kv,
            kvec_from_affine_uid(str(affine_uid)),
        ):
            continue
        for witness_meta in witness_meta_list:
            solver_matches.append(symop_from_metadata(witness_meta))
    solver_matches = list(_dedupe_symops(solver_matches))
    if not payload_matches:
        raise ValueError(
            f"paper endpoint payload witnesses for source-normalizing "
            f"{payload['source_manifold']} cell {source_payload_rep_cell.label} are empty; "
            f"path={payload.get('paper_path_label')}, endpoint_side={side}, "
            f"witness_scope={witness_scope}"
        )
    if not solver_matches:
        raise ValueError(
            f"paper endpoint solver witnesses for source-normalizing "
            f"{payload['source_manifold']} to {source_solver_cell.label} are empty; "
            f"path={payload.get('paper_path_label')}, endpoint_side={side}, "
            f"witness_scope={witness_scope}"
        )

    valid_transports: list[dict[str, Any]] = []
    transport_errors: list[str] = []
    for payload_witness in payload_matches:
        for solver_witness in solver_matches:
            op_payload_to_solver = compose_symops(
                solver_witness,
                inverse_symop(payload_witness, point_group_data),
            )
            mapped_payload_kv = apply_symop_to_kvec(
                op_payload_to_solver,
                source_payload_rep_cell.kv,
                point_group_data,
            )
            if not same_affine_kset_mod_reciprocal(mapped_payload_kv, source_solver_cell.kv):
                continue
            context = (
                f"paper endpoint source-normalization for "
                f"{payload['source_manifold']} -> {source_solver_cell.label}; "
                f"path={payload.get('paper_path_label')}, "
                f"endpoint_side={side}, witness_scope={witness_scope}"
            )
            try:
                fixed_permutation = list(
                    _cell_transport_permutation_by_fixed_op_cached(
                        source_solver_cell,
                        source_payload_rep_cell,
                        op_payload_to_solver,
                        _point_group_cache_id(point_group_data),
                        True,
                    )
                )
            except ValueError as exc:
                transport_errors.append(
                    f"payload={symop_signature(payload_witness)}, "
                    f"solver={symop_signature(solver_witness)}: {context}: {exc}"
                )
                continue
            valid_transports.append(
                {
                    "payload_witness": payload_witness,
                    "solver_witness": solver_witness,
                    "op": op_payload_to_solver,
                    "fixed_permutation": tuple(int(value) for value in fixed_permutation),
                }
            )
    if not valid_transports:
        raise ValueError(
            f"paper endpoint source-normalization has no valid witness transport for "
            f"{payload['source_manifold']} cell {source_payload_rep_cell.label} -> "
            f"{source_solver_cell.label}; path={payload.get('paper_path_label')}, "
            f"endpoint_side={side}, witness_scope={witness_scope}; "
            f"candidate_errors={transport_errors[:8]}"
        )

    return {
        "candidate_records": tuple(valid_transports),
        "candidate_ops": _dedupe_symops(record["op"] for record in valid_transports),
    }


def _normalize_solver_payload(
    payload: dict[str, Any],
    manifold_by_label: dict[str, RepresentativeManifoldData],
    paper_to_exact_maximal_label: dict[str, str],
    cells: list[CellData],
    point_group_data: PointGroupData,
) -> dict[str, Any]:
    payload_source_label = str(payload["source_manifold"])
    payload_target_label = str(payload["target_manifold"])
    source_label = _solver_normalized_source_label(payload, paper_to_exact_maximal_label)
    if payload_source_label not in manifold_by_label:
        raise ValueError(
            f"selected payload source manifold {payload_source_label} is missing from representative manifolds"
        )
    if payload_target_label not in manifold_by_label:
        raise ValueError(
            f"selected payload target manifold {payload_target_label} is missing from representative manifolds"
        )
    source_solver = manifold_by_label[source_label]
    source_payload_manifold = manifold_by_label[payload_source_label]

    matrix_old = [list(row) for row in payload["matrix"]]
    source_labels_old = tuple(str(label) for label in payload["source_irreps"])
    target_labels_old = tuple(str(label) for label in payload["target_irreps"])
    source_solver_cell = cells[source_solver.representative_cell_index]
    source_payload_rep_cell = cells[source_payload_manifold.representative_cell_index]
    target_label = payload_target_label
    target_solver = manifold_by_label[target_label]
    if payload_source_label == source_label:
        identity_op = _identity_symop_data()
        source_normalization = {
            "candidate_records": (
                {
                    "op": identity_op,
                    "fixed_permutation": tuple(range(len(source_solver_cell.basis.irreps))),
                },
            ),
            "candidate_ops": (identity_op,),
        }
    else:
        source_normalization = _solver_source_payload_to_normalization_data(
            payload,
            source_solver_cell,
            source_payload_rep_cell,
            point_group_data,
        )
    target_old_index = {
        str(label): idx
        for idx, label in enumerate(target_labels_old)
    }
    source_old_index = {
        str(label): idx
        for idx, label in enumerate(source_labels_old)
    }

    normalization_candidates: list[dict[str, Any]] = []
    normalization_errors: list[str] = []
    candidate_records = source_normalization["candidate_records"]
    for record in candidate_records:
        source_normalization_op = record["op"]
        fixed_source_perm = list(record["fixed_permutation"])
        endpoint_lift_perm = list(range(len(fixed_source_perm)))
        reciprocal_endpoint_shift: list[int] | None = None
        if (
            bool(payload.get("paper_path_monodromy_required", False))
            and str(payload["paper_endpoint_side"]) == "right"
        ):
            paper_endpoint_shift = unique_affine_uid_translation_shift(
                [str(value) for value in payload["paper_left_endpoint_copy_affine_uids"]],
                [str(value) for value in payload["paper_right_endpoint_copy_affine_uids"]],
                context=(
                    "paper endpoint reciprocal monodromy shift for source-normalizing "
                    f"{payload_source_label} -> {source_label}"
                ),
            )
            same_star_flags = {
                affine_uid_same_star_as_shifted_partner(
                    str(path_affine_uid),
                    paper_endpoint_shift,
                    point_group_data,
                )
                for path_affine_uid in payload["paper_path_shared_copy_affine_uids"]
            }
            same_star = unique_element(
                sorted(same_star_flags),
                context=(
                    "paper endpoint reciprocal monodromy same-star test for "
                    f"{payload_source_label} -> {source_label}"
                ),
            )
            if not same_star:
                endpoint_uids = [
                    str(value)
                    for value in payload["paper_right_endpoint_copy_affine_uids"]
                ]
                source_mod_uid = canonical_affine_uid_from_kv(source_payload_rep_cell.kv)
                source_lift_shifts = [
                    affine_uid_translation_shift(
                        source_mod_uid,
                        endpoint_uid,
                        context=(
                            "paper endpoint lifted-copy shift for source-normalizing "
                            f"{payload_source_label} -> {source_label}"
                        ),
                    )
                    for endpoint_uid in endpoint_uids
                    if same_affine_kset_mod_reciprocal(
                        source_payload_rep_cell.kv,
                        kvec_from_affine_uid(endpoint_uid),
                    )
                ]
                source_lift_shift = unique_element(
                    sorted(source_lift_shifts),
                    context=(
                        "paper endpoint lifted-copy shift for source-normalizing "
                        f"{payload_source_label} -> {source_label}"
                    ),
                )
                source_norm_rot_idx = point_group_data.rotation_to_index[source_normalization_op.rotation]
                source_norm_reciprocal_sign = spin_time_reversal_sign(source_normalization_op.spin_o3)
                source_norm_reciprocal_rotation = tuple(
                    tuple(source_norm_reciprocal_sign * value for value in row)
                    for row in point_group_data.reciprocal_rotations[source_norm_rot_idx]
                )
                rotated_shift = matvec_int_fraction(
                    source_norm_reciprocal_rotation,
                    [Fraction(value, 1) for value in source_lift_shift],
                )
                if any(value.denominator != 1 for value in rotated_shift):
                    raise ValueError(
                        "paper endpoint lifted-copy shift did not remain reciprocal after source normalization: "
                        f"{source_lift_shift} -> {rotated_shift}"
                    )
                reciprocal_endpoint_shift = [int(value) for value in rotated_shift]
        if reciprocal_endpoint_shift is not None:
            reciprocal_shift = reciprocal_endpoint_shift
            if any(value != 0 for value in reciprocal_shift) and reciprocal_shift_twist_is_little_group_character(
                source_solver_cell.basis,
                reciprocal_shift,
                point_group_data,
            ):
                solver_to_payload = irrep_reciprocal_monodromy_permutation_at_same_kpoint(
                    source_solver_cell.basis,
                    [Fraction(0, 1) for _ in range(3)],
                    reciprocal_shift,
                    point_group_data,
                    context=(
                        f"paper endpoint reciprocal monodromy source-normalization "
                        f"for {payload_source_label} -> {source_label}"
                    ),
                )
                endpoint_lift_perm = inverse_permutation(solver_to_payload)
        source_perm = compose_permutations(fixed_source_perm, endpoint_lift_perm)
        source_solver_to_payload = inverse_permutation(source_perm)
        matrix = []
        for target_solver_idx in range(len(target_solver.canonical_irrep_labels)):
            target_irrep_label = str(target_solver.canonical_irrep_labels[target_solver_idx])
            if target_irrep_label not in target_old_index:
                raise ValueError(
                    f"target irrep {target_irrep_label} missing from payload label set "
                    f"for source-normalized payload {payload_source_label} -> {target_label}"
                )
            old_target_idx = target_old_index[target_irrep_label]
            row: list[int] = []
            for source_solver_idx in range(len(source_solver.canonical_irrep_labels)):
                old_source_idx = source_solver_to_payload[source_solver_idx]
                if old_source_idx >= len(source_labels_old):
                    raise ValueError(
                        f"source-normalized index {old_source_idx} is outside payload source labels "
                        f"for {payload_source_label} -> {source_label}"
                    )
                old_source_label = source_labels_old[old_source_idx]
                if old_source_label not in source_old_index:
                    raise ValueError(
                        f"source irrep {old_source_label} missing from payload label set "
                        f"for source-normalized payload {payload_source_label} -> {source_label}"
                    )
                row.append(int(matrix_old[old_target_idx][source_old_index[old_source_label]]))
            matrix.append(row)
        normalization_candidates.append(
            {
                "representative_op": source_normalization_op,
                "fixed_permutation": [int(value) for value in fixed_source_perm],
                "endpoint_lift_permutation": [int(value) for value in endpoint_lift_perm],
                "source_permutation": [int(value) for value in source_perm],
                "matrix": matrix,
            }
        )
    if not normalization_candidates:
        raise ValueError(
            f"paper endpoint source-normalization produced no normalization candidates for "
            f"{payload_source_label} -> {source_label}; "
            f"candidate_errors={normalization_errors[:8]}"
        )
    normalization_candidates.sort(
        key=lambda candidate: (
            symop_signature(candidate["representative_op"]),
            tuple(int(value) for value in candidate["fixed_permutation"]),
            tuple(int(value) for value in candidate["endpoint_lift_permutation"]),
            tuple(int(value) for value in candidate["source_permutation"]),
        )
    )
    witness_ops = tuple(
        symop_to_metadata(candidate["representative_op"])
        for candidate in normalization_candidates
    )
    unique_witness_ops = []
    seen_witness_op_keys = set()
    for op_meta in witness_ops:
        key = (
            tuple(tuple(int(value) for value in row) for row in op_meta["rotation"]),
            tuple(str(value) for value in op_meta["translation"]),
            tuple(tuple(float(value) for value in row) for row in op_meta["spin_o3"]),
        )
        if key in seen_witness_op_keys:
            continue
        seen_witness_op_keys.add(key)
        unique_witness_ops.append(op_meta)
    normalization_candidate = normalization_candidates[0]
    fixed_source_perm = normalization_candidate["fixed_permutation"]
    endpoint_lift_perm = normalization_candidate["endpoint_lift_permutation"]
    source_perm = normalization_candidate["source_permutation"]
    matrix = normalization_candidate["matrix"]

    return {
        **payload,
        "source_manifold": source_label,
        "target_manifold": target_label,
        "source_irreps": list(source_solver.canonical_irrep_labels),
        "target_irreps": list(target_solver.canonical_irrep_labels),
        "matrix": matrix,
        "source_normalization_witness_ops": unique_witness_ops,
        "source_normalization_fixed_permutation": [int(value) for value in fixed_source_perm],
        "source_normalization_endpoint_lift_permutation": [
            int(value) for value in endpoint_lift_perm
        ],
        "source_normalization_permutation": [int(value) for value in source_perm],
    }


_SOLVER_PAYLOAD_WORKER_CONTEXT: tuple[
    dict[str, RepresentativeManifoldData],
    dict[str, str],
    list[CellData],
    PointGroupData,
] | None = None


def _init_solver_payload_worker(
    manifold_by_label: dict[str, RepresentativeManifoldData],
    paper_to_exact_maximal_label: dict[str, str],
    cells: list[CellData],
    point_group_data: PointGroupData,
) -> None:
    global _SOLVER_PAYLOAD_WORKER_CONTEXT
    _SOLVER_PAYLOAD_WORKER_CONTEXT = (
        manifold_by_label,
        paper_to_exact_maximal_label,
        cells,
        point_group_data,
    )


def _normalize_solver_payload_worker(payload: dict[str, Any]) -> dict[str, Any]:
    if _SOLVER_PAYLOAD_WORKER_CONTEXT is None:
        raise RuntimeError("solver payload worker context is not initialized")
    manifold_by_label, paper_to_exact_maximal_label, cells, point_group_data = _SOLVER_PAYLOAD_WORKER_CONTEXT
    return _normalize_solver_payload(
        payload,
        manifold_by_label,
        paper_to_exact_maximal_label,
        cells,
        point_group_data,
    )


def build_solver_manifolds_and_payloads(
    manifolds: list[RepresentativeManifoldData],
    selected_payloads: list[dict[str, Any]],
    maximal_labels: list[str],
    paper_to_exact_maximal_label: dict[str, str],
    cells: list[CellData],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
    *,
    workers: int = 1,
) -> tuple[list[RepresentativeManifoldData], list[dict[str, Any]]]:
    maximal_label_set = set(maximal_labels)
    manifold_by_label = {manifold.label: manifold for manifold in manifolds}
    worker_count = max(1, int(workers))
    if worker_count > 1 and len(selected_payloads) > 1:
        with futures.ProcessPoolExecutor(
            max_workers=min(worker_count, len(selected_payloads)),
            initializer=_init_solver_payload_worker,
            initargs=(manifold_by_label, paper_to_exact_maximal_label, cells, point_group_data),
        ) as executor:
            normalized_payloads = list(executor.map(_normalize_solver_payload_worker, selected_payloads))
    else:
        normalized_payloads = [
            _normalize_solver_payload(
                payload,
                manifold_by_label,
                paper_to_exact_maximal_label,
                cells,
                point_group_data,
            )
            for payload in selected_payloads
        ]
    required_solver_labels = {
        str(label)
        for label in maximal_labels
    } | {
        str(label)
        for payload in normalized_payloads
        for label in (str(payload["source_manifold"]), str(payload["target_manifold"]))
    }
    missing_solver_labels = sorted(
        label for label in required_solver_labels if label not in manifold_by_label
    )
    if missing_solver_labels:
        raise ValueError(
            f"solver manifold layer is missing representative manifolds for labels {missing_solver_labels}"
        )
    selected_solver_labels = sorted(required_solver_labels)
    solver_manifolds = [manifold_by_label[label] for label in selected_solver_labels]
    solver_manifolds.sort(key=lambda manifold: (0 if manifold.label in maximal_label_set else 1, manifold.nfree, manifold.label))
    return solver_manifolds, normalized_payloads

    source_normalization_transport_cache: dict[
        tuple[str, str, tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...], tuple[tuple[float, ...], ...]], bool],
        tuple[bool, tuple[int, ...] | str],
    ] = {}
    source_normalization_symop_cache: dict[Any, SymOpData] = {}

    def cached_symop_from_metadata(data: dict[str, Any]) -> SymOpData:
        key = stable_metadata_key(data)
        cached = source_normalization_symop_cache.get(key)
        if cached is not None:
            return cached
        op = symop_from_metadata(data)
        source_normalization_symop_cache[key] = op
        return op

    def cached_source_normalization_transport(
        representative_cell: CellData,
        cell: CellData,
        op_cell_to_representative: SymOpData,
        *,
        context: str,
        require_representative_line_interval: bool = True,
    ) -> list[int]:
        cache_key = (
            representative_cell.label,
            cell.label,
            symop_signature(op_cell_to_representative),
            bool(require_representative_line_interval),
        )
        cached = source_normalization_transport_cache.get(cache_key)
        if cached is None:
            try:
                permutation = tuple(
                    _cell_transport_permutation_by_fixed_op_cached(
                        representative_cell,
                        cell,
                        op_cell_to_representative,
                        _point_group_cache_id(point_group_data),
                        require_representative_line_interval,
                    )
                )
            except ValueError as exc:
                cached = (False, str(exc))
            else:
                cached = (True, permutation)
            source_normalization_transport_cache[cache_key] = cached
        ok, value = cached
        if not ok:
            raise ValueError(f"{context}: {value}")
        return [int(item) for item in value]

    def normalized_source_solver_label(payload: dict[str, Any]) -> str:
        if payload.get("source_normalization") == "identity":
            return str(payload["source_manifold"])
        side = str(payload["paper_endpoint_side"])
        if side == "left":
            paper_label = str(payload["paper_left_maximal"])
        elif side == "right":
            paper_label = str(payload["paper_right_maximal"])
        else:
            raise ValueError(f"unknown paper endpoint side {side}")
        if paper_label not in paper_to_exact_maximal_label:
            raise ValueError(
                f"paper maximal manifold {paper_label} is missing from the paper->exact maximal map"
            )
        return str(paper_to_exact_maximal_label[paper_label])

    def source_payload_to_solver_normalization_data(
        payload: dict[str, Any],
        source_solver_cell: CellData,
        source_payload_rep_cell: CellData,
    ) -> dict[str, Any]:
        identity_op = SymOpData(
            rotation=identity_rotation(3),
            translation=(Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
            spin_o3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        if payload.get("source_normalization") == "identity":
            if source_solver_cell.label != source_payload_rep_cell.label:
                raise ValueError(
                    f"identity source-normalization expected the same source cell, got "
                    f"{source_payload_rep_cell.label} -> {source_solver_cell.label}"
                )
            return {
                "representative_op": identity_op,
                "fixed_permutation": list(range(len(source_solver_cell.basis.irreps))),
                "candidate_ops": (identity_op,),
            }
        side = str(payload["paper_endpoint_side"])
        witness_scope = str(payload.get("source_normalization_witness_scope", "endpoint_representation_orbit"))
        if side == "left":
            if witness_scope == "boundary_carrier_orbit":
                affine_uids = payload["paper_left_maximal_orbit_copy_affine_uids"]
                witness_op_candidates = payload["paper_left_maximal_orbit_copy_witness_op_candidates"]
                solver_affine_uids = payload["paper_left_maximal_orbit_copy_affine_uids"]
                solver_witness_op_candidates = payload["paper_left_maximal_orbit_copy_witness_op_candidates"]
            elif witness_scope == "endpoint_copy":
                affine_uids = payload["paper_left_endpoint_copy_affine_uids"]
                witness_op_candidates = payload["paper_left_endpoint_copy_witness_op_candidates"]
                solver_affine_uids = payload["paper_left_representation_orbit_copy_affine_uids"]
                solver_witness_op_candidates = payload["paper_left_representation_orbit_copy_witness_op_candidates"]
            elif witness_scope == "endpoint_representation_orbit":
                affine_uids = payload["paper_left_representation_orbit_copy_affine_uids"]
                witness_op_candidates = payload["paper_left_representation_orbit_copy_witness_op_candidates"]
                solver_affine_uids = payload["paper_left_representation_orbit_copy_affine_uids"]
                solver_witness_op_candidates = payload["paper_left_representation_orbit_copy_witness_op_candidates"]
            else:
                raise ValueError(f"unknown source-normalization witness scope {witness_scope}")
        elif side == "right":
            if witness_scope == "boundary_carrier_orbit":
                affine_uids = payload["paper_right_maximal_orbit_copy_affine_uids"]
                witness_op_candidates = payload["paper_right_maximal_orbit_copy_witness_op_candidates"]
                solver_affine_uids = payload["paper_right_maximal_orbit_copy_affine_uids"]
                solver_witness_op_candidates = payload["paper_right_maximal_orbit_copy_witness_op_candidates"]
            elif witness_scope == "endpoint_copy":
                affine_uids = payload["paper_right_endpoint_copy_affine_uids"]
                witness_op_candidates = payload["paper_right_endpoint_copy_witness_op_candidates"]
                solver_affine_uids = payload["paper_right_representation_orbit_copy_affine_uids"]
                solver_witness_op_candidates = payload["paper_right_representation_orbit_copy_witness_op_candidates"]
            elif witness_scope == "endpoint_representation_orbit":
                affine_uids = payload["paper_right_representation_orbit_copy_affine_uids"]
                witness_op_candidates = payload["paper_right_representation_orbit_copy_witness_op_candidates"]
                solver_affine_uids = payload["paper_right_representation_orbit_copy_affine_uids"]
                solver_witness_op_candidates = payload["paper_right_representation_orbit_copy_witness_op_candidates"]
            else:
                raise ValueError(f"unknown source-normalization witness scope {witness_scope}")
        else:
            raise ValueError(f"unknown paper endpoint side {side}")

        payload_matches = []
        for affine_uid, witness_meta_list in zip(affine_uids, witness_op_candidates):
            if affine_kset_subset_mod_reciprocal(
                source_payload_rep_cell.kv,
                kvec_from_affine_uid(str(affine_uid)),
            ):
                for witness_meta in witness_meta_list:
                    witness = cached_symop_from_metadata(witness_meta)
                    payload_matches.append(witness)
        payload_matches = list(_dedupe_symops(payload_matches))
        solver_matches = []
        for affine_uid, witness_meta_list in zip(solver_affine_uids, solver_witness_op_candidates):
            if not affine_kset_subset_mod_reciprocal(
                source_solver_cell.kv,
                kvec_from_affine_uid(str(affine_uid)),
            ):
                continue
            for witness_meta in witness_meta_list:
                witness = cached_symop_from_metadata(witness_meta)
                solver_matches.append(witness)
        solver_matches = list(_dedupe_symops(solver_matches))
        if not payload_matches:
            raise ValueError(
                f"paper endpoint payload witnesses for source-normalizing "
                f"{payload['source_manifold']} cell {source_payload_rep_cell.label} are empty; "
                f"path={payload.get('paper_path_label')}, endpoint_side={side}, "
                f"witness_scope={witness_scope}"
            )
        if not solver_matches:
            raise ValueError(
                f"paper endpoint solver witnesses for source-normalizing "
                f"{payload['source_manifold']} to {source_solver_cell.label} are empty; "
                f"path={payload.get('paper_path_label')}, endpoint_side={side}, "
                f"witness_scope={witness_scope}"
            )

        valid_transports: list[dict[str, Any]] = []
        transport_errors: list[str] = []
        for payload_witness in payload_matches:
            for solver_witness in solver_matches:
                # R_i maps the paper endpoint-representation representative to
                # the payload source copy, and R_j maps the same representative
                # to the solver source copy; hence copy i -> j is R_j R_i^-1.
                op_payload_to_solver = compose_symops(
                    solver_witness,
                    inverse_symop(payload_witness, point_group_data),
                )
                mapped_payload_kv = apply_symop_to_kvec(
                    op_payload_to_solver,
                    source_payload_rep_cell.kv,
                    point_group_data,
                )
                if not same_affine_kset_mod_reciprocal(mapped_payload_kv, source_solver_cell.kv):
                    continue
                try:
                    fixed_permutation = cached_source_normalization_transport(
                        source_solver_cell,
                        source_payload_rep_cell,
                        op_payload_to_solver,
                        context=(
                            f"paper endpoint source-normalization for "
                            f"{payload['source_manifold']} -> {source_solver_cell.label}; "
                            f"path={payload.get('paper_path_label')}, "
                            f"endpoint_side={side}, witness_scope={witness_scope}"
                        ),
                    )
                except ValueError as exc:
                    transport_errors.append(
                        f"payload={symop_signature(payload_witness)}, "
                        f"solver={symop_signature(solver_witness)}: {exc}"
                    )
                    continue
                valid_transports.append(
                    {
                        "payload_witness": payload_witness,
                        "solver_witness": solver_witness,
                        "op": op_payload_to_solver,
                        "fixed_permutation": tuple(int(value) for value in fixed_permutation),
                    }
                )
        if not valid_transports:
            raise ValueError(
                f"paper endpoint source-normalization has no valid witness transport for "
                f"{payload['source_manifold']} cell {source_payload_rep_cell.label} -> "
                f"{source_solver_cell.label}; path={payload.get('paper_path_label')}, "
                f"endpoint_side={side}, witness_scope={witness_scope}; "
                f"candidate_errors={transport_errors[:8]}"
            )

        return {
            "candidate_records": tuple(valid_transports),
            "candidate_ops": _dedupe_symops(record["op"] for record in valid_transports),
        }

    normalized_payloads: list[dict[str, Any]] = []

    for payload in selected_payloads:
        payload_source_label = str(payload["source_manifold"])
        payload_target_label = str(payload["target_manifold"])
        source_label = normalized_source_solver_label(payload)
        if payload_source_label not in manifold_by_label:
            raise ValueError(
                f"selected payload source manifold {payload_source_label} is missing from representative manifolds"
            )
        if payload_target_label not in manifold_by_label:
            raise ValueError(
                f"selected payload target manifold {payload_target_label} is missing from representative manifolds"
            )
        source_solver = manifold_by_label[source_label]
        source_payload_manifold = manifold_by_label[payload_source_label]

        matrix_old = [list(row) for row in payload["matrix"]]
        source_labels_old = tuple(str(label) for label in payload["source_irreps"])
        target_labels_old = tuple(str(label) for label in payload["target_irreps"])
        source_solver_cell = cells[source_solver.representative_cell_index]
        source_payload_rep_cell = cells[source_payload_manifold.representative_cell_index]
        target_label = payload_target_label
        target_solver = manifold_by_label[target_label]
        if payload_source_label == source_label:
            source_normalization = {
                "candidate_records": (
                    {
                        "op": SymOpData(
                            rotation=identity_rotation(3),
                            translation=(Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
                            spin_o3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                        ),
                        "fixed_permutation": tuple(range(len(source_solver_cell.basis.irreps))),
                    },
                ),
                "candidate_ops": (
                    SymOpData(
                        rotation=identity_rotation(3),
                        translation=(Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
                        spin_o3=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                    ),
                ),
            }
        else:
            source_normalization = source_payload_to_solver_normalization_data(
                payload,
                source_solver_cell,
                source_payload_rep_cell,
            )
        target_old_index = {
            str(label): idx
            for idx, label in enumerate(target_labels_old)
        }
        source_old_index = {
            str(label): idx
            for idx, label in enumerate(source_labels_old)
        }

        normalization_candidates: list[dict[str, Any]] = []
        normalization_errors: list[str] = []
        candidate_records = source_normalization["candidate_records"]
        for record in candidate_records:
            source_normalization_op = record["op"]
            fixed_source_perm = list(record["fixed_permutation"])
            endpoint_lift_perm = list(range(len(fixed_source_perm)))
            reciprocal_endpoint_shift: list[int] | None = None
            if (
                bool(payload.get("paper_path_monodromy_required", False))
                and str(payload["paper_endpoint_side"]) == "right"
            ):
                paper_endpoint_shift = unique_affine_uid_translation_shift(
                    [str(value) for value in payload["paper_left_endpoint_copy_affine_uids"]],
                    [str(value) for value in payload["paper_right_endpoint_copy_affine_uids"]],
                    context=(
                        "paper endpoint reciprocal monodromy shift for source-normalizing "
                        f"{payload_source_label} -> {source_label}"
                    ),
                )
                same_star_flags = {
                    affine_uid_same_star_as_shifted_partner(
                        str(path_affine_uid),
                        paper_endpoint_shift,
                        point_group_data,
                    )
                    for path_affine_uid in payload["paper_path_shared_copy_affine_uids"]
                }
                same_star = unique_element(
                    sorted(same_star_flags),
                    context=(
                        "paper endpoint reciprocal monodromy same-star test for "
                        f"{payload_source_label} -> {source_label}"
                    ),
                )
                if not same_star:
                    endpoint_uids = [
                        str(value)
                        for value in payload["paper_right_endpoint_copy_affine_uids"]
                    ]
                    source_mod_uid = canonical_affine_uid_from_kv(source_payload_rep_cell.kv)
                    source_lift_shifts = [
                        affine_uid_translation_shift(
                            source_mod_uid,
                            endpoint_uid,
                            context=(
                                "paper endpoint lifted-copy shift for source-normalizing "
                                f"{payload_source_label} -> {source_label}"
                            ),
                        )
                        for endpoint_uid in endpoint_uids
                        if same_affine_kset_mod_reciprocal(
                            source_payload_rep_cell.kv,
                            kvec_from_affine_uid(endpoint_uid),
                        )
                    ]
                    source_lift_shift = unique_element(
                        sorted(source_lift_shifts),
                        context=(
                            "paper endpoint lifted-copy shift for source-normalizing "
                            f"{payload_source_label} -> {source_label}"
                        ),
                    )
                    source_norm_rot_idx = point_group_data.rotation_to_index[source_normalization_op.rotation]
                    source_norm_reciprocal_sign = spin_time_reversal_sign(source_normalization_op.spin_o3)
                    source_norm_reciprocal_rotation = tuple(
                        tuple(source_norm_reciprocal_sign * value for value in row)
                        for row in point_group_data.reciprocal_rotations[source_norm_rot_idx]
                    )
                    rotated_shift = matvec_int_fraction(
                        source_norm_reciprocal_rotation,
                        [Fraction(value, 1) for value in source_lift_shift],
                    )
                    if any(value.denominator != 1 for value in rotated_shift):
                        raise ValueError(
                            "paper endpoint lifted-copy shift did not remain reciprocal after source normalization: "
                            f"{source_lift_shift} -> {rotated_shift}"
                        )
                    reciprocal_endpoint_shift = [int(value) for value in rotated_shift]
            if reciprocal_endpoint_shift is not None:
                reciprocal_shift = reciprocal_endpoint_shift
                if any(value != 0 for value in reciprocal_shift) and reciprocal_shift_twist_is_little_group_character(
                    source_solver_cell.basis,
                    reciprocal_shift,
                    point_group_data,
                ):
                    solver_to_payload = irrep_reciprocal_monodromy_permutation_at_same_kpoint(
                        source_solver_cell.basis,
                        [Fraction(0, 1) for _ in range(3)],
                        reciprocal_shift,
                        point_group_data,
                        context=(
                            f"paper endpoint reciprocal monodromy source-normalization "
                            f"for {payload_source_label} -> {source_label}"
                        ),
                    )
                    endpoint_lift_perm = inverse_permutation(solver_to_payload)
            source_perm = compose_permutations(fixed_source_perm, endpoint_lift_perm)
            source_solver_to_payload = inverse_permutation(source_perm)
            matrix = []
            for target_solver_idx in range(len(target_solver.canonical_irrep_labels)):
                target_irrep_label = str(target_solver.canonical_irrep_labels[target_solver_idx])
                if target_irrep_label not in target_old_index:
                    raise ValueError(
                        f"target irrep {target_irrep_label} missing from payload label set "
                        f"for source-normalized payload {payload_source_label} -> {target_label}"
                    )
                old_target_idx = target_old_index[target_irrep_label]
                row: list[int] = []
                for source_solver_idx in range(len(source_solver.canonical_irrep_labels)):
                    old_source_idx = source_solver_to_payload[source_solver_idx]
                    if old_source_idx >= len(source_labels_old):
                        raise ValueError(
                            f"source-normalized index {old_source_idx} is outside payload source labels "
                            f"for {payload_source_label} -> {source_label}"
                        )
                    old_source_label = source_labels_old[old_source_idx]
                    if old_source_label not in source_old_index:
                        raise ValueError(
                            f"source irrep {old_source_label} missing from payload label set "
                            f"for source-normalized payload {payload_source_label} -> {source_label}"
                        )
                    row.append(int(matrix_old[old_target_idx][source_old_index[old_source_label]]))
                matrix.append(row)
            normalization_candidates.append(
                {
                    "representative_op": source_normalization_op,
                    "fixed_permutation": [int(value) for value in fixed_source_perm],
                    "endpoint_lift_permutation": [int(value) for value in endpoint_lift_perm],
                    "source_permutation": [int(value) for value in source_perm],
                    "matrix": matrix,
                }
            )
        if not normalization_candidates:
            raise ValueError(
                f"paper endpoint source-normalization produced no normalization candidates for "
                f"{payload_source_label} -> {source_label}; "
                f"candidate_errors={normalization_errors[:8]}"
            )
        # Multiple transport-equivalent witness pairs can induce the same exact
        # source-normalization. Keep one deterministic representative and retain
        # the full witness set in metadata.
        normalization_candidates.sort(
            key=lambda candidate: (
                symop_signature(candidate["representative_op"]),
                tuple(int(value) for value in candidate["fixed_permutation"]),
                tuple(int(value) for value in candidate["endpoint_lift_permutation"]),
                tuple(int(value) for value in candidate["source_permutation"]),
            )
        )
        witness_ops = tuple(
            symop_to_metadata(candidate["representative_op"])
            for candidate in normalization_candidates
        )
        unique_witness_ops = []
        seen_witness_op_keys = set()
        for op_meta in witness_ops:
            key = (
                tuple(tuple(int(value) for value in row) for row in op_meta["rotation"]),
                tuple(str(value) for value in op_meta["translation"]),
                tuple(tuple(float(value) for value in row) for row in op_meta["spin_o3"]),
            )
            if key in seen_witness_op_keys:
                continue
            seen_witness_op_keys.add(key)
            unique_witness_ops.append(op_meta)
        normalization_candidate = normalization_candidates[0]
        fixed_source_perm = normalization_candidate["fixed_permutation"]
        endpoint_lift_perm = normalization_candidate["endpoint_lift_permutation"]
        source_perm = normalization_candidate["source_permutation"]
        matrix = normalization_candidate["matrix"]

        normalized_payloads.append(
            {
                **payload,
                "source_manifold": source_label,
                "target_manifold": target_label,
                "source_irreps": list(source_solver.canonical_irrep_labels),
                "target_irreps": list(target_solver.canonical_irrep_labels),
                "matrix": matrix,
                "source_normalization_witness_ops": unique_witness_ops,
                "source_normalization_fixed_permutation": [int(value) for value in fixed_source_perm],
                "source_normalization_endpoint_lift_permutation": [
                    int(value) for value in endpoint_lift_perm
                ],
                "source_normalization_permutation": [int(value) for value in source_perm],
            }
        )

    required_solver_labels = {
        str(label)
        for label in maximal_labels
    } | {
        str(label)
        for payload in normalized_payloads
        for label in (str(payload["source_manifold"]), str(payload["target_manifold"]))
    }
    missing_solver_labels = sorted(
        label for label in required_solver_labels if label not in manifold_by_label
    )
    if missing_solver_labels:
        raise ValueError(
            f"solver manifold layer is missing representative manifolds for labels {missing_solver_labels}"
        )
    selected_solver_labels = sorted(required_solver_labels)
    solver_manifolds = [manifold_by_label[label] for label in selected_solver_labels]

    solver_manifolds.sort(key=lambda manifold: (0 if manifold.label in maximal_label_set else 1, manifold.nfree, manifold.label))
    return solver_manifolds, normalized_payloads


def build_paper_maximal_exact_band_count_rows(
    manifolds: list[RepresentativeManifoldData],
    maximal_labels: list[str],
    cells: list[CellData],
    variable_index: dict[tuple[str, int], int],
):
    rows = []
    row_meta = []
    seen_rows: dict[tuple[int, ...], int] = {}

    paper_maximal_exact_manifolds = [manifold for manifold in manifolds if manifold.label in maximal_labels]
    if len(paper_maximal_exact_manifolds) <= 1:
        return rows, row_meta

    reference = min(paper_maximal_exact_manifolds, key=lambda manifold: manifold.label)
    reference_dims = manifold_ordered_irrep_dimensions(reference, cells)
    for manifold in paper_maximal_exact_manifolds[1:]:
        manifold_dims = manifold_ordered_irrep_dimensions(manifold, cells)
        row = [0 for _ in range(len(variable_index))]
        for irrep_idx, dim in enumerate(reference_dims):
            row[variable_index[(reference.label, irrep_idx)]] += dim
        for irrep_idx, dim in enumerate(manifold_dims):
            row[variable_index[(manifold.label, irrep_idx)]] -= dim
        push_unique_row(
            rows,
            row_meta,
            seen_rows,
            row,
            {
                "constraint": "paper_maximal_exact_band_count",
                "reference_exact_manifold": reference.label,
                "exact_manifold": manifold.label,
            },
        )
    return rows, row_meta


def build_exact_reciprocal_deck_monodromy_rows(
    manifolds: list[RepresentativeManifoldData],
    cells: list[CellData],
    variable_index: dict[tuple[str, int], int],
    point_group_data: PointGroupData,
    *,
    reference_manifolds: list[RepresentativeManifoldData] | None = None,
):
    rows = []
    row_meta = []
    seen_rows: dict[tuple[int, ...], int] = {}
    if reference_manifolds is None:
        reference_manifolds = manifolds

    def add_irrep_permutation_rows(
        manifold: RepresentativeManifoldData,
        representative_cell: CellData,
        permutation: list[int],
        metadata: dict[str, Any],
    ) -> None:
        local_labels = cell_projection_irrep_labels(representative_cell)
        label_to_manifold_index = {
            label: idx for idx, label in enumerate(manifold.canonical_irrep_labels)
        }
        for cycle in permutation_cycles(permutation):
            if len(cycle) <= 1:
                continue
            mapped_cycle = [label_to_manifold_index[local_labels[idx]] for idx in cycle]
            for idx in range(len(mapped_cycle) - 1):
                left_idx = mapped_cycle[idx]
                right_idx = mapped_cycle[idx + 1]
                row = [0 for _ in range(len(variable_index))]
                row[variable_index[(manifold.label, left_idx)]] += 1
                row[variable_index[(manifold.label, right_idx)]] -= 1
                push_unique_row(
                    rows,
                    row_meta,
                    seen_rows,
                    row,
                    {
                        "constraint": "exact_reciprocal_deck_monodromy",
                        "exact_manifold": manifold.label,
                        "cell": representative_cell.label,
                        "left_irrep": manifold.canonical_irrep_labels[left_idx],
                        "right_irrep": manifold.canonical_irrep_labels[right_idx],
                        **metadata,
                    },
                )

    def geometry_metadata(manifold: RepresentativeManifoldData) -> dict[str, Any]:
        return dict(manifold.metadata.get("geometry_metadata", {}))

    def endpoint_deck_source_line_shifts(
        manifold: RepresentativeManifoldData,
    ) -> list[tuple[str, str, tuple[int, int, int]]]:
        metadata = geometry_metadata(manifold)
        source_seed_labels: set[str] = {
            str(label)
            for label in metadata.get("maximal_line_boundary_seed_labels", ())
        }
        if not source_seed_labels:
            return []
        representative_cell = cells[manifold.representative_cell_index]
        if int(representative_cell.nfree) != 0:
            raise ValueError(f"endpoint deck monodromy target {manifold.label} is not a point")
        point = list(representative_cell.kv.constant_vector)
        source_line_labels: set[str] = set()
        containing_cell_labels: set[str] = set()
        shifts: list[tuple[str, str, tuple[int, int, int]]] = []
        seen_shifts: set[tuple[int, int, int]] = set()
        for source_manifold in reference_manifolds:
            if int(source_manifold.nfree) != 1:
                continue
            source_metadata = geometry_metadata(source_manifold)
            source_line_seed_labels = {
                str(label)
                for label in source_metadata.get("source_seed_base_labels", ())
            }
            if not (source_seed_labels & source_line_seed_labels):
                continue
            source_line_labels.add(source_manifold.label)
            for source_cell_index in source_manifold.equivalent_cell_indices:
                source_cell = cells[source_cell_index]
                if not point_lies_in_exact_cell_closure(point, source_cell):
                    continue
                containing_cell_labels.add(source_cell.label)
                for generator in periodic_parameter_generators(source_cell.kv):
                    reciprocal_shift = tuple(int(value) for value in generator["reciprocal_shift"])
                    if not any(value != 0 for value in reciprocal_shift):
                        continue
                    if reciprocal_shift in seen_shifts:
                        continue
                    seen_shifts.add(reciprocal_shift)
                    shifts.append((source_manifold.label, source_cell.label, reciprocal_shift))
        if not source_line_labels:
            raise ValueError(
                f"endpoint deck monodromy for {manifold.label} did not find any exact source line "
                f"for seed labels {sorted(source_seed_labels)}"
            )
        if not containing_cell_labels:
            raise ValueError(
                f"endpoint deck monodromy for {manifold.label} found exact source lines "
                f"{sorted(source_line_labels)} but no source local cell closure containing the endpoint"
            )
        if not shifts:
            raise ValueError(
                f"endpoint deck monodromy for {manifold.label} found source local cells "
                f"{sorted(containing_cell_labels)} but no nonzero reciprocal deck shift"
            )
        return shifts

    def reciprocal_period_point_deck_source_shifts(
        manifold: RepresentativeManifoldData,
    ) -> list[tuple[str, str, tuple[int, int, int]]]:
        metadata = geometry_metadata(manifold)
        boundary_point_kinds = {str(kind) for kind in metadata.get("boundary_point_kinds", ())}
        if "reciprocal_period" not in boundary_point_kinds:
            return []
        source_manifold_labels: set[str] = {
            str(label)
            for label in metadata.get("boundary_source_manifold_labels", ())
        }
        source_seed_labels: set[str] = {
            str(label)
            for label in metadata.get("boundary_source_labels", ())
        }
        if not source_manifold_labels and not source_seed_labels:
            raise ValueError(
                f"reciprocal-period point deck monodromy for {manifold.label} has neither resolved "
                "boundary source manifold labels nor raw boundary source labels"
            )
        expanded_source_manifold_labels = set(source_manifold_labels)
        changed = True
        while changed:
            changed = False
            for source_manifold in reference_manifolds:
                source_metadata = geometry_metadata(source_manifold)
                source_labels_for_manifold = {
                    str(source_manifold.label),
                    str(source_manifold.base_label),
                    *[str(label) for label in source_manifold.k_labels],
                }
                if not (expanded_source_manifold_labels & source_labels_for_manifold):
                    continue
                for parent_label in source_metadata.get("boundary_source_manifold_labels", ()):
                    parent_label = str(parent_label)
                    if parent_label in expanded_source_manifold_labels:
                        continue
                    expanded_source_manifold_labels.add(parent_label)
                    changed = True
        representative_cell = cells[manifold.representative_cell_index]
        if int(representative_cell.nfree) != 0:
            raise ValueError(f"reciprocal-period deck monodromy target {manifold.label} is not a point")
        point = list(representative_cell.kv.constant_vector)
        source_labels: set[str] = set()
        containing_cell_labels: set[str] = set()
        shifts: list[tuple[str, str, tuple[int, int, int]]] = []
        seen_shifts: set[tuple[int, int, int]] = set()
        for source_manifold in reference_manifolds:
            if int(source_manifold.nfree) == 0:
                continue
            source_metadata = geometry_metadata(source_manifold)
            source_labels_for_manifold = {
                str(source_manifold.label),
                str(source_manifold.base_label),
                *[str(label) for label in source_manifold.k_labels],
            }
            source_seed_labels_for_manifold = {
                str(label)
                for label in source_metadata.get("source_seed_base_labels", ())
            }
            matched_resolved_source = bool(expanded_source_manifold_labels & source_labels_for_manifold)
            matched_line_period_source = (
                not source_manifold_labels
                and int(source_manifold.nfree) == 1
                and bool(source_seed_labels & source_seed_labels_for_manifold)
            )
            if not (matched_resolved_source or matched_line_period_source):
                continue
            source_labels.add(source_manifold.label)
            for source_cell_index in source_manifold.equivalent_cell_indices:
                source_cell = cells[source_cell_index]
                if not point_lies_in_exact_cell_closure(point, source_cell):
                    continue
                containing_cell_labels.add(source_cell.label)
                for generator in periodic_parameter_generators(source_cell.kv):
                    reciprocal_shift = tuple(int(value) for value in generator["reciprocal_shift"])
                    if not any(value != 0 for value in reciprocal_shift):
                        continue
                    if reciprocal_shift in seen_shifts:
                        continue
                    seen_shifts.add(reciprocal_shift)
                    shifts.append((source_manifold.label, source_cell.label, reciprocal_shift))
        if not source_labels:
            raise ValueError(
                f"reciprocal-period point deck monodromy for {manifold.label} did not find any exact source "
                f"manifold for resolved labels {sorted(source_manifold_labels)} "
                f"or line-period seed labels {sorted(source_seed_labels)}"
            )
        if not containing_cell_labels:
            raise ValueError(
                f"reciprocal-period point deck monodromy for {manifold.label} found exact sources "
                f"{sorted(source_labels)} but no source local cell closure containing the point"
            )
        if not shifts:
            raise ValueError(
                f"reciprocal-period point deck monodromy for {manifold.label} found source local cells "
                f"{sorted(containing_cell_labels)} but no nonzero reciprocal deck shift"
            )
        return shifts

    for manifold in manifolds:
        representative_cell = cells[manifold.representative_cell_index]
        alpha_base = cell_sample_parameters(representative_cell, point_group_data)

        for generator in periodic_parameter_generators(representative_cell.kv):
            reciprocal_shift = tuple(int(value) for value in generator["reciprocal_shift"])
            # A pure reciprocal-lattice deck shift acts internally on the
            # multiplicity vector only when it is an intrinsic period of this
            # exact k-manifold.  Points have no internal deck generator; lines
            # only have their line-period shift; planes have their two in-plane
            # shifts.  The twist must also be a one-dimensional character of the
            # stored projective table, otherwise it changes cocycle section
            # rather than permuting labels inside this table.
            if not reciprocal_shift_twist_is_little_group_character(
                representative_cell.basis,
                list(reciprocal_shift),
                point_group_data,
            ):
                continue
            if len(representative_cell.basis.irreps) <= 1:
                continue
            permutation = irrep_reciprocal_monodromy_permutation_at_same_kpoint(
                representative_cell.basis,
                alpha_base,
                list(reciprocal_shift),
                point_group_data,
                context=f"exact reciprocal deck monodromy for {manifold.label}",
            )
            add_irrep_permutation_rows(
                manifold,
                representative_cell,
                permutation,
                {
                    "constraint": "exact_reciprocal_deck_monodromy",
                    "monodromy_source": "reciprocal_lattice_deck_transform",
                    "reciprocal_shift": [int(value) for value in reciprocal_shift],
                },
            )

        if int(manifold.nfree) == 0:
            for source_manifold_label, source_cell_label, reciprocal_shift in (
                reciprocal_period_point_deck_source_shifts(manifold)
            ):
                if not reciprocal_shift_twist_is_little_group_character(
                    representative_cell.basis,
                    list(reciprocal_shift),
                    point_group_data,
                ):
                    continue
                if len(representative_cell.basis.irreps) <= 1:
                    continue
                permutation = irrep_reciprocal_monodromy_permutation_at_same_kpoint(
                    representative_cell.basis,
                    alpha_base,
                    list(reciprocal_shift),
                    point_group_data,
                    context=(
                        f"reciprocal-period point deck monodromy for {manifold.label} "
                        f"from {source_manifold_label}"
                    ),
                )
                add_irrep_permutation_rows(
                    manifold,
                    representative_cell,
                    permutation,
                    {
                        "constraint": "exact_reciprocal_deck_monodromy",
                        "monodromy_source": "reciprocal_period_point_boundary",
                        "source_manifold": source_manifold_label,
                        "source_cell": source_cell_label,
                        "reciprocal_shift": [int(value) for value in reciprocal_shift],
                    },
                )

            # Endpoint monodromy is fixed by the actual deck transformation of a
            # source line whose closure contains this point.  The provenance tag
            # of the boundary point is not the constraint; the nonzero reciprocal
            # period of the source line is.
            for source_manifold_label, source_cell_label, reciprocal_shift in endpoint_deck_source_line_shifts(manifold):
                if not reciprocal_shift_twist_is_little_group_character(
                    representative_cell.basis,
                    list(reciprocal_shift),
                    point_group_data,
                ):
                    raise ValueError(
                        f"line-boundary monodromy for {manifold.label} from "
                        f"{source_manifold_label} has a shift {reciprocal_shift} that is not a "
                        "same-table projective character twist"
                    )
                permutation = irrep_reciprocal_monodromy_permutation_at_same_kpoint(
                    representative_cell.basis,
                    alpha_base,
                    list(reciprocal_shift),
                    point_group_data,
                    context=(
                        f"line-boundary monodromy for {manifold.label} "
                        f"from {source_manifold_label}"
                    ),
                )
                add_irrep_permutation_rows(
                    manifold,
                    representative_cell,
                    permutation,
                    {
                        "constraint": "exact_reciprocal_deck_monodromy",
                        "monodromy_source": "line_boundary_point",
                        "source_line_manifold": source_manifold_label,
                        "source_line_cell": source_cell_label,
                        "reciprocal_shift": [int(value) for value in reciprocal_shift],
                    },
                )

    return rows, row_meta


def build_paper_path_carrier_monodromy_rows(
    manifolds: list[RepresentativeManifoldData],
    cells: list[CellData],
    variable_index: dict[tuple[str, int], int],
    point_group_data: PointGroupData,
):
    rows = []
    row_meta = []
    seen_rows: dict[tuple[int, ...], int] = {}
    permutation_cache: dict[tuple[str, tuple[int, ...]], tuple[list[int], list[Fraction]]] = {}

    for manifold in manifolds:
        metadata = manifold.metadata
        if not bool(metadata.get("paper_path_monodromy_required", False)):
            continue
        representative_cell = cells[manifold.representative_cell_index]
        reciprocal_shifts = {
            tuple(int(component) for component in shift)
            for shift in metadata.get("paper_branch_monodromy_reciprocal_shifts", ())
        }
        if not reciprocal_shifts:
            raise ValueError(
                f"paper path monodromy carrier {manifold.label} has no reciprocal period shift"
            )
        alpha_base = cell_sample_parameters(representative_cell, point_group_data)
        local_labels = cell_projection_irrep_labels(representative_cell)
        label_to_manifold_index = {
            label: idx for idx, label in enumerate(manifold.canonical_irrep_labels)
        }
        for reciprocal_shift in sorted(reciprocal_shifts):
            stage_log(
                "paper path carrier monodromy shift: "
                f"{manifold.label}, cell={representative_cell.label}, "
                f"shift={tuple(int(value) for value in reciprocal_shift)}, "
                f"irreps={len(representative_cell.basis.irreps)}"
            )
            cache_key = (representative_cell.label, tuple(int(value) for value in reciprocal_shift))
            if cache_key in permutation_cache:
                permutation, parameter_shift = permutation_cache[cache_key]
            else:
                parameter_shift = parameter_shift_for_reciprocal_shift(
                    representative_cell.kv,
                    reciprocal_shift,
                    context=f"paper path carrier monodromy for {manifold.label}",
                )
                stage_log(
                    "paper path carrier monodromy permutation: "
                    f"{manifold.label}, cell={representative_cell.label}, "
                    f"shift={tuple(int(value) for value in reciprocal_shift)}, "
                    f"irreps={len(representative_cell.basis.irreps)}"
                )
                alpha_shifted = alpha_base[:]
                for idx, delta in enumerate(parameter_shift):
                    alpha_shifted[idx] += delta
                realized_shift = tuple(
                    int(value)
                    for value in integer_parameter_transport_shift(
                        representative_cell.kv,
                        alpha_shifted,
                        alpha_base,
                    )
                )
                if realized_shift != tuple(int(value) for value in reciprocal_shift):
                    raise ValueError(
                        f"paper path carrier monodromy for {manifold.label} realized shift "
                        f"{realized_shift}, expected {reciprocal_shift}"
                    )
                permutation = irrep_monodromy_shift_permutation_at_kpoint(
                    representative_cell.basis,
                    alpha_shifted,
                    alpha_base,
                    point_group_data,
                )
                permutation_cache[cache_key] = (permutation, parameter_shift)
            for cycle in permutation_cycles(permutation):
                if len(cycle) <= 1:
                    continue
                mapped_cycle = [label_to_manifold_index[local_labels[idx]] for idx in cycle]
                for idx in range(len(mapped_cycle) - 1):
                    left_idx = mapped_cycle[idx]
                    right_idx = mapped_cycle[idx + 1]
                    row = [0 for _ in range(len(variable_index))]
                    row[variable_index[(manifold.label, left_idx)]] += 1
                    row[variable_index[(manifold.label, right_idx)]] -= 1
                    push_unique_row(
                        rows,
                        row_meta,
                        seen_rows,
                        row,
                        {
                            "constraint": "paper_path_carrier_monodromy",
                            "monodromy_source": "paper_carrier_line_boundary",
                            "exact_manifold": manifold.label,
                            "cell": representative_cell.label,
                            "paper_path_label": metadata.get("paper_path_label"),
                            "paper_path_uid": metadata.get("paper_path_uid"),
                            "paper_branch_key": metadata.get("paper_branch_key"),
                            "left_irrep": manifold.canonical_irrep_labels[left_idx],
                            "right_irrep": manifold.canonical_irrep_labels[right_idx],
                            "parameter_shift": [str(value) for value in parameter_shift],
                            "reciprocal_shift": [int(value) for value in reciprocal_shift],
                        },
                    )

    return rows, row_meta


def build_nonmaximal_exact_segment_glue_rows(
    manifolds: list[RepresentativeManifoldData],
    cells: list[CellData],
    cover_payloads: list[dict[str, Any]],
    variable_index: dict[tuple[str, int], int],
    point_group_data: PointGroupData,
):
    rows = []
    row_meta = []
    seen_rows: dict[tuple[int, ...], int] = {}

    def branch_glue_key(manifold: RepresentativeManifoldData) -> str:
        branch_key = manifold.metadata.get("paper_branch_key")
        if branch_key is None:
            return str(manifold.metadata["paper_path_uid"])
        return str(branch_key).rsplit("|interval=", 1)[0]

    def paper_interval_segment_descriptor(manifold: RepresentativeManifoldData) -> list[str] | None:
        segment_descriptor = manifold.metadata.get("segment_descriptor")
        if segment_descriptor is None:
            return None
        return list(segment_descriptor)

    grouped: dict[tuple[str, str, str], list[RepresentativeManifoldData]] = defaultdict(list)
    for manifold in manifolds:
        parent_exact_label = manifold.metadata.get("parent_exact_label")
        paper_path_uid = manifold.metadata.get("paper_path_uid")
        segment_descriptor = paper_interval_segment_descriptor(manifold)
        if parent_exact_label is None or paper_path_uid is None or segment_descriptor is None:
            continue
        grouped[
            (str(parent_exact_label), str(paper_path_uid), branch_glue_key(manifold))
        ].append(manifold)

    for (parent_exact_label, paper_path_uid, branch_key), family_manifolds in sorted(grouped.items()):
        if len(family_manifolds) <= 1:
            continue
        family_manifolds = sorted(
            family_manifolds,
            key=lambda manifold: tuple(paper_interval_segment_descriptor(manifold) or ()),
        )
        reference = family_manifolds[0]
        reference_cell = cells[reference.representative_cell_index]
        for manifold in family_manifolds[1:]:
            representative_cell = cells[manifold.representative_cell_index]
            permutation = exact_manifold_generic_point_permutation(
                reference_cell,
                representative_cell,
                point_group_data,
            )
            for manifold_irrep_idx, reference_irrep_idx in enumerate(permutation):
                row = [0 for _ in range(len(variable_index))]
                row[variable_index[(manifold.label, manifold_irrep_idx)]] += 1
                row[variable_index[(reference.label, reference_irrep_idx)]] -= 1
                push_unique_row(
                    rows,
                    row_meta,
                    seen_rows,
                    row,
                        {
                            "constraint": "nonmaximal_exact_segment_glue",
                            "parent_exact_manifold": parent_exact_label,
                            "paper_path_uid": paper_path_uid,
                            "paper_branch_glue_key": branch_key,
                            "reference_segment_manifold": reference.label,
                            "exact_manifold": manifold.label,
                            "reference_segment_descriptor": list(
                                paper_interval_segment_descriptor(reference) or ()
                            ),
                            "segment_descriptor": list(
                                paper_interval_segment_descriptor(manifold) or ()
                            ),
                    },
                )
    return rows, row_meta


def build_full_c_from_manifolds(
    manifolds: list[RepresentativeManifoldData],
    cover_payloads: list[dict[str, Any]],
    maximal_labels: list[str],
    cells: list[CellData],
    point_group_data: PointGroupData,
    *,
    projected_paper_maximal_labels: list[str],
    projected_exact_by_paper: dict[str, str],
    reference_manifolds: list[RepresentativeManifoldData] | None = None,
) -> dict[str, Any]:
    variables = []
    variable_index: dict[tuple[str, int], int] = {}
    maximal_label_set = set(maximal_labels)

    for manifold in manifolds:
        representative_cell = cells[manifold.representative_cell_index]
        for irrep_idx, irrep_label in enumerate(manifold.canonical_irrep_labels):
            variable_index[(manifold.label, irrep_idx)] = len(variables)
            variables.append(
                {
                    "label": f"{manifold.label}:{irrep_label}",
                    "manifold": manifold.label,
                    "nfree": manifold.nfree,
                    "k_label": representative_cell.k_label,
                    "cell": representative_cell.label,
                    "irrep": irrep_label,
                    "is_maximal": manifold.label in maximal_label_set,
                }
            )

    rows = []
    row_meta = []
    seen_rows: dict[tuple[int, ...], int] = {}
    manifold_by_label = {manifold.label: manifold for manifold in manifolds}
    right_endpoint_target_monodromy_cache: dict[tuple[str, tuple[int, ...]], list[int]] = {}

    def right_endpoint_target_variable_index(
        payload: dict[str, Any],
        target_irrep_idx: int,
    ) -> tuple[int, dict[str, Any]]:
        if (
            not bool(payload.get("paper_path_monodromy_required", False))
            or str(payload.get("paper_endpoint_side")) != "right"
        ):
            return target_irrep_idx, {}
        target_manifold = manifold_by_label[str(payload["target_manifold"])]
        if not bool(target_manifold.metadata.get("paper_branch_full_period", False)):
            return target_irrep_idx, {}
        representative_cell = cells[target_manifold.representative_cell_index]
        reciprocal_shifts = {
            tuple(int(component) for component in shift)
            for shift in target_manifold.metadata.get("paper_branch_monodromy_reciprocal_shifts", ())
        }
        if not reciprocal_shifts:
            raise ValueError(
                f"right endpoint monodromy target {target_manifold.label} is a full-period "
                "paper branch but is missing explicit paper_branch_monodromy_reciprocal_shifts"
            )
        reciprocal_shift = unique_element(
            sorted(reciprocal_shifts),
            context=f"right endpoint monodromy shift for {target_manifold.label}",
        )
        cache_key = (target_manifold.label, reciprocal_shift)
        if cache_key not in right_endpoint_target_monodromy_cache:
            parameter_shift = parameter_shift_for_reciprocal_shift(
                representative_cell.kv,
                reciprocal_shift,
                context=f"right endpoint target monodromy for {target_manifold.label}",
            )
            alpha_base = cell_sample_parameters(representative_cell, point_group_data)
            alpha_shifted = alpha_base[:]
            for idx, delta in enumerate(parameter_shift):
                alpha_shifted[idx] += delta
            realized_shift = tuple(
                int(value)
                for value in integer_parameter_transport_shift(
                    representative_cell.kv,
                    alpha_shifted,
                    alpha_base,
                )
            )
            if realized_shift != reciprocal_shift:
                raise ValueError(
                    f"right endpoint target monodromy for {target_manifold.label} realized "
                    f"shift {realized_shift}, expected {reciprocal_shift}"
                )
            right_endpoint_target_monodromy_cache[cache_key] = irrep_monodromy_shift_permutation_at_kpoint(
                representative_cell.basis,
                alpha_shifted,
                alpha_base,
                point_group_data,
            )
        permutation = right_endpoint_target_monodromy_cache[cache_key]
        return int(permutation[int(target_irrep_idx)]), {
            "target_endpoint_monodromy_reciprocal_shift": [int(value) for value in reciprocal_shift],
            "target_endpoint_monodromy_local_irrep": target_irrep_idx,
            "target_endpoint_monodromy_variable_irrep": int(permutation[int(target_irrep_idx)]),
        }

    def target_irrep_row_scale(
        payload: dict[str, Any],
        target_irrep_idx: int,
    ) -> int:
        target_manifold = manifold_by_label[str(payload["target_manifold"])]
        representative_cell = cells[target_manifold.representative_cell_index]
        representative_labels = manifold_representative_irrep_labels(
            target_manifold,
            representative_cell,
        )
        if target_irrep_idx < 0 or target_irrep_idx >= len(representative_labels):
            raise ValueError(
                f"target irrep index {target_irrep_idx} is out of range for "
                f"representative manifold {target_manifold.label}"
            )
        target_label = str(payload["target_irreps"][target_irrep_idx])
        if str(representative_labels[target_irrep_idx]) != target_label:
            try:
                representative_idx = unique_element(
                    [
                        idx
                        for idx, label in enumerate(representative_labels)
                        if str(label) == target_label
                    ],
                    context=(
                        f"target irrep {target_label} representative-basis index "
                        f"for manifold {target_manifold.label}"
                    ),
                )
            except ValueError as exc:
                raise ValueError(
                    f"target irrep {target_label} is not aligned with representative "
                    f"labels {representative_labels} of manifold {target_manifold.label}"
                ) from exc
        else:
            representative_idx = target_irrep_idx
        return projective_character_normalization(
            representative_cell.basis.irreps[int(representative_idx)]
        )

    stage_log(f"assembling compatibility payload rows: {len(cover_payloads)} payloads")
    for payload in cover_payloads:
        for target_irrep_idx, target_irrep in enumerate(payload["target_irreps"]):
            row = [0 for _ in range(len(variables))]
            target_variable_irrep_idx, target_monodromy_meta = right_endpoint_target_variable_index(
                payload,
                target_irrep_idx,
            )
            row_scale = target_irrep_row_scale(payload, target_irrep_idx)
            row[variable_index[(payload["target_manifold"], target_variable_irrep_idx)]] += row_scale
            for source_irrep_idx, _ in enumerate(payload["source_irreps"]):
                row[variable_index[(payload["source_manifold"], source_irrep_idx)]] -= payload["matrix"][target_irrep_idx][source_irrep_idx]
            if payload.get("compatibility_constraint_kind") == "generic_top_dimensional_compatibility":
                meta = {
                    "constraint": "generic_top_dimensional_compatibility",
                    "source_manifold": payload["source_manifold"],
                    "target_manifold": payload["target_manifold"],
                    "source_cell": payload["source_cell"],
                    "target_cell": payload["target_cell"],
                    "source_k_label": payload["source_k_label"],
                    "target_k_label": payload["target_k_label"],
                    "irrep": target_irrep,
                    "target_irrep_row_scale": row_scale,
                    "exact_payload_family_key": list(exact_payload_family_key(payload)),
                    "branch_candidate_metadata": payload["branch_candidate_metadata"],
                    "equivalent_branch_candidates": list(payload["equivalent_branch_candidates"]),
                    "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
                    "equivalent_common_point_branch_pairs": list(payload["equivalent_common_point_branch_pairs"]),
                    "equivalent_local_realizations": list(payload["equivalent_local_realizations"]),
                    **target_monodromy_meta,
                }
            else:
                meta = {
                    "constraint": "compatibility",
                    "source_manifold": payload["source_manifold"],
                    "target_manifold": payload["target_manifold"],
                    "source_cell": payload["source_cell"],
                    "target_cell": payload["target_cell"],
                    "source_k_label": payload["source_k_label"],
                    "target_k_label": payload["target_k_label"],
                    "irrep": target_irrep,
                    "target_irrep_row_scale": row_scale,
                    "paper_left_maximal": payload["paper_left_maximal"],
                    "paper_right_maximal": payload["paper_right_maximal"],
                    "paper_path_label": payload["paper_path_label"],
                    "paper_path_uid": payload["paper_path_uid"],
                    "paper_path_dim": payload["paper_path_dim"],
                    "paper_path_family_member_records": payload["paper_path_family_member_records"],
                    "paper_path_shared_copy_indices": payload["paper_path_shared_copy_indices"],
                    "paper_path_shared_copy_affine_uids": payload["paper_path_shared_copy_affine_uids"],
                    "paper_left_endpoint_copy_indices": payload["paper_left_endpoint_copy_indices"],
                    "paper_left_endpoint_copy_affine_uids": payload["paper_left_endpoint_copy_affine_uids"],
                    "paper_right_endpoint_copy_indices": payload["paper_right_endpoint_copy_indices"],
                    "paper_right_endpoint_copy_affine_uids": payload["paper_right_endpoint_copy_affine_uids"],
                    "paper_compatibility_relation_set_count": payload["paper_compatibility_relation_set_count"],
                    "paper_endpoint_side": payload["paper_endpoint_side"],
                    "paper_endpoint_has_immediate_boundary_carrier": payload["paper_endpoint_has_immediate_boundary_carrier"],
                    "paper_endpoint_boundary_relabeling_required": payload["paper_endpoint_boundary_relabeling_required"],
                    "source_normalization_witness_ops": payload.get("source_normalization_witness_ops"),
                    "source_normalization_fixed_permutation": payload.get("source_normalization_fixed_permutation"),
                    "source_normalization_endpoint_lift_permutation": payload.get("source_normalization_endpoint_lift_permutation"),
                    "source_normalization_permutation": payload.get("source_normalization_permutation"),
                    "exact_payload_family_key": list(exact_payload_family_key(payload)),
                    "branch_candidate_metadata": payload["branch_candidate_metadata"],
                    "equivalent_branch_candidates": list(payload["equivalent_branch_candidates"]),
                    "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
                    "equivalent_common_point_branch_pairs": list(payload["equivalent_common_point_branch_pairs"]),
                    "equivalent_local_realizations": list(payload["equivalent_local_realizations"]),
                    "equivalent_compatibility_families": [],
                    **target_monodromy_meta,
                }
            push_unique_row(
                rows,
                row_meta,
                seen_rows,
                row,
                meta,
            )
    stage_log(f"assembled compatibility payload rows: {len(rows)} unique rows")

    stage_log("assembling nonmaximal segment-glue rows")
    segment_glue_rows, segment_glue_meta = build_nonmaximal_exact_segment_glue_rows(
        manifolds,
        cells,
        cover_payloads,
        variable_index,
        point_group_data,
    )
    rows.extend(segment_glue_rows)
    row_meta.extend(segment_glue_meta)
    stage_log(f"assembled nonmaximal segment-glue rows: {len(segment_glue_rows)} rows")

    stage_log("assembling paper path carrier monodromy rows")
    path_carrier_monodromy_rows, path_carrier_monodromy_meta = build_paper_path_carrier_monodromy_rows(
        manifolds,
        cells,
        variable_index,
        point_group_data,
    )
    rows.extend(path_carrier_monodromy_rows)
    row_meta.extend(path_carrier_monodromy_meta)
    stage_log(f"assembled paper path carrier monodromy rows: {len(path_carrier_monodromy_rows)} rows")

    stage_log("assembling exact reciprocal deck monodromy rows")
    monodromy_rows, monodromy_meta = build_exact_reciprocal_deck_monodromy_rows(
        manifolds,
        cells,
        variable_index,
        point_group_data,
        reference_manifolds=reference_manifolds,
    )
    rows.extend(monodromy_rows)
    row_meta.extend(monodromy_meta)
    stage_log(f"assembled exact reciprocal deck monodromy rows: {len(monodromy_rows)} rows")

    stage_log("assembling paper maximal band-count rows")
    band_count_rows, band_count_meta = build_paper_maximal_exact_band_count_rows(
        manifolds,
        maximal_labels,
        cells,
        variable_index,
    )
    rows.extend(band_count_rows)
    row_meta.extend(band_count_meta)
    stage_log(f"assembled paper maximal band-count rows: {len(band_count_rows)} rows")

    paper_projected_variables: list[dict[str, Any]] = []
    paper_maximal_variable_indices: list[int] = []
    for paper_label in projected_paper_maximal_labels:
        if paper_label not in projected_exact_by_paper:
            raise ValueError(
                f"paper maximal manifold {paper_label} does not map onto any exact solver manifold"
            )
        exact_label = projected_exact_by_paper[paper_label]
        if exact_label not in manifold_by_label:
            raise ValueError(
                f"paper maximal manifold {paper_label} maps to missing exact solver manifold {exact_label}"
            )
        manifold = manifold_by_label[exact_label]
        representative_cell = cells[manifold.representative_cell_index]
        for irrep_idx, irrep_label in enumerate(manifold.canonical_irrep_labels):
            paper_maximal_variable_indices.append(variable_index[(exact_label, irrep_idx)])
            paper_projected_variables.append(
                {
                    "label": f"{paper_label}:{irrep_label}",
                    "manifold": paper_label,
                    "paper_manifold": paper_label,
                    "exact_manifold": exact_label,
                    "nfree": manifold.nfree,
                    "k_label": representative_cell.k_label,
                    "cell": representative_cell.label,
                    "irrep": irrep_label,
                    "is_maximal": True,
                }
            )
    exact_nonmaximal_manifolds = [
        manifold.label for manifold in manifolds if manifold.label not in maximal_label_set
    ]
    row_constraint_counts = Counter(str(meta["constraint"]) for meta in row_meta)

    return {
        "variable_layer": "exact_top_manifold",
        "exact_variable_layer": "exact_top_manifold",
        "projected_variable_layer": "paper_maximal",
        "variables": variables,
        "paper_maximal_manifolds": list(projected_paper_maximal_labels),
        "exact_nonmaximal_manifolds": exact_nonmaximal_manifolds,
        "paper_maximal_variable_indices": paper_maximal_variable_indices[:],
        "paper_projected_variables": paper_projected_variables,
        "c_matrix": rows,
        "row_meta": row_meta,
        "debug_summary": {
            "exact_variable_count": len(variables),
            "paper_projected_variable_count": len(paper_projected_variables),
            "compatibility_row_count": row_constraint_counts.get("compatibility", 0),
            "exact_reciprocal_deck_monodromy_row_count": row_constraint_counts.get(
                "exact_reciprocal_deck_monodromy",
                0,
            ),
            "nonmaximal_exact_segment_glue_row_count": row_constraint_counts.get(
                "nonmaximal_exact_segment_glue",
                0,
            ),
            "paper_maximal_exact_band_count_row_count": row_constraint_counts.get(
                "paper_maximal_exact_band_count",
                0,
            ),
            "total_row_count": len(rows),
            "row_constraint_counts": dict(sorted(row_constraint_counts.items())),
        },
    }


def build_general_manifold_c(
    raw: dict[str, Any],
    cells: list[CellData],
    grouped_cell_indices: list[list[int]],
    point_group_data: PointGroupData,
    primitive_ops: tuple[SymOpData, ...],
    *,
    include_web_display: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    stage_t0 = time.perf_counter()
    stage_log("building representative exact manifolds")
    manifolds, manifold_group = build_representative_manifolds(
        raw,
        cells,
        point_group_data,
        grouped_cell_indices,
    )
    stage_log(
        f"representative exact manifolds: {len(manifolds)} "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    stage_t0 = time.perf_counter()
    stage_log("building paper minimal graph")
    coarse_group, paper_minimal_graph = build_paper_bandpaths_from_raw(raw)
    stage_log(
        "paper minimal graph: "
        f"{len(paper_minimal_graph['maximal_manifolds'])} maximal, "
        f"{sum(len(v) for v in paper_minimal_graph['direct_paths'].values())} direct-path records, "
        f"{sum(len(v) for v in paper_minimal_graph['independent_paths'].values())} independent-path records "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    paper_maximal_labels_coarse = [
        str(entry["label"])
        for entry in paper_minimal_graph["maximal_manifolds"]
    ]
    paper_to_exact_maximal_label = paper_maximal_exact_label_map(
        coarse_group,
        paper_minimal_graph,
        manifolds,
        cells,
    )
    if len(set(paper_to_exact_maximal_label.values())) != len(paper_to_exact_maximal_label):
        raise ValueError(
            f"paper maximal -> exact mapping is not one-to-one: {paper_to_exact_maximal_label}"
        )
    paper_exact_maximal_labels = sorted(
        paper_to_exact_maximal_label[paper_label]
        for paper_label in paper_maximal_labels_coarse
    )
    stage_t0 = time.perf_counter()
    stage_log("lifting paper families to exact payloads")
    selected_payloads, display_payloads, paper_minimal_graph, solver_base_manifolds = build_selected_minimal_manifold_payloads(
        raw,
        manifolds,
        cells,
        point_group_data,
        primitive_ops,
        paper_minimal_graph,
        coarse_group,
        paper_exact_maximal_labels,
        include_direct_display=include_web_display,
    )
    stage_log(
        f"selected exact payloads: {len(selected_payloads)} "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    stage_t0 = time.perf_counter()
    stage_log("building generic top-dimensional compatibility payloads")
    generic_top_payloads = build_generic_top_dimensional_compatibility_payloads(
        manifolds,
        cells,
        point_group_data,
        primitive_ops,
        paper_exact_maximal_labels,
    )
    selected_payloads.extend(generic_top_payloads)
    stage_log(
        f"generic top-dimensional compatibility payloads: {len(generic_top_payloads)} "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    stage_t0 = time.perf_counter()
    stage_log("building solver manifold layer")
    solver_manifolds, solver_payloads = build_solver_manifolds_and_payloads(
        solver_base_manifolds,
        selected_payloads,
        paper_exact_maximal_labels,
        paper_to_exact_maximal_label,
        cells,
        point_group_data,
        primitive_ops,
        workers=workers,
    )
    stage_log(
        f"solver manifolds: {len(solver_manifolds)}, solver payloads: {len(solver_payloads)} "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    stage_t0 = time.perf_counter()
    stage_log("assembling compatibility matrix C")
    result = build_full_c_from_manifolds(
        solver_manifolds,
        solver_payloads,
        paper_exact_maximal_labels,
        cells,
        point_group_data,
        projected_paper_maximal_labels=paper_maximal_labels_coarse,
        projected_exact_by_paper=paper_to_exact_maximal_label,
        reference_manifolds=manifolds,
    )
    stage_log(
        "assembled C: "
        f"{len(result['c_matrix'])} rows x {len(result['variables'])} exact variables, "
        f"{len(result['paper_projected_variables'])} projected paper-maximal variables "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    paper_payloads = [
        payload
        for payload in selected_payloads
        if payload.get("compatibility_constraint_kind") != "generic_top_dimensional_compatibility"
    ]
    paper_pair_compatibility_families = serialize_paper_pair_compatibility_families(
        paper_payloads
    )
    paper_display_compatibility_families = serialize_paper_pair_compatibility_families(
        display_payloads
    )
    result["manifold_layer"] = {
        "source": "exact primitive k-manifolds",
        "metadata": dict(manifold_group["metadata"]),
        "paper_maximal_manifolds": paper_maximal_labels_coarse,
        "paper_direct_paths": dict(paper_minimal_graph["direct_paths"]),
        "paper_independent_paths": dict(paper_minimal_graph["independent_paths"]),
        "paper_direct_connections": dict(paper_minimal_graph.get("direct_connections", {})),
        "paper_independent_connections": dict(paper_minimal_graph.get("independent_connections", {})),
        "paper_nonpoint_maximal_manifolds": [
            str(entry["label"])
            for entry in paper_minimal_graph["maximal_manifolds"]
            if int(entry["dim"]) > 0
        ],
        "paper_to_exact_maximal_manifold_map": dict(sorted(paper_to_exact_maximal_label.items())),
        "manifolds": [serialize_manifold_for_output(manifold, cells) for manifold in manifolds],
        "solver_manifolds": [serialize_manifold_for_output(manifold, cells) for manifold in solver_manifolds],
        "selected_path_compatibility_payloads": [
            serialize_selected_path_payload(payload)
            for payload in selected_payloads
        ],
        "paper_pair_compatibility_families": paper_pair_compatibility_families,
        "paper_display_compatibility_families": paper_display_compatibility_families,
        "paper_minimal_graph": paper_minimal_graph,
    }
    result["debug_summary"].update(
        {
            "cell_count": len(cells),
            "representative_exact_manifold_count": len(manifolds),
            "solver_manifold_count": len(solver_manifolds),
            "paper_maximal_count": len(paper_maximal_labels_coarse),
            "paper_direct_pair_count": len(paper_minimal_graph["direct_paths"]),
            "paper_direct_record_count": sum(len(v) for v in paper_minimal_graph["direct_paths"].values()),
            "paper_independent_pair_count": len(paper_minimal_graph["independent_paths"]),
            "paper_independent_record_count": sum(len(v) for v in paper_minimal_graph["independent_paths"].values()),
            "selected_payload_count": len(selected_payloads),
            "display_payload_count": len(display_payloads),
            "solver_payload_count": len(solver_payloads),
            "paper_pair_compatibility_family_count": len(paper_pair_compatibility_families),
            "paper_display_compatibility_family_count": len(paper_display_compatibility_families),
        }
    )
    return result


def little_group_identity_index(basis: BasisData) -> int:
    identity_rot = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for idx, op in enumerate(basis.little_group_ops):
        if op.rotation == identity_rot and all(value == 0 for value in op.translation):
            return idx
    raise ValueError("failed to find the identity little-group operation")


def irrep_dimension(basis: BasisData, irrep: IrrepData) -> int:
    identity_idx = little_group_identity_index(basis)
    chi = characters_at_alpha(irrep, basis.kv, [Fraction(0, 1) for _ in range(3)])[identity_idx]
    if abs(chi.imag) > 1e-8:
        raise ValueError(f"unexpected imaginary part in irrep dimension for {irrep.label}: {chi}")
    dim_float = chi.real
    dim = round(dim_float)
    if abs(dim_float - dim) > 1e-8:
        raise ValueError(f"unexpected non-integral irrep dimension for {irrep.label}: {dim_float}")
    return int(dim)


def serialize_selected_path_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("compatibility_constraint_kind") == "generic_top_dimensional_compatibility":
        return {
            "source_manifold": payload["source_manifold"],
            "target_manifold": payload["target_manifold"],
            "source_cell": payload["source_cell"],
            "target_cell": payload["target_cell"],
            "constraint": "generic_top_dimensional_compatibility",
            "source_k_label": payload["source_k_label"],
            "target_k_label": payload["target_k_label"],
            "source_irreps": payload["source_irreps"],
            "target_irreps": payload["target_irreps"],
            "exact_payload_family_key": list(exact_payload_family_key(payload)),
            "branch_candidate_metadata": payload["branch_candidate_metadata"],
            "equivalent_branch_candidates": payload["equivalent_branch_candidates"],
            "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
            "equivalent_common_point_branch_pairs": payload["equivalent_common_point_branch_pairs"],
            "equivalent_local_realizations": payload["equivalent_local_realizations"],
            "matrix": payload["matrix"],
        }
    return {
        "source_manifold": payload["source_manifold"],
        "target_manifold": payload["target_manifold"],
        "source_cell": payload["source_cell"],
        "target_cell": payload["target_cell"],
        "paper_left_maximal": payload["paper_left_maximal"],
        "paper_right_maximal": payload["paper_right_maximal"],
        "paper_path_label": payload["paper_path_label"],
        "paper_path_uid": payload["paper_path_uid"],
        "paper_path_dim": payload["paper_path_dim"],
        "paper_path_family_member_records": payload["paper_path_family_member_records"],
        "paper_path_shared_copy_indices": payload["paper_path_shared_copy_indices"],
        "paper_path_shared_copy_affine_uids": payload["paper_path_shared_copy_affine_uids"],
        "paper_path_orbit_copy_affine_uids": payload["paper_path_orbit_copy_affine_uids"],
        "paper_left_endpoint_copy_indices": payload["paper_left_endpoint_copy_indices"],
        "paper_left_endpoint_copy_affine_uids": payload["paper_left_endpoint_copy_affine_uids"],
        "paper_right_endpoint_copy_indices": payload["paper_right_endpoint_copy_indices"],
        "paper_right_endpoint_copy_affine_uids": payload["paper_right_endpoint_copy_affine_uids"],
        "paper_compatibility_relation_set_count": payload["paper_compatibility_relation_set_count"],
        "paper_endpoint_side": payload["paper_endpoint_side"],
        "paper_endpoint_has_immediate_boundary_carrier": payload["paper_endpoint_has_immediate_boundary_carrier"],
        "paper_endpoint_boundary_relabeling_required": payload["paper_endpoint_boundary_relabeling_required"],
        "exact_payload_family_key": list(exact_payload_family_key(payload)),
        "branch_candidate_metadata": payload["branch_candidate_metadata"],
        "equivalent_branch_candidates": payload["equivalent_branch_candidates"],
        "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
        "equivalent_common_point_branch_pairs": payload["equivalent_common_point_branch_pairs"],
        "equivalent_local_realizations": payload["equivalent_local_realizations"],
        "matrix": payload["matrix"],
    }


def serialize_exact_realization(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_manifold": payload["source_manifold"],
        "target_manifold": payload["target_manifold"],
        "source_cell": payload["source_cell"],
        "target_cell": payload["target_cell"],
        "source_irreps": payload["source_irreps"],
        "target_irreps": payload["target_irreps"],
        "branch_candidate_metadata": payload["branch_candidate_metadata"],
        "equivalent_branch_candidates": payload["equivalent_branch_candidates"],
        "common_point_branch_pair_metadata": payload["common_point_branch_pair_metadata"],
        "equivalent_common_point_branch_pairs": payload["equivalent_common_point_branch_pairs"],
        "equivalent_local_realizations": payload["equivalent_local_realizations"],
        "matrix": payload["matrix"],
    }


def stable_metadata_key(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(
            (str(key), stable_metadata_key(val))
            for key, val in sorted(value.items(), key=lambda item: str(item[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(stable_metadata_key(item) for item in value)
    return value


def paper_pair_compatibility_family_group_key(
    payload: dict[str, Any],
) -> tuple[Any, ...]:
    return (
        str(payload["paper_left_maximal"]),
        str(payload["paper_right_maximal"]),
        str(payload["paper_path_label"]),
        str(payload["paper_path_uid"]),
        int(payload["paper_path_dim"]),
        int(payload["paper_compatibility_relation_set_count"]),
        tuple(str(value) for value in payload["paper_path_shared_copy_affine_uids"]),
        tuple(str(value) for value in payload["paper_left_endpoint_copy_affine_uids"]),
        tuple(str(value) for value in payload["paper_right_endpoint_copy_affine_uids"]),
        exact_payload_family_key(payload),
    )


def serialize_paper_pair_compatibility_families(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Paper II.D / II.F organize compatibility information by maximal pair and
    # independent path family. Exact endpoint realizations are implementation
    # details and stay nested underneath the paper family rather than driving
    # the family list itself.
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for payload in payloads:
        key = paper_pair_compatibility_family_group_key(payload)
        if key not in grouped:
            grouped[key] = {
                "paper_left_maximal": payload["paper_left_maximal"],
                "paper_right_maximal": payload["paper_right_maximal"],
                "paper_path_label": payload["paper_path_label"],
                "paper_path_uid": payload["paper_path_uid"],
                "paper_path_dim": payload["paper_path_dim"],
                "paper_compatibility_relation_set_count": payload["paper_compatibility_relation_set_count"],
                "paper_path_shared_copy_indices": payload["paper_path_shared_copy_indices"],
                "paper_path_shared_copy_affine_uids": payload["paper_path_shared_copy_affine_uids"],
                "paper_left_endpoint_copy_indices": payload["paper_left_endpoint_copy_indices"],
                "paper_left_endpoint_copy_affine_uids": payload["paper_left_endpoint_copy_affine_uids"],
                "paper_right_endpoint_copy_indices": payload["paper_right_endpoint_copy_indices"],
                "paper_right_endpoint_copy_affine_uids": payload["paper_right_endpoint_copy_affine_uids"],
                "compatibility_relation_family_key": list(exact_payload_family_key(payload)),
                "endpoint_realizations": {
                    "left": [],
                    "right": [],
                },
            }
        endpoint_side = str(payload["paper_endpoint_side"])
        realization = serialize_exact_realization(payload)
        grouped_family = grouped[key]
        endpoint_realizations = grouped_family["endpoint_realizations"][endpoint_side]
        if realization not in endpoint_realizations:
            endpoint_realizations.append(realization)
    for grouped_family in grouped.values():
        for endpoint_side in ("left", "right"):
            grouped_family["endpoint_realizations"][endpoint_side].sort(
                key=stable_metadata_key
            )
    return [grouped[key] for key in sorted(grouped)]


def generate_c_from_exported_data(
    raw: dict[str, Any],
    *,
    msg_pkl: Path | None = None,
    include_web_display: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    total_t0 = time.perf_counter()
    stage_t0 = time.perf_counter()
    stage_log("rewriting primitive operations from msg.pkl")
    raw = rewrite_exported_payload_with_msg_ops(raw, msg_pkl=msg_pkl)
    stage_log(f"rewrote primitive operations (elapsed {time.perf_counter() - stage_t0:.2f}s)")
    point_group_data = PointGroupData.from_json(raw["point_group_data"])
    if "k_labels" not in raw or "primitive_spacegroup_ops" not in raw:
        raise ValueError("primitive data JSON must contain 'k_labels' and 'primitive_spacegroup_ops'")
    k_label_entries = raw["k_labels"]
    k_labels = [KLabelData.from_json(item) for item in k_label_entries]
    primitive_ops = tuple(SymOpData.from_json(op) for op in raw["primitive_spacegroup_ops"])
    k_labels_by_label = {k_label_entry.label: k_label_entry for k_label_entry in k_labels}
    if not raw_has_ssg_backend(raw):
        raise ValueError(
            "strict paper->C mainline requires representation backend metadata in raw['metadata']; "
            "no branch-construction path exists without backend metadata"
        )
    stage_t0 = time.perf_counter()
    stage_log("building k-label arm entries")
    arms_by_k_label = build_k_label_arm_entries(
        k_labels,
        primitive_ops,
        point_group_data,
    )
    arm_count = sum(len(arms) for arms in arms_by_k_label.values())
    stage_log(
        f"built k-label arm entries: {len(arms_by_k_label)} labels / {arm_count} arms "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    canonical_basis_by_k_label = {}
    for label, arms in arms_by_k_label.items():
        canonical_arms = [arm for arm in arms if arm.is_canonical]
        if len(canonical_arms) != 1:
            raise ValueError(
                f"k-label {label} has {len(canonical_arms)} canonical arms; expected exactly one"
            )
        canonical_basis_by_k_label[label] = unique_element(
            [arm.basis for arm in canonical_arms],
            context=f"k-label {label} canonical arm basis",
        )
    stage_t0 = time.perf_counter()
    stage_log("building local cells")
    cells = build_local_cells(
        k_labels,
        arms_by_k_label,
        point_group_data,
        workers=workers,
    )
    stage_log(f"built {len(cells)} local cells (elapsed {time.perf_counter() - stage_t0:.2f}s)")
    stage_t0 = time.perf_counter()
    stage_log("annotating canonical cell labels")
    cells = annotate_cell_canonical_labels(
        cells,
        k_labels_by_label,
        canonical_basis_by_k_label,
        point_group_data,
    )
    stage_log(
        f"annotated canonical cell labels for {len(cells)} cells "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    stage_t0 = time.perf_counter()
    stage_log("grouping provisional exact manifolds")
    grouped_cell_indices = group_cells_by_exact_manifold_identity(cells)
    stage_log(
        f"grouped provisional exact manifolds: {len(grouped_cell_indices)} "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    stage_t0 = time.perf_counter()
    stage_log("refining nonpoint canonical labels within exact manifolds")
    cells = refine_nonpoint_canonical_labels_within_groups(
        cells,
        grouped_cell_indices,
        point_group_data,
        primitive_ops,
    )
    stage_log(
        f"refined nonpoint canonical labels for {len(cells)} cells "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    cells_payload = [serialize_cell_for_output(cell) for cell in cells]
    stage_t0 = time.perf_counter()
    stage_log("building paper-aligned compatibility matrix")
    result = build_general_manifold_c(
        raw,
        cells,
        grouped_cell_indices,
        point_group_data,
        primitive_ops,
        include_web_display=include_web_display,
        workers=workers,
    )
    stage_log(
        f"built paper-aligned compatibility matrix "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s, total {time.perf_counter() - total_t0:.2f}s)"
    )
    result["sgnum"] = int(raw["sgnum"])
    result["cells"] = cells_payload
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate C from exported primitive group-theory data.")
    parser.add_argument("input", type=Path, help="Input primitive-data JSON path.")
    parser.add_argument("output", type=Path, help="Output C-only JSON path.")
    parser.add_argument("--msg-pkl", type=Path, help="Optional msg.pkl path used as the unique primitive-operation source.")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for independent C-stage tasks.")
    args = parser.parse_args()

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    result = generate_c_from_exported_data(
        raw,
        msg_pkl=args.msg_pkl,
        workers=args.workers,
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote Python-generated C JSON for SG {result['sgnum']} to {args.output}")


if __name__ == "__main__":
    main()
