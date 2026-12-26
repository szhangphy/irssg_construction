#!/usr/bin/env python3
"""
Shared exact-affine data structures and linear algebra for the strict mainline.

This module hosts the implementation-layer reciprocal-space objects used by the
exact geometry builder and the C-construction layer. It does not decide any
paper-layer path families by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from fractions import Fraction
from functools import lru_cache
from typing import Any

from msg_ops_source import (
    full_operation_lookup_signature,
    parse_fraction,
)


def parse_complex_pair(value: Any) -> complex:
    return complex(float(value[0]), float(value[1]))


def gcd_int(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def primitive_row(values: list[int]) -> list[int]:
    g = 0
    for value in values:
        g = gcd_int(g, abs(value))
    if g == 0:
        g = 1
    reduced = [value // g for value in values]
    for value in reduced:
        if value == 0:
            continue
        if value < 0:
            reduced = [-entry for entry in reduced]
        break
    return reduced


def egcd_int(a: int, b: int) -> tuple[int, int, int]:
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def matmul_int(left: list[list[int]], right: list[list[int]]) -> list[list[int]]:
    if not left or not right:
        return [[] for _ in range(len(left))]
    out = [[0 for _ in range(len(right[0]))] for _ in range(len(left))]
    for i in range(len(left)):
        for k in range(len(right)):
            if left[i][k] == 0:
                continue
            for j in range(len(right[0])):
                out[i][j] += left[i][k] * right[k][j]
    return out


def single_row_kernel_basis(coeffs: list[int]) -> list[list[int]]:
    width = len(coeffs)
    if width == 0:
        return []
    transform = [[1 if i == j else 0 for j in range(width)] for i in range(width)]
    row = coeffs[:]
    pivot = next((idx for idx, value in enumerate(row) if value != 0), None)
    if pivot is None:
        return [[transform[row_idx][col_idx] for row_idx in range(width)] for col_idx in range(width)]

    if pivot != 0:
        for line in transform:
            line[0], line[pivot] = line[pivot], line[0]
        row[0], row[pivot] = row[pivot], row[0]

    for col in range(1, width):
        a, b = row[0], row[col]
        if b == 0:
            continue
        gcd_value, s, t = egcd_int(a, b)
        m00, m01 = s, -(b // gcd_value)
        m10, m11 = t, a // gcd_value
        col0 = [line[0] for line in transform]
        colj = [line[col] for line in transform]
        for idx, line in enumerate(transform):
            line[0] = m00 * col0[idx] + m10 * colj[idx]
            line[col] = m01 * col0[idx] + m11 * colj[idx]
        row[0], row[col] = gcd_value, 0

    return [[transform[row_idx][col_idx] for row_idx in range(width)] for col_idx in range(1, width)]


def integer_kernel_basis(rows: list[list[int]], width: int) -> list[list[int]]:
    basis = [[1 if row == col else 0 for col in range(width)] for row in range(width)]
    current_width = width
    for row in rows:
        projected = [
            sum(row[row_idx] * basis[row_idx][col_idx] for row_idx in range(width))
            for col_idx in range(current_width)
        ]
        if all(value == 0 for value in projected):
            continue
        kernel_cols = single_row_kernel_basis(projected)
        if not kernel_cols:
            return []
        reduction = [[kernel_cols[col_idx][row_idx] for col_idx in range(len(kernel_cols))] for row_idx in range(current_width)]
        basis = matmul_int(basis, reduction)
        current_width = len(reduction[0]) if reduction and reduction[0] else 0
        if current_width == 0:
            return []
    return [
        primitive_row([basis[row_idx][col_idx] for row_idx in range(width)])
        for col_idx in range(current_width)
    ]


def rational_rref(matrix: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    A = [row[:] for row in matrix]
    m = len(A)
    n = len(A[0]) if A else 0
    pivots: list[int] = []
    pivot_row = 0
    for col in range(n):
        pivot = None
        for row in range(pivot_row, m):
            if A[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        if pivot != pivot_row:
            A[pivot], A[pivot_row] = A[pivot_row], A[pivot]

        pivot_value = A[pivot_row][col]
        A[pivot_row] = [value / pivot_value for value in A[pivot_row]]
        for row in range(m):
            if row == pivot_row:
                continue
            factor = A[row][col]
            if factor == 0:
                continue
            A[row] = [A[row][j] - factor * A[pivot_row][j] for j in range(n)]
        pivots.append(col)
        pivot_row += 1
        if pivot_row >= m:
            break
    return A, pivots


def rational_nullspace_basis(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    if not matrix:
        return []
    _, n = len(matrix), len(matrix[0])
    rref, pivots = rational_rref(matrix)
    freecols = [col for col in range(n) if col not in pivots]
    basis: list[list[Fraction]] = []
    for freecol in freecols:
        vec = [Fraction(0, 1) for _ in range(n)]
        vec[freecol] = Fraction(1, 1)
        for row_idx, pivot_col in enumerate(pivots):
            vec[pivot_col] = -rref[row_idx][freecol]
        basis.append(vec)
    return basis


@lru_cache(maxsize=200000)
def _solve_rational_linear_or_none_cached(
    a_key: tuple[tuple[Fraction, ...], ...],
    b_key: tuple[Fraction, ...],
) -> tuple[Fraction, ...] | None:
    A = [list(row) for row in a_key]
    b = list(b_key)
    augmented = [row[:] + [rhs] for row, rhs in zip(A, b)]
    rref, pivots = rational_rref(augmented)
    m = len(rref)
    n = len(rref[0]) - 1 if rref else len(A[0]) if A else 0
    for row in range(m):
        if all(rref[row][col] == 0 for col in range(n)) and rref[row][-1] != 0:
            return None
    x = [Fraction(0, 1) for _ in range(n)]
    for row_idx, pivot_col in enumerate(pivots):
        if pivot_col >= n:
            raise ValueError("unexpected pivot in augmented column")
        x[pivot_col] = rref[row_idx][-1]
    return tuple(x)


def solve_rational_linear_or_none(A: list[list[Fraction]], b: list[Fraction]) -> list[Fraction] | None:
    result = _solve_rational_linear_or_none_cached(
        tuple(tuple(row) for row in A),
        tuple(b),
    )
    if result is None:
        return None
    return list(result)


def rational_row_to_int(vector: list[Fraction]) -> list[int]:
    denominator_lcm = 1
    for value in vector:
        denominator_lcm = denominator_lcm * value.denominator // gcd_int(denominator_lcm, value.denominator)
    return primitive_row([int(denominator_lcm * value) for value in vector])


class _TranslationRows(tuple):
    """The immutable tuple of all operation translations is a frequent cache key."""
    @cached_property
    def _value_hash(self):
        return super().__hash__()

    def __hash__(self):
        return self._value_hash


@dataclass(frozen=True)
class SymOpData:
    rotation: tuple[tuple[int, ...], ...]
    translation: tuple[Fraction, ...]
    spin_o3: tuple[tuple[float, ...], ...]

    @cached_property
    def _value_hash(self):
        return hash((self.rotation, self.translation, self.spin_o3))

    def __hash__(self):
        return self._value_hash

    @staticmethod
    def from_json(data: dict[str, Any]) -> "SymOpData":
        if "spin_o3" not in data:
            raise ValueError("symmetry operation JSON is missing spin_o3")
        raw_spin_o3 = data["spin_o3"]
        return SymOpData(
            rotation=tuple(tuple(int(v) for v in row) for row in data["rotation"]),
            translation=tuple(parse_fraction(v) for v in data["translation"]),
            spin_o3=tuple(tuple(float(value) for value in row) for row in raw_spin_o3),
        )


@dataclass(frozen=True)
class KVecData:
    constant_vector: tuple[Fraction, ...]
    free_matrix: tuple[tuple[Fraction, ...], ...]
    free_parameter_indices: tuple[int, ...]
    nfree: int

    @cached_property
    def _value_hash(self):
        return hash((self.constant_vector, self.free_matrix, self.free_parameter_indices, self.nfree))

    def __hash__(self):
        return self._value_hash

    @staticmethod
    def from_json(data: dict[str, Any]) -> "KVecData":
        raw_free = [
            [parse_fraction(v) for v in row]
            for row in data["free_matrix"]
        ]
        raw_indices = tuple(int(v) - 1 for v in data["free_parameter_indices"])
        if len(raw_free) != 3:
            raise ValueError(f"k-vector free_matrix must have 3 rows, got {len(raw_free)}")
        if raw_free and any(len(row) != len(raw_free[0]) for row in raw_free):
            raise ValueError("k-vector free_matrix rows must have equal length")
        raw_ncols = len(raw_free[0]) if raw_free else 0
        if raw_ncols == 3:
            free_matrix = tuple(tuple(row) for row in raw_free)
            free_parameter_indices = raw_indices
        else:
            if raw_ncols != len(raw_indices):
                raise ValueError(
                    "compressed k-vector free_matrix column count must match free_parameter_indices"
                )
            expanded = [[Fraction(0, 1) for _ in range(3)] for __ in range(3)]
            for src_col, dst_col in enumerate(raw_indices):
                if dst_col < 0 or dst_col >= 3:
                    raise ValueError(f"k-vector free parameter index out of range: {dst_col + 1}")
                for row in range(3):
                    expanded[row][dst_col] = raw_free[row][src_col]
            free_matrix = tuple(tuple(row) for row in expanded)
            free_parameter_indices = raw_indices
        return KVecData(
            constant_vector=tuple(parse_fraction(v) for v in data["constant_vector"]),
            free_matrix=free_matrix,
            free_parameter_indices=free_parameter_indices,
            nfree=int(data["nfree"]),
        )

    def sample_point(self, alpha: list[Fraction]) -> list[Fraction]:
        point: list[Fraction] = []
        for i in range(len(self.constant_vector)):
            total = self.constant_vector[i]
            for j in range(len(self.free_matrix[i])):
                total += self.free_matrix[i][j] * alpha[j]
            point.append(total)
        return point


@dataclass(frozen=True)
class PointGroupData:
    direct_rotations: tuple[tuple[tuple[int, ...], ...], ...]
    reciprocal_rotations: tuple[tuple[tuple[int, ...], ...], ...]
    point_translations: tuple[tuple[Fraction, ...], ...]
    point_spin_o3: tuple[tuple[tuple[float, ...], ...], ...]
    magnetic_point_rotations: tuple[tuple[tuple[int, ...], ...], ...]
    operation_rotations: tuple[tuple[tuple[int, ...], ...], ...]
    operation_translations: tuple[tuple[Fraction, ...], ...]
    operation_spin_o3: tuple[tuple[tuple[float, ...], ...], ...]
    operation_magnetic_k_rotations: tuple[tuple[tuple[int, ...], ...], ...]
    operation_multiplication: tuple[tuple[int, ...], ...]
    operation_inverses: tuple[int, ...]
    multiplication: tuple[tuple[int, ...], ...]
    magnetic_multiplication: tuple[tuple[int, ...], ...]
    inverses: tuple[int, ...]
    magnetic_inverses: tuple[int, ...]
    rotation_to_index: dict[tuple[tuple[int, ...], ...], int]
    magnetic_rotation_to_index: dict[tuple[tuple[int, ...], ...], int]
    operation_to_index: dict[
        tuple[
            tuple[tuple[int, ...], ...],
            tuple[Fraction, ...],
            tuple[int, tuple[float, float, float, float]],
        ],
        int,
    ]
    operation_su2: tuple[tuple[tuple[complex, ...], ...], ...] | None = None

    @staticmethod
    def from_json(data: dict[str, Any]) -> "PointGroupData":
        direct_rotations = tuple(
            tuple(tuple(int(v) for v in row) for row in rot)
            for rot in data["direct_rotations"]
        )
        reciprocal_rotations = tuple(
            tuple(tuple(int(v) for v in row) for row in rot)
            for rot in data["reciprocal_rotations"]
        )
        point_translations = tuple(
            tuple(parse_fraction(v) for v in row)
            for row in data["point_translations"]
        )
        point_spin_o3 = tuple(
            tuple(tuple(float(value) for value in row) for row in matrix)
            for matrix in data["point_spin_o3"]
        )
        magnetic_point_rotations = tuple(
            tuple(tuple(int(v) for v in row) for row in rot)
            for rot in data.get("magnetic_point_rotations", data["reciprocal_rotations"])
        )
        operation_rotations = tuple(
            tuple(tuple(int(v) for v in row) for row in rot)
            for rot in data["operation_rotations"]
        )
        operation_translations = _TranslationRows(
            tuple(parse_fraction(v) for v in row)
            for row in data["operation_translations"]
        )
        operation_spin_o3 = tuple(
            tuple(tuple(float(value) for value in row) for row in matrix)
            for matrix in data["operation_spin_o3"]
        )
        operation_magnetic_k_rotations = tuple(
            tuple(tuple(int(v) for v in row) for row in rot)
            for rot in data.get("operation_magnetic_k_rotations", data["operation_rotations"])
        )
        operation_multiplication = tuple(
            tuple(int(v) - 1 for v in row)
            for row in data["operation_multiplication"]
        )
        operation_inverses = tuple(int(v) - 1 for v in data["operation_inverses"])
        multiplication = tuple(
            tuple(int(v) - 1 for v in row)
            for row in data["multiplication"]
        )
        magnetic_multiplication = tuple(
            tuple(int(v) - 1 for v in row)
            for row in data.get("magnetic_multiplication", data["multiplication"])
        )
        inverses = tuple(int(v) - 1 for v in data["inverses"])
        magnetic_inverses = tuple(int(v) - 1 for v in data.get("magnetic_inverses", data["inverses"]))
        rotation_to_index = {rot: idx for idx, rot in enumerate(direct_rotations)}
        magnetic_rotation_to_index = {rot: idx for idx, rot in enumerate(magnetic_point_rotations)}
        operation_to_index = {
            full_operation_lookup_signature(rotation, translation, spin_o3): idx
            for idx, (rotation, translation, spin_o3) in enumerate(
                zip(operation_rotations, operation_translations, operation_spin_o3)
            )
        }
        raw_operation_su2 = data.get("operation_su2")
        operation_su2 = (
            None
            if raw_operation_su2 is None
            else tuple(
                tuple(
                    tuple(parse_complex_pair(value) for value in row)
                    for row in matrix
                )
                for matrix in raw_operation_su2
            )
        )
        return PointGroupData(
            direct_rotations=direct_rotations,
            reciprocal_rotations=reciprocal_rotations,
            point_translations=point_translations,
            point_spin_o3=point_spin_o3,
            magnetic_point_rotations=magnetic_point_rotations,
            operation_rotations=operation_rotations,
            operation_translations=operation_translations,
            operation_spin_o3=operation_spin_o3,
            operation_magnetic_k_rotations=operation_magnetic_k_rotations,
            operation_multiplication=operation_multiplication,
            operation_inverses=operation_inverses,
            multiplication=multiplication,
            magnetic_multiplication=magnetic_multiplication,
            inverses=inverses,
            magnetic_inverses=magnetic_inverses,
            rotation_to_index=rotation_to_index,
            magnetic_rotation_to_index=magnetic_rotation_to_index,
            operation_to_index=operation_to_index,
            operation_su2=operation_su2,
        )


def kvec_from_components(constant_vector: list[Fraction], free_matrix: list[list[Fraction]]) -> KVecData:
    free_parameter_indices = [idx for idx in range(3) if any(free_matrix[row][idx] != 0 for row in range(3))]
    return KVecData(
        constant_vector=tuple(constant_vector),
        free_matrix=tuple(tuple(free_matrix[row][col] for col in range(3)) for row in range(3)),
        free_parameter_indices=tuple(free_parameter_indices),
        nfree=len(free_parameter_indices),
    )


@lru_cache(maxsize=200000)
def _rational_free_parameter_matrix_cached(
    kv: KVecData,
) -> tuple[tuple[int, ...], tuple[tuple[Fraction, ...], ...]]:
    free_parameter_indices = tuple(kv.free_parameter_indices)
    free_matrix = tuple(
        tuple(kv.free_matrix[row][col] for col in free_parameter_indices)
        for row in range(3)
    )
    return free_parameter_indices, free_matrix


def rational_free_parameter_matrix(kv: KVecData) -> tuple[list[int], list[list[Fraction]]]:
    free_indices, free_matrix = _rational_free_parameter_matrix_cached(kv)
    return list(free_indices), [list(row) for row in free_matrix]


def rational_constant_vector(kv: KVecData) -> list[Fraction]:
    return list(kv.constant_vector)


@lru_cache(maxsize=200000)
def _integer_annihilator_rows_cached(
    free_matrix_key: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    free_matrix = [list(row) for row in free_matrix_key]
    if free_matrix and len(free_matrix[0]) == 0:
        rows = [
            primitive_row([1 if row == col else 0 for row in range(len(free_matrix))])
            for col in range(len(free_matrix))
        ]
        return tuple(tuple(row) for row in rows)
    if not free_matrix or not free_matrix[0]:
        return tuple()
    if len(free_matrix[0]) == 1 and len(free_matrix) == 3:
        direction = primitive_row(
            rational_row_to_int([free_matrix[row][0] for row in range(3)])
        )
        if all(value == 0 for value in direction):
            return ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        reducer = unimodular_row_reduction_to_e1(direction)
        return (
            tuple(primitive_row(reducer[1])),
            tuple(primitive_row(reducer[2])),
        )
    transposed = [[free_matrix[row][col] for row in range(len(free_matrix))] for col in range(len(free_matrix[0]))]
    rows: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for basis_vec in rational_nullspace_basis(transposed):
        row = primitive_row(rational_row_to_int(basis_vec))
        key = tuple(row)
        neg = tuple(-value for value in row)
        if key in seen or neg in seen:
            continue
        seen.add(key)
        rows.append(row)
    return tuple(tuple(row) for row in rows)


def integer_annihilator_rows(free_matrix: list[list[Fraction]]) -> list[list[int]]:
    return [list(row) for row in _integer_annihilator_rows_cached(tuple(tuple(row) for row in free_matrix))]


@lru_cache(maxsize=200000)
def _kvec_annihilator_rows_cached(kv: KVecData) -> tuple[tuple[int, ...], ...]:
    _, free_matrix = _rational_free_parameter_matrix_cached(kv)
    rows = list(_integer_annihilator_rows_cached(free_matrix))
    rows.sort()
    return tuple(rows)


def kvec_annihilator_rows(kv: KVecData) -> list[list[int]]:
    return [list(row) for row in _kvec_annihilator_rows_cached(kv)]


def bezout_vector_primitive_row(row: list[int]) -> list[int]:
    if len(row) != 3:
        raise ValueError("expected a three-component integer row")
    g12, s12, t12 = egcd_int(row[0], row[1])
    g, s3, t3 = egcd_int(g12, row[2])
    if g != 1:
        raise ValueError(f"expected a primitive integer row, got gcd {g}")
    return [s3 * s12, s3 * t12, t3]


def cross_int(left: list[int], right: list[int]) -> list[int]:
    return [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]


def unimodular_row_reduction_to_e1(vector: list[int]) -> list[list[int]]:
    if len(vector) != 3 or primitive_row(vector) != vector:
        raise ValueError("expected a primitive three-component vector")
    matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    work = vector[:]

    if work[0] == 0 and work[1] == 0:
        if abs(work[2]) != 1:
            raise ValueError("expected a primitive axial vector")
        return [
            [0, 0, 1 if work[2] > 0 else -1],
            [1, 0, 0],
            [0, 1, 0],
        ]

    g12, s12, t12 = egcd_int(work[0], work[1])
    t12_matrix = [
        [s12, t12, 0],
        [-(work[1] // g12), work[0] // g12, 0],
        [0, 0, 1],
    ]
    matrix = matmul_int(t12_matrix, matrix)
    work = [sum(t12_matrix[i][j] * work[j] for j in range(3)) for i in range(3)]

    g13, s13, t13 = egcd_int(work[0], work[2])
    if g13 != 1:
        raise ValueError("expected a primitive vector after Euclidean reduction")
    t13_matrix = [
        [s13, 0, t13],
        [0, 1, 0],
        [-(work[2] // g13), 0, work[0] // g13],
    ]
    matrix = matmul_int(t13_matrix, matrix)
    work = [sum(t13_matrix[i][j] * work[j] for j in range(3)) for i in range(3)]
    if work != [1, 0, 0]:
        raise ValueError("failed to reduce primitive vector to e1")
    return matrix


def inverse_unimodular_int(matrix: list[list[int]]) -> list[list[int]]:
    det = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    if abs(det) != 1:
        raise ValueError("inverse of unimodular matrix is not integral")
    cof = [
        [
            ((-1) ** (i + j))
            * (
                matrix[(i + 1) % 3][(j + 1) % 3] * matrix[(i + 2) % 3][(j + 2) % 3]
                - matrix[(i + 1) % 3][(j + 2) % 3] * matrix[(i + 2) % 3][(j + 1) % 3]
            )
            for j in range(3)
        ]
        for i in range(3)
    ]
    adj = [[cof[j][i] for j in range(3)] for i in range(3)]
    return [[adj[i][j] // det for j in range(3)] for i in range(3)]


def solve_integer_shift_from_annihilator(
    annihilator_rows: list[list[int]],
    displacement: list[Fraction],
) -> list[int] | None:
    if len(displacement) != 3:
        raise ValueError("expected a three-component reciprocal displacement")
    if not annihilator_rows:
        return [0, 0, 0]

    rhs: list[int] = []
    for row in annihilator_rows:
        value = sum(Fraction(row[idx], 1) * displacement[idx] for idx in range(3))
        if value.denominator != 1:
            return None
        rhs.append(int(value.numerator))

    if len(annihilator_rows) == 1:
        generator = bezout_vector_primitive_row(annihilator_rows[0])
        return [rhs[0] * generator[idx] for idx in range(3)]
    if len(annihilator_rows) == 2:
        kernel_direction = primitive_row(cross_int(annihilator_rows[0], annihilator_rows[1]))
        if all(value == 0 for value in kernel_direction):
            raise ValueError("rank-two annihilator unexpectedly has zero kernel")
        reducer = unimodular_row_reduction_to_e1(kernel_direction)
        completion = inverse_unimodular_int(reducer)
        complement = [[completion[i][1], completion[i][2]] for i in range(3)]
        block = [
            [
                sum(annihilator_rows[row_idx][k] * complement[k][col_idx] for k in range(3))
                for col_idx in range(2)
            ]
            for row_idx in range(2)
        ]
        det_block = block[0][0] * block[1][1] - block[0][1] * block[1][0]
        if abs(det_block) == 1:
            y1 = (block[1][1] * rhs[0] - block[0][1] * rhs[1]) // det_block
            y2 = (-block[1][0] * rhs[0] + block[0][0] * rhs[1]) // det_block
            return [
                complement[idx][0] * y1 + complement[idx][1] * y2
                for idx in range(3)
            ]
        row1, row2 = annihilator_rows
        for fixed_idx in range(3):
            free_cols = [idx for idx in range(3) if idx != fixed_idx]
            a11, a12 = row1[free_cols[0]], row1[free_cols[1]]
            a21, a22 = row2[free_cols[0]], row2[free_cols[1]]
            det_a = a11 * a22 - a12 * a21
            if det_a == 0:
                continue
            t_mod = abs(det_a)
            for t in range(max(t_mod, 1)):
                rhs1 = rhs[0] - row1[fixed_idx] * t
                rhs2 = rhs[1] - row2[fixed_idx] * t
                num1 = a22 * rhs1 - a12 * rhs2
                num2 = -a21 * rhs1 + a11 * rhs2
                if num1 % det_a != 0 or num2 % det_a != 0:
                    continue
                solution = [0, 0, 0]
                solution[fixed_idx] = t
                solution[free_cols[0]] = num1 // det_a
                solution[free_cols[1]] = num2 // det_a
                return solution
        return None
    if len(annihilator_rows) == 3:
        shift: list[int] = []
        for value in displacement:
            if value.denominator != 1:
                return None
            shift.append(int(value.numerator))
        return shift
    raise ValueError(f"unsupported annihilator rank {len(annihilator_rows)} in three dimensions")


@lru_cache(maxsize=200000)
def _kvec_from_bandpaths_manifold_cached(
    affine_matrix_key: tuple[tuple[Fraction, ...], ...],
    offset_key: tuple[Fraction, ...],
) -> KVecData:
    nfree = len(affine_matrix_key[0]) if affine_matrix_key and len(affine_matrix_key) > 0 else 0
    free = [[Fraction(0, 1) for _ in range(3)] for __ in range(3)]
    free_parameter_indices = []
    for col_idx in range(nfree):
        free_parameter_indices.append(col_idx)
        for row_idx in range(3):
            free[row_idx][col_idx] = affine_matrix_key[row_idx][col_idx]
    return KVecData(
        offset_key,
        tuple(tuple(row) for row in free),
        tuple(free_parameter_indices),
        nfree,
    )


def kvec_from_bandpaths_manifold(manifold: dict[str, Any]) -> KVecData:
    affine_matrix = tuple(
        tuple(parse_fraction(value) for value in row)
        for row in manifold["A"]
    )
    offset = tuple(parse_fraction(value) for value in manifold["b"])
    return _kvec_from_bandpaths_manifold_cached(
        affine_matrix,
        offset,
    )
