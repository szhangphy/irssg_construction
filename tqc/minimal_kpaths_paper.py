#!/usr/bin/env python3
"""
Strict paper-layer minimal k-path construction.

This module implements the object/path selection logic from
PhysRevE.96.023310, Sec. II.A-II.C:
  - maximal manifolds
  - direct paths
  - independent paths
  - nonsymmorphic one-vs-two compatibility-relation families
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd
from typing import Any, Callable, Dict, List, Sequence, Tuple

from exact_affine_core import (
    integer_annihilator_rows,
    integer_kernel_basis,
    primitive_row,
    rational_nullspace_basis,
    rational_row_to_int,
    solve_rational_linear_or_none,
)
import minimal_kpaths_core as CORE


def _unique_manifold_by_uid(manifolds: Sequence[CORE.Manifold]) -> Dict[str, CORE.Manifold]:
    by_uid: Dict[str, CORE.Manifold] = {}
    for manifold in manifolds:
        if manifold.uid in by_uid:
            raise ValueError(f"duplicate manifold uid in paper-layer data: {manifold.uid}")
        by_uid[manifold.uid] = manifold
    return by_uid


def _unique_manifold_by_label(manifolds: Sequence[CORE.Manifold]) -> Dict[str, CORE.Manifold]:
    by_label: Dict[str, CORE.Manifold] = {}
    for manifold in manifolds:
        if manifold.label in by_label:
            raise ValueError(f"duplicate manifold label in paper-layer data: {manifold.label}")
        by_label[manifold.label] = manifold
    return by_label


@dataclass(frozen=True)
class PaperPathRecord:
    label: str
    manifold: CORE.Manifold
    star_connections: int
    compatibility_relation_set_count: int
    shared_copy_indices: Tuple[int, ...]
    shared_copy_affine_uids: Tuple[str, ...]
    left_endpoint_copy_indices: Tuple[int, ...]
    left_endpoint_copy_affine_uids: Tuple[str, ...]
    right_endpoint_copy_indices: Tuple[int, ...]
    right_endpoint_copy_affine_uids: Tuple[str, ...]
    monodromy_constraint_required: bool = False

    @property
    def dim(self) -> int:
        return self.manifold.dim

def _paper_raw_same_star_as_shifted_partner(
    raw_kv: Dict[str, Any],
    group: CORE.SpaceGroupData,
    period: Sequence[Fraction],
) -> bool:
    # Paper II.C compares a generic point with the reciprocal-periodic partner
    # obtained by reversing the selected monodromy period.  If k(x)=c+F x and
    # the reciprocal period is K=F q, a symmetry R implements this same-star
    # identification exactly when
    #
    #   R F = F A,        A q = -q,        R c - c - K in Lambda*.
    #
    # For a line this reduces to R(c+f t)=K+c-f t+G0.  For a plane it is
    # important that only the selected period direction is reversed; the other
    # in-plane parameter may be linearly reshuffled by A.
    constant = CORE._raw_kv_constant(raw_kv)
    free = CORE._raw_kv_free(raw_kv)
    nfree = len(free[0]) if free and free[0] else 0
    if nfree == 0:
        period_vec = [Fraction(value) for value in period]
        for op in group.point_ops.values():
            rotation = [[int(round(op.R[row, col])) for col in range(3)] for row in range(3)]
            offset = [
                sum(Fraction(rotation[row][col], 1) * constant[col] for col in range(3))
                - constant[row]
                - period_vec[row]
                for row in range(3)
            ]
            if all(value.denominator == 1 for value in offset):
                return True
        return False
    period_parameter = solve_rational_linear_or_none(
        free,
        [Fraction(value) for value in period],
    )
    if period_parameter is None:
        return False
    for op in group.point_ops.values():
        rotation = [[int(round(op.R[row, col])) for col in range(3)] for row in range(3)]
        parameter_action_columns: list[list[Fraction]] = []
        for col in range(nfree):
            rotated_column = [
                sum(Fraction(rotation[row][mid], 1) * free[mid][col] for mid in range(3))
                for row in range(3)
            ]
            coordinates = solve_rational_linear_or_none(free, rotated_column)
            if coordinates is None:
                break
            parameter_action_columns.append(coordinates)
        if len(parameter_action_columns) != nfree:
            continue
        reversed_period_parameter = [
            sum(parameter_action_columns[col][row] * period_parameter[col] for col in range(nfree))
            for row in range(nfree)
        ]
        if any(
            reversed_period_parameter[row] != -period_parameter[row]
            for row in range(nfree)
        ):
            continue
        offset = [
            sum(Fraction(rotation[row][col], 1) * constant[col] for col in range(3))
            - constant[row]
            - Fraction(period[row])
            for row in range(3)
        ]
        if all(value.denominator == 1 for value in offset):
            return True
    return False


def _paper_codim_one_same_star_as_shifted_partner(
    path_affine_uid: str,
    endpoint_affine_uid: str,
    group: CORE.SpaceGroupData,
) -> bool:
    # For a codimension-one endpoint/path relation, paper II.C reverses only
    # the quotient coordinate of the path modulo the endpoint manifold.  A
    # valid point-group operation must reverse the generic quotient parameter,
    # not merely identify the two endpoint copies modulo a reciprocal vector.
    period = _paper_codim_one_quotient_period_shift(path_affine_uid, endpoint_affine_uid)
    raw_path = _paper_raw_kv_from_affine_uid(path_affine_uid)
    return _paper_raw_same_star_as_shifted_partner(raw_path, group, period)


def _paper_record_compatibility_relation_set_count(
    group: CORE.SpaceGroupData,
    path_manifold: CORE.Manifold,
    path_copy_affine_uids: Sequence[str],
    left_endpoint_affine_uids: Sequence[str],
    right_endpoint_affine_uids: Sequence[str],
) -> int:
    if (
        not _paper_has_screw_or_glide(group, path_manifold)
        or group.has_time_reversal
    ):
        return 1
    endpoint_affine_uids = tuple(left_endpoint_affine_uids) + tuple(right_endpoint_affine_uids)
    codim_one_results: list[bool] = []
    codim_one_phase_results: list[bool] = []
    for path_affine_uid in path_copy_affine_uids:
        path_dim = len(_paper_affine_uid_parts(path_affine_uid)[1][0])
        for endpoint_affine_uid in endpoint_affine_uids:
            endpoint_dim = len(_paper_affine_uid_parts(endpoint_affine_uid)[1][0])
            if path_dim == endpoint_dim + 1:
                period = _paper_codim_one_quotient_period_shift(path_affine_uid, endpoint_affine_uid)
                codim_one_phase_results.append(
                    _paper_period_has_projective_monodromy_phase(
                        group,
                        path_manifold,
                        period,
                    )
                )
                codim_one_results.append(
                    _paper_codim_one_same_star_as_shifted_partner(
                        path_affine_uid,
                        endpoint_affine_uid,
                        group,
                    )
                )
    if codim_one_results:
        if len(set(codim_one_results)) != 1:
            raise ValueError(
                f"paper II.C codimension-one star test is inconsistent for path {path_manifold.label}: "
                f"{codim_one_results}"
            )
        if not any(codim_one_phase_results):
            return 1
        return 1 if codim_one_results[0] else 2

    return 1


def _paper_same_star_manifold(
    group: CORE.SpaceGroupData,
    source: CORE.Manifold,
    target: CORE.Manifold,
) -> bool:
    if source.dim != target.dim:
        return False
    raw_source = CORE._raw_kv(source)
    raw_target = CORE._raw_kv(target)
    for op in group.point_ops.values():
        transformed = CORE._transform_raw_kv(raw_source, op)
        if CORE._same_affine_raw_kv_mod_integer(transformed, raw_target):
            return True
    return False


def _paper_intersect(source: CORE.Manifold, target: CORE.Manifold) -> bool:
    raw_source = CORE._raw_kv(source)
    raw_target = CORE._raw_kv(target)
    return CORE._raw_kv_intersect(raw_source, raw_target)


def _paper_contains(container: CORE.Manifold, sub: CORE.Manifold) -> bool:
    if container.dim <= sub.dim:
        return False
    raw_container = CORE._raw_kv(container)
    raw_sub = CORE._raw_kv(sub)
    container_rows = CORE._raw_kv_annihilator_rows(raw_container)
    sub_free = CORE._raw_kv_free(raw_sub)
    displacement = [
        CORE._raw_kv_constant(raw_sub)[idx] - CORE._raw_kv_constant(raw_container)[idx]
        for idx in range(3)
    ]
    for row in container_rows:
        for col in range(len(sub_free[0]) if sub_free and sub_free[0] else 0):
            value = sum(Fraction(row[idx], 1) * sub_free[idx][col] for idx in range(3))
            if value != 0:
                return False
        offset = sum(Fraction(row[idx], 1) * displacement[idx] for idx in range(3))
        if offset.denominator != 1:
            return False
    return True


def _paper_path_incident_with_endpoint(endpoint: CORE.Manifold, path: CORE.Manifold) -> bool:
    if endpoint.dim == path.dim:
        return _paper_intersect(endpoint, path)
    if endpoint.dim < path.dim:
        return _paper_contains(path, endpoint)
    return _paper_contains(endpoint, path)


def _paper_is_boundary_representative_of_maximal_line(manifold: CORE.Manifold) -> bool:
    return manifold.metadata.get("source") in {
        "representation-domain boundary point of a maximal k-vector line",
    }


def _paper_boundary_point_kinds(manifold: CORE.Manifold) -> set[str]:
    kinds: set[str] = set()
    direct_kind = manifold.metadata.get("boundary_point_kind")
    if direct_kind is not None:
        kinds.add(str(direct_kind))
    for kind in manifold.metadata.get("boundary_point_kinds", []):
        kinds.add(str(kind))
    member_metadata = manifold.metadata.get("geometry_metadata", {}).get("member_geometry_metadata", {})
    for metadata in member_metadata.values():
        if "boundary_point_kind" in metadata:
            kinds.add(str(metadata["boundary_point_kind"]))
        for kind in metadata.get("boundary_point_kinds", []):
            kinds.add(str(kind))
    return kinds


def _paper_boundary_source_labels(manifold: CORE.Manifold) -> set[str]:
    labels: set[str] = set()
    if manifold.metadata.get("boundary_source_label") is not None:
        labels.add(str(manifold.metadata["boundary_source_label"]))
    for label in manifold.metadata.get("boundary_source_labels", []):
        labels.add(str(label))
    return labels


def _paper_affine_uid(manifold: CORE.Manifold) -> str:
    return _paper_canonical_affine_uid_from_raw(CORE._raw_kv(manifold))


def _paper_canonical_affine_uid_from_raw(raw_kv: Dict[str, Any]) -> str:
    raw_free = CORE._raw_kv_free(raw_kv)
    raw_constant = CORE._raw_kv_constant(raw_kv)
    rows = sorted(integer_annihilator_rows(raw_free))
    rhs = [
        CORE._mod_one_fraction(
            sum(Fraction(row[idx], 1) * raw_constant[idx] for idx in range(3))
        )
        for row in rows
    ]
    if rows:
        solution = solve_rational_linear_or_none(
            [[Fraction(value, 1) for value in row] for row in rows],
            rhs,
        )
        if solution is None:
            raise ValueError(f"failed to reconstruct affine set from constraints {rows} = {rhs}")
        offset = [CORE._mod_one_fraction(value) for value in solution]
        kernel = integer_kernel_basis(rows, 3)
        matrix = [
            [Fraction(kernel[col][row], 1) for col in range(len(kernel))]
            for row in range(3)
        ]
    else:
        offset = [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)]
        matrix = [
            [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
            [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)],
            [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)],
        ]
    matrix_part = ";".join(",".join(str(value) for value in row) for row in matrix)
    offset_part = ",".join(str(value) for value in offset)
    return f"{offset_part}|{matrix_part}"


def _paper_affine_uid_parts(affine_uid: str) -> tuple[list[Fraction], list[list[Fraction]]]:
    offset_part, matrix_part = affine_uid.split("|", 1)
    offset = [CORE._frac(value) for value in offset_part.split(",")]
    matrix_rows = matrix_part.split(";") if matrix_part else []
    matrix = [
        [CORE._frac(value) for value in row.split(",")] if row else []
        for row in matrix_rows
    ]
    return offset, matrix


def _paper_affine_uid_is_point(affine_uid: str) -> bool:
    _offset, matrix = _paper_affine_uid_parts(affine_uid)
    return all(not row for row in matrix)


def _paper_lifted_affine_uid_from_parts(offset: Sequence[Fraction], matrix: Sequence[Sequence[Fraction]]) -> str:
    matrix_part = ";".join(
        ",".join(str(Fraction(value)) for value in row)
        for row in matrix
    )
    offset_part = ",".join(str(Fraction(value)) for value in offset)
    return f"{offset_part}|{matrix_part}"


def _paper_raw_kv_from_affine_uid(affine_uid: str) -> Dict[str, Any]:
    offset, matrix = _paper_affine_uid_parts(affine_uid)
    dim = len(matrix[0]) if matrix else 0
    full_free = [[Fraction(0, 1) for _ in range(3)] for __ in range(3)]
    for col in range(dim):
        for row in range(3):
            full_free[row][col] = matrix[row][col]
    return {
        "constant_vector": [str(value) for value in offset],
        "free_matrix": [[str(value) for value in row] for row in full_free],
        "free_parameter_indices": [idx + 1 for idx in range(dim)],
        "nfree": dim,
    }


def _paper_shift_affine_uid(affine_uid: str, shift: Sequence[Fraction]) -> str:
    offset, matrix = _paper_affine_uid_parts(affine_uid)
    shifted = [offset[idx] + shift[idx] for idx in range(3)]
    # Sec. II.C monodromy is precisely the distinction between k and k+K in
    # the same physical affine set.  Do not fold this shifted endpoint modulo
    # the reciprocal lattice here; the lifted K is needed later to compute the
    # projective irrep relabeling.
    return _paper_lifted_affine_uid_from_parts(shifted, matrix)


def _paper_periodic_shift_generators(affine_uid: str) -> list[list[Fraction]]:
    _offset, matrix = _paper_affine_uid_parts(affine_uid)
    dim = len(matrix[0]) if matrix else 0
    if dim == 0:
        return []
    transposed = [[matrix[row][col] for row in range(3)] for col in range(dim)]
    null_basis = rational_nullspace_basis(transposed)
    if not null_basis:
        reciprocal_basis = [
            primitive_row([1 if row == col else 0 for row in range(3)])
            for col in range(3)
        ]
    else:
        reciprocal_basis = integer_kernel_basis(
            [rational_row_to_int(vector) for vector in null_basis],
            3,
        )
    generators: list[list[Fraction]] = []
    for reciprocal_shift in reciprocal_basis:
        rhs = [Fraction(value, 1) for value in reciprocal_shift]
        if solve_rational_linear_or_none(matrix, rhs) is None:
            continue
        generators.append(rhs)
    return generators


def _paper_shift_lies_in_affine_period(affine_uid: str, shift: Sequence[Fraction]) -> bool:
    _offset, matrix = _paper_affine_uid_parts(affine_uid)
    if not matrix or not matrix[0]:
        return all(value == 0 for value in shift)
    return solve_rational_linear_or_none(
        matrix,
        [Fraction(value) for value in shift],
    ) is not None


def _paper_codim_one_quotient_period_shift(path_affine_uid: str, endpoint_affine_uid: str) -> list[Fraction]:
    _path_offset, path_matrix = _paper_affine_uid_parts(path_affine_uid)
    _endpoint_offset, endpoint_matrix = _paper_affine_uid_parts(endpoint_affine_uid)
    path_dim = len(path_matrix[0]) if path_matrix else 0
    endpoint_dim = len(endpoint_matrix[0]) if endpoint_matrix else 0
    if path_dim != endpoint_dim + 1:
        raise ValueError(
            f"monodromy endpoint shift requires a codimension-one incidence, got "
            f"path dim {path_dim} and endpoint dim {endpoint_dim}"
        )
    candidates = [
        shift
        for shift in _paper_periodic_shift_generators(path_affine_uid)
        if not _paper_shift_lies_in_affine_period(endpoint_affine_uid, shift)
    ]
    if not candidates:
        raise ValueError(
            f"path {path_affine_uid} has no period generator transverse to endpoint {endpoint_affine_uid}"
        )
    for left in candidates:
        for right in candidates:
            diff = [left[idx] - right[idx] for idx in range(3)]
            summ = [left[idx] + right[idx] for idx in range(3)]
            if (
                not _paper_shift_lies_in_affine_period(endpoint_affine_uid, diff)
                and not _paper_shift_lies_in_affine_period(endpoint_affine_uid, summ)
            ):
                raise ValueError(
                    f"path {path_affine_uid} has multiple inequivalent transverse period generators "
                    f"modulo endpoint {endpoint_affine_uid}: {candidates}"
                )
    return min(candidates, key=lambda shift: tuple((value.numerator, value.denominator) for value in shift))


def _paper_endpoint_quotient_period_shifts(path_affine_uid: str, endpoint_affine_uid: str) -> list[list[Fraction]]:
    # Paper II.C compares compatibility at equivalent endpoint copies lying on
    # the same nonsymmorphic line or plane.  Algebraically the allowed reciprocal
    # translations are the quotient lattice
    #   (Lambda* cap span(path)) / (Lambda* cap span(endpoint)).
    # For codimension one this quotient is cyclic and must have a unique
    # generator up to endpoint periods; higher codimension returns a lattice
    # basis of independent lifted endpoint copies.
    _path_offset, path_matrix = _paper_affine_uid_parts(path_affine_uid)
    _endpoint_offset, endpoint_matrix = _paper_affine_uid_parts(endpoint_affine_uid)
    path_dim = len(path_matrix[0]) if path_matrix else 0
    endpoint_dim = len(endpoint_matrix[0]) if endpoint_matrix else 0
    if path_dim <= endpoint_dim:
        return []
    candidates = [
        shift
        for shift in _paper_periodic_shift_generators(path_affine_uid)
        if not _paper_shift_lies_in_affine_period(endpoint_affine_uid, shift)
    ]
    if not candidates:
        return []
    if path_dim == endpoint_dim + 1:
        return [_paper_codim_one_quotient_period_shift(path_affine_uid, endpoint_affine_uid)]
    return sorted(
        candidates,
        key=lambda shift: tuple((value.numerator, value.denominator) for value in shift),
    )


def _paper_endpoint_has_nontrivial_quotient_stabilizer(
    path_affine_uid: str,
    endpoint_affine_uid: str,
    group: CORE.SpaceGroupData,
) -> bool:
    path_raw = _paper_raw_kv_from_affine_uid(path_affine_uid)
    endpoint_raw = _paper_raw_kv_from_affine_uid(endpoint_affine_uid)
    _path_offset, path_matrix = _paper_affine_uid_parts(path_affine_uid)
    _endpoint_offset, endpoint_matrix = _paper_affine_uid_parts(endpoint_affine_uid)
    path_dim = len(path_matrix[0]) if path_matrix else 0
    endpoint_dim = len(endpoint_matrix[0]) if endpoint_matrix else 0
    if path_dim <= endpoint_dim:
        return False

    endpoint_tangent_parameters: list[list[Fraction]] = []
    for col in range(endpoint_dim):
        tangent = [endpoint_matrix[row][col] for row in range(3)]
        coordinates = solve_rational_linear_or_none(path_matrix, tangent)
        if coordinates is None:
            raise ValueError(
                f"failed to express endpoint tangent of {endpoint_affine_uid} inside path {path_affine_uid}"
            )
        endpoint_tangent_parameters.append(coordinates)
    endpoint_tangent_matrix = [
        [basis[row] for basis in endpoint_tangent_parameters]
        for row in range(path_dim)
    ]

    for op in group.point_ops.values():
        transformed_path_uid = _paper_canonical_affine_uid_from_raw(
            CORE._transform_raw_kv(path_raw, op)
        )
        if transformed_path_uid != path_affine_uid:
            continue
        transformed_endpoint_uid = _paper_canonical_affine_uid_from_raw(
            CORE._transform_raw_kv(endpoint_raw, op)
        )
        if transformed_endpoint_uid != endpoint_affine_uid:
            continue

        quotient_action_is_nontrivial = False
        for col in range(path_dim):
            rotated_column = [
                sum(Fraction(int(op.R[row, mid]), 1) * path_matrix[mid][col] for mid in range(3))
                for row in range(3)
            ]
            coordinates = solve_rational_linear_or_none(path_matrix, rotated_column)
            if coordinates is None:
                raise ValueError(
                    f"failed to express transformed path tangent of {path_affine_uid} back in its parameter basis"
                )
            delta = [
                coordinates[row] - (Fraction(1, 1) if row == col else Fraction(0, 1))
                for row in range(path_dim)
            ]
            if endpoint_dim == 0:
                if any(value != 0 for value in delta):
                    quotient_action_is_nontrivial = True
                    break
                continue
            if solve_rational_linear_or_none(endpoint_tangent_matrix, delta) is None:
                quotient_action_is_nontrivial = True
                break

        if quotient_action_is_nontrivial:
            return True

    return False


def _paper_endpoint_is_quotient_period_boundary(
    path_affine_uid: str,
    endpoint_affine_uid: str,
    period_shift: Sequence[Fraction],
    group: CORE.SpaceGroupData,
) -> bool:
    # In Sec. II.C the extra compatibility set is attached to equivalent
    # endpoint copies of the same quotient-period interval.  An incident
    # maximal manifold in the interior of that quotient interval is handled by
    # the ordinary endpoint/path compatibility rows; it is not itself a
    # monodromy endpoint.
    path_offset, path_matrix = _paper_affine_uid_parts(path_affine_uid)
    endpoint_offset, endpoint_matrix = _paper_affine_uid_parts(endpoint_affine_uid)
    path_dim = len(path_matrix[0]) if path_matrix else 0
    endpoint_dim = len(endpoint_matrix[0]) if endpoint_matrix else 0
    if path_dim <= endpoint_dim:
        return False
    if path_dim == endpoint_dim + 1:
        period_parameter = solve_rational_linear_or_none(
            path_matrix,
            [Fraction(value) for value in period_shift],
        )
        if period_parameter is None:
            return False
        endpoint_parameter = solve_rational_linear_or_none(
            path_matrix,
            [endpoint_offset[idx] - path_offset[idx] for idx in range(3)],
        )
        if endpoint_parameter is None:
            return False
        endpoint_tangent_parameters: list[list[Fraction]] = []
        for col in range(endpoint_dim):
            tangent = [endpoint_matrix[row][col] for row in range(3)]
            coordinates = solve_rational_linear_or_none(path_matrix, tangent)
            if coordinates is None:
                return False
            endpoint_tangent_parameters.append(coordinates)
        quotient_functional = solve_rational_linear_or_none(
            endpoint_tangent_parameters + [period_parameter],
            [Fraction(0, 1) for _ in endpoint_tangent_parameters] + [Fraction(1, 1)],
        )
        if quotient_functional is None:
            raise ValueError(
                f"failed to construct quotient-period functional for path {path_affine_uid} "
                f"and endpoint {endpoint_affine_uid}"
            )
        quotient_coordinate = sum(
            quotient_functional[idx] * endpoint_parameter[idx]
            for idx in range(path_dim)
        )
        if quotient_coordinate.denominator == 1:
            return True
    return _paper_endpoint_has_nontrivial_quotient_stabilizer(
        path_affine_uid,
        endpoint_affine_uid,
        group,
    )


def _paper_mod_period(value: Fraction, period: Fraction) -> Fraction:
    quotient = value // period
    reduced = value - quotient * period
    while reduced < 0:
        reduced += period
    if reduced == period:
        return Fraction(0, 1)
    return reduced


def _paper_line_period_from_direction(direction: list[Fraction]) -> Fraction:
    nonzero = [component for component in direction if component != 0]
    if not nonzero:
        raise ValueError("line direction cannot be zero")
    denominator_lcm = 1
    for component in nonzero:
        denominator_lcm = denominator_lcm * component.denominator // gcd(denominator_lcm, component.denominator)
    integer_direction = [int(component * denominator_lcm) for component in direction]
    direction_gcd = 0
    for component in integer_direction:
        direction_gcd = gcd(direction_gcd, abs(component))
    if direction_gcd == 0:
        raise ValueError("line direction cannot be zero")
    return Fraction(denominator_lcm, direction_gcd)


def _paper_endpoint_parameters_on_line(
    line_affine_uid: str,
    endpoint_affine_uids: Sequence[str],
) -> tuple[list[Fraction], Fraction]:
    line_offset, line_matrix = _paper_affine_uid_parts(line_affine_uid)
    if len(line_matrix) != 3 or any(len(row) != 1 for row in line_matrix):
        raise ValueError(f"expected one-dimensional line affine uid, got {line_affine_uid}")
    direction = [row[0] for row in line_matrix]
    period = _paper_line_period_from_direction(direction)
    parameters: set[Fraction] = set()
    for endpoint_uid in endpoint_affine_uids:
        endpoint_offset, endpoint_matrix = _paper_affine_uid_parts(endpoint_uid)
        candidate_raws: set[Fraction] | None = None
        for row in integer_annihilator_rows(endpoint_matrix):
            slope = sum(Fraction(row[idx], 1) * direction[idx] for idx in range(3))
            offset = sum(
                Fraction(row[idx], 1) * (line_offset[idx] - endpoint_offset[idx])
                for idx in range(3)
            )
            if slope == 0:
                if offset.denominator != 1:
                    candidate_raws = set()
                    break
                continue
            winding = slope * period
            if winding.denominator != 1:
                raise ValueError(
                    f"line period {period} is inconsistent with endpoint congruence slope {slope}"
                )
            generated = {
                period * (Fraction(m, 1) - offset) / winding
                for m in range(abs(winding.numerator))
            }
            if candidate_raws is None:
                candidate_raws = generated
            else:
                candidate_raws = {
                    raw
                    for raw in candidate_raws
                    if any(_paper_mod_period(raw - other, period) == 0 for other in generated)
                }
        if candidate_raws is None:
            continue
        for raw in candidate_raws:
            parameters.add(_paper_mod_period(raw, period))
    return sorted(parameters), period


def _paper_direct_interval_candidates_on_line(
    line_affine_uid: str,
    left_endpoint_affine_uids: Sequence[str],
    right_endpoint_affine_uids: Sequence[str],
) -> tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]:
    left_parameters, period = _paper_endpoint_parameters_on_line(line_affine_uid, left_endpoint_affine_uids)
    right_parameters, right_period = _paper_endpoint_parameters_on_line(line_affine_uid, right_endpoint_affine_uids)
    if period != right_period or not left_parameters or not right_parameters:
        return ()
    candidates: list[tuple[Fraction, Fraction, Fraction]] = []
    for left in left_parameters:
        for right in right_parameters:
            length = _paper_mod_period(right - left, period)
            if length != 0:
                candidates.append((length, left, right))
    if not candidates:
        return ()
    min_length = min(length for length, _left, _right in candidates)
    return tuple(
        (left, right, min_length, period)
        for left, right in sorted(
        {
            (left, right)
            for length, left, right in candidates
            if length == min_length
        }
        )
    )


def _paper_line_record_matches_representation_branch(
    line_affine_uid: str,
    left_endpoint_affine_uids: Sequence[str],
    right_endpoint_affine_uids: Sequence[str],
) -> bool:
    intervals = _paper_direct_interval_candidates_on_line(
        line_affine_uid,
        left_endpoint_affine_uids,
        right_endpoint_affine_uids,
    ) + _paper_direct_interval_candidates_on_line(
        line_affine_uid,
        right_endpoint_affine_uids,
        left_endpoint_affine_uids,
    )
    if not intervals:
        return False
    return True


def _paper_transform_manifold(manifold: CORE.Manifold, op: CORE.PointOp) -> CORE.Manifold:
    raw_kv = CORE._raw_kv(manifold)
    metadata = dict(manifold.metadata)
    metadata["raw_kv"] = CORE._transform_raw_kv(raw_kv, op)
    return CORE.Manifold(
        label=manifold.label,
        A=op.R @ manifold.A,
        b=op.R @ manifold.b,
        C=manifold.C.copy(),
        d=manifold.d.copy(),
        little_cogroup_ops=manifold.little_cogroup_ops,
        little_group_ops=manifold.little_group_ops,
        eligible_as_maximal=manifold.eligible_as_maximal,
        metadata=metadata,
    )


def _paper_orbit_copies(group: CORE.SpaceGroupData, manifold: CORE.Manifold) -> list[CORE.Manifold]:
    reps: list[CORE.Manifold] = []
    seen_raw: list[dict[str, Any]] = []
    for op in group.point_ops.values():
        transformed = _paper_transform_manifold(manifold, op)
        transformed_raw = CORE._raw_kv(transformed)
        if any(CORE._same_affine_raw_kv_mod_integer(transformed_raw, existing) for existing in seen_raw):
            # This point-group image is the same star copy modulo reciprocal lattice.
            continue
        seen_raw.append(transformed_raw)
        reps.append(transformed)
    return reps


def _paper_rotation_fixes_generic_point(
    raw_kv: Dict[str, Any],
    rotation_matrix: Any,
) -> bool:
    constant = CORE._raw_kv_constant(raw_kv)
    free = CORE._raw_kv_free(raw_kv)
    rotation = [
        [int(round(rotation_matrix[row, col])) for col in range(3)]
        for row in range(3)
    ]
    free_cols = len(free[0]) if free and free[0] else 0
    for row in range(3):
        for col in range(free_cols):
            value = sum(
                Fraction(rotation[row][mid] - (1 if row == mid else 0), 1) * free[mid][col]
                for mid in range(3)
            )
            if value != 0:
                return False
    diff = [
        sum(Fraction(rotation[row][col], 1) * constant[col] for col in range(3)) - constant[row]
        for row in range(3)
    ]
    return all(value.denominator == 1 for value in diff)


def _paper_inferred_little_cogroup_ops(
    group: CORE.SpaceGroupData,
    manifold: CORE.Manifold,
) -> tuple[str, ...]:
    raw_kv = CORE._raw_kv(manifold)
    keep: list[str] = []
    for name, op in group.point_ops.items():
        if _paper_rotation_fixes_generic_point(raw_kv, op.R):
            keep.append(name)
    return tuple(sorted(keep))


def _paper_inferred_little_group_ops(
    group: CORE.SpaceGroupData,
    manifold: CORE.Manifold,
) -> tuple[str, ...]:
    raw_kv = CORE._raw_kv(manifold)
    keep: list[str] = []
    for name, op in group.space_ops.items():
        if _paper_rotation_fixes_generic_point(raw_kv, op.R):
            keep.append(name)
    return tuple(sorted(keep))


def _paper_inferred_unitary_little_cogroup_ops(
    group: CORE.SpaceGroupData,
    manifold: CORE.Manifold,
) -> tuple[str, ...]:
    keep: list[str] = []
    for name, op in group.space_ops.items():
        if op.time_reversal <= 0:
            continue
        if _paper_rotation_fixes_generic_point(CORE._raw_kv(manifold), op.R):
            keep.append(name)
    return tuple(sorted(keep))


def _paper_has_screw_or_glide(group: CORE.SpaceGroupData, manifold: CORE.Manifold) -> bool:
    for name in _paper_inferred_little_group_ops(group, manifold):
        op = group.space_ops[name]
        if op.is_nonsymmorphic:
            return True
    return False


def _paper_period_has_projective_monodromy_phase(
    group: CORE.SpaceGroupData,
    manifold: CORE.Manifold,
    period_shift: Sequence[Fraction],
) -> bool:
    # Under k -> k+G, a space-group operation {R|tau} in the little group is
    # represented as D_{k+G}({R|tau}) = exp(-2*pi*i G.tau) D_k({R|tau}).
    # A reciprocal-period candidate can permute projective irrep labels only if
    # this phase is nontrivial for at least one nonsymmorphic little-group
    # operation.  Otherwise the candidate is the identity relabeling.
    for name in _paper_inferred_little_group_ops(group, manifold):
        op = group.space_ops[name]
        if not op.is_nonsymmorphic:
            continue
        translation = list(op.t_fraction)
        phase_exponent = sum(
            Fraction(period_shift[idx]) * translation[idx]
            for idx in range(3)
        )
        if phase_exponent.denominator != 1:
            return True
    return False


def _paper_connected_up_to_star(
    group: CORE.SpaceGroupData,
    orbit_cache: Dict[str, List[CORE.Manifold]],
    m1: CORE.Manifold,
    m2: CORE.Manifold,
) -> bool:
    for copy1 in orbit_cache[m1.uid]:
        for copy2 in orbit_cache[m2.uid]:
            if copy1.dim == copy2.dim:
                if _paper_intersect(copy1, copy2):
                    return True
                continue
            lower, higher = (copy1, copy2) if copy1.dim < copy2.dim else (copy2, copy1)
            if _paper_contains(higher, lower):
                return True
    return False


def _paper_is_parameter_value_of_ordinary_kmanifold(
    group: CORE.SpaceGroupData,
    orbit_cache: Dict[str, List[CORE.Manifold]],
    manifold: CORE.Manifold,
    *,
    line_boundary_value_predicate: Callable[[CORE.Manifold], bool] | None = None,
) -> bool:
    if line_boundary_value_predicate is not None and line_boundary_value_predicate(manifold):
        return False
    if manifold.metadata.get("source") != "exact k-manifold closure from swyckoff seed":
        return False
    manifold_little = set(_paper_inferred_little_cogroup_ops(group, manifold))
    for container in group.manifolds:
        if container.uid == manifold.uid:
            continue
        if container.dim <= manifold.dim:
            continue
        if set(_paper_inferred_little_cogroup_ops(group, container)) != manifold_little:
            continue
        if _paper_connected_up_to_star(group, orbit_cache, manifold, container):
            return True
    return False


def determine_maximal_manifolds(group: CORE.SpaceGroupData) -> List[CORE.Manifold]:
    orbit_cache: Dict[str, List[CORE.Manifold]] = {
        manifold.uid: _paper_orbit_copies(group, manifold)
        for manifold in group.manifolds
    }

    def is_line_boundary_value(manifold: CORE.Manifold) -> bool:
        if manifold.dim != 0:
            return False
        if manifold.metadata.get("source") != "representation-domain boundary point of a maximal k-vector line":
            return False
        boundary_point_kinds = _paper_boundary_point_kinds(manifold)
        if boundary_point_kinds:
            unknown = boundary_point_kinds - {"reciprocal_period", "quotient_stabilizer", "wigner_seitz_face"}
            if unknown:
                raise ValueError(
                    f"line boundary point {manifold.label} has unsupported boundary_point_kinds {sorted(unknown)}"
                )
            return bool({"reciprocal_period", "quotient_stabilizer", "wigner_seitz_face"} & boundary_point_kinds)
        if _paper_boundary_source_labels(manifold):
            raise ValueError(
                f"line boundary point {manifold.label} is missing boundary_point_kinds metadata"
            )
        return False

    def is_paper_maximal_candidate(manifold: CORE.Manifold) -> bool:
        if not manifold.eligible_as_maximal:
            return False
        if _paper_is_parameter_value_of_ordinary_kmanifold(
            group,
            orbit_cache,
            manifold,
            line_boundary_value_predicate=is_line_boundary_value,
        ):
            return False
        return True

    candidates = [
        manifold
        for manifold in group.manifolds
        if is_paper_maximal_candidate(manifold)
    ]

    maximal: List[CORE.Manifold] = []
    for mi in candidates:
        if not mi.eligible_as_maximal:
            # Coarse input can mark manifolds that paper layer should never consider as
            # maximal candidates (for example, auxiliary cells introduced below paper objects).
            continue
        Gi = set(_paper_inferred_little_cogroup_ops(group, mi))
        is_maximal = True
        for mj in candidates:
            if mi.uid == mj.uid:
                continue
            Gj = set(_paper_inferred_little_cogroup_ops(group, mj))
            if not _paper_connected_up_to_star(group, orbit_cache, mi, mj):
                continue
            if Gi < Gj or (Gi == Gj and mi.dim > mj.dim):
                is_maximal = False
                break
        if is_maximal:
            maximal.append(mi)
    maximal_labels = {manifold.label for manifold in maximal}
    maximal = [
        manifold
        for manifold in maximal
        if not (
            _paper_is_boundary_representative_of_maximal_line(manifold)
            and is_line_boundary_value(manifold)
            and bool(_paper_boundary_source_labels(manifold) & maximal_labels)
        )
    ]
    return maximal


def representation_domain_maximal_manifolds(
    group: CORE.SpaceGroupData,
    maximal: Sequence[CORE.Manifold],
) -> List[CORE.Manifold]:
    reps: List[CORE.Manifold] = []
    for manifold in sorted(maximal, key=lambda m: (m.dim, m.label)):
        if any(_paper_same_star_manifold(group, manifold, rep) for rep in reps):
            # Representation-domain maximal objects keep one star representative only.
            continue
        reps.append(manifold)
    return reps


def direct_paths(
    group: CORE.SpaceGroupData,
    maximal: Sequence[CORE.Manifold],
) -> Tuple[
    Dict[str, Dict[str, int]],
    Dict[Tuple[str, str], List[PaperPathRecord]],
    Dict[str, List[CORE.Manifold]],
    Dict[Tuple[str, str], List[PaperPathRecord]],
]:
    maximal_uids = {x.uid for x in maximal}
    all_orbit_cache: Dict[str, List[CORE.Manifold]] = {
        manifold.uid: _paper_orbit_copies(group, manifold)
        for manifold in group.manifolds
    }
    nonmax = []
    for manifold in group.manifolds:
        if manifold.uid in maximal_uids:
            # Paper paths run through nonmaximal objects only.
            continue
        if any(_paper_same_star_manifold(group, manifold, rep) for rep in maximal):
            # Same-star copies of chosen representation-domain maximal manifolds are
            # not separate paper path objects.
            continue
        if manifold.dim == 3:
            # A generic volume has trivial little co-group.  Subduction to it only
            # records the total band count, which is imposed separately on the
            # paper maximal layer; it is not a compatibility-path carrier.
            continue
        if len(_paper_inferred_unitary_little_cogroup_ops(group, manifold)) == 1:
            # Paper direct carriers are ordinary k-manifolds whose compatibility
            # data is resolved inside the unitary little subgroup.  If that
            # unitary subgroup is trivial, the carrier contributes only total
            # count consistency and no distinct branching information, even if
            # the full magnetic little group also contains antiunitary
            # stabilizers.
            continue
        if _paper_is_parameter_value_of_ordinary_kmanifold(group, all_orbit_cache, manifold):
            # Paper direct carriers are ordinary k-manifolds, not lower-dimensional
            # parameter-value slices that inherit the same little co-group from a
            # higher-dimensional ordinary carrier.
            continue
        nonmax.append(manifold)

    nonmax_by_uid = _unique_manifold_by_uid(nonmax)
    orbit_cache: Dict[str, List[CORE.Manifold]] = {
        manifold.uid: all_orbit_cache[manifold.uid]
        for manifold in nonmax
    }
    maximal_orbit_cache: Dict[str, List[CORE.Manifold]] = {
        manifold.uid: all_orbit_cache[manifold.uid]
        for manifold in maximal
    }
    connected: Dict[str, Dict[str, int]] = {m.label: {} for m in maximal}

    for maximal_manifold in maximal:
        for path_manifold in nonmax:
            path_copies = orbit_cache[path_manifold.uid]
            maximal_copies = maximal_orbit_cache[maximal_manifold.uid]
            copy_indices = tuple(
                idx
                for idx, path_copy in enumerate(path_copies)
                if any(_paper_path_incident_with_endpoint(maximal_copy, path_copy) for maximal_copy in maximal_copies)
            )
            if not copy_indices:
                # No orbit copy of this path is incident with the maximal endpoint.
                continue
            connected[maximal_manifold.label][path_manifold.uid] = len(copy_indices)

    pair_paths: Dict[Tuple[str, str], List[PaperPathRecord]] = {}
    for idx, left in enumerate(maximal):
        for right in maximal[idx + 1 :]:
            common = sorted(set(connected[left.label]).intersection(connected[right.label]))
            records: List[PaperPathRecord] = []
            for uid in common:
                if uid not in nonmax_by_uid:
                    raise ValueError(f"missing nonmaximal paper path manifold for uid {uid}")
                path_manifold = nonmax_by_uid[uid]
                endpoint_classes: Dict[
                    Tuple[Tuple[str, ...], Tuple[str, ...]],
                    Dict[str, Tuple[int, ...] | Tuple[str, ...]],
                ] = {}
                left_copies = maximal_orbit_cache[left.uid]
                right_copies = maximal_orbit_cache[right.uid]
                for path_copy_idx in range(len(orbit_cache[path_manifold.uid])):
                    path_copy = orbit_cache[path_manifold.uid][path_copy_idx]
                    left_hits = tuple(
                        idx
                        for idx, left_copy in enumerate(left_copies)
                        if _paper_path_incident_with_endpoint(left_copy, path_copy)
                    )
                    right_hits = tuple(
                        idx
                        for idx, right_copy in enumerate(right_copies)
                        if _paper_path_incident_with_endpoint(right_copy, path_copy)
                    )
                    if not left_hits or not right_hits:
                        # This path copy is not a realization of the current maximal pair.
                        continue
                    left_hit_affine_uids = tuple(
                        _paper_affine_uid(left_copies[copy_idx])
                        for copy_idx in left_hits
                    )
                    right_hit_affine_uids = tuple(
                        _paper_affine_uid(right_copies[copy_idx])
                        for copy_idx in right_hits
                    )
                    if (
                        path_copy.dim == 1
                        and all(
                            _paper_affine_uid_is_point(endpoint_affine_uid)
                            for endpoint_affine_uid in left_hit_affine_uids + right_hit_affine_uids
                        )
                    ):
                        if not _paper_line_record_matches_representation_branch(
                            _paper_affine_uid(path_copy),
                            left_hit_affine_uids,
                            right_hit_affine_uids,
                        ):
                            continue
                    class_key = (left_hit_affine_uids, right_hit_affine_uids)
                    if class_key not in endpoint_classes:
                        endpoint_classes[class_key] = {
                            "left_hits": left_hits,
                            "right_hits": right_hits,
                            "left_hit_affine_uids": left_hit_affine_uids,
                            "right_hit_affine_uids": right_hit_affine_uids,
                            "class_copy_indices": (path_copy_idx,),
                            "class_copy_affine_uids": (_paper_affine_uid(path_copy),),
                        }
                        continue
                    existing = endpoint_classes[class_key]
                    endpoint_classes[class_key] = {
                        **existing,
                        "class_copy_indices": tuple(existing["class_copy_indices"]) + (path_copy_idx,),
                        "class_copy_affine_uids": tuple(existing["class_copy_affine_uids"]) + (_paper_affine_uid(path_copy),),
                    }
                for class_key in sorted(endpoint_classes):
                    class_info = endpoint_classes[class_key]
                    left_hits = tuple(class_info["left_hits"])
                    right_hits = tuple(class_info["right_hits"])
                    left_hit_affine_uids = tuple(class_info["left_hit_affine_uids"])
                    right_hit_affine_uids = tuple(class_info["right_hit_affine_uids"])
                    class_copy_indices = tuple(class_info["class_copy_indices"])
                    class_copy_affine_uids = tuple(class_info["class_copy_affine_uids"])
                    copy_buckets: dict[int, list[tuple[int, str]]] = {}
                    for copy_idx, copy_affine_uid in zip(class_copy_indices, class_copy_affine_uids):
                        relation_set_count = _paper_record_compatibility_relation_set_count(
                            group,
                            path_manifold,
                            (copy_affine_uid,),
                            left_hit_affine_uids,
                            right_hit_affine_uids,
                        )
                        copy_buckets.setdefault(relation_set_count, []).append((copy_idx, copy_affine_uid))
                    for relation_set_count, copy_bucket in sorted(copy_buckets.items()):
                        bucket_copy_indices = tuple(copy_idx for copy_idx, _copy_affine_uid in copy_bucket)
                        bucket_copy_affine_uids = tuple(copy_affine_uid for _copy_idx, copy_affine_uid in copy_bucket)
                        records.append(
                            PaperPathRecord(
                                label=path_manifold.label,
                                manifold=path_manifold,
                                star_connections=len(bucket_copy_indices),
                                compatibility_relation_set_count=relation_set_count,
                                shared_copy_indices=bucket_copy_indices,
                                shared_copy_affine_uids=bucket_copy_affine_uids,
                                left_endpoint_copy_indices=left_hits,
                                left_endpoint_copy_affine_uids=left_hit_affine_uids,
                                right_endpoint_copy_indices=right_hits,
                                right_endpoint_copy_affine_uids=right_hit_affine_uids,
                            )
                        )
            pair_paths[(left.label, right.label)] = records

    def add_connection_class(
        endpoint_classes: Dict[
            Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], bool],
            Dict[str, Tuple[int, ...] | Tuple[str, ...] | bool],
        ],
        *,
        left_hits: Tuple[int, ...],
        left_affine_uids: Tuple[str, ...],
        right_hits: Tuple[int, ...],
        right_affine_uids: Tuple[str, ...],
        path_copy_idx: int,
        path_copy_affine_uid: str,
        monodromy_required: bool,
    ) -> None:
        class_key = (
            left_affine_uids,
            right_affine_uids,
            (path_copy_affine_uid,),
            bool(monodromy_required),
        )
        if class_key not in endpoint_classes:
            endpoint_classes[class_key] = {
                "hits": left_hits,
                "hit_affine_uids": left_affine_uids,
                "right_hits": right_hits,
                "right_hit_affine_uids": right_affine_uids,
                "class_copy_indices": (path_copy_idx,),
                "class_copy_affine_uids": (path_copy_affine_uid,),
                "monodromy_constraint_required": bool(monodromy_required),
            }
            return
        existing = endpoint_classes[class_key]
        endpoint_classes[class_key] = {
            **existing,
            "class_copy_indices": tuple(existing["class_copy_indices"]) + (path_copy_idx,),
            "class_copy_affine_uids": tuple(existing["class_copy_affine_uids"]) + (path_copy_affine_uid,),
        }

    def same_star_endpoint_pairs_on_carrier(
        path_copy: CORE.Manifold,
        path_copy_affine_uid: str,
        hits: Tuple[int, ...],
        maximal_copies: List[CORE.Manifold],
    ) -> List[Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[int, ...], Tuple[str, ...]]]:
        pairs: List[Tuple[Tuple[int, ...], Tuple[str, ...], Tuple[int, ...], Tuple[str, ...]]] = []
        for left_pos, left_hit_idx in enumerate(hits):
            for right_hit_idx in hits[left_pos + 1 :]:
                left_affine_uids = (_paper_affine_uid(maximal_copies[left_hit_idx]),)
                right_affine_uids = (_paper_affine_uid(maximal_copies[right_hit_idx]),)
                if (
                    path_copy.dim == 1
                    and all(
                        _paper_affine_uid_is_point(endpoint_affine_uid)
                        for endpoint_affine_uid in left_affine_uids + right_affine_uids
                    )
                    and not _paper_line_record_matches_representation_branch(
                        path_copy_affine_uid,
                        left_affine_uids,
                        right_affine_uids,
                    )
                ):
                    continue
                pairs.append(((left_hit_idx,), left_affine_uids, (right_hit_idx,), right_affine_uids))
        return pairs

    connection_paths: Dict[Tuple[str, str], List[PaperPathRecord]] = {}
    for maximal_manifold in maximal:
        maximal_copies = maximal_orbit_cache[maximal_manifold.uid]
        records: List[PaperPathRecord] = []
        for path_manifold in nonmax:
            if path_manifold.dim <= maximal_manifold.dim:
                continue
            endpoint_classes: Dict[
                Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...], bool],
                Dict[str, Tuple[int, ...] | Tuple[str, ...]],
            ] = {}
            for path_copy_idx, path_copy in enumerate(orbit_cache[path_manifold.uid]):
                path_copy_affine_uid = _paper_affine_uid(path_copy)
                hits = tuple(
                    idx
                    for idx, maximal_copy in enumerate(maximal_copies)
                    if _paper_path_incident_with_endpoint(maximal_copy, path_copy)
                )
                if not hits:
                    continue
                hit_affine_uids = tuple(
                    _paper_affine_uid(maximal_copies[copy_idx])
                    for copy_idx in hits
                )

                # If one nonmaximal carrier copy is incident with two distinct
                # star copies of the same representation-domain maximal object,
                # the two endpoint restrictions must agree after both endpoints
                # are transported back to the chosen representative copy.
                for (
                    left_hits,
                    left_hit_affine_uids,
                    right_hits,
                    right_hit_affine_uids,
                ) in same_star_endpoint_pairs_on_carrier(
                    path_copy,
                    path_copy_affine_uid,
                    hits,
                    maximal_copies,
                ):
                    add_connection_class(
                        endpoint_classes,
                        left_hits=left_hits,
                        left_affine_uids=left_hit_affine_uids,
                        right_hits=right_hits,
                        right_affine_uids=right_hit_affine_uids,
                        path_copy_idx=path_copy_idx,
                        path_copy_affine_uid=path_copy_affine_uid,
                        monodromy_required=False,
                    )

                if _paper_has_screw_or_glide(group, path_manifold):
                    endpoint_records = []
                    for hit_idx, endpoint_uid in zip(hits, hit_affine_uids):
                        for period_shift in _paper_endpoint_quotient_period_shifts(
                            path_copy_affine_uid,
                            endpoint_uid,
                        ):
                            if not _paper_endpoint_is_quotient_period_boundary(
                                path_copy_affine_uid,
                                endpoint_uid,
                                period_shift,
                                group,
                            ):
                                continue
                            if not _paper_period_has_projective_monodromy_phase(
                                group,
                                path_copy,
                                period_shift,
                            ):
                                continue
                            shifted_endpoint_uid = _paper_shift_affine_uid(endpoint_uid, period_shift)
                            endpoint_records.append(
                                (
                                    (hit_idx,),
                                    (endpoint_uid,),
                                    (shifted_endpoint_uid,),
                                )
                            )
                    for endpoint_hits, endpoint_hit_affine_uids, right_hit_affine_uids in endpoint_records:
                        add_connection_class(
                            endpoint_classes,
                            left_hits=endpoint_hits,
                            left_affine_uids=endpoint_hit_affine_uids,
                            right_hits=endpoint_hits,
                            right_affine_uids=right_hit_affine_uids,
                            path_copy_idx=path_copy_idx,
                            path_copy_affine_uid=path_copy_affine_uid,
                            monodromy_required=True,
                        )
            for class_key in sorted(endpoint_classes):
                class_info = endpoint_classes[class_key]
                hit_affine_uids = tuple(class_info["hit_affine_uids"])
                right_hit_affine_uids = tuple(class_info["right_hit_affine_uids"])
                class_copy_indices = tuple(class_info["class_copy_indices"])
                class_copy_affine_uids = tuple(class_info["class_copy_affine_uids"])
                relation_set_count = _paper_record_compatibility_relation_set_count(
                    group,
                    path_manifold,
                    class_copy_affine_uids,
                    hit_affine_uids,
                    right_hit_affine_uids,
                )
                records.append(
                    PaperPathRecord(
                        label=path_manifold.label,
                        manifold=path_manifold,
                        star_connections=len(class_copy_indices),
                        compatibility_relation_set_count=relation_set_count,
                        shared_copy_indices=class_copy_indices,
                        shared_copy_affine_uids=class_copy_affine_uids,
                        left_endpoint_copy_indices=tuple(class_info["hits"]),
                        left_endpoint_copy_affine_uids=hit_affine_uids,
                        right_endpoint_copy_indices=tuple(class_info.get("right_hits", class_info["hits"])),
                        right_endpoint_copy_affine_uids=right_hit_affine_uids,
                        monodromy_constraint_required=bool(class_info.get("monodromy_constraint_required", True)),
                    )
                )
        if records:
            connection_paths[(maximal_manifold.label, maximal_manifold.label)] = records

    return connected, pair_paths, orbit_cache, connection_paths


def _paths_in_same_star_for_pair(
    group: CORE.SpaceGroupData,
    endpoint_a: CORE.Manifold,
    endpoint_b: CORE.Manifold,
    source: PaperPathRecord,
    target: PaperPathRecord,
    orbit_cache: Dict[str, List[CORE.Manifold]],
    maximal_orbit_cache: Dict[str, List[CORE.Manifold]],
) -> bool:
    if source.dim != target.dim:
        return False
    if source.manifold.uid != target.manifold.uid:
        return False
    if source.compatibility_relation_set_count != target.compatibility_relation_set_count:
        return False
    if source.monodromy_constraint_required != target.monodromy_constraint_required:
        return False
    target_path_affines = tuple(sorted(target.shared_copy_affine_uids))
    target_left_affines = tuple(sorted(target.left_endpoint_copy_affine_uids))
    target_right_affines = tuple(sorted(target.right_endpoint_copy_affine_uids))
    for op in group.point_ops.values():
        mapped_path_affines = tuple(sorted(
            _paper_affine_uid(_paper_transform_manifold(orbit_cache[source.manifold.uid][copy_idx], op))
            for copy_idx in source.shared_copy_indices
        ))
        if mapped_path_affines != target_path_affines:
            continue
        mapped_a_affines = tuple(sorted(
            _paper_affine_uid(_paper_transform_manifold(maximal_orbit_cache[endpoint_a.uid][copy_idx], op))
            for copy_idx in source.left_endpoint_copy_indices
        ))
        mapped_b_affines = tuple(sorted(
            _paper_affine_uid(_paper_transform_manifold(maximal_orbit_cache[endpoint_b.uid][copy_idx], op))
            for copy_idx in source.right_endpoint_copy_indices
        ))
        preserve = mapped_a_affines == target_left_affines and mapped_b_affines == target_right_affines
        swap = mapped_a_affines == target_right_affines and mapped_b_affines == target_left_affines
        if preserve or swap:
            return True
    return False


def reduce_symmetry_related_path_copies(
    group: CORE.SpaceGroupData,
    maximal: Sequence[CORE.Manifold],
    pair_paths: Dict[Tuple[str, str], List[PaperPathRecord]],
    orbit_cache: Dict[str, List[CORE.Manifold]],
) -> tuple[
    Dict[Tuple[str, str], List[PaperPathRecord]],
    Dict[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool], List[PaperPathRecord]],
]:
    maximal_by_label = _unique_manifold_by_label(maximal)
    maximal_orbit_cache: Dict[str, List[CORE.Manifold]] = {
        manifold.uid: _paper_orbit_copies(group, manifold)
        for manifold in maximal
    }
    reduced = {key: list(value) for key, value in pair_paths.items()}

    def record_key(record: PaperPathRecord) -> tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]:
        return (
            record.label,
            record.manifold.uid,
            record.left_endpoint_copy_affine_uids,
            record.right_endpoint_copy_affine_uids,
            record.shared_copy_affine_uids,
            record.monodromy_constraint_required,
        )

    family_members: Dict[
        tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool],
        List[PaperPathRecord],
    ] = {
        record_key(record): [record]
        for paths in reduced.values()
        for record in paths
    }

    def record_contains(container: PaperPathRecord, sub: PaperPathRecord) -> bool:
        for container_idx in container.shared_copy_indices:
            container_copy = orbit_cache[container.manifold.uid][container_idx]
            for sub_idx in sub.shared_copy_indices:
                sub_copy = orbit_cache[sub.manifold.uid][sub_idx]
                if _paper_contains(container_copy, sub_copy):
                    return True
        return False

    for key, paths in list(reduced.items()):
        redundant_containers: set[
            tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]
        ] = set()
        for container in paths:
            for subpath in paths:
                if container == subpath:
                    continue
                if container.dim <= subpath.dim:
                    continue
                if record_contains(container, subpath):
                    redundant_containers.add(record_key(container))
                    break
        if redundant_containers:
            for container_key in redundant_containers:
                family_members.pop(container_key, None)
            reduced[key] = [
                path
                for path in paths
                if record_key(path) not in redundant_containers
            ]

    for key, paths in list(reduced.items()):
        endpoint_a_label, endpoint_b_label = key
        if endpoint_a_label not in maximal_by_label or endpoint_b_label not in maximal_by_label:
            raise ValueError(
                f"paper-layer path pair {endpoint_a_label}--{endpoint_b_label} references a missing maximal manifold"
            )
        endpoint_a = maximal_by_label[endpoint_a_label]
        endpoint_b = maximal_by_label[endpoint_b_label]
        kept: List[PaperPathRecord] = []
        redundant: set[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]] = set()
        for path in sorted(paths, key=record_key):
            merged_into: PaperPathRecord | None = None
            for previous in kept:
                if _paths_in_same_star_for_pair(
                    group,
                    endpoint_a,
                    endpoint_b,
                    previous,
                    path,
                    orbit_cache,
                    maximal_orbit_cache,
                ):
                    merged_into = previous
                    break
            if merged_into is not None:
                merged_key = record_key(merged_into)
                path_key = record_key(path)
                if merged_key not in family_members:
                    raise ValueError(f"missing merged paper family for representative path {merged_key}")
                if path_key not in family_members:
                    raise ValueError(f"missing merged paper family for redundant path {path_key}")
                family_members[merged_key].extend(family_members.pop(path_key))
                redundant.add(path_key)
                continue
            kept.append(path)
        if redundant:
            reduced[key] = [path for path in paths if record_key(path) not in redundant]

    surviving_family_members = {
        record_key(record): list(family_members[record_key(record)])
        for paths in reduced.values()
        for record in paths
    }
    return reduced, surviving_family_members


def reduce_to_independent_connections(
    _group: CORE.SpaceGroupData,
    connection_paths: Dict[Tuple[str, str], List[PaperPathRecord]],
) -> tuple[
    Dict[Tuple[str, str], List[PaperPathRecord]],
    Dict[tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool], List[PaperPathRecord]],
]:
    def affine_uid_contains(container_uid: str, sub_uid: str) -> bool:
        raw_container = _paper_raw_kv_from_affine_uid(container_uid)
        raw_sub = _paper_raw_kv_from_affine_uid(sub_uid)
        if int(raw_container["nfree"]) <= int(raw_sub["nfree"]):
            return False
        container_rows = CORE._raw_kv_annihilator_rows(raw_container)
        sub_free = CORE._raw_kv_free(raw_sub)
        displacement = [
            CORE._raw_kv_constant(raw_sub)[idx] - CORE._raw_kv_constant(raw_container)[idx]
            for idx in range(3)
        ]
        for row in container_rows:
            for col in range(len(sub_free[0]) if sub_free and sub_free[0] else 0):
                value = sum(Fraction(row[idx], 1) * sub_free[idx][col] for idx in range(3))
                if value != 0:
                    return False
            offset = sum(Fraction(row[idx], 1) * displacement[idx] for idx in range(3))
            if offset.denominator != 1:
                return False
        return True

    def record_contains(container: PaperPathRecord, sub: PaperPathRecord) -> bool:
        return any(
            affine_uid_contains(container_uid, sub_uid)
            for container_uid in container.shared_copy_affine_uids
            for sub_uid in sub.shared_copy_affine_uids
        )

    def record_key(record: PaperPathRecord) -> tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]:
        return (
            record.label,
            record.manifold.uid,
            record.left_endpoint_copy_affine_uids,
            record.right_endpoint_copy_affine_uids,
            record.shared_copy_affine_uids,
            record.monodromy_constraint_required,
        )

    records_by_key: Dict[Tuple[str, str], List[PaperPathRecord]] = {}
    reduced: Dict[Tuple[str, str], List[PaperPathRecord]] = {}
    for key, records in connection_paths.items():
        redundant_by_dimension: set[
            tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool]
        ] = set()
        for candidate in records:
            candidate_key = record_key(candidate)
            for lower_dimensional in records:
                if lower_dimensional == candidate:
                    continue
                if lower_dimensional.dim >= candidate.dim:
                    continue
                if record_contains(candidate, lower_dimensional):
                    redundant_by_dimension.add(candidate_key)
                    break
        dimension_reduced = [
            record
            for record in records
            if record_key(record) not in redundant_by_dimension
        ]
        records_by_key[key] = dimension_reduced
        if dimension_reduced:
            reduced[key] = sorted(dimension_reduced, key=record_key)
    family_members: Dict[
        tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool],
        List[PaperPathRecord],
    ] = {}
    for key, records in reduced.items():
        source_records = records_by_key.get(key, [])
        for record in records:
            family_members[record_key(record)] = [
                candidate
                for candidate in source_records
                if candidate.manifold.uid == record.manifold.uid
            ]
    return reduced, family_members


def run(group: CORE.SpaceGroupData) -> Dict[str, Any]:
    maximal_all = determine_maximal_manifolds(group)
    maximal = representation_domain_maximal_manifolds(group, maximal_all)
    group_by_uid = _unique_manifold_by_uid(group.manifolds)
    connected, pair_paths, orbit_cache, connection_paths = direct_paths(group, maximal)
    independent, independent_family_members = reduce_symmetry_related_path_copies(
        group,
        maximal,
        pair_paths,
        orbit_cache,
    )
    independent_connections, independent_connection_family_members = reduce_to_independent_connections(group, connection_paths)

    def encode_member(record: PaperPathRecord) -> Dict[str, Any]:
        return {
            "label": record.label,
            "uid": record.manifold.uid,
            "kind": record.manifold.kind,
            "dim": record.dim,
            "star_connections": record.star_connections,
            "compatibility_relation_set_count": record.compatibility_relation_set_count,
            "shared_copy_indices": list(record.shared_copy_indices),
            "shared_copy_affine_uids": list(record.shared_copy_affine_uids),
            "left_endpoint_copy_indices": list(record.left_endpoint_copy_indices),
            "left_endpoint_copy_affine_uids": list(record.left_endpoint_copy_affine_uids),
            "right_endpoint_copy_indices": list(record.right_endpoint_copy_indices),
            "right_endpoint_copy_affine_uids": list(record.right_endpoint_copy_affine_uids),
            "monodromy_constraint_required": record.monodromy_constraint_required,
        }

    def encode(record: PaperPathRecord) -> Dict[str, Any]:
        encoded = encode_member(record)
        family_key = (
            record.label,
            record.manifold.uid,
            record.left_endpoint_copy_affine_uids,
            record.right_endpoint_copy_affine_uids,
            record.shared_copy_affine_uids,
            record.monodromy_constraint_required,
        )
        if family_key not in independent_family_members:
            raise ValueError(f"missing paper family members for independent record {family_key}")
        encoded["family_member_records"] = [
            encode_member(member)
            for member in independent_family_members[family_key]
        ]
        return encoded

    return {
        "space_group": group.number,
        "metadata": {
            **group.metadata,
            "paper": "PhysRevE.96.023310",
            "paper_sections": ["II.A", "II.B", "II.C"],
        },
        "maximal_manifolds": [
            {
                "label": manifold.label,
                "uid": manifold.uid,
                "kind": manifold.kind,
                "dim": manifold.dim,
                "little_cogroup_ops": list(_paper_inferred_little_cogroup_ops(group, manifold)),
            }
            for manifold in maximal
        ],
        "connected_nonmaximal_to_each_maximal": {
            label: {
                path_uid: {
                    "label": group_by_uid[path_uid].label,
                    "star_connections": multiplicity,
                    "kind": group_by_uid[path_uid].kind,
                }
                for path_uid, multiplicity in sorted(paths.items())
            }
            for label, paths in connected.items()
        },
        "direct_paths": {
            f"{left}--{right}": [encode_member(record) for record in records]
            for (left, right), records in sorted(pair_paths.items())
            if records
        },
        "independent_paths": {
            f"{left}--{right}": [encode(record) for record in records]
            for (left, right), records in sorted(independent.items())
            if records
        },
        "direct_connections": {
            f"{left}--{right}": [encode_member(record) for record in records]
            for (left, right), records in sorted(connection_paths.items())
            if records
        },
        "independent_connections": {
            f"{left}--{right}": [
                {
                    **encode_member(record),
                    "family_member_records": [
                        encode_member(member)
                        for member in independent_connection_family_members[
                            (
                                record.label,
                                record.manifold.uid,
                                record.left_endpoint_copy_affine_uids,
                                record.right_endpoint_copy_affine_uids,
                                record.shared_copy_affine_uids,
                                record.monodromy_constraint_required,
                            )
                        ]
                    ],
                }
                for record in records
            ]
            for (left, right), records in sorted(independent_connections.items())
            if records
        },
    }
