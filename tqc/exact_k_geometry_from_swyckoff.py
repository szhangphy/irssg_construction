#!/usr/bin/env python3
"""
Exact special-k geometry construction from coarse swyckoff manifolds.

This module refines the coarse geometry into exact affine k-manifolds used by
the implementation layer. It does not decide the paper-layer path family set.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.matrices.normalforms import smith_normal_decomp

from exact_affine_core import (
    KVecData,
    PointGroupData,
    kvec_from_bandpaths_manifold,
    kvec_from_components,
    kvec_annihilator_rows,
    rational_constant_vector,
    rational_free_parameter_matrix,
)
from msg_ops_source import (
    build_msg_primitive_ops_from_entry,
    build_point_group_data_from_ops,
    fraction_to_json,
    load_msg_entry_for_label,
    mod_one_fraction,
    primitive_chart_bz_metric_from_msg_entry,
    sgnum_from_msg_entry,
)
import minimal_kpaths_paper as PAPER_MINIMAL_KPATHS
from swyckoff_manifold_source import build_swyckoff_seed_group_dict


@dataclass(frozen=True)
class CandidateManifold:
    kv: KVecData
    generic_little_cogroup_indices: tuple[int, ...]
    seed_base_labels: tuple[str, ...]
    seed_orbit_labels: tuple[str, ...]
    derivation_depth: int


def _matrix_times_vector(matrix: tuple[tuple[int, ...], ...], vector: list[Fraction]) -> list[Fraction]:
    return [
        sum(Fraction(matrix[row][col], 1) * vector[col] for col in range(3))
        for row in range(3)
    ]


def _matrix_difference_times_vector(
    matrix: tuple[tuple[int, ...], ...],
    vector: list[Fraction],
) -> list[Fraction]:
    out = _matrix_times_vector(matrix, vector)
    return [out[idx] - vector[idx] for idx in range(3)]


def _matrix_difference_times_free(
    matrix: tuple[tuple[int, ...], ...],
    free_matrix: list[list[Fraction]],
) -> list[list[Fraction]]:
    if not free_matrix or not free_matrix[0]:
        return [[Fraction(0, 1) for _ in range(0)] for __ in range(3)]
    out = [[Fraction(0, 1) for _ in range(len(free_matrix[0]))] for __ in range(3)]
    for row in range(3):
        for col in range(len(free_matrix[0])):
            out[row][col] = sum(Fraction(matrix[row][k], 1) * free_matrix[k][col] for k in range(3)) - free_matrix[row][col]
    return out


def _normalize_kv(kv: KVecData) -> KVecData:
    constant_vector = [mod_one_fraction(value) for value in kv.constant_vector]
    free_matrix = [[kv.free_matrix[row][col] for col in range(3)] for row in range(3)]
    return kvec_from_components(constant_vector, free_matrix)


def _same_affine_kset_exact(kv_left: KVecData, kv_right: KVecData) -> bool:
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


def _kv_sort_key(kv: KVecData):
    return (
        kv.nfree,
        tuple(tuple(row) for row in kvec_annihilator_rows(kv)),
        tuple((value.numerator, value.denominator) for value in kv.constant_vector),
        tuple(
            tuple((value.numerator, value.denominator) for value in row)
            for row in kv.free_matrix
        ),
    )


def _generic_little_cogroup_indices(
    kv: KVecData,
    point_group_data: PointGroupData,
) -> tuple[int, ...]:
    constant_vector = rational_constant_vector(kv)
    _, free_matrix = rational_free_parameter_matrix(kv)
    keep: list[int] = []
    for idx, reciprocal_rotation in enumerate(point_group_data.magnetic_point_rotations):
        diff_free = _matrix_difference_times_free(reciprocal_rotation, free_matrix)
        if any(value != 0 for row in diff_free for value in row):
            # Generic free parameters move under this rotation, so it is not in the
            # generic little co-group of the affine set.
            continue
        diff_const = _matrix_difference_times_vector(reciprocal_rotation, constant_vector)
        if all(value.denominator == 1 for value in diff_const):
            keep.append(idx)
    return tuple(keep)


def _fixed_submanifolds_for_rotation(
    kv: KVecData,
    reciprocal_rotation: tuple[tuple[int, ...], ...],
) -> list[KVecData]:
    constant_vector = rational_constant_vector(kv)
    parent_rows = kvec_annihilator_rows(kv)
    matrix: list[list[int]] = []
    rhs: list[Fraction] = []
    for row in parent_rows:
        matrix.append(row[:])
        rhs.append(mod_one_fraction(sum(Fraction(row[idx], 1) * constant_vector[idx] for idx in range(3))))
    for row_idx in range(3):
        row = [
            int(reciprocal_rotation[row_idx][col_idx]) - (1 if row_idx == col_idx else 0)
            for col_idx in range(3)
        ]
        if any(value != 0 for value in row):
            matrix.append(row)
            rhs.append(Fraction(0, 1))

    components = _torus_congruence_components(matrix, rhs)
    out: list[KVecData] = []
    for derived in components:
        if derived.nfree >= kv.nfree and _same_affine_kset_exact(derived, kv):
            continue
        if derived.nfree >= kv.nfree:
            continue
        if not any(_same_affine_kset_exact(existing, derived) for existing in out):
            out.append(derived)
    return out


def _torus_congruence_components(
    matrix: list[list[int]],
    rhs: list[Fraction],
) -> list[KVecData]:
    # Solve B k = q on the reciprocal torus, i.e. modulo integer reciprocal
    # vectors.  With U B V = D in Smith normal form and k = V y, the equations
    # become D y = U q.  Nonzero diagonal entries give finite residues; zero
    # diagonal columns are the free directions of each connected component.
    if len(matrix) != len(rhs):
        raise ValueError("torus congruence matrix/rhs length mismatch")
    if not matrix:
        return [
            kvec_from_components(
                [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
                [
                    [Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)],
                    [Fraction(0, 1), Fraction(1, 1), Fraction(0, 1)],
                    [Fraction(0, 1), Fraction(0, 1), Fraction(1, 1)],
                ],
            )
        ]

    smith, left, right = smith_normal_decomp(sp.Matrix(matrix), domain=sp.ZZ)
    transformed_rhs = [
        mod_one_fraction(sum(Fraction(int(left[row, col]), 1) * rhs[col] for col in range(len(rhs))))
        for row in range(left.rows)
    ]
    diagonal = [
        int(smith[idx, idx]) if idx < smith.rows and idx < smith.cols else 0
        for idx in range(3)
    ]
    nonzero_indices = [idx for idx, value in enumerate(diagonal) if value != 0]
    free_indices = [idx for idx, value in enumerate(diagonal) if value == 0]
    for row in range(len(transformed_rhs)):
        diagonal_value = int(smith[row, row]) if row < smith.rows and row < smith.cols else 0
        if diagonal_value == 0 and transformed_rhs[row] != 0:
            return []

    right_matrix = [[int(right[row, col]) for col in range(3)] for row in range(3)]
    components: list[KVecData] = []
    residue_ranges = [range(abs(diagonal[idx])) for idx in nonzero_indices]
    for residues in itertools.product(*residue_ranges):
        y_constant = [Fraction(0, 1) for _ in range(3)]
        for idx, residue in zip(nonzero_indices, residues):
            y_constant[idx] = (transformed_rhs[idx] + Fraction(residue, 1)) / Fraction(diagonal[idx], 1)
        constant = [
            sum(Fraction(right_matrix[row][col], 1) * y_constant[col] for col in range(3))
            for row in range(3)
        ]
        full_free = [[Fraction(0, 1) for _ in range(3)] for __ in range(3)]
        for free_col, smith_col in enumerate(free_indices):
            for row in range(3):
                full_free[row][free_col] = Fraction(right_matrix[row][smith_col], 1)
        derived = _normalize_kv(kvec_from_components(constant, full_free))
        if not any(_same_affine_kset_exact(existing, derived) for existing in components):
            components.append(derived)
    return components


def _candidate_from_kv(
    kv: KVecData,
    point_group_data: PointGroupData,
    *,
    seed_base_labels: tuple[str, ...],
    seed_orbit_labels: tuple[str, ...],
    derivation_depth: int,
) -> CandidateManifold:
    if not seed_base_labels and not seed_orbit_labels:
        raise ValueError("exact candidate construction requires at least one seed label")
    return CandidateManifold(
        kv=_normalize_kv(kv),
        generic_little_cogroup_indices=_generic_little_cogroup_indices(kv, point_group_data),
        seed_base_labels=tuple(sorted(set(seed_base_labels))),
        seed_orbit_labels=tuple(sorted(set(seed_orbit_labels))),
        derivation_depth=derivation_depth,
    )


def _representation_domain_point_candidates(
    manifold_group: dict[str, Any],
    point_group_data: PointGroupData,
) -> list[CandidateManifold]:
    group = PAPER_MINIMAL_KPATHS.CORE.SpaceGroupData.from_dict(manifold_group)
    paper_bandpaths = PAPER_MINIMAL_KPATHS.run(group)
    manifolds_by_uid = {
        str(manifold["metadata"]["uid"]): manifold
        for manifold in manifold_group["manifolds"]
    }
    candidates: list[CandidateManifold] = []
    for record in paper_bandpaths["maximal_manifolds"]:
        if int(record["dim"]) != 0:
            # Representation-domain maximal lines/planes are not seed points for the exact
            # geometry construction; this helper only lifts paper maximal points.
            continue
        uid = str(record["uid"])
        if uid not in manifolds_by_uid:
            raise ValueError(
                f"paper maximal point {record['label']} (uid={uid}) is missing from swyckoff coarse manifolds"
            )
        kv = kvec_from_bandpaths_manifold(manifolds_by_uid[uid])
        candidates.append(
            CandidateManifold(
                kv=_normalize_kv(kv),
                generic_little_cogroup_indices=_generic_little_cogroup_indices(kv, point_group_data),
                seed_base_labels=(str(record["label"]),),
                seed_orbit_labels=(),
                derivation_depth=0,
            )
        )
    return candidates


def _merge_seed_labels(left: CandidateManifold, right: CandidateManifold) -> CandidateManifold:
    return CandidateManifold(
        kv=left.kv,
        generic_little_cogroup_indices=left.generic_little_cogroup_indices,
        seed_base_labels=tuple(sorted(set(left.seed_base_labels).union(right.seed_base_labels))),
        seed_orbit_labels=tuple(sorted(set(left.seed_orbit_labels).union(right.seed_orbit_labels))),
        derivation_depth=min(left.derivation_depth, right.derivation_depth),
    )


def _insert_unique_candidate(candidates: list[CandidateManifold], candidate: CandidateManifold) -> bool:
    for idx, existing in enumerate(candidates):
        if _same_affine_kset_exact(existing.kv, candidate.kv):
            candidates[idx] = _merge_seed_labels(existing, candidate)
            return False
    candidates.append(candidate)
    return True


def _original_maximal_line_seed_labels(manifold_group: dict[str, Any]) -> set[str]:
    source_group = {
        **manifold_group,
        "manifolds": [
            manifold
            for manifold in manifold_group["manifolds"]
            if manifold.get("metadata", {}).get("source") == "swyckoff_k.py geometry"
        ],
        "orbit_manifolds": [
            manifold
            for manifold in manifold_group["orbit_manifolds"]
            if manifold.get("metadata", {}).get("source") == "swyckoff_k.py geometry"
        ],
    }
    group = PAPER_MINIMAL_KPATHS.CORE.SpaceGroupData.from_dict(source_group)
    maximal = PAPER_MINIMAL_KPATHS.representation_domain_maximal_manifolds(
        group,
        PAPER_MINIMAL_KPATHS.determine_maximal_manifolds(group),
    )
    return {manifold.label for manifold in maximal if manifold.dim == 1}


def _boundary_source_labels_for_seed(metadata: dict[str, Any]) -> set[str]:
    labels = {
        str(label)
        for label in metadata.get("boundary_source_labels", ())
    }
    if "boundary_source_label" in metadata:
        labels.add(str(metadata["boundary_source_label"]))
    return labels


def build_exact_k_candidates(
    manifold_group: dict[str, Any],
    point_group_data: PointGroupData,
) -> list[CandidateManifold]:
    seed_candidates: list[CandidateManifold] = []
    for manifold in manifold_group["orbit_manifolds"]:
        if "base_label" not in manifold:
            raise ValueError(f"orbit manifold is missing base_label: {manifold}")
        kv = kvec_from_bandpaths_manifold(manifold)
        _insert_unique_candidate(
            seed_candidates,
            _candidate_from_kv(
                kv,
                point_group_data,
                seed_base_labels=(str(manifold["base_label"]),),
                seed_orbit_labels=(str(manifold["label"]),),
                derivation_depth=0,
            ),
        )

    candidates = list(seed_candidates)
    queue = list(seed_candidates)

    while queue:
        current = queue.pop(0)
        if current.kv.nfree == 0:
            # Points are already zero-dimensional; there is no lower-dimensional
            # exact geometry to derive from them.
            continue
        generic_ops = set(current.generic_little_cogroup_indices)
        for op_idx, reciprocal_rotation in enumerate(point_group_data.magnetic_point_rotations):
            if op_idx in generic_ops:
                # Rotations already in the generic little co-group do not cut the
                # manifold further; only symmetry enhancement can create new exact
                # submanifolds.
                continue
            for derived_kv in _fixed_submanifolds_for_rotation(
                current.kv,
                reciprocal_rotation,
            ):
                derived = _candidate_from_kv(
                    derived_kv,
                    point_group_data,
                    seed_base_labels=current.seed_base_labels,
                    seed_orbit_labels=current.seed_orbit_labels,
                    derivation_depth=current.derivation_depth + 1,
                )
                if _insert_unique_candidate(candidates, derived):
                    queue.append(derived)

    candidates.sort(key=lambda item: _kv_sort_key(item.kv))
    return candidates


def assign_labels(candidates: list[CandidateManifold]) -> list[str]:
    labels = ["" for _ in candidates]
    counters = {0: 0, 1: 0, 2: 0, 3: 0}
    prefixes = {0: "KPT", 1: "KLINE", 2: "KPLANE", 3: "KVOL"}
    for idx, candidate in enumerate(candidates):
        if candidate.kv.nfree not in prefixes:
            raise ValueError(f"unsupported manifold dimension {candidate.kv.nfree} in label assignment")
        counters[candidate.kv.nfree] += 1
        labels[idx] = f"{prefixes[candidate.kv.nfree]}_{counters[candidate.kv.nfree]}"
    return labels


def _serialize_kvec(kv: KVecData) -> dict[str, Any]:
    return {
        "constant_vector": [fraction_to_json(value) for value in kv.constant_vector],
        "free_matrix": [
            [fraction_to_json(value) for value in row]
            for row in kv.free_matrix
        ],
        "free_parameter_indices": [idx + 1 for idx in kv.free_parameter_indices],
        "nfree": kv.nfree,
    }


def build_exact_geometry_payload(
    ssgnum: str,
    *,
    msg_pkl: Path | None = None,
) -> dict[str, Any]:
    msg_entry = load_msg_entry_for_label(ssgnum, msg_pkl=msg_pkl)
    sgnum = sgnum_from_msg_entry(msg_entry)
    primitive_ops = build_msg_primitive_ops_from_entry(msg_entry, sgnum=sgnum)
    point_group_data_json = build_point_group_data_from_ops(primitive_ops)
    point_group_data = PointGroupData.from_json(point_group_data_json)

    paper_bz_metric = msg_entry.get("paper_bz_metric")
    if paper_bz_metric is None:
        paper_bz_metric = [
            [fraction_to_json(value) for value in row]
            for row in primitive_chart_bz_metric_from_msg_entry(sgnum, msg_entry)
        ]

    operation_source = msg_entry.get("operation_source", "msg.pkl -> S -> primitive ops")
    swyckoff_input = {
        "sgnum": sgnum,
        "primitive_spacegroup_ops": primitive_ops,
        "point_group_data": point_group_data_json,
        "k_labels": [],
        "metadata": {
            "operation_source": operation_source,
            "paper_bz_metric": paper_bz_metric,
        },
    }
    manifold_group = build_swyckoff_seed_group_dict(swyckoff_input)
    seed_metadata_by_label = {
        str(manifold["label"]): dict(manifold.get("metadata", {}))
        for manifold in manifold_group["manifolds"]
    }
    maximal_line_seed_labels = _original_maximal_line_seed_labels(manifold_group)
    candidates = build_exact_k_candidates(
        manifold_group,
        point_group_data,
    )
    for point_candidate in _representation_domain_point_candidates(manifold_group, point_group_data):
        _insert_unique_candidate(candidates, point_candidate)
    labels = assign_labels(candidates)

    k_labels = [
        {
            "label": label,
            "nfree": candidate.kv.nfree,
            "basis": {
                "kv": _serialize_kvec(candidate.kv),
            },
            "geometry_metadata": {
                "generic_little_cogroup_indices": [idx + 1 for idx in candidate.generic_little_cogroup_indices],
                "seed_base_labels": list(candidate.seed_base_labels),
                "seed_orbit_labels": list(candidate.seed_orbit_labels),
                "derivation_depth": candidate.derivation_depth,
                "maximal_line_boundary_seed_labels": sorted(
                    {
                        label
                        for seed_label in candidate.seed_base_labels
                        for label in _boundary_source_labels_for_seed(seed_metadata_by_label.get(seed_label, {}))
                        if label in maximal_line_seed_labels
                    }
                ),
                "boundary_source_labels": sorted(
                    {
                        str(label)
                        for seed_label in candidate.seed_base_labels
                        if seed_label in seed_metadata_by_label
                        for label in (
                            list(seed_metadata_by_label[seed_label].get("boundary_source_labels", ()))
                            + (
                                [seed_metadata_by_label[seed_label]["boundary_source_label"]]
                                if "boundary_source_label" in seed_metadata_by_label[seed_label]
                                else []
                            )
                        )
                    }
                ),
                "boundary_point_kinds": sorted(
                    {
                        str(seed_metadata_by_label[seed_label]["boundary_point_kind"])
                        for seed_label in candidate.seed_base_labels
                        if seed_label in seed_metadata_by_label
                        and "boundary_point_kind" in seed_metadata_by_label[seed_label]
                    }
                ),
            },
        }
        for label, candidate in zip(labels, candidates)
    ]

    return {
        "sgnum": sgnum,
        "primitive_spacegroup_ops": primitive_ops,
        "point_group_data": point_group_data_json,
        "k_labels": k_labels,
        "metadata": {
            "geometry_source": "python exact k-type closure from swyckoff coarse manifolds + material primitive ops",
            "input_ssgnum": ssgnum,
            "msg_label": str(msg_entry["ssgNum"]),
            "special_k_label_count": len(k_labels),
            "operation_source": operation_source,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build exact special-k geometry from msg primitive ops and swyckoff coarse manifolds."
    )
    parser.add_argument("ssgnum", help="Complete spin-group ssgNum, e.g. 46.1.338.1000.")
    parser.add_argument("output", type=Path, help="Output geometry JSON path.")
    parser.add_argument("--msg-pkl", type=Path, help="Optional msg.pkl override.")
    args = parser.parse_args()

    payload = build_exact_geometry_payload(
        args.ssgnum,
        msg_pkl=args.msg_pkl,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote exact geometry JSON for SG {payload['sgnum']} ({payload['metadata']['msg_label']}) "
        f"with {len(payload['k_labels'])} special k-labels to {args.output}"
    )


if __name__ == "__main__":
    main()
