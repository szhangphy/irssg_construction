#!/usr/bin/env python3
"""
Strict end-to-end orchestrator for the Python paper-aligned mainline.

This entry point does not decide any paper-layer objects itself. It only chains:
  exact geometry -> backend irreps -> compatibility matrix C -> BS solver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

from generate_c_from_exported_data import generate_c_from_exported_data
from msg_ops_source import (
    entry_ssgnum,
    load_msg_entry_for_label,
    resolve_msg_pkl_path,
    rewrite_exported_payload_with_msg_ops,
)
from solve_bs_from_c import print_summary, solve_from_c
from ssg_reps_source import (
    DEFAULT_SSG_MSG_PKL,
    DEFAULT_SSG_REPS,
    build_representations_from_ssg,
)
from swyckoff_manifold_source import require_strict_geometry_payload


def stage_log(message: str) -> None:
    print(f"[generate_bs] {message}", file=sys.stderr, flush=True)


def resolve_requested_msg_label(ssgnum: str, msg_pkl: Path) -> str:
    return entry_ssgnum(load_msg_entry_for_label(ssgnum, msg_pkl=msg_pkl))


def resolve_single_msg_pkl_path(msg_pkl: Path | None, ssg_msg_pkl: Path | None) -> Path:
    if msg_pkl is not None and ssg_msg_pkl is not None:
        resolved_msg = resolve_msg_pkl_path(msg_pkl)
        resolved_ssg = resolve_msg_pkl_path(ssg_msg_pkl)
        if resolved_msg != resolved_ssg:
            raise SystemExit(
                "--msg-pkl and --ssg-msg-pkl point to different files; "
                "the strict spin-group path requires one shared msg.pkl source"
            )
        return resolved_msg
    if msg_pkl is not None:
        return resolve_msg_pkl_path(msg_pkl)
    if ssg_msg_pkl is not None:
        return resolve_msg_pkl_path(ssg_msg_pkl)
    return resolve_msg_pkl_path(DEFAULT_SSG_MSG_PKL)


def sparse_integer_rows(rows: Any) -> list[list[list[int]]]:
    sparse_rows: list[list[list[int]]] = []
    if not isinstance(rows, list):
        return sparse_rows
    for row in rows:
        if not isinstance(row, list):
            sparse_rows.append([])
            continue
        sparse_rows.append(
            [
                [idx, int(value)]
                for idx, value in enumerate(row)
                if int(value) != 0
            ]
        )
    return sparse_rows


def collect_web_k_labels(c_data: dict[str, Any]) -> set[str]:
    labels: set[str] = set()
    variables = c_data.get("paper_projected_variables", [])
    if isinstance(variables, list):
        for variable in variables:
            if not isinstance(variable, dict):
                continue
            for label_key in ("paper_manifold", "k_label", "manifold"):
                value = variable.get(label_key)
                if value is not None:
                    labels.add(str(value))
                    break
    manifolds = c_data.get("paper_maximal_manifolds", [])
    if isinstance(manifolds, list):
        labels.update(str(label) for label in manifolds)
    manifold_layer = c_data.get("manifold_layer", {})
    if isinstance(manifold_layer, dict):
        for path_map_name in (
            "paper_direct_paths",
            "paper_independent_paths",
            "paper_direct_connections",
            "paper_independent_connections",
        ):
            path_map = manifold_layer.get(path_map_name, {})
            if not isinstance(path_map, dict):
                continue
            for records in path_map.values():
                if not isinstance(records, list):
                    continue
                for record in records:
                    if isinstance(record, dict) and record.get("label") is not None:
                        labels.add(str(record["label"]))
        for family_list_name in (
            "paper_pair_compatibility_families",
            "paper_display_compatibility_families",
        ):
            families = manifold_layer.get(family_list_name, [])
            if not isinstance(families, list):
                continue
            for family in families:
                if not isinstance(family, dict):
                    continue
                if family.get("paper_path_label") is not None:
                    labels.add(str(family["paper_path_label"]))
                for side in ("left", "right"):
                    endpoint_realizations = family.get("endpoint_realizations", {})
                    if not isinstance(endpoint_realizations, dict):
                        continue
                    for realization in endpoint_realizations.get(side, []) or []:
                        if not isinstance(realization, dict):
                            continue
                        for key in ("source_manifold", "target_manifold", "source_cell", "target_cell"):
                            value = realization.get(key)
                            if value is not None:
                                labels.add(str(value).split("#", 1)[0])
    return labels


def compact_k_manifolds_for_web(
    merged_data: dict[str, Any],
    requested_labels: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in merged_data.get("k_labels", []):
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", ""))
        if label not in requested_labels:
            continue
        basis = entry.get("basis", {})
        if not isinstance(basis, dict):
            basis = {}
        rows.append(
            {
                "label": label,
                "dimension": entry.get("dimension"),
                "nfree": entry.get("nfree"),
                "representative": entry.get("representative"),
                "kv": basis.get("kv"),
            }
        )
    rows.sort(key=lambda item: str(item["label"]))
    return rows


def minimal_graph_compatibility_rows_for_audit(compact_layer: dict[str, Any]) -> list[dict[str, Any]]:
    families_by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    families = compact_layer.get("paper_pair_compatibility_families", [])
    if isinstance(families, list):
        for family in families:
            if not isinstance(family, dict):
                continue
            key = (
                str(family.get("paper_left_maximal")),
                str(family.get("paper_path_label")),
                str(family.get("paper_right_maximal")),
            )
            families_by_key.setdefault(key, []).append(family)

    rows: list[dict[str, Any]] = []
    independent_paths = compact_layer.get("paper_independent_paths", {})
    if not isinstance(independent_paths, dict):
        return rows
    for pair, records in independent_paths.items():
        endpoints = str(pair).split("--", 1)
        if len(endpoints) != 2 or not isinstance(records, list):
            continue
        left, right = endpoints
        for record in records:
            if not isinstance(record, dict):
                continue
            path_label = str(record.get("label"))
            key = (left, path_label, right)
            rows.append(
                {
                    "left_maximal": left,
                    "path_label": path_label,
                    "right_maximal": right,
                    "path_kind": record.get("kind"),
                    "path_dim": record.get("dim"),
                    "star_connections": record.get("star_connections"),
                    "compatibility_relation_set_count": record.get(
                        "compatibility_relation_set_count"
                    ),
                    "families": families_by_key.get(key, []),
                }
            )
    return rows


def compact_path_record(record: dict[str, Any], left: str, right: str) -> dict[str, Any]:
    return {
        "left_maximal": left,
        "path_label": record.get("label"),
        "right_maximal": right,
        "path_kind": record.get("kind"),
        "path_dim": record.get("dim"),
        "star_connections": record.get("star_connections"),
        "compatibility_relation_set_count": record.get("compatibility_relation_set_count"),
        "shared_copy_indices": record.get("shared_copy_indices", []),
        "shared_copy_affine_uids": record.get("shared_copy_affine_uids", []),
        "left_endpoint_copy_indices": record.get("left_endpoint_copy_indices", []),
        "left_endpoint_copy_affine_uids": record.get("left_endpoint_copy_affine_uids", []),
        "right_endpoint_copy_indices": record.get("right_endpoint_copy_indices", []),
        "right_endpoint_copy_affine_uids": record.get("right_endpoint_copy_affine_uids", []),
        "monodromy_constraint_required": bool(record.get("monodromy_constraint_required", False)),
        "family_member_records": record.get("family_member_records", []),
    }


def compact_path_records(path_records_by_pair: Any) -> list[dict[str, Any]]:
    if not isinstance(path_records_by_pair, dict):
        return []
    rows: list[dict[str, Any]] = []
    for pair, records in sorted(path_records_by_pair.items(), key=lambda item: str(item[0])):
        endpoints = str(pair).split("--", 1)
        if len(endpoints) != 2 or not isinstance(records, list):
            continue
        left, right = endpoints
        for record in records:
            if isinstance(record, dict):
                rows.append(compact_path_record(record, left, right))
    return rows


def compact_endpoint_realization(realization: Any) -> dict[str, Any]:
    if not isinstance(realization, dict):
        return {}
    keys = [
        "source_manifold",
        "target_manifold",
        "source_cell",
        "target_cell",
        "source_irreps",
        "target_irreps",
        "matrix",
    ]
    return {key: realization[key] for key in keys if key in realization}


def compact_paper_family_rows_for_web(compact_layer: dict[str, Any]) -> list[dict[str, Any]]:
    families = compact_layer.get("paper_pair_compatibility_families", [])
    if not isinstance(families, list):
        return []
    rows: list[dict[str, Any]] = []
    for family in families:
        if not isinstance(family, dict):
            continue
        endpoint_realizations = family.get("endpoint_realizations", {})
        if not isinstance(endpoint_realizations, dict):
            endpoint_realizations = {}
        rows.append(
            {
                "left_maximal": family.get("paper_left_maximal"),
                "path_label": family.get("paper_path_label"),
                "right_maximal": family.get("paper_right_maximal"),
                "path_uid": family.get("paper_path_uid"),
                "path_dim": family.get("paper_path_dim"),
                "compatibility_relation_set_count": family.get(
                    "paper_compatibility_relation_set_count"
                ),
                "shared_copy_indices": family.get("paper_path_shared_copy_indices", []),
                "shared_copy_affine_uids": family.get("paper_path_shared_copy_affine_uids", []),
                "left_endpoint_copy_indices": family.get("paper_left_endpoint_copy_indices", []),
                "left_endpoint_copy_affine_uids": family.get(
                    "paper_left_endpoint_copy_affine_uids",
                    [],
                ),
                "right_endpoint_copy_indices": family.get("paper_right_endpoint_copy_indices", []),
                "right_endpoint_copy_affine_uids": family.get(
                    "paper_right_endpoint_copy_affine_uids",
                    [],
                ),
                "compatibility_relation_family_key": family.get(
                    "compatibility_relation_family_key",
                    [],
                ),
                "left_realizations": [
                    compact_endpoint_realization(realization)
                    for realization in endpoint_realizations.get("left", [])
                    if isinstance(realization, dict)
                ],
                "right_realizations": [
                    compact_endpoint_realization(realization)
                    for realization in endpoint_realizations.get("right", [])
                    if isinstance(realization, dict)
                ],
            }
        )
    return rows


def compact_dbandrep_monodromy_rows_for_web(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    compact_rows: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        payload = {
            "constraint": row.get("constraint"),
            "lhs_terms": row.get("lhs_terms", []),
            "rhs_terms": row.get("rhs_terms", []),
        }
        derivations = row.get("derivations", [])
        if isinstance(derivations, list):
            path_labels = sorted(
                {
                    str(derivation["paper_path_label"])
                    for derivation in derivations
                    if isinstance(derivation, dict) and derivation.get("paper_path_label") is not None
                }
            )
            if path_labels:
                payload["path_labels"] = path_labels
        compact_rows.append(payload)
    return compact_rows


def irrep_dimension_from_payload(irrep: dict[str, Any]) -> int | None:
    rep_degree = irrep.get("rep_degree")
    if rep_degree not in (None, "", 0):
        try:
            value = abs(int(rep_degree))
            return value if value > 0 else None
        except Exception:
            pass
    chars = irrep.get("characters_zero")
    if isinstance(chars, list) and chars:
        first = chars[0]
        real_part = first[0] if isinstance(first, list) and first else first
        try:
            value = float(real_part)
        except Exception:
            return None
        rounded = round(value)
        if abs(value - rounded) <= 1e-7 and rounded > 0:
            return int(rounded)
    return None


def irrep_dimension_lookup_from_merged_data(
    merged_data: dict[str, Any],
) -> dict[tuple[str, str], int]:
    lookup: dict[tuple[str, str], int] = {}
    for entry in merged_data.get("k_labels", []):
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", ""))
        basis = entry.get("basis", {})
        if not label or not isinstance(basis, dict):
            continue
        for irrep in basis.get("irreps", []):
            if not isinstance(irrep, dict):
                continue
            irrep_label = str(irrep.get("label", ""))
            dim = irrep_dimension_from_payload(irrep)
            if irrep_label and dim is not None:
                lookup[(label, irrep_label)] = dim
    return lookup


def realization_preserves_irrep_dimensions(
    realization: dict[str, Any],
    source_label: str,
    target_label: str,
    dim_lookup: dict[tuple[str, str], int],
) -> bool:
    matrix = realization.get("matrix")
    source_irreps = realization.get("source_irreps", [])
    target_irreps = realization.get("target_irreps", [])
    if not isinstance(matrix, list) or not isinstance(source_irreps, list) or not isinstance(target_irreps, list):
        return True
    for col_idx, source_irrep in enumerate(source_irreps):
        source_dim = dim_lookup.get((source_label, str(source_irrep)))
        if source_dim is None:
            continue
        target_total = 0
        complete = True
        for row_idx, row in enumerate(matrix):
            if not isinstance(row, list) or col_idx >= len(row):
                continue
            coeff = int(row[col_idx])
            if coeff == 0:
                continue
            if row_idx >= len(target_irreps):
                complete = False
                continue
            target_dim = dim_lookup.get((target_label, str(target_irreps[row_idx])))
            if target_dim is None:
                complete = False
                continue
            target_total += coeff * target_dim
        if complete and target_total != source_dim:
            return False
    return True


def web_row_preserves_irrep_dimensions(
    row: dict[str, Any],
    dim_lookup: dict[tuple[str, str], int],
) -> bool:
    path_label = str(row.get("path_label", ""))
    for side, endpoint_key in (("left", "left_maximal"), ("right", "right_maximal")):
        endpoint_label = str(row.get(endpoint_key, ""))
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            if not realization_preserves_irrep_dimensions(
                realization,
                endpoint_label,
                path_label,
                dim_lookup,
            ):
                return False
    return True


def filter_dimension_preserving_web_rows(
    rows: list[dict[str, Any]],
    dim_lookup: dict[tuple[str, str], int],
) -> list[dict[str, Any]]:
    if not dim_lookup:
        return rows
    return [
        row
        for row in rows
        if isinstance(row, dict) and web_row_preserves_irrep_dimensions(row, dim_lookup)
    ]


def compact_web_data_from_c(
    c_data: dict[str, Any],
    solved: dict[str, Any],
    merged_data: dict[str, Any],
    *,
    msg_label: str,
    group_type: str,
) -> dict[str, Any]:
    requested_k_labels = collect_web_k_labels(c_data)
    manifold_layer = c_data.get("manifold_layer", {})
    if not isinstance(manifold_layer, dict):
        manifold_layer = {}
    display_families = manifold_layer.get("paper_display_compatibility_families")
    if not isinstance(display_families, list):
        display_families = manifold_layer.get("paper_pair_compatibility_families", [])
    dim_lookup = irrep_dimension_lookup_from_merged_data(merged_data)
    display_rows = filter_dimension_preserving_web_rows(
        compact_paper_family_rows_for_web(
            {"paper_pair_compatibility_families": display_families}
        ),
        dim_lookup,
    )
    compatibility_rows = filter_dimension_preserving_web_rows(
        compact_paper_family_rows_for_web(manifold_layer),
        dim_lookup,
    )
    return {
        "schema": "ssg_bs_web_v1",
        "sgnum": int(c_data["sgnum"]),
        "ssgnum": msg_label,
        "group_type": group_type,
        "basis": "primitive",
        "projected_variable_layer": c_data.get("projected_variable_layer"),
        "paper_maximal_manifolds": c_data.get("paper_maximal_manifolds", []),
        "paper_projected_variables": c_data.get("paper_projected_variables", []),
        "k_manifolds": compact_k_manifolds_for_web(merged_data, requested_k_labels),
        "dbandrep_display_rows": display_rows,
        "dbandrep_display_row_source": "paper_display_compatibility_families",
        "dbandrep_compatibility_rows": compatibility_rows,
        "dbandrep_compatibility_row_source": "paper_pair_compatibility_families",
        "paper_direct_path_rows": compact_path_records(manifold_layer.get("paper_direct_paths")),
        "paper_independent_path_rows": compact_path_records(
            manifold_layer.get("paper_independent_paths")
        ),
        "paper_direct_connection_rows": compact_path_records(
            manifold_layer.get("paper_direct_connections")
        ),
        "paper_independent_connection_rows": compact_path_records(
            manifold_layer.get("paper_independent_connections")
        ),
        "dbandrep_monodromy_rows": compact_dbandrep_monodromy_rows_for_web(
            c_data.get("dbandrep_point_monodromy_constraints", [])
        ),
        "boundary_display_k_rows": c_data.get("boundary_display_k_rows", []),
        "bs": {
            "variables": solved.get("variables", []),
            "rank_c": solved.get("rank_c"),
            "nullity_c": solved.get("nullity_c"),
        },
    }


def compact_audit_data_from_c(
    c_data: dict[str, Any],
    solved: dict[str, Any],
    merged_data: dict[str, Any],
    *,
    msg_label: str,
    group_type: str,
) -> dict[str, Any]:
    c_matrix = c_data.get("c_matrix", [])
    c_width = len(c_data.get("variables", []))
    if isinstance(c_matrix, list) and c_matrix:
        first_row = c_matrix[0]
        if isinstance(first_row, list):
            c_width = len(first_row)
    manifold_layer = c_data.get("manifold_layer", {})
    if isinstance(manifold_layer, dict):
        audit_minimal_graph_rows = minimal_graph_compatibility_rows_for_audit(manifold_layer)
    else:
        manifold_layer = {}
        audit_minimal_graph_rows = []
    return {
        "schema": "ssg_bs_audit_v1",
        "sgnum": int(c_data["sgnum"]),
        "ssgnum": msg_label,
        "group_type": group_type,
        "basis": "primitive",
        "variable_layer": c_data.get("variable_layer"),
        "exact_variable_layer": c_data.get("exact_variable_layer"),
        "projected_variable_layer": c_data.get("projected_variable_layer"),
        "exact_variables": c_data.get("variables", []),
        "paper_projected_variables": c_data.get("paper_projected_variables", []),
        "paper_graph_endpoint_variables": c_data.get("paper_graph_endpoint_variables", []),
        "exact_nonmaximal_manifolds": c_data.get("exact_nonmaximal_manifolds", []),
        "paper_maximal_variable_indices": c_data.get("paper_maximal_variable_indices", []),
        "paper_graph_endpoint_variable_indices": c_data.get("paper_graph_endpoint_variable_indices", []),
        "paper_point_monodromy_constraints": c_data.get("paper_point_monodromy_constraints", []),
        "dbandrep_point_monodromy_constraints": c_data.get("dbandrep_point_monodromy_constraints", []),
        "dbandrep_point_monodromy_basis_constraints": c_data.get(
            "dbandrep_point_monodromy_basis_constraints",
            [],
        ),
        "boundary_display_k_rows": c_data.get("boundary_display_k_rows", []),
        "cells": c_data.get("cells", []),
        "manifold_layer": manifold_layer,
        "minimal_graph_compatibility_rows": audit_minimal_graph_rows,
        "k_irrep_character_tables": compact_k_irrep_character_tables(
            merged_data,
            c_data,
        ),
        "compatibility_matrix": {
            "format": "sparse_rows",
            "basis": "exact_variables",
            "note": (
                "Rows act on exact_variables. The paper-projected compatibility check "
                "is the integer membership test in bs.variables / bs.bs_integer_basis."
            ),
            "shape": [
                len(c_matrix) if isinstance(c_matrix, list) else 0,
                c_width,
            ],
            "rows": sparse_integer_rows(c_matrix),
            "row_meta": c_data.get("row_meta", []),
        },
        "bs": {
            "variables": solved.get("variables", []),
            "bs_integer_basis": solved.get("bs_integer_basis", []),
            "rank_c": solved.get("rank_c"),
            "nullity_c": solved.get("nullity_c"),
            "rank_full_c": solved.get("rank_full_c"),
            "nullity_full_c": solved.get("nullity_full_c"),
            "solver_debug_summary": solved.get("solver_debug_summary", {}),
        },
        "debug_summary": c_data.get("debug_summary", {}),
    }


def compact_k_irrep_character_tables(
    merged_data: dict[str, Any],
    c_data: dict[str, Any],
) -> list[dict[str, Any]]:
    requested_labels = collect_web_k_labels(c_data)
    if not requested_labels:
        for manifold in c_data.get("paper_maximal_manifolds", []):
            if isinstance(manifold, dict) and manifold.get("label") is not None:
                requested_labels.add(str(manifold["label"]))
            elif manifold is not None:
                requested_labels.add(str(manifold))

    compact_tables: list[dict[str, Any]] = []
    for entry in merged_data.get("k_labels", []):
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", ""))
        if label not in requested_labels:
            continue
        basis = entry.get("basis", {})
        if not isinstance(basis, dict):
            basis = {}
        compact_tables.append(
            {
                "label": label,
                "dimension": entry.get("dimension"),
                "nfree": entry.get("nfree"),
                "representative": entry.get("representative"),
                "basis": {
                    "character_mode": basis.get("character_mode"),
                    "has_antiunitary_little_group": basis.get("has_antiunitary_little_group"),
                    "little_group_ops": basis.get("little_group_ops", []),
                    "little_group_global_indices": basis.get("little_group_global_indices", []),
                    "little_group_operation_indices": basis.get("little_group_operation_indices", []),
                    "irssg_unitary_little_group_operation_indices": basis.get(
                        "irssg_unitary_little_group_operation_indices",
                        [],
                    ),
                    "magnetic_little_group_ops": basis.get("magnetic_little_group_ops", []),
                    "magnetic_little_group_operation_indices": basis.get(
                        "magnetic_little_group_operation_indices",
                        [],
                    ),
                    "irssg_magnetic_little_group_operation_indices": basis.get(
                        "irssg_magnetic_little_group_operation_indices",
                        [],
                    ),
                    "magnetic_little_group_time_reversal": basis.get(
                        "magnetic_little_group_time_reversal",
                        [],
                    ),
                    "irssg_phase": basis.get("irssg_phase", []),
                    "double_su2_lifts": basis.get("double_su2_lifts", []),
                    "irreps": [
                        {
                            irrep_key: irrep[irrep_key]
                            for irrep_key in (
                                "label",
                                "rep_degree",
                                "characters_zero",
                                "characters_with_phase",
                                "translations",
                                "torsion",
                            )
                            if isinstance(irrep, dict) and irrep_key in irrep
                        }
                        for irrep in basis.get("irreps", [])
                        if isinstance(irrep, dict)
                    ],
                },
            }
        )
    return compact_tables


def main() -> None:
    parser = argparse.ArgumentParser(
        description="严格主线：Python 生成 exact geometry，表示后端只补 little-group 表示，随后按论文对象构造 C 并求 BS。"
    )
    parser.add_argument("ssgnum", help="Complete spin-group ssgNum, e.g. 46.1.338.1000.")
    parser.add_argument("--timereversal", action="store_true", default=False, help="Reserved for future use.")
    parser.add_argument("--no-timereversal", dest="timereversal", action="store_false", help="Disable time reversal.")
    parser.add_argument("--data-output", type=Path, help="Optional path for exported primitive data JSON.")
    parser.add_argument("--c-output", type=Path, help="Optional path for generated C JSON.")
    parser.add_argument("--web-output", type=Path, help="Optional path for compact PRE web-facing compatibility JSON.")
    parser.add_argument("--audit-output", type=Path, help="Optional path for compact audit-facing compatibility JSON.")
    parser.add_argument("--output", type=Path, help="Optional path for solved BS JSON.")
    parser.add_argument(
        "--geometry-input",
        type=Path,
        help="Python-generated exact geometry JSON. The strict mainline fills only representations on these primitive-basis k-points.",
    )
    parser.add_argument("--msg-pkl", type=Path, help="Optional msg.pkl path used as the unique primitive-operation source.")
    parser.add_argument("--ssg-reps", type=Path, default=DEFAULT_SSG_REPS, help="Path to SSGReps.py.")
    parser.add_argument(
        "--ssg-msg-pkl",
        type=Path,
        default=None,
        help="Path to the SSGReps msg.pkl used while querying little-group irreps.",
    )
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
        help="Number of worker processes for independent BS/C-stage tasks.",
    )
    parser.add_argument(
        "--rep-workers",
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
    parser.add_argument("--json", action="store_true", help="Print final JSON.")
    args = parser.parse_args()

    if args.timereversal:
        raise SystemExit("当前这条 Python 算法移植线只支持无 TR。")
    msg_pkl_path = resolve_single_msg_pkl_path(args.msg_pkl, args.ssg_msg_pkl)

    if args.geometry_input is None:
        raise SystemExit(
            "当前严格主线禁止默认旧导出。请先用 Python exact geometry 生成 geometry JSON，"
            "再通过 --geometry-input 进入“Python 几何 + 表示补全 + C + BS”的论文口径主线。"
        )
    geometry_payload = json.loads(args.geometry_input.read_text(encoding="utf-8"))
    try:
        require_strict_geometry_payload(geometry_payload, context="geometry JSON")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    requested_msg_label = resolve_requested_msg_label(
        args.ssgnum,
        msg_pkl_path,
    )
    geometry_msg_label = str(geometry_payload.get("metadata", {}).get("msg_label", ""))
    if geometry_msg_label != requested_msg_label:
        raise SystemExit(
            "geometry JSON msg_label does not match the requested group: "
            f"geometry has {geometry_msg_label!r}, request resolved to {requested_msg_label!r}."
        )
    legacy_worker_values = [
        int(value)
        for value in (args.rep_workers, args.cell_workers)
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

    total_t0 = time.perf_counter()
    stage_log(f"validated strict geometry payload for SG {geometry_payload['sgnum']} ({requested_msg_label})")
    stage_t0 = time.perf_counter()
    stage_log("building little-group representations from SSGReps")
    merged_data = build_representations_from_ssg(
        geometry_payload,
        ssg_reps_path=args.ssg_reps,
        msg_pkl=msg_pkl_path,
        msg_label=requested_msg_label,
        group_type=args.group_type,
        optimize=args.optimize,
        workers=worker_count,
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
        msg_label=requested_msg_label,
        msg_pkl=msg_pkl_path,
    )
    stage_log(f"rewrote primitive operations (elapsed {time.perf_counter() - stage_t0:.2f}s)")
    if args.data_output is not None:
        args.data_output.parent.mkdir(parents=True, exist_ok=True)
        args.data_output.write_text(json.dumps(merged_data, ensure_ascii=False, indent=2), encoding="utf-8")
        stage_log(f"wrote merged primitive data JSON to {args.data_output}")

    stage_t0 = time.perf_counter()
    stage_log("building compatibility matrix C")
    c_data = generate_c_from_exported_data(
        merged_data,
        msg_pkl=msg_pkl_path,
        include_web_display=bool(args.web_output or args.audit_output),
        workers=worker_count,
    )
    stage_log(
        "built compatibility matrix C: "
        f"{len(c_data['c_matrix'])} rows x {len(c_data['variables'])} exact variables "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s)"
    )
    if args.c_output is not None:
        args.c_output.parent.mkdir(parents=True, exist_ok=True)
        args.c_output.write_text(json.dumps(c_data, ensure_ascii=False, indent=2), encoding="utf-8")
        stage_log(f"wrote C JSON to {args.c_output}")

    stage_t0 = time.perf_counter()
    stage_log("solving BS from C")
    solved = solve_from_c(c_data)
    stage_log(
        f"solved BS: dBS={solved['nullity_c']} "
        f"(elapsed {time.perf_counter() - stage_t0:.2f}s, total {time.perf_counter() - total_t0:.2f}s)"
    )
    if args.web_output is not None:
        args.web_output.parent.mkdir(parents=True, exist_ok=True)
        web_data = compact_web_data_from_c(
            c_data,
            solved,
            merged_data,
            msg_label=requested_msg_label,
            group_type=args.group_type,
        )
        args.web_output.write_text(json.dumps(web_data, ensure_ascii=False, indent=2), encoding="utf-8")
        stage_log(f"wrote compact web JSON to {args.web_output}")
    if args.audit_output is not None:
        args.audit_output.parent.mkdir(parents=True, exist_ok=True)
        audit_data = compact_audit_data_from_c(
            c_data,
            solved,
            merged_data,
            msg_label=requested_msg_label,
            group_type=args.group_type,
        )
        args.audit_output.write_text(json.dumps(audit_data, ensure_ascii=False, indent=2), encoding="utf-8")
        stage_log(f"wrote compact audit JSON to {args.audit_output}")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(solved, ensure_ascii=False, indent=2), encoding="utf-8")
        stage_log(f"wrote BS JSON to {args.output}")
    if args.json:
        print(json.dumps(solved, ensure_ascii=False, indent=2))
    else:
        print_summary(solved)


if __name__ == "__main__":
    main()
