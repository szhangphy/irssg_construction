#!/usr/bin/env python3
"""Verify PRE-style invariants of the self-generated web payloads."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from generate_self_web_pages import (
    canonical_dbandrep_rows_by_key,
    irrep_dimension_lookup_from_audit,
    row_preserves_subduction_dimensions,
)
from generate_web_pages_from_branch_outputs import branch_dirs, web_payloads


def branch_name(group_type: str, label: str) -> str:
    return f"{label} {group_type}"


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def check_realizations(
    failures: list[str],
    *,
    prefix: str,
    row: dict[str, Any],
    side: str,
) -> None:
    realizations = row.get(f"{side}_realizations", [])
    if not isinstance(realizations, list):
        failures.append(f"{prefix}: {side}_realizations is not a list")
        return
    for idx, realization in enumerate(realizations):
        if not isinstance(realization, dict):
            failures.append(f"{prefix}: {side}_realizations[{idx}] is not an object")
            continue
        matrix = realization.get("matrix")
        source_irreps = realization.get("source_irreps")
        target_irreps = realization.get("target_irreps")
        if not isinstance(source_irreps, list) or not source_irreps:
            failures.append(f"{prefix}: {side}_realizations[{idx}] has no source_irreps")
            continue
        if not isinstance(target_irreps, list) or not target_irreps:
            failures.append(f"{prefix}: {side}_realizations[{idx}] has no target_irreps")
            continue
        if not isinstance(matrix, list) or not matrix:
            failures.append(f"{prefix}: {side}_realizations[{idx}] has no matrix")
            continue
        if len(matrix) != len(target_irreps):
            failures.append(
                f"{prefix}: {side}_realizations[{idx}] matrix rows {len(matrix)} != target_irreps {len(target_irreps)}"
            )
        for row_idx, matrix_row in enumerate(matrix):
            if not isinstance(matrix_row, list):
                failures.append(f"{prefix}: {side}_realizations[{idx}] matrix row {row_idx} is not a list")
                continue
            if len(matrix_row) != len(source_irreps):
                failures.append(
                    f"{prefix}: {side}_realizations[{idx}] matrix row {row_idx} columns {len(matrix_row)} != source_irreps {len(source_irreps)}"
                )
            for col_idx, coeff in enumerate(matrix_row):
                if not isinstance(coeff, int) or coeff < 0:
                    failures.append(
                        f"{prefix}: {side}_realizations[{idx}] matrix[{row_idx}][{col_idx}]={coeff!r} is not a nonnegative integer"
                    )


def check_row(
    failures: list[str],
    *,
    label: str,
    group_type: str,
    row_kind: str,
    row_idx: int,
    row: dict[str, Any],
    maximal_labels: set[str],
    projected_labels: set[str],
    irrep_lookup: dict[tuple[str, str], dict[str, Any]],
) -> None:
    prefix = f"{branch_name(group_type, label)} {row_kind}[{row_idx}]"
    left = str(row.get("left_maximal", ""))
    right = str(row.get("right_maximal", ""))
    path = str(row.get("path_label", ""))
    if left not in maximal_labels:
        failures.append(f"{prefix}: left endpoint {left!r} is not a maximal manifold")
    if right not in maximal_labels:
        failures.append(f"{prefix}: right endpoint {right!r} is not a maximal manifold")
    if not path:
        failures.append(f"{prefix}: missing path_label")
    if path in maximal_labels:
        failures.append(f"{prefix}: path_label {path!r} is also a maximal manifold")
    try:
        path_dim = int(row.get("path_dim"))
    except Exception:
        path_dim = -1
    if path_dim < 1:
        failures.append(f"{prefix}: path_dim={row.get('path_dim')!r} is not a positive-dimensional path")
    if row_kind == "display" and (not as_list(row.get("left_realizations")) or not as_list(row.get("right_realizations"))):
        failures.append(f"{prefix}: display row must realize both endpoints")
    if not as_list(row.get("left_realizations")) and not as_list(row.get("right_realizations")):
        failures.append(f"{prefix}: row has no endpoint realization")
    check_realizations(failures, prefix=prefix, row=row, side="left")
    check_realizations(failures, prefix=prefix, row=row, side="right")
    if irrep_lookup and not row_preserves_subduction_dimensions(row, group_type, irrep_lookup):
        failures.append(f"{prefix}: subduction matrix does not preserve irrep dimensions")
    for side, endpoint in (("left", left), ("right", right)):
        for realization in as_list(row.get(f"{side}_realizations")):
            if not isinstance(realization, dict):
                continue
            for irrep in as_list(realization.get("source_irreps")):
                if (endpoint, str(irrep)) not in irrep_lookup:
                    failures.append(f"{prefix}: missing audit source irrep {(endpoint, str(irrep))!r}")
            for irrep in as_list(realization.get("target_irreps")):
                if (path, str(irrep)) not in irrep_lookup:
                    failures.append(f"{prefix}: missing audit target irrep {(path, str(irrep))!r}")
    if projected_labels:
        endpoint_projected = [value for value in projected_labels if value.startswith(f"{left}:") or value.startswith(f"{right}:")]
        if not endpoint_projected:
            failures.append(f"{prefix}: neither endpoint has projected variables")


def check_branch(
    failures: list[str],
    *,
    label: str,
    group_type: str,
    branch: dict[str, Any],
    audit: dict[str, Any],
) -> int:
    maximal = {str(value) for value in as_list(branch.get("paper_maximal_manifolds")) if value is not None}
    variables = as_list(branch.get("paper_projected_variables"))
    projected = {
        str(value.get("label"))
        for value in variables
        if isinstance(value, dict) and value.get("label") is not None
    }
    if not maximal:
        failures.append(f"{branch_name(group_type, label)}: no paper maximal manifolds")
    if not projected:
        failures.append(f"{branch_name(group_type, label)}: no projected variable basis")
    irrep_lookup = irrep_dimension_lookup_from_audit(audit, group_type)
    if not irrep_lookup:
        failures.append(f"{branch_name(group_type, label)}: no audit character table")
    checked = 0
    for row_kind, key in (("display", "dbandrep_display_rows"), ("compatibility", "dbandrep_compatibility_rows")):
        rows = branch.get(key, [])
        if not isinstance(rows, list):
            failures.append(f"{branch_name(group_type, label)}: {key} is not a list")
            continue
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                failures.append(f"{branch_name(group_type, label)} {key}[{idx}] is not an object")
                continue
            check_row(
                failures,
                label=label,
                group_type=group_type,
                row_kind=row_kind,
                row_idx=idx,
                row=row,
                maximal_labels=maximal,
                projected_labels=projected,
                irrep_lookup=irrep_lookup,
            )
            checked += 1
    try:
        canonical = canonical_dbandrep_rows_by_key({"branches": {group_type: branch}}, audit)
    except Exception as exc:
        failures.append(f"{branch_name(group_type, label)}: canonical DBANDREP rows failed: {exc}")
    else:
        if not canonical and branch.get("dbandrep_display_rows"):
            failures.append(f"{branch_name(group_type, label)}: canonical DBANDREP rows are empty")
    return checked


def check_html(failures: list[str], *, html_root: Path, prefix: str, label: str) -> None:
    stem = label.replace(".", "_")
    for name in (
        f"DBANDREP-self-{prefix}_{stem}.html",
        f"Dsitesym-self-{prefix}_{stem}.html",
        f"Indicator-self-{prefix}_{stem}.html",
    ):
        path = html_root / name
        if not path.exists():
            failures.append(f"{label}: missing HTML file {path}")
            continue
        text = path.read_text(encoding="utf-8")
        for placeholder in ("realization matrix", "realization matrices", "unavailable"):
            if placeholder in text:
                failures.append(f"{label}: HTML {name} contains placeholder {placeholder!r}")


def verify(input_root: Path, html_root: Path | None) -> tuple[int, int, int, list[str]]:
    groups = branch_dirs(input_root)
    failures: list[str] = []
    checked_branches = 0
    checked_rows = 0
    for group_dir in groups:
        prefix, label, bs_web, _ebr_web, _indicator, audit, has_audit = web_payloads(group_dir)
        if not has_audit:
            failures.append(f"{label}: missing audit payload")
        for group_type, branch in bs_web.get("branches", {}).items():
            if not isinstance(branch, dict):
                failures.append(f"{label} {group_type}: branch payload is not an object")
                continue
            checked_branches += 1
            checked_rows += check_branch(
                failures,
                label=label,
                group_type=str(group_type),
                branch=branch,
                audit=audit,
            )
        if html_root is not None:
            check_html(failures, html_root=html_root, prefix=prefix, label=label)
    return len(groups), checked_branches, checked_rows, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--html-root", type=Path)
    args = parser.parse_args()
    checked_groups, checked_branches, checked_rows, failures = verify(args.input_root, args.html_root)
    print(f"checked_groups {checked_groups}")
    print(f"checked_branches {checked_branches}")
    print(f"checked_paper_rows {checked_rows}")
    print(f"failures {len(failures)}")
    for failure in failures[:100]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
