#!/usr/bin/env python3
"""Generate canonical PRE self-computed HTML pages from compact SSG output."""

from __future__ import annotations

from tqc import _compat
import argparse
import html
import itertools
import math
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form

from msg_ops_source import identify_sg_lattice


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in label).replace(".", "_")


def label_sort_key(label: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part for part in label.split("."))


def h(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def frac_text(value: object) -> str:
    text = str(value)
    try:
        frac = Fraction(text)
    except Exception:
        return text
    if frac.denominator == 1:
        return str(frac.numerator)
    return f"{frac.numerator}/{frac.denominator}"


def parse_label(label: str) -> tuple[str, str]:
    for prefix, symbol in (("KPT_", "p"), ("KLINE_", "l"), ("KPLANE_", "s")):
        if label.startswith(prefix):
            return symbol, _compat.remove_prefix(label, prefix)
    return label, ""


def irrep_index(irrep: object) -> str:
    if isinstance(irrep, dict):
        irrep = irrep.get("label", "")
    text = str(irrep)
    match = re.search(r"(\d+)$", text)
    return match.group(1) if match else text


def label_html(label: str, *, group_type: str = "single", irrep: object = None, dim: object = None) -> str:
    symbol, sub = parse_label(str(label))
    if group_type == "double":
        base = f'<span class="bar">{h(symbol)}</span>'
    else:
        base = h(symbol)
    if sub:
        base += f"<sub>{h(sub)}</sub>"
    if irrep is not None:
        base += f"<sup>{h(irrep_index(irrep))}</sup>"
    if dim not in (None, ""):
        base += f"({h(dim)})"
    return base


def site_irrep_html(site_irrep: str, *, group_type: str, dim: object = None) -> str:
    match = re.match(r"([A-Za-z]+)_site_irrep_(\d+)$", site_irrep)
    if match:
        letter, idx = match.groups()
    else:
        letter, idx = site_irrep, ""
    base = f'<span class="bar">{h(letter)}</span>' if group_type == "double" else h(letter)
    if idx:
        base += f"<sup>{h(idx)}</sup>"
    if dim not in (None, ""):
        base += f"({h(dim)})"
    return base


def affine_uid_to_coord(uid: object) -> str:
    text = str(uid or "")
    if "|" not in text:
        return text
    const, free = text.split("|", 1)
    const_parts = [part.strip() for part in const.split(",") if part.strip()]
    rows = [row.strip() for row in free.split(";")]
    nfree = 0
    if rows and any(row for row in rows):
        first = rows[0]
        nfree = 1 if "," not in first and first != "" else len([part for part in first.split(",") if part != ""])
    params = ["u", "v", "w"][:nfree]
    out: list[str] = []
    for idx in range(3):
        terms: list[str] = []
        if idx < len(const_parts):
            c = Fraction(const_parts[idx])
            if c:
                terms.append(frac_text(c))
        coeffs: list[str] = []
        if idx < len(rows) and rows[idx] != "":
            coeffs = [part.strip() for part in rows[idx].split(",")]
        for coeff_text, param in zip(coeffs, params):
            coeff = Fraction(coeff_text)
            if coeff == 0:
                continue
            if coeff == 1:
                terms.append(param)
            elif coeff == -1:
                terms.append(f"-{param}")
            else:
                terms.append(f"{frac_text(coeff)}{param}")
        out.append("+".join(terms).replace("+-", "-") if terms else "0")
    return "(" + ",".join(out) + ")"


def kv_coord(kv: Any) -> str:
    if not isinstance(kv, dict):
        return ""
    constant = kv.get("constant_vector", [])
    free = kv.get("free_matrix", [])
    nfree = int(kv.get("nfree", 0) or 0)
    params = ["u", "v", "w"][:nfree]
    out: list[str] = []
    for row_idx in range(3):
        terms: list[str] = []
        if row_idx < len(constant):
            c = Fraction(str(constant[row_idx]))
            if c:
                terms.append(frac_text(c))
        row = free[row_idx] if isinstance(free, list) and row_idx < len(free) else []
        for coeff_text, param in zip(row, params):
            coeff = Fraction(str(coeff_text))
            if coeff == 0:
                continue
            if coeff == 1:
                terms.append(param)
            elif coeff == -1:
                terms.append(f"-{param}")
            else:
                terms.append(f"{frac_text(coeff)}{param}")
        out.append("+".join(terms).replace("+-", "-") if terms else "0")
    return "(" + ",".join(out) + ")"


def coord_from_k_entry(entry: dict[str, Any]) -> str:
    if isinstance(entry.get("kv"), dict):
        return kv_coord(entry["kv"])
    sample_k = entry.get("sample_k")
    if isinstance(sample_k, list):
        return "(" + ",".join(frac_text(x) for x in sample_k) + ")"
    return ""


def coord_from_vector_values(values: Any) -> str:
    if not isinstance(values, list) or len(values) != 3:
        return ""
    return "(" + ",".join(frac_text(value) for value in values) + ")"


def td(content: str, *, cls: str = "", width: int = 80, height: int = 40, colspan: int = 1) -> str:
    cls_attr = f' class="{cls}"' if cls else ""
    colspan_attr = f' colspan="{colspan}"' if colspan != 1 else ""
    return f'<td{cls_attr}{colspan_attr} style="min-width:{width}px" height="{height}" align="center">&nbsp;{content}</td>'


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ['<table frame="box" rules="all" align="center">']
    out.append("<tr>" + "".join(td(head, cls="head") for head in headers) + "</tr>")
    for row in rows:
        out.append("<tr>" + "".join(td(cell) for cell in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def dsitesym_table(header_rows: list[list[str]], rows: list[list[str]]) -> str:
    out = ['<table frame="box" rules="all" align="center">']
    for row in header_rows:
        if not row:
            continue
        out.append(
            "<tr>"
            + td(row[0], cls="head", colspan=2)
            + "".join(td(cell, cls="head") for cell in row[1:])
            + "</tr>"
        )
    for row in rows:
        out.append("<tr>" + "".join(td(cell) for cell in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def page(title: str, body: str) -> str:
    return f"""<!doctype html><meta charset="utf-8">
<title>{h(title)}</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;background:white;color:#111;margin:20px}}
.darkblue{{color:#173f7a}}
table{{border-collapse:collapse;margin:14px auto;max-width:98%}}
td{{border:1px solid #555;padding:6px 8px;vertical-align:middle;font-size:13px}}
.head{{background:#d5d5d5;font-weight:bold}}
.bar{{text-decoration:overline}}
hr{{border:0;border-top:1px solid #aaa;margin:7px 0}}
.muted{{color:#666}}
a{{color:#0645ad}}
</style>
<center><h2 class="darkblue">{h(title)}</h2></center>
{body}
"""


def build_k_coord_map(bs_web: dict[str, Any], ebr_web: dict[str, Any]) -> dict[str, str]:
    coords: dict[str, str] = {}
    for branch in bs_web.get("branches", {}).values():
        if not isinstance(branch, dict):
            continue
        for entry in branch.get("k_manifolds", []):
            if isinstance(entry, dict) and entry.get("label") is not None:
                coords[str(entry["label"])] = coord_from_k_entry(entry)
    for branch in ebr_web.get("branches", {}).values():
        if not isinstance(branch, dict):
            continue
        for entry in branch.get("k_labels", []):
            if isinstance(entry, dict) and entry.get("label") is not None:
                coords.setdefault(str(entry["label"]), coord_from_k_entry(entry))
    return coords


def manifold_display(label: str, coords: dict[str, str], *, group_type: str = "single") -> str:
    coord = coords.get(label, "")
    return label_html(label, group_type=group_type) + (f":{h(coord)}" if coord else "")


def row_display_path_label(row: dict[str, Any]) -> str:
    return str(row.get("_display_path_label") or row.get("path_label", ""))


def path_display(row: dict[str, Any], coords: dict[str, str], *, group_type: str = "single") -> str:
    label = row_display_path_label(row)
    coord = ""
    shared = row.get("shared_copy_affine_uids")
    if isinstance(shared, list) and shared:
        coord = affine_uid_to_coord(shared[0])
    coord = coord or coords.get(label, "")
    return label_html(label, group_type=group_type) + (f":{h(coord)}" if coord else "")


def irrep_name(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("label", ""))
    return str(value)


def irrep_dim(value: Any) -> object:
    if isinstance(value, dict):
        for key in ("dimension", "degree"):
            if key in value:
                return value[key]
        rep_degree = value.get("rep_degree")
        if rep_degree not in (None, "", 0):
            try:
                return abs(int(rep_degree))
            except Exception:
                try:
                    return abs(float(rep_degree))
                except Exception:
                    return rep_degree
        chars = value.get("characters_zero")
        if isinstance(chars, list) and chars:
            first = chars[0]
            if isinstance(first, list) and first:
                real_part = first[0]
            else:
                real_part = first
            try:
                rounded = round(float(real_part))
            except Exception:
                return None
            if abs(float(real_part) - rounded) <= 1e-7:
                return rounded
    return None


def irrep_dimension_lookup_from_audit(audit: dict[str, Any] | None, group_type: str) -> dict[tuple[str, str], dict[str, Any]]:
    if not isinstance(audit, dict):
        return {}
    branch = audit.get("branches", {}).get(group_type, {})
    if not isinstance(branch, dict):
        return {}
    bs_audit = branch.get("bs", {})
    if not isinstance(bs_audit, dict):
        return {}
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in bs_audit.get("k_irrep_character_tables", []):
        if not isinstance(entry, dict):
            continue
        k_label = str(entry.get("label", ""))
        basis = entry.get("basis", {})
        if not k_label or not isinstance(basis, dict):
            continue
        for irrep in basis.get("irreps", []):
            if not isinstance(irrep, dict):
                continue
            irrep_label = str(irrep.get("label", ""))
            if irrep_label:
                lookup[(k_label, irrep_label)] = irrep
    return lookup


def irrep_with_metadata(
    k_label: str,
    irrep: object,
    lookup: dict[tuple[str, str], dict[str, Any]],
) -> object:
    name = irrep_name(irrep)
    return lookup.get((base_cell_label(k_label), name), irrep)


def base_cell_label(value: object) -> str:
    return str(value or "").split("#", 1)[0]


def relation_lines(
    realizations: Any,
    source_label: str,
    target_label: str,
    group_type: str,
    irrep_lookup: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> list[str]:
    if not isinstance(realizations, list):
        return []
    if irrep_lookup is None:
        irrep_lookup = {}
    lines: list[str] = []
    seen: set[str] = set()
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        matrix = realization.get("matrix")
        source_irreps = realization.get("source_irreps", [])
        target_irreps = realization.get("target_irreps", [])
        if not isinstance(matrix, list) or not matrix:
            continue
        if not isinstance(source_irreps, list) or not isinstance(target_irreps, list):
            continue
        for col_idx, source_irrep in enumerate(source_irreps):
            rhs: list[str] = []
            for row_idx, row in enumerate(matrix):
                if not isinstance(row, list) or col_idx >= len(row):
                    continue
                coeff = int(row[col_idx])
                if coeff == 0:
                    continue
                target_irrep = target_irreps[row_idx] if row_idx < len(target_irreps) else f"IR{row_idx + 1}"
                target_irrep_meta = irrep_with_metadata(target_label, target_irrep, irrep_lookup)
                term = label_html(
                    target_label,
                    group_type=group_type,
                    irrep=target_irrep_meta,
                    dim=irrep_dim(target_irrep_meta),
                )
                rhs.append(term if coeff == 1 else f"{coeff}{term}")
            if not rhs:
                continue
            source_irrep_meta = irrep_with_metadata(source_label, source_irrep, irrep_lookup)
            line = (
                label_html(
                    source_label,
                    group_type=group_type,
                    irrep=source_irrep_meta,
                    dim=irrep_dim(source_irrep_meta),
                )
                + "&rarr;"
                + "&oplus;".join(rhs)
            )
            if line not in seen:
                seen.add(line)
                lines.append(line)
    return lines


def numeric_irrep_dim(
    k_label: str,
    irrep: object,
    lookup: dict[tuple[str, str], dict[str, Any]],
) -> int | None:
    meta = irrep_with_metadata(k_label, irrep, lookup)
    dim = irrep_dim(meta)
    if dim in (None, ""):
        return None
    try:
        value = int(dim)
    except Exception:
        return None
    return value if value > 0 else None


def realization_preserves_dimensions(
    realization: dict[str, Any],
    source_label: str,
    target_label: str,
    lookup: dict[tuple[str, str], dict[str, Any]],
) -> bool:
    matrix = realization.get("matrix")
    source_irreps = realization.get("source_irreps", [])
    target_irreps = realization.get("target_irreps", [])
    if not isinstance(matrix, list) or not isinstance(source_irreps, list) or not isinstance(target_irreps, list):
        return True
    for col_idx, source_irrep in enumerate(source_irreps):
        source_dim = numeric_irrep_dim(source_label, source_irrep, lookup)
        if source_dim is None:
            continue
        target_total = 0
        saw_all_target_dims = True
        for row_idx, row in enumerate(matrix):
            if not isinstance(row, list) or col_idx >= len(row):
                continue
            coeff = int(row[col_idx])
            if coeff == 0:
                continue
            if row_idx >= len(target_irreps):
                saw_all_target_dims = False
                continue
            target_dim = numeric_irrep_dim(target_label, target_irreps[row_idx], lookup)
            if target_dim is None:
                saw_all_target_dims = False
                continue
            target_total += coeff * target_dim
        if saw_all_target_dims and target_total != source_dim:
            return False
    return True


def row_preserves_subduction_dimensions(
    row: dict[str, Any],
    group_type: str,
    lookup: dict[tuple[str, str], dict[str, Any]],
) -> bool:
    if not lookup:
        return True
    path_label = str(row.get("path_label", ""))
    for side, endpoint_key in (("left", "left_maximal"), ("right", "right_maximal")):
        endpoint_label = str(row.get(endpoint_key, ""))
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            if not realization_preserves_dimensions(realization, endpoint_label, path_label, lookup):
                return False
    return True


def audit_bs_for_group(audit: dict[str, Any] | None, group_type: str) -> dict[str, Any]:
    if not isinstance(audit, dict):
        return {}
    branch = audit.get("branches", {}).get(group_type, {})
    if not isinstance(branch, dict):
        return {}
    bs = branch.get("bs", {})
    return bs if isinstance(bs, dict) else {}


def antiunitary_little_group_by_label(audit_bs: dict[str, Any]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    tables = audit_bs.get("k_irrep_character_tables", [])
    if not isinstance(tables, list):
        return out
    for table_entry in tables:
        if not isinstance(table_entry, dict):
            continue
        label = str(table_entry.get("label") or "")
        basis = table_entry.get("basis", {})
        if not label or not isinstance(basis, dict):
            continue
        if "has_antiunitary_little_group" in basis:
            out[label] = bool(basis["has_antiunitary_little_group"])
            continue
        time_reversals = basis.get("magnetic_little_group_time_reversal", [])
        out[label] = isinstance(time_reversals, list) and any(int(value) == -1 for value in time_reversals)
    return out


def paper_representative_exact_label_by_paper(branch: dict[str, Any], audit_bs: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for source in (branch, audit_bs):
        variables = source.get("paper_projected_variables", []) if isinstance(source, dict) else []
        if not isinstance(variables, list):
            continue
        for variable in variables:
            if not isinstance(variable, dict):
                continue
            paper_label = str(variable.get("paper_manifold") or variable.get("manifold") or "")
            exact_label = base_cell_label(
                variable.get("k_label")
                or variable.get("cell")
                or variable.get("exact_manifold")
                or variable.get("manifold")
            )
            if paper_label and exact_label:
                out.setdefault(paper_label, exact_label)
    return out


def copy_display_split_labels(branch: dict[str, Any], audit_bs: dict[str, Any]) -> set[str]:
    anti_by_label = antiunitary_little_group_by_label(audit_bs)
    has_antiunitary_group_action = any(anti_by_label.values())
    if not has_antiunitary_group_action:
        return set()
    representative_by_paper = paper_representative_exact_label_by_paper(branch, audit_bs)
    labels: set[str] = set()
    for paper_label in branch_dbandrep_endpoint_labels(branch):
        representative = representative_by_paper.get(paper_label, paper_label)
        if anti_by_label.get(representative) is False:
            labels.add(paper_label)
    return labels


def unique_source_cell_base(row: dict[str, Any], side: str) -> str:
    labels: set[str] = set()
    realizations = row.get(f"{side}_realizations", [])
    if not isinstance(realizations, list):
        return ""
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        source = realization.get("source_cell") or realization.get("source_manifold")
        if source is not None:
            labels.add(base_cell_label(source))
    if len(labels) != 1:
        return ""
    return next(iter(labels))


def row_connects_distinct_source_endpoint_representatives(row: dict[str, Any]) -> bool:
    left_source = unique_source_cell_base(row, "left")
    right_source = unique_source_cell_base(row, "right")
    return bool(left_source and right_source and left_source != right_source)


def copy_equivalent_source_labels_by_paper(branch: dict[str, Any]) -> dict[str, set[str]]:
    equivalent: dict[str, set[str]] = {}
    for paper_row in branch.get("paper_direct_connection_rows", []) or []:
        if not isinstance(paper_row, dict):
            continue
        paper_label = str(paper_row.get("left_maximal") or "")
        if not paper_label or paper_label != str(paper_row.get("right_maximal") or ""):
            continue
        try:
            row = exact_realization_row_for_paper_record(branch, paper_row)
        except Exception:
            continue
        left_source = unique_source_cell_base(row, "left")
        right_source = unique_source_cell_base(row, "right")
        if not left_source or not right_source or left_source == right_source:
            continue
        labels = equivalent.setdefault(paper_label, {paper_label})
        labels.add(left_source)
        labels.add(right_source)
    changed = True
    while changed:
        changed = False
        for labels in list(equivalent.values()):
            for paper_label, other in list(equivalent.items()):
                if labels is other or labels.isdisjoint(other):
                    continue
                before = len(labels)
                labels.update(other)
                if len(labels) != before:
                    changed = True
                equivalent[paper_label] = labels
    return equivalent


def copy_distinguished_source_labels_by_paper(branch: dict[str, Any]) -> dict[str, set[str]]:
    distinguished: dict[str, set[str]] = {}
    for row_source in ("paper_direct_connection_rows", "paper_independent_connection_rows"):
        for paper_row in branch.get(row_source, []) or []:
            if not isinstance(paper_row, dict):
                continue
            paper_label = str(paper_row.get("left_maximal") or "")
            if not paper_label or paper_label != str(paper_row.get("right_maximal") or ""):
                continue
            try:
                row = exact_realization_row_for_paper_record(branch, paper_row)
            except Exception:
                continue
            left_source = unique_source_cell_base(row, "left")
            right_source = unique_source_cell_base(row, "right")
            if not left_source or left_source != right_source:
                continue
            distinguished.setdefault(paper_label, set()).add(left_source)
    return distinguished


def collapse_unsplit_endpoint_realizations(
    row: dict[str, Any],
    side: str,
    split_labels: set[str],
) -> None:
    maximal_key = "left_maximal" if side == "left" else "right_maximal"
    paper_label = str(row.get(maximal_key, ""))
    if paper_label in split_labels:
        return
    realizations = row.get(f"{side}_realizations", [])
    if not isinstance(realizations, list):
        return
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        key = (
            str(realization.get("target_manifold") or ""),
            str(realization.get("target_cell") or ""),
        )
        selected.setdefault(key, realization)
    row[f"{side}_realizations"] = list(selected.values())


def combined_relation_cell(
    rows_by_group: dict[str, dict[str, Any]],
    side: str,
    irrep_lookups: dict[str, dict[tuple[str, str], dict[str, Any]]] | None = None,
) -> str:
    if irrep_lookups is None:
        irrep_lookups = {}
    parts: list[str] = []
    for group_type in ("single", "double"):
        row = rows_by_group.get(group_type)
        if not row:
            continue
        source = str(
            row.get(f"{side}_display_label")
            or row.get("left_maximal" if side == "left" else "right_maximal", "")
        )
        target = str(row.get("path_label", ""))
        realizations = row.get(f"{side}_realizations", [])
        lines = relation_lines(
            realizations,
            source,
            target,
            group_type,
            irrep_lookups.get(group_type, {}),
        )
        if not lines:
            matrix_count = len(realizations) if isinstance(realizations, list) else 0
            lines = [f"{h(group_type)}: {matrix_count} realization matrix/matrices"]
        if parts:
            parts.append("<hr>")
        parts.extend(lines)
    return "<br>".join(parts)


def row_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("left_maximal", "")),
        str(row.get("path_label", "")),
        str(row.get("right_maximal", "")),
        "|".join(str(x) for x in row.get("shared_copy_affine_uids", []) or []),
    )


def main_dbandrep_row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("left_display_label") or row.get("left_maximal", "")),
        str(row.get("path_label", "")),
        str(row.get("right_display_label") or row.get("right_maximal", "")),
    )


def integer_matrix_key(matrix: Any) -> tuple[tuple[int, ...], ...]:
    if not isinstance(matrix, list):
        return ()
    rows: list[tuple[int, ...]] = []
    for row in matrix:
        if not isinstance(row, list):
            return ()
        rows.append(tuple(int(value) for value in row))
    return tuple(rows)


def matrix_with_permuted_rows(
    matrix: tuple[tuple[int, ...], ...],
    permutation: tuple[int, ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(matrix[index] for index in permutation)


def matrix_with_sorted_columns(matrix: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    if not matrix:
        return ()
    column_count = max((len(row) for row in matrix), default=0)
    columns = sorted(
        tuple(row[col] if col < len(row) else 0 for row in matrix)
        for col in range(column_count)
    )
    return tuple(
        tuple(column[row_index] for column in columns)
        for row_index in range(len(matrix))
    )


def row_profile_blocks(
    left_matrix: tuple[tuple[int, ...], ...],
    right_matrix: tuple[tuple[int, ...], ...],
) -> list[list[int]]:
    profiles: dict[tuple[Any, ...], list[int]] = {}
    for row_index in range(len(left_matrix)):
        left_row = left_matrix[row_index]
        right_row = right_matrix[row_index]
        profile = (tuple(sorted(left_row)), tuple(sorted(right_row)))
        profiles.setdefault(profile, []).append(row_index)
    return [profiles[key] for key in sorted(profiles)]


def canonical_restriction_pair(
    left_matrix: tuple[tuple[int, ...], ...],
    right_matrix: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]:
    return canonical_restriction_family([left_matrix], [right_matrix])


def canonical_restriction_family(
    left_matrices: list[tuple[tuple[int, ...], ...]],
    right_matrices: list[tuple[tuple[int, ...], ...]],
) -> tuple[tuple[tuple[tuple[int, ...], ...], ...], tuple[tuple[tuple[int, ...], ...], ...]]:
    matrices = left_matrices + right_matrices
    if not matrices:
        return ((), ())
    row_count = len(matrices[0])
    if any(len(matrix) != row_count for matrix in matrices):
        raise ValueError(
            "restriction matrices over the same target manifold do not have the same target-irrep row count"
        )
    profile_left = tuple(tuple(row) for row in left_matrices[0]) if left_matrices else ()
    profile_right = tuple(tuple(row) for row in right_matrices[0]) if right_matrices else ()
    blocks = row_profile_blocks(profile_left, profile_right) if left_matrices and right_matrices else [[idx] for idx in range(row_count)]
    if len(matrices) > 2:
        profiles: dict[tuple[Any, ...], list[int]] = {}
        for row_index in range(row_count):
            profile = (
                tuple(sorted(tuple(sorted(matrix[row_index])) for matrix in left_matrices)),
                tuple(sorted(tuple(sorted(matrix[row_index])) for matrix in right_matrices)),
            )
            profiles.setdefault(profile, []).append(row_index)
        blocks = [profiles[key] for key in sorted(profiles)]
    def key_for_permutation(
        permutation: tuple[int, ...],
    ) -> tuple[tuple[tuple[tuple[int, ...], ...], ...], tuple[tuple[tuple[int, ...], ...], ...]]:
        left_key = tuple(sorted({
            matrix_with_sorted_columns(matrix_with_permuted_rows(matrix, permutation))
            for matrix in left_matrices
        }))
        right_key = tuple(sorted({
            matrix_with_sorted_columns(matrix_with_permuted_rows(matrix, permutation))
            for matrix in right_matrices
        }))
        return (left_key, right_key)

    base_permutation = tuple(index for block in blocks for index in block)
    base_key = key_for_permutation(base_permutation)
    permutation_count = math.prod(math.factorial(len(block)) for block in blocks)
    if permutation_count > 40320:
        invariant_under_block_generators = True
        offset = 0
        for block in blocks:
            for local_index in range(len(block) - 1):
                swapped = list(base_permutation)
                pos = offset + local_index
                swapped[pos], swapped[pos + 1] = swapped[pos + 1], swapped[pos]
                if key_for_permutation(tuple(swapped)) != base_key:
                    invariant_under_block_generators = False
                    break
            if not invariant_under_block_generators:
                break
            offset += len(block)
        if invariant_under_block_generators:
            return base_key
        # Display-layer row coalescing must never merge relations unless the
        # equivalence is explicit.  If the quotient by target-row permutations
        # is too large to canonicalize exactly here, keep the exact ordered
        # incidence key instead of guessing an identification.
        return base_key
    best: tuple[tuple[tuple[tuple[int, ...], ...], ...], tuple[tuple[tuple[int, ...], ...], ...]] | None = None
    block_permutations = [list(itertools.permutations(block)) for block in blocks]
    for block_choice in itertools.product(*block_permutations):
        permutation = tuple(index for block in block_choice for index in block)
        key = key_for_permutation(permutation)
        if best is None or key < best:
            best = key
    if best is None:
        return ((), ())
    return best


def realizations_by_target(realizations: Any) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(realizations, list):
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        target = str(realization.get("target_manifold") or "")
        if not target:
            target = str(realization.get("target_cell") or "")
        if not target:
            raise ValueError("restriction realization is missing target manifold/cell")
        out.setdefault(target, []).append(realization)
    return out


def realization_target_sort_key(realization: dict[str, Any]) -> tuple[str, str]:
    return (
        str(realization.get("target_manifold") or ""),
        str(realization.get("target_cell") or ""),
    )


def source_cell_branch_rows(
    row: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if int(row.get("path_dim") or -1) > 1 and metadata_by_label is not None:
        endpoint_kinds = set()
        for side in ("left", "right"):
            endpoint_kinds |= boundary_point_kind_set(
                metadata_by_label,
                row.get(f"{side}_maximal", ""),
            )
        if "reciprocal_period" in endpoint_kinds:
            return [row]
    left_by_target = realizations_by_target(row.get("left_realizations"))
    right_by_target = realizations_by_target(row.get("right_realizations"))
    if not left_by_target or not right_by_target:
        return [row]
    if set(left_by_target) != set(right_by_target):
        # Splitting is only a display normalization.  If the two endpoint
        # restrictions do not determine the same target branches, there is no
        # canonical source-cell pairing to display, so keep the original
        # aggregate row instead of inventing a pairing.
        return [row]
    branch_pairs: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for target in sorted(left_by_target):
        left_items = sorted(left_by_target[target], key=realization_target_sort_key)
        right_items = sorted(right_by_target[target], key=realization_target_sort_key)
        target_cells = {
            str(item.get("target_cell") or "")
            for item in left_items + right_items
        }
        target_cells.discard("")
        left_source_cells = {
            str(item.get("source_cell") or "")
            for item in left_items
        }
        right_source_cells = {
            str(item.get("source_cell") or "")
            for item in right_items
        }
        left_source_cells.discard("")
        right_source_cells.discard("")
        if (
            len(target_cells) <= 1
            and (len(left_items) != 1 or len(right_items) != 1)
            and len(left_source_cells) <= 1
            and len(right_source_cells) <= 1
        ):
            return [row]
        if len(left_items) == len(right_items):
            paired_items = list(zip(left_items, right_items))
        elif len(left_items) == 1:
            paired_items = [(left_items[0], right_item) for right_item in right_items]
        elif len(right_items) == 1:
            paired_items = [(left_item, right_items[0]) for left_item in left_items]
        else:
            # Multiple-to-multiple source-cell pairing is not determined by the
            # display payload alone.  The strict output is the unsplit row.
            return [row]
        for left_realization, right_realization in paired_items:
            branch_key = (
                str(left_realization.get("source_cell") or ""),
                str(right_realization.get("source_cell") or ""),
            )
            if not branch_key[0] or not branch_key[1]:
                raise ValueError("restriction realization is missing source cell")
            branch_pairs.setdefault(branch_key, []).append((left_realization, right_realization))
    if len(branch_pairs) <= 1:
        return [row]
    provisional_rows: list[dict[str, Any]] = []
    for branch_key in sorted(branch_pairs):
        split_row = dict(row)
        split_row["left_realizations"] = [pair[0] for pair in branch_pairs[branch_key]]
        split_row["right_realizations"] = [pair[1] for pair in branch_pairs[branch_key]]
        split_row["_display_source_cell_branch"] = branch_key
        provisional_rows.append(split_row)
    restriction_keys = {display_restriction_key(split_row) for split_row in provisional_rows}
    if len(restriction_keys) <= 1:
        return [row]
    rows: list[dict[str, Any]] = []
    for split_row in provisional_rows:
        rows.append(split_row)
    return rows


def k_manifold_constant_vectors(branch: dict[str, Any]) -> dict[str, tuple[Fraction, ...]]:
    out: dict[str, tuple[Fraction, ...]] = {}
    for entry in branch.get("k_manifolds", []) or []:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", ""))
        kv = entry.get("kv", {})
        if not label or not isinstance(kv, dict):
            continue
        constant = kv.get("constant_vector", [])
        if not isinstance(constant, list):
            continue
        try:
            out[label] = tuple(Fraction(str(value)) for value in constant)
        except Exception:
            continue
    return out


def narrow_endpoint_copies_to_source_cells(
    row: dict[str, Any],
    k_constants: dict[str, tuple[Fraction, ...]],
) -> dict[str, Any]:
    narrowed = dict(row)
    for side in ("left", "right"):
        realizations = narrowed.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        source_bases = {
            base_cell_label(realization.get("source_cell"))
            for realization in realizations
            if isinstance(realization, dict) and realization.get("source_cell")
        }
        if len(source_bases) != 1:
            continue
        source_base = next(iter(source_bases))
        source_constant = k_constants.get(source_base)
        if source_constant is None:
            continue
        copy_key = f"{side}_endpoint_copy_affine_uids"
        copies = [str(value) for value in narrowed.get(copy_key, []) or []]
        if len(copies) <= 1:
            continue
        matching = [
            copy_uid
            for copy_uid in copies
            if affine_constant_vector(copy_uid) == source_constant
        ]
        if len(matching) != 1:
            raise ValueError(
                f"expected a unique endpoint copy for {side} source cell "
                f"{source_base}, found {matching}"
            )
        narrowed[copy_key] = matching
        narrowed[f"_display_{side}_coord"] = source_constant
    return narrowed


def paired_restriction_key(row: dict[str, Any]) -> tuple[Any, ...]:
    left_by_target = realizations_by_target(row.get("left_realizations"))
    right_by_target = realizations_by_target(row.get("right_realizations"))
    if set(left_by_target) != set(right_by_target):
        raise ValueError(
            "left/right restriction realizations do not refer to the same target manifolds"
        )
    pairs: list[Any] = []
    for target in sorted(left_by_target):
        left_matrices = [
            integer_matrix_key(realization.get("matrix"))
            for realization in left_by_target[target]
        ]
        right_matrices = [
            integer_matrix_key(realization.get("matrix"))
            for realization in right_by_target[target]
        ]
        pairs.append(canonical_restriction_family(left_matrices, right_matrices))
    return tuple(sorted(set(pairs)))


def display_restriction_side_key(row: dict[str, Any], side: str) -> tuple[Any, ...]:
    entries: list[tuple[Any, ...]] = []
    realizations = row.get(f"{side}_realizations", [])
    if not isinstance(realizations, list):
        return tuple()
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        source_irreps = tuple(irrep_name(value) for value in realization.get("source_irreps", []) or [])
        target_irreps = tuple(irrep_name(value) for value in realization.get("target_irreps", []) or [])
        matrix = integer_matrix_key(realization.get("matrix"))
        if matrix:
            entries.append((source_irreps, target_irreps, matrix))
    return tuple(sorted(entries))


def display_restriction_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        display_restriction_side_key(row, "left"),
        display_restriction_side_key(row, "right"),
    )


def dbandrep_branch_incidence_key(row: dict[str, Any]) -> tuple[Any, ...]:
    left_label = str(row.get("left_display_label") or row.get("left_maximal", ""))
    right_label = str(row.get("right_display_label") or row.get("right_maximal", ""))
    path_label = row_display_path_label(row)
    path_dim = int(row.get("path_dim") or -1)
    restriction_pair = paired_restriction_key(row)
    forward = (left_label, right_label, restriction_pair)
    reverse = (
        right_label,
        left_label,
        tuple((right_key, left_key) for left_key, right_key in restriction_pair),
    )
    return (path_dim, path_label, min(forward, reverse))


def dbandrep_relation_family_key(row: dict[str, Any]) -> tuple[Any, ...]:
    left_label = str(row.get("left_display_label") or row.get("left_maximal", ""))
    right_label = str(row.get("right_display_label") or row.get("right_maximal", ""))
    restriction_pair = paired_restriction_key(row)
    forward = (left_label, right_label, restriction_pair)
    reverse = (
        right_label,
        left_label,
        tuple((right_key, left_key) for left_key, right_key in restriction_pair),
    )
    return min(forward, reverse)


def dbandrep_path_copy_row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    branch_identity = str(row.get("_display_branch_identity", ""))
    preserves_copy_incidence_identity = (
        "direct_incidence=" in branch_identity
        or (
            bool(row.get("_display_representation_domain_copy_incidence"))
            and bool(branch_identity)
        )
    )
    if preserves_copy_incidence_identity:
        branch_identity = branch_identity
    elif row.get("_display_force_collapse_endpoint_copy_line"):
        branch_identity = ""
    elif row.get("_display_collapse_multi_copy_boundary_endpoint"):
        branch_identity = ""
    elif row.get("_display_collapse_origin_reciprocal_line_copy"):
        branch_identity = ""
    elif row.get("_display_collapse_endpoint_copy_line"):
        if preserves_copy_incidence_identity:
            branch_identity = branch_identity
        elif row.get("_display_endpoint_copy_branch_is_paper_distinct"):
            endpoint_copy = absolute_endpoint_copy_identity(row)
            branch_identity = f"endpoint_copy={endpoint_copy!r}".replace("|", "/")
        elif (
            row.get("_display_high_symmetry_path")
            and "endpoint_copy=" in branch_identity
        ):
            branch_identity = branch_identity
        else:
            branch_identity = ""
    elif (
        row_is_copy_distinguished_line_path(row)
        and not row.get("_display_multi_affine_line_copy")
        and not row_has_nontrivial_branching(row)
        and row_has_multi_source_irrep_family(row)
    ):
        branch_identity = ""
    elif row_is_copy_distinguished_line_path(row):
        branch_identity = "relative_affine=" + repr(affine_display_record_identity(row)).replace("|", "/")
        if row.get("_display_preserve_absolute_endpoint_copy"):
            branch_identity += (
                "|endpoint_copy_abs="
                + repr(absolute_endpoint_copy_identity(row)).replace("|", "/")
            )
    return (
        str(row.get("left_display_label") or row.get("left_maximal", "")),
        row_display_path_label(row),
        str(row.get("right_display_label") or row.get("right_maximal", "")),
        int(row.get("path_dim") or -1),
        branch_identity,
    )


def dbandrep_table_display_identity(row: dict[str, Any]) -> str:
    identity = str(row.get("_display_branch_identity") or "")
    if not identity:
        return ""
    bookkeeping_prefixes = (
        "path_copy=",
        "direct_path_orbit=",
        "relation_copy=",
        "display_endpoint_copy=",
        "independent_family=",
    )
    preserved_prefixes = (
        "direct_path_copy=",
        "restriction_sector=",
        "target_branch=",
        "endpoint_copy=",
        "endpoint_copy_abs=",
        "direct_incidence=",
        "exact_boundary_line",
        "relative_affine=",
    )
    cleaned_parts: list[str] = []
    parts = re.split(
        r"\|(?=(?:direct_path_orbit|direct_path_copy|restriction_sector|target_branch|"
        r"endpoint_copy|endpoint_copy_abs|direct_incidence|exact_boundary_line|"
        r"relative_affine|path_copy|relation_copy|display_endpoint_copy|"
        r"independent_family)=)",
        identity,
    )
    for part in parts:
        if not part:
            continue
        if part == "copy":
            continue
        if any(part.startswith(prefix) for prefix in bookkeeping_prefixes):
            continue
        if not any(part.startswith(prefix) for prefix in preserved_prefixes):
            continue
        cleaned_parts.append(part)
    return "|".join(cleaned_parts)


def merge_dbandrep_table_display_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = (dbandrep_branch_incidence_key(row), dbandrep_table_display_identity(row))
        if key in merged:
            merged[key] = merge_equivalent_dbandrep_representative(merged[key], row)
        else:
            merged[key] = row
    return list(merged.values())


def strip_display_endpoint_copy_identity(identity: object) -> str:
    parts = [
        part
        for part in str(identity or "").split("|")
        if part
        and not part.startswith("display_endpoint_copy=")
        and not part.startswith("endpoint_copy=")
    ]
    return "|".join(parts)


def affine_display_record_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    left_uids = [value for value in row.get("left_endpoint_copy_affine_uids", []) or [] if value is not None]
    right_uids = [value for value in row.get("right_endpoint_copy_affine_uids", []) or [] if value is not None]
    displacements = []
    for left_uid in left_uids:
        for right_uid in right_uids:
            displacement = affine_displacement_between(left_uid, right_uid)
            if displacement is not None:
                displacements.append(displacement)
    return (
        tuple(
            tuple(affine_basis_columns(value))
            for value in row.get("shared_copy_affine_uids", []) or []
        ),
        tuple(sorted(displacements)),
    )


def absolute_endpoint_copy_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or []),
    )


def mark_absolute_endpoint_copy_display_collisions(rows: list[dict[str, Any]]) -> None:
    rows_by_relative_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("_display_collapse_endpoint_copy_line"):
            continue
        if not row_is_copy_distinguished_line_path(row):
            continue
        if not row_has_nontrivial_branching(row):
            continue
        row.pop("_display_preserve_absolute_endpoint_copy", None)
        rows_by_relative_key.setdefault(dbandrep_path_copy_row_key(row), []).append(row)
    for relative_rows in rows_by_relative_key.values():
        absolute_identities = {
            absolute_endpoint_copy_identity(row)
            for row in relative_rows
        }
        if len(absolute_identities) <= 1:
            continue
        for row in relative_rows:
            row["_display_preserve_absolute_endpoint_copy"] = True


def mark_colliding_affine_display_copies(rows: list[dict[str, Any]]) -> None:
    collision_groups: dict[tuple[Any, ...], dict[tuple[Any, ...], list[dict[str, Any]]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get("_display_collapse_endpoint_copy_line"):
            continue
        try:
            key = (dbandrep_path_copy_row_key(row), dbandrep_branch_incidence_key(row))
        except Exception:
            continue
        collision_groups.setdefault(key, {}).setdefault(affine_display_record_identity(row), []).append(row)
    for records_by_identity in collision_groups.values():
        if len(records_by_identity) <= 1:
            continue
        for identity, identity_rows in records_by_identity.items():
            identity_text = "affine_copy=" + repr(identity).replace("|", "/")
            for row in identity_rows:
                branch_identity = str(row.get("_display_branch_identity") or "")
                parts = [part for part in branch_identity.split("|") if part]
                if identity_text not in parts:
                    parts.append(identity_text)
                row["_display_branch_identity"] = "|".join(parts)


def paper_record_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("left_maximal", "")),
        str(row.get("path_label", "")),
        str(row.get("right_maximal", "")),
        tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or []),
    )


def paper_record_identity_members(row: dict[str, Any]) -> set[tuple[Any, ...]]:
    identities = {paper_record_identity(row)}
    members = row.get("family_member_records")
    if not isinstance(members, list) or not members:
        return identities
    for member in members:
        if not isinstance(member, dict):
            continue
        inherited = dict(row)
        inherited.update(member)
        identities.add(paper_record_identity(inherited))
    return identities


def independent_family_member_count_by_record(branch: dict[str, Any]) -> dict[tuple[Any, ...], int]:
    out: dict[tuple[Any, ...], int] = {}
    for list_name in ("paper_independent_path_rows", "paper_independent_connection_rows"):
        rows = branch.get(list_name, [])
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            family_members = row.get("family_member_records")
            if not isinstance(family_members, list) or not family_members:
                family_members = [row]
            count = sum(1 for member in family_members if isinstance(member, dict))
            if count <= 0:
                continue
            out[paper_record_family_identity(row)] = count
            for member in family_members:
                if isinstance(member, dict):
                    out[paper_record_family_identity(member)] = count
    return out


def merged_realization_row_for_paper_record(
    branch: dict[str, Any],
    paper_row: dict[str, Any],
) -> dict[str, Any]:
    identities = paper_record_identity_members(paper_row)
    display_rows = branch.get("dbandrep_display_rows") or branch.get("dbandrep_compatibility_rows", [])
    if not isinstance(display_rows, list):
        display_rows = []
    merged: dict[str, Any] | None = None
    for row in display_rows:
        if not isinstance(row, dict):
            continue
        if paper_record_identity(row) not in identities:
            continue
        merged = dict(row) if merged is None else merge_dbandrep_row(merged, row)
    if merged is None:
        raise ValueError(f"missing realization data for DBANDREP connection row {paper_record_identity(paper_row)}")
    out = dict(paper_row)
    for key in (
        "left_realizations",
        "right_realizations",
        "path_uid",
        "compatibility_relation_family_key",
    ):
        if key in merged:
            out[key] = merged[key]
    return out


def merged_display_source_rows(
    branch: dict[str, Any],
    maximal_labels: set[str],
    metadata_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_record: dict[tuple[Any, ...], dict[str, Any]] = {}
    display_rows = list(branch.get("dbandrep_display_rows") or branch.get("dbandrep_compatibility_rows", []))
    same_copy_labels_by_path: dict[str, set[str]] = {}
    same_copy_line_directions_by_label: dict[str, set[tuple[str, ...]]] = {}
    for row in display_rows:
        if not isinstance(row, dict) or not row_uses_maximal_endpoints(row, maximal_labels):
            continue
        if not row_is_same_maximal_copy_connection(row):
            continue
        path_label = str(row.get("path_label", ""))
        label = str(row.get("left_maximal", ""))
        if path_label and label:
            same_copy_labels_by_path.setdefault(path_label, set()).add(label)
        if int(row.get("path_dim") or -1) == 1 and label:
            same_copy_line_directions_by_label.setdefault(label, set()).add(
                tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or [])
            )
    boundary_copy_labels = (
        reciprocal_period_endpoint_labels(metadata_by_label)
        | reciprocal_period_copy_endpoint_labels(metadata_by_label)
        | wigner_seitz_face_endpoint_labels(metadata_by_label)
        | true_maximal_rdf_reciprocal_endpoint_labels(
            metadata_by_label,
            branch_maximal_labels(branch),
        )
    )
    boundary_star_labels = {
        label
        for label, directions in same_copy_line_directions_by_label.items()
        if len(directions) > 1
    }
    display_active_same_copy_labels = (
        boundary_copy_labels
        | boundary_star_labels
        | representation_domain_endpoint_copy_labels(branch, metadata_by_label)
    )
    keep_same_copy_connection_records: set[tuple[Any, ...]] = set()
    for row in display_rows:
        if (
            isinstance(row, dict)
            and row_uses_maximal_endpoints(row, maximal_labels)
            and row_is_same_maximal_copy_connection(row)
            and str(row.get("left_maximal", "")) in display_active_same_copy_labels
        ):
            keep_same_copy_connection_records.add(paper_record_identity(row))
    for row in display_rows:
        if not isinstance(row, dict) or not row_uses_maximal_endpoints(row, maximal_labels):
            continue
        if row_is_same_maximal_copy_connection(row):
            continue
        path_label = str(row.get("path_label", ""))
        labels = same_copy_labels_by_path.get(path_label, set())
        left_label = str(row.get("left_maximal", ""))
        right_label = str(row.get("right_maximal", ""))
        if not (left_label in labels and right_label in labels):
            continue
        if not ({left_label, right_label} & display_active_same_copy_labels):
            continue
        for candidate in display_rows:
            if (
                isinstance(candidate, dict)
                and row_is_same_maximal_copy_connection(candidate)
                and str(candidate.get("path_label", "")) == path_label
                and str(candidate.get("left_maximal", "")) in {left_label, right_label}
                and str(candidate.get("left_maximal", "")) in display_active_same_copy_labels
            ):
                keep_same_copy_connection_records.add(paper_record_identity(candidate))
    for row in display_rows:
        if not isinstance(row, dict) or not row_uses_maximal_endpoints(row, maximal_labels):
            continue
        if (
            row_is_same_maximal_copy_connection(row)
            and paper_record_identity(row) not in keep_same_copy_connection_records
        ):
            continue
        if row_is_same_maximal_copy_connection(row):
            row = dict(row)
            row["_display_active_same_copy_connection"] = True
        key = paper_record_identity(row)
        if key in rows_by_record:
            rows_by_record[key] = merge_dbandrep_row(rows_by_record[key], row)
        else:
            rows_by_record[key] = dict(row)
    return sorted(rows_by_record.values(), key=display_row_sort_key)


def exact_realization_row_for_paper_record(
    branch: dict[str, Any],
    paper_row: dict[str, Any],
) -> dict[str, Any]:
    identities = paper_record_identity_members(paper_row)
    display_rows = branch.get("dbandrep_display_rows") or branch.get("dbandrep_compatibility_rows", [])
    if not isinstance(display_rows, list):
        display_rows = []
    merged: dict[str, Any] | None = None
    for row in display_rows:
        if not isinstance(row, dict):
            continue
        if paper_record_identity(row) not in identities:
            continue
        merged = dict(row) if merged is None else merge_dbandrep_row(merged, row)
    if merged is None:
        raise ValueError(f"missing realization data for DBANDREP direct row {paper_record_identity(paper_row)}")
    out = dict(paper_row)
    for key in (
        "left_realizations",
        "right_realizations",
        "path_uid",
        "compatibility_relation_family_key",
    ):
        if key in merged:
            out[key] = merged[key]
    return out


def paper_record_has_display_realization(branch: dict[str, Any], paper_row: dict[str, Any]) -> bool:
    identities = paper_record_identity_members(paper_row)
    display_rows = branch.get("dbandrep_display_rows") or branch.get("dbandrep_compatibility_rows", [])
    if not isinstance(display_rows, list):
        return False
    return any(
        isinstance(row, dict) and paper_record_identity(row) in identities
        for row in display_rows
    )


def path_is_non_high_symmetry_boundary_component(
    row: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    if int(row.get("path_dim") or -1) <= 0:
        return False
    metadata = metadata_by_label.get(str(row.get("path_label", "")), {})
    if not isinstance(metadata, dict):
        return False
    if not metadata.get("boundary_source_manifold_labels"):
        return False
    if metadata.get("maximal_line_boundary_seed_labels"):
        return False
    boundary_sources = {
        str(value)
        for value in metadata.get("boundary_source_labels", []) or []
        if value is not None
    }
    for endpoint_key in ("left_maximal", "right_maximal"):
        endpoint_metadata = metadata_by_label.get(str(row.get(endpoint_key, "")), {})
        if not isinstance(endpoint_metadata, dict):
            continue
        endpoint_line_sources = {
            str(value)
            for value in endpoint_metadata.get("maximal_line_boundary_seed_labels", []) or []
            if value is not None
        }
        if endpoint_line_sources & boundary_sources:
            return False
    return True


def boundary_line_is_exact_source_direct_path(
    row: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
    *,
    branch_has_monodromy_rows: bool,
) -> bool:
    if branch_has_monodromy_rows or int(row.get("path_dim") or -1) != 1:
        return False
    metadata = metadata_by_label.get(str(row.get("path_label", "")), {})
    if not isinstance(metadata, dict) or not metadata.get("boundary_source_manifold_labels"):
        return False
    boundary_sources = {
        str(value)
        for value in metadata.get("boundary_source_labels", []) or []
        if value is not None
    }
    if not boundary_sources:
        return False
    for endpoint_key in ("left_maximal", "right_maximal"):
        endpoint_metadata = metadata_by_label.get(str(row.get(endpoint_key, "")), {})
        endpoint_sources = {
            str(value)
            for value in endpoint_metadata.get("boundary_source_labels", []) or []
            if value is not None
        } if isinstance(endpoint_metadata, dict) else set()
        if endpoint_sources != boundary_sources:
            return False
    return True


def boundary_line_is_redundant_same_endpoint_higher_dim_carrier_edge(
    row: dict[str, Any],
    direct_rows: Iterable[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    metadata = metadata_by_label.get(str(row.get("path_label", "")), {})
    if not isinstance(metadata, dict):
        return False
    carrier_labels = {
        str(value)
        for value in metadata.get("boundary_source_manifold_labels", []) or []
        if value is not None
    }
    if not carrier_labels:
        return False
    endpoint_pair = tuple(
        sorted(
            (
                str(row.get("left_maximal", "")),
                str(row.get("right_maximal", "")),
            )
        )
    )
    for direct_row in direct_rows:
        if not isinstance(direct_row, dict) or int(direct_row.get("path_dim") or -1) <= 1:
            continue
        direct_endpoint_pair = tuple(
            sorted(
                (
                    str(direct_row.get("left_maximal", "")),
                    str(direct_row.get("right_maximal", "")),
                )
            )
        )
        if (
            direct_endpoint_pair == endpoint_pair
            and str(direct_row.get("path_label", "")) in carrier_labels
        ):
            carrier_metadata = metadata_by_label.get(str(direct_row.get("path_label", "")), {})
            if (
                isinstance(carrier_metadata, dict)
                and len(carrier_metadata.get("equivalent_cells", []) or []) > 1
            ):
                continue
            return True
    return False


def same_copy_line_connection_has_higher_dim_direct_carrier(
    row: dict[str, Any],
    direct_rows: Iterable[dict[str, Any]],
) -> bool:
    if (
        int(row.get("path_dim") or -1) != 1
        or not row_is_same_maximal_copy_connection(row)
    ):
        return False
    line_uids = [
        str(value)
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    if not line_uids:
        return False
    for direct_row in direct_rows:
        if not isinstance(direct_row, dict) or int(direct_row.get("path_dim") or -1) <= 1:
            continue
        for carrier_uid in direct_row.get("shared_copy_affine_uids", []) or []:
            if carrier_uid is None:
                continue
            for line_uid in line_uids:
                try:
                    if affine_subspace_contains_affine(str(carrier_uid), line_uid):
                        return True
                except Exception:
                    continue
    return False


def same_copy_line_endpoint_pair_identity(row: dict[str, Any]) -> tuple[str, tuple[tuple[str, ...], tuple[str, ...]]] | None:
    if not row_is_same_maximal_copy_connection(row):
        return None
    label = str(row.get("left_maximal", ""))
    left = tuple(
        str(value)
        for value in row.get("left_endpoint_copy_affine_uids", []) or []
        if value is not None
    )
    right = tuple(
        str(value)
        for value in row.get("right_endpoint_copy_affine_uids", []) or []
        if value is not None
    )
    if not label or not left or not right:
        return None
    return label, tuple(sorted((left, right)))


def same_copy_line_connection_has_unique_carrier_for_copy_pair(
    row: dict[str, Any],
    connection_rows: Iterable[dict[str, Any]],
) -> bool:
    pair_identity = same_copy_line_endpoint_pair_identity(row)
    if pair_identity is None:
        return False
    carrier_labels: set[str] = set()
    for candidate in connection_rows:
        if (
            not isinstance(candidate, dict)
            or int(candidate.get("path_dim") or -1) != 1
            or candidate.get("monodromy_constraint_required")
        ):
            continue
        if same_copy_line_endpoint_pair_identity(candidate) != pair_identity:
            continue
        path_label = str(candidate.get("path_label", ""))
        if path_label:
            carrier_labels.add(path_label)
    return len(carrier_labels) == 1


def same_copy_line_connection_is_independent_display_edge(
    row: dict[str, Any],
    branch: dict[str, Any],
) -> bool:
    if (
        int(row.get("path_dim") or -1) != 1
        or not row_is_same_maximal_copy_connection(row)
        or row.get("monodromy_constraint_required")
    ):
        return False
    path_label = str(row.get("path_label", ""))
    if not path_label:
        return False
    endpoint = str(row.get("left_maximal", ""))
    distinguished_sources = copy_distinguished_source_labels_by_paper(branch)
    projection_copy_edge_allowed = (
        branch_has_nontrivial_projection_quotient(branch)
        and not distinguished_sources
    )
    endpoint_is_distinguished = endpoint in distinguished_sources
    if not endpoint_is_distinguished and not projection_copy_edge_allowed:
        return False
    independent_direct_rows = [
        candidate
        for candidate in branch.get("paper_independent_path_rows", []) or []
        if isinstance(candidate, dict)
        and int(candidate.get("path_dim") or -1) == 1
        and str(candidate.get("path_label", "")) == path_label
        and str(candidate.get("left_maximal", "")) != str(candidate.get("right_maximal", ""))
        and not candidate.get("monodromy_constraint_required")
    ]
    if len(independent_direct_rows) != 1:
        return False
    has_same_path_monodromy = any(
        isinstance(candidate, dict)
        and int(candidate.get("path_dim") or -1) == 1
        and str(candidate.get("path_label", "")) == path_label
        and candidate.get("monodromy_constraint_required")
        for candidate in branch.get("paper_direct_connection_rows", []) or []
    )
    if has_same_path_monodromy:
        return False
    if (
        not endpoint_is_distinguished
        and not same_copy_line_connection_has_unique_carrier_for_copy_pair(
            row,
            branch.get("paper_independent_connection_rows", []) or [],
        )
    ):
        return False
    return row_has_nontrivial_branching(row) and not row_restrictions_preserve_irrep_count(row)


def d_bandrep_main_source_rows(
    branch: dict[str, Any],
    maximal_labels: set[str],
    split_labels: set[str],
    metadata_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    independent_family_member_count = independent_family_member_count_by_record(branch)
    independent_path_family_identities: set[tuple[Any, ...]] = set()
    for paper_row in branch.get("paper_independent_path_rows", []) or []:
        if not isinstance(paper_row, dict):
            continue
        independent_path_family_identities.add(paper_record_family_identity(paper_row))
        family_members = paper_row.get("family_member_records")
        if not isinstance(family_members, list) or not family_members:
            family_members = [paper_row]
        for member in family_members:
            if isinstance(member, dict):
                independent_path_family_identities.add(paper_record_family_identity(member))
    direct_path_endpoint_labels: dict[str, set[str]] = {}
    paper_direct_rows = [
        paper_row
        for paper_row in branch.get("paper_direct_path_rows", []) or []
        if isinstance(paper_row, dict)
    ]
    for paper_row in paper_direct_rows:
        if not row_uses_maximal_endpoints(paper_row, maximal_labels):
            continue
        if paper_record_family_identity(paper_row) not in independent_path_family_identities:
            continue
        exact_boundary_direct_line = boundary_line_is_exact_source_direct_path(
            paper_row,
            metadata_by_label,
            branch_has_monodromy_rows=bool(branch.get("dbandrep_monodromy_rows")),
        )
        if (
            path_is_non_high_symmetry_boundary_component(paper_row, metadata_by_label)
            and independent_family_member_count.get(paper_record_family_identity(paper_row), 1) > 1
            and (
                not exact_boundary_direct_line
                or boundary_line_is_redundant_same_endpoint_higher_dim_carrier_edge(
                    paper_row,
                    paper_direct_rows,
                    metadata_by_label,
                )
            )
        ):
            continue
        if not paper_record_has_display_realization(branch, paper_row):
            continue
        path_label = str(paper_row.get("path_label", ""))
        if path_label:
            direct_path_endpoint_labels.setdefault(path_label, set()).update(
                {
                    str(paper_row.get("left_maximal", "")),
                    str(paper_row.get("right_maximal", "")),
                }
        )
        realized = exact_realization_row_for_paper_record(branch, paper_row)
        realized["_display_paper_direct_path_row"] = True
        realized["_display_paper_independent_path_row"] = True
        rows.append(realized)
    for paper_row in branch.get("paper_direct_connection_rows", []) or []:
        if not isinstance(paper_row, dict):
            continue
        if not row_uses_maximal_endpoints(paper_row, maximal_labels):
            continue
        if (
            path_is_non_high_symmetry_boundary_component(paper_row, metadata_by_label)
            and independent_family_member_count.get(paper_record_family_identity(paper_row), 1) > 1
        ):
            continue
        if not paper_record_has_display_realization(branch, paper_row):
            continue
        realized = exact_realization_row_for_paper_record(branch, paper_row)
        independent_same_copy_display_edge = (
            same_copy_line_connection_is_independent_display_edge(
                realized,
                branch,
            )
        )
        if (
            row_is_same_maximal_copy_connection(realized)
            and int(realized.get("path_dim") or -1) == 1
            and not same_copy_line_connection_has_higher_dim_direct_carrier(
                realized,
                paper_direct_rows,
            )
            and not independent_same_copy_display_edge
        ):
            continue
        if independent_same_copy_display_edge:
            realized["_display_same_copy_independent_edge"] = True
        split_connection = (
            str(paper_row.get("left_maximal", "")) in split_labels
            and str(paper_row.get("right_maximal", "")) in split_labels
        )
        endpoint_copy_connection = (
            row_has_nontrivial_branching(realized)
            and row_connects_distinct_source_endpoint_representatives(realized)
            and len(direct_path_endpoint_labels.get(str(paper_row.get("path_label", "")), set())) == 2
        )
        if not split_connection and not endpoint_copy_connection:
            continue
        if endpoint_copy_connection:
            realized["_display_independent_endpoint_connection"] = True
        rows.append(realized)
    existing_identities = {paper_record_identity(row) for row in rows}
    for display_row in merged_display_source_rows(branch, maximal_labels, metadata_by_label):
        identity = paper_record_identity(display_row)
        if identity in existing_identities:
            continue
        if path_is_non_high_symmetry_boundary_component(display_row, metadata_by_label):
            continue
        rows.append(display_row)
        existing_identities.add(identity)
    return sorted(rows, key=display_row_sort_key)


def append_unique_items(target: list[Any], incoming: Any) -> None:
    if not isinstance(incoming, list):
        return
    for item in incoming:
        if item not in target:
            target.append(item)


def merge_dbandrep_row(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    for key in (
        "shared_copy_indices",
        "shared_copy_affine_uids",
        "left_endpoint_copy_indices",
        "left_endpoint_copy_affine_uids",
        "right_endpoint_copy_indices",
        "right_endpoint_copy_affine_uids",
        "left_realizations",
        "right_realizations",
        "_display_incidence_members",
    ):
        values = list(merged.get(key, []) if isinstance(merged.get(key), list) else [])
        append_unique_items(values, incoming.get(key, []))
        merged[key] = values
    if incoming.get("_display_paper_direct_path_row"):
        merged["_display_paper_direct_path_row"] = True
    if incoming.get("_display_paper_independent_path_row"):
        merged["_display_paper_independent_path_row"] = True
    return merged


def merge_equivalent_dbandrep_representative(
    existing: dict[str, Any],
    incoming: dict[str, Any],
) -> dict[str, Any]:
    merged = dict(existing)
    for key in (
        "shared_copy_indices",
        "shared_copy_affine_uids",
        "left_endpoint_copy_indices",
        "left_endpoint_copy_affine_uids",
        "right_endpoint_copy_indices",
        "right_endpoint_copy_affine_uids",
        "_display_incidence_members",
    ):
        values = list(merged.get(key, []) if isinstance(merged.get(key), list) else [])
        append_unique_items(values, incoming.get(key, []))
        merged[key] = values
    if incoming.get("_display_paper_direct_path_row"):
        merged["_display_paper_direct_path_row"] = True
    if incoming.get("_display_paper_independent_path_row"):
        merged["_display_paper_independent_path_row"] = True
    return merged


def row_has_nontrivial_branching(row: dict[str, Any]) -> bool:
    for side in ("left", "right"):
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            target_irreps = realization.get("target_irreps", [])
            if isinstance(target_irreps, list) and len(target_irreps) > 1:
                return True
    return False


def row_has_multi_source_irrep_family(row: dict[str, Any]) -> bool:
    for side in ("left", "right"):
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            source_irreps = realization.get("source_irreps", [])
            if isinstance(source_irreps, list) and len(source_irreps) > 1:
                return True
    return False


def row_target_irrep_name_set(row: dict[str, Any]) -> set[str]:
    targets: set[str] = set()
    for side in ("left", "right"):
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            for irrep in realization.get("target_irreps", []) or []:
                targets.add(irrep_name(irrep))
    return targets


def exact_target_manifold_roots(row: dict[str, Any]) -> tuple[str, ...]:
    roots: set[str] = set()
    for side in ("left", "right"):
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            target = str(realization.get("target_manifold") or "")
            if target:
                roots.add(target.split("#", 1)[0])
    return tuple(sorted(roots))


def unique_exact_target_manifold_root(row: dict[str, Any]) -> str:
    roots = exact_target_manifold_roots(row)
    return roots[0] if len(roots) == 1 else ""


def row_is_copy_distinguished_line_path(row: dict[str, Any]) -> bool:
    identity = str(row.get("_display_branch_identity") or "")
    return (
        int(row.get("path_dim") or -1) == 1
        and ("endpoint_copy=" in identity or "path_copy=" in identity)
    )


def copy_distinguished_face_line_family_key(row: dict[str, Any]) -> tuple[Any, ...]:
    left_label = str(row.get("left_display_label") or row.get("left_maximal", ""))
    right_label = str(row.get("right_display_label") or row.get("right_maximal", ""))
    path_label = str(row.get("path_label", ""))
    try:
        restriction_pair = paired_restriction_key(row)
    except Exception:
        restriction_pair = ()
    forward = (left_label, right_label, path_label, restriction_pair)
    reverse = (
        right_label,
        left_label,
        path_label,
        tuple((right_key, left_key) for left_key, right_key in restriction_pair),
    )
    return min(forward, reverse)


def row_is_collapsible_path_copy_line(row: dict[str, Any]) -> bool:
    identity = str(row.get("_display_branch_identity") or "")
    return (
        row_is_copy_distinguished_line_path(row)
        and "path_copy=" in identity
        and "endpoint_copy=" not in identity
        and "endpoint_copy_abs=" not in identity
        and "display_endpoint_copy=" not in identity
        and "direct_path_orbit=" not in identity
    )


def row_is_collapsible_direct_path_orbit_line(row: dict[str, Any]) -> bool:
    identity = str(row.get("_display_branch_identity") or "")
    return (
        int(row.get("path_dim") or -1) == 1
        and bool(row.get("_display_endpoint_copy_branch_is_paper_distinct"))
        and "direct_path_orbit=" in identity
        and "endpoint_copy=" not in identity
        and "endpoint_copy_abs=" not in identity
        and "display_endpoint_copy=" not in identity
        and "path_copy=" not in identity
    )


def display_identity_protects_relation(row: dict[str, Any]) -> bool:
    identity = str(row.get("_display_branch_identity") or "")
    if not identity:
        return False
    parts = {part for part in identity.split("|") if part}
    if not parts:
        return False
    return any(not part.startswith("direct_path_orbit=") for part in parts)


def row_is_display_relevant_higher_dim_carrier(row: dict[str, Any]) -> bool:
    return (
        int(row.get("path_dim") or -1) > 1
        and row_has_multi_source_irrep_family(row)
    )


def row_has_multiple_target_branches(row: dict[str, Any]) -> bool:
    return len(row_target_branch_values(row)) > 1


def row_target_branch_values(row: dict[str, Any]) -> tuple[str, ...]:
    identity = str(row.get("_display_branch_identity") or "")
    match = re.search(r"(?:^|\|)target_branch=([^|]+)", identity)
    if not match:
        return ()
    return tuple(part.strip() for part in match.group(1).split(",") if part.strip())


def side_restriction_separates_path_irreps(row: dict[str, Any], side: str) -> bool:
    realizations = row.get(f"{side}_realizations", [])
    if not isinstance(realizations, list):
        return False
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        target_irreps = realization.get("target_irreps", [])
        matrix = integer_matrix_key(realization.get("matrix"))
        if (
            isinstance(target_irreps, list)
            and len(target_irreps) > 1
            and len(matrix) > 1
            and len({tuple(row_values) for row_values in matrix}) > 1
        ):
            return True
    return False


def row_has_fractional_carrier_offset(row: dict[str, Any]) -> bool:
    for uid in row.get("shared_copy_affine_uids", []) or []:
        try:
            constant = affine_constant_vector(uid)
        except Exception:
            continue
        if any(value.denominator != 1 for value in constant):
            return True
    return False


def row_is_exact_source_cell_copy_carrier(row: dict[str, Any]) -> bool:
    return (
        int(row.get("path_dim") or -1) > 1
        and "copy" in str(row.get("_display_branch_identity") or "").split("|")
        and not row_is_same_maximal_copy_connection(row)
        and bool(row.get("_display_source_cell_branch"))
        and row_has_fractional_carrier_offset(row)
        and row_restrictions_preserve_irrep_count(row)
        and display_restriction_side_key(row, "left")
        == display_restriction_side_key(row, "right")
        and not row_has_nontrivial_branching(row)
    )


def row_is_distinct_branching_endpoint_path(row: dict[str, Any]) -> bool:
    return bool(
        row.get("_display_independent_endpoint_connection")
        and row.get("_display_endpoint_copy_branch_is_paper_distinct")
        and row.get("_display_high_symmetry_path")
        and row_has_nontrivial_branching(row)
        and row_connects_distinct_source_endpoint_representatives(row)
        and not row_restrictions_preserve_irrep_count(row)
    )


def row_qualifies_dbandrep_path_display(
    group_type: str,
    row: dict[str, Any],
    double_branch_has_monodromy_rows: bool = False,
) -> bool:
    distinct_branching_endpoint_path = row_is_distinct_branching_endpoint_path(row)
    if (
        row.get("_display_representation_domain_same_copy_incidence")
        and row.get("_display_high_symmetry_path")
    ):
        return True
    if row.get("_display_projection_auxiliary_line_orbit"):
        return True
    if (
        row.get("_display_no_projection_auxiliary_branch")
        and row_is_same_torus_endpoint_copy_connection(row)
    ):
        return False
    if (
        int(row.get("path_dim") or -1) == 1
        and
        row_is_same_maximal_copy_connection(row)
        and not (
            row.get("_display_independent_endpoint_connection")
            and row.get("_display_endpoint_copy_branch_is_paper_distinct")
            and not row.get("_display_no_projection_auxiliary_branch")
        )
        and display_restriction_side_key(row, "left")
        == display_restriction_side_key(row, "right")
        and not distinct_branching_endpoint_path
    ):
        return False
    has_monodromy_rows = bool(row.get("_display_branch_has_monodromy_rows"))
    if (
        row.get("_display_path_same_copy_connection_candidate")
        and row_is_same_maximal_copy_connection(row)
    ):
        return bool(
            row.get("_display_dbandrep_skeleton_branch")
            and row.get("_display_high_symmetry_path")
            and row_has_nontrivial_branching(row)
            and not row_restrictions_preserve_irrep_count(row)
            and row_connects_distinct_source_endpoint_representatives(row)
        )
    if (
        int(row.get("path_dim") or -1) > 1
        and row_is_same_maximal_copy_connection(row)
    ):
        if not row.get("_display_dbandrep_skeleton_branch"):
            return False
        return bool(
            has_monodromy_rows
            and not row_restrictions_preserve_irrep_count(row)
            and (
                row.get("_display_active_boundary_copy_connection")
                or row_has_fractional_carrier_offset(row)
            )
        )
    if (
        has_monodromy_rows
        and int(row.get("path_dim") or -1) == 1
        and row_is_same_maximal_copy_connection(row)
        and not row.get("_display_active_same_copy_connection")
        and not distinct_branching_endpoint_path
    ):
        return False
    if (
        int(row.get("path_dim") or -1) == 1
        and row_is_same_maximal_copy_connection(row)
        and row.get("_display_independent_endpoint_connection")
        and not row.get("_display_endpoint_copy_branch_is_paper_distinct")
    ):
        return False
    if (
        int(row.get("path_dim") or -1) == 1
        and row_is_same_maximal_copy_connection(row)
        and row.get("_display_independent_endpoint_connection")
        and not row.get("_display_active_same_copy_connection")
        and not str(row.get("_display_branch_identity") or "")
        and not tuple(row.get("_display_same_source_family_key") or ())
        and not distinct_branching_endpoint_path
    ):
        return False
    if (
        int(row.get("path_dim") or -1) == 1
        and row.get("_display_no_projection_auxiliary_branch")
        and row_is_same_maximal_copy_connection(row)
        and not row_is_same_torus_endpoint_copy_connection(row)
        and not row_restrictions_preserve_irrep_count(row)
        and not distinct_branching_endpoint_path
    ):
        return False
    if (
        int(row.get("path_dim") or -1) == 1
        and row.get("_display_internal_single_source_carrier_intersection_line")
        and not row_has_nontrivial_branching(row)
    ):
        return False
    if (
        row.get("_display_paper_direct_path_row")
        and int(row.get("path_dim") or -1) > 0
        and not row_is_same_maximal_copy_connection(row)
    ):
        return True
    if (
        int(row.get("path_dim") or -1) == 1
        and row_is_same_maximal_copy_connection(row)
        and (
            not double_branch_has_monodromy_rows
            or bool(row.get("_display_same_source_family_key"))
        )
    ):
        return bool(
            row.get("_display_independent_endpoint_connection")
            and row.get("_display_high_symmetry_path")
            and row_has_nontrivial_branching(row)
            and row_connects_distinct_source_endpoint_representatives(row)
        )
    target_branches = row_target_branch_values(row)
    if (
        has_monodromy_rows
        and int(row.get("path_dim") or -1) == 1
        and bool(row.get("_display_path_has_boundary_source_roots"))
        and row.get("_display_both_endpoints_reciprocal_period")
        and target_branches
        and target_branches != ("1",)
    ):
        return False
    if (
        double_branch_has_monodromy_rows
        and row.get("_display_redundant_same_source_target_branch_line")
        and not row_is_copy_distinguished_line_path(row)
        and not row.get("_display_keep_redundant_same_source_target_branch_line")
    ):
        return False
    if row.get("_display_root_boundary_multisource_line"):
        return True
    if (
        row.get("_display_multi_affine_line_copy")
        and not row_restrictions_preserve_irrep_count(row)
    ):
        return True
    if (
        row.get("_display_dbandrep_skeleton_branch")
        and row.get("_display_no_projection_auxiliary_branch")
        and row_is_exact_source_cell_copy_carrier(row)
    ):
        return True
    if row_has_nontrivial_branching(row):
        return not (
            double_branch_has_monodromy_rows
            and not row.get("_display_dbandrep_skeleton_branch")
            and row.get("_display_redundant_same_source_boundary_line_refined")
        )
    if row_is_copy_distinguished_line_path(row):
        return False
    return False


def expand_higher_dim_endpoint_display_copies(
    row: dict[str, Any],
    copy_split_endpoint_labels: set[str],
    k_constants: dict[str, tuple[Fraction, ...]] | None = None,
    preserve_equivalent_copy_labels: set[str] | None = None,
) -> list[dict[str, Any]]:
    if (
        int(row.get("path_dim") or -1) <= 1
        or not row_has_nontrivial_branching(row)
        or not copy_split_endpoint_labels
    ):
        return [row]
    side_copies: list[tuple[str, list[str]]] = []
    for side in ("left", "right"):
        endpoint_label = str(row.get(f"{side}_maximal", ""))
        if endpoint_label not in copy_split_endpoint_labels:
            continue
        copies = [
            str(value)
            for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
            if value is not None
        ]
        if len(copies) > 1:
            side_copies.append((side, copies))
    if not side_copies:
        return [row]
    k_constants = k_constants or {}
    preserve_equivalent_copy_labels = preserve_equivalent_copy_labels or set()

    def side_restriction_key_for_copy(side: str, copy_uid: str) -> tuple[Any, ...]:
        try:
            copy_constant = affine_constant_vector(copy_uid)
        except Exception:
            return tuple()
        entries: list[tuple[Any, ...]] = []
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            return tuple()
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            source_base = base_cell_label(realization.get("source_cell"))
            if not source_base or k_constants.get(source_base) != copy_constant:
                continue
            source_irreps = tuple(irrep_name(value) for value in realization.get("source_irreps", []) or [])
            target_irreps = tuple(irrep_name(value) for value in realization.get("target_irreps", []) or [])
            matrix = integer_matrix_key(realization.get("matrix"))
            entries.append((source_irreps, target_irreps, matrix))
        return tuple(sorted(entries))

    def collapse_equivalent_side_copies(side: str, copies: list[str]) -> list[str]:
        if len(copies) <= 1:
            return copies
        endpoint_label = str(row.get(f"{side}_maximal", ""))
        if endpoint_label in preserve_equivalent_copy_labels:
            return copies
        keyed = [(side_restriction_key_for_copy(side, copy_uid), copy_uid) for copy_uid in copies]
        nonempty_keys = {key for key, _copy_uid in keyed if key}
        if len(nonempty_keys) == 1 and all(key in nonempty_keys for key, _copy_uid in keyed):
            return [copies[0]]
        return copies

    shared = [
        str(value)
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    incidence_entries: list[tuple[str, dict[str, str]]] = []
    if shared:
        shared_indices = list(row.get("shared_copy_indices", []) or [])
        side_copy_values = {
            side: [
                str(value)
                for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if value is not None
            ]
            for side, _copies in side_copies
        }
        side_copy_indices = {
            side: list(row.get(f"{side}_endpoint_copy_indices", []) or [])
            for side, _copies in side_copies
        }
        lengths = [len(shared)]
        lengths.extend(len(values) for values in side_copy_values.values())
        incidence_count = max(lengths) if lengths else 0

        def indexed_value(values: list[str], indices: list[Any], pos: int) -> str | None:
            if len(values) == incidence_count and (not indices or len(indices) == incidence_count):
                return values[pos]
            if len(values) == 1:
                return values[0]
            return None

        if (
            incidence_count > 1
            and (not shared_indices or len(shared_indices) in (1, incidence_count))
            and all(
                len(values) in (1, incidence_count)
                and (not side_copy_indices.get(side) or len(side_copy_indices.get(side, [])) in (1, incidence_count))
                for side, values in side_copy_values.items()
            )
        ):
            for pos in range(incidence_count):
                shared_uid = indexed_value(shared, shared_indices, pos)
                if not shared_uid:
                    incidence_entries = []
                    break
                selected_by_side: dict[str, str] = {}
                for side, values in side_copy_values.items():
                    copy_uid = indexed_value(values, side_copy_indices.get(side, []), pos)
                    if not copy_uid:
                        selected_by_side = {}
                        break
                    selected_by_side[side] = copy_uid
                if not selected_by_side:
                    incidence_entries = []
                    break
                incidence_entries.append((shared_uid, selected_by_side))
            if len({
                (
                    shared_uid,
                    tuple(sorted(selected_by_side.items())),
                )
                for shared_uid, selected_by_side in incidence_entries
            }) != len(incidence_entries):
                incidence_entries = []
    if incidence_entries:
        out: list[dict[str, Any]] = []
        for shared_uid, selected_by_side in incidence_entries:
            expanded = dict(row)
            expanded["shared_copy_affine_uids"] = [shared_uid]
            identity_parts = [
                part
                for part in str(expanded.get("_display_branch_identity") or "").split("|")
                if part and not part.startswith("display_endpoint_copy=")
            ]
            display_copy_parts = [f"shared={shared_uid}"]
            for side, copy_uid in sorted(selected_by_side.items()):
                expanded[f"{side}_endpoint_copy_affine_uids"] = [copy_uid]
                expanded[f"_display_{side}_coord"] = affine_constant_part(copy_uid)
                display_copy_parts.append(f"{side}={copy_uid}")
            identity = "display_endpoint_copy=" + ";".join(display_copy_parts).replace("|", "/")
            identity_parts.append(identity)
            expanded["_display_branch_identity"] = "|".join(identity_parts)
            out.append(expanded)
        return out
    shared_candidates = shared or [""]
    out: list[dict[str, Any]] = []
    for shared_uid in shared_candidates:
        selections_by_side: list[tuple[str, list[str]]] = []
        for side, _copies in side_copies:
            copies = [
                str(value)
                for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if value is not None
            ]
            selected = [
                copy_uid
                for copy_uid in copies
                if not shared_uid
                or affine_subspace_contains_coord_mod_lattice(shared_uid, affine_constant_part(copy_uid))
            ]
            if not selected:
                selections_by_side = []
                break
            selected = collapse_equivalent_side_copies(side, selected)
            selections_by_side.append((side, selected))
        if not selections_by_side:
            continue
        for selected_copies in itertools.product(
            *(copies for _side, copies in selections_by_side)
        ):
            expanded = dict(row)
            if shared_uid:
                expanded["shared_copy_affine_uids"] = [shared_uid]
            identity_parts = [
                part
                for part in str(expanded.get("_display_branch_identity") or "").split("|")
                if part and not part.startswith("display_endpoint_copy=")
            ]
            display_copy_parts = [f"shared={shared_uid}"] if shared_uid else []
            for (side, _copies), copy_uid in _compat.strict_zip(
                selections_by_side,
                selected_copies):
                expanded[f"{side}_endpoint_copy_affine_uids"] = [copy_uid]
                expanded[f"_display_{side}_coord"] = affine_constant_part(copy_uid)
                display_copy_parts.append(f"{side}={copy_uid}")
            identity = "display_endpoint_copy=" + ";".join(display_copy_parts).replace("|", "/")
            identity_parts.append(identity)
            expanded["_display_branch_identity"] = "|".join(identity_parts)
            out.append(expanded)
    return out or [row]


def branch_has_higher_dim_independent_path_rows(branch: dict[str, Any]) -> bool:
    rows = branch.get("paper_independent_path_rows", [])
    if not isinstance(rows, list):
        return False
    return any(
        isinstance(row, dict) and int(row.get("path_dim") or -1) > 1
        for row in rows
    )


def independent_self_connection_data(branch: dict[str, Any]) -> tuple[set[str], dict[str, set[str]]]:
    higher_dim_labels: set[str] = set()
    line_paths_by_label: dict[str, set[str]] = {}
    rows = branch.get("paper_independent_connection_rows", [])
    if not isinstance(rows, list):
        return higher_dim_labels, line_paths_by_label
    for row in rows:
        if not isinstance(row, dict):
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        path_label = str(row.get("path_label", ""))
        if not left or left != right:
            continue
        if int(row.get("path_dim") or -1) > 1:
            left_copies = row.get("left_endpoint_copy_affine_uids", []) or []
            right_copies = row.get("right_endpoint_copy_affine_uids", []) or []
            if left_copies and right_copies:
                try:
                    left_coord = parse_fraction_vector(affine_constant_part(left_copies[0]))
                    right_coord = parse_fraction_vector(affine_constant_part(right_copies[0]))
                except Exception:
                    left_coord = ()
                    right_coord = ()
                if (
                    left_coord
                    and len(left_coord) == len(right_coord)
                    and any(
                        (right_coord[idx] - left_coord[idx]).denominator != 1
                        for idx in range(len(left_coord))
                    )
                ):
                    higher_dim_labels.add(left)
        elif path_label:
            line_paths_by_label.setdefault(left, set()).add(path_label)
    return higher_dim_labels, line_paths_by_label


def displayed_multicarrier_same_copy_line_paths(branch: dict[str, Any]) -> dict[str, set[str]]:
    paths_by_label: dict[str, set[str]] = {}
    rows = branch.get("paper_independent_connection_rows", [])
    if not isinstance(rows, list):
        return paths_by_label
    for row in rows:
        if not isinstance(row, dict):
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        path_label = str(row.get("path_label", ""))
        if (
            not left
            or left != right
            or not path_label
            or int(row.get("path_dim") or -1) != 1
            or row.get("monodromy_constraint_required")
        ):
            continue
        family_members = row.get("family_member_records")
        if not isinstance(family_members, list) or not family_members:
            family_members = [row]
        shared_carriers = {
            tuple(str(value) for value in member.get("shared_copy_affine_uids", []) or [])
            for member in family_members
            if isinstance(member, dict)
        }
        if len(shared_carriers) <= 1:
            continue
        try:
            realized = exact_realization_row_for_paper_record(branch, row)
        except Exception:
            continue
        if same_copy_line_connection_is_independent_display_edge(realized, branch):
            paths_by_label.setdefault(left, set()).add(path_label)
    return paths_by_label


def copy_line_orbit_collapse_family_key(
    row: dict[str, Any],
    multicarrier_same_copy_line_paths: dict[str, set[str]],
) -> tuple[Any, ...]:
    key = copy_distinguished_face_line_family_key(row)
    if not row_is_collapsible_direct_path_orbit_line(row):
        return key
    path_label = str(row.get("path_label", ""))
    endpoint_parts: list[tuple[str, str, tuple[str, ...], str]] = []
    for side, maximal_key in (("left", "left_maximal"), ("right", "right_maximal")):
        endpoint = str(row.get(maximal_key, ""))
        if path_label not in multicarrier_same_copy_line_paths.get(endpoint, set()):
            continue
        copies = tuple(
            str(value)
            for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
            if value is not None
        )
        coord = str(row.get(f"_display_{side}_coord") or "")
        if copies or coord:
            endpoint_parts.append((side, endpoint, copies, coord))
    if not endpoint_parts:
        return key
    return key + (("endpoint_copy_branch", tuple(endpoint_parts)),)


def row_has_boundary_kind_endpoint(
    row: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    for key in ("left_maximal", "right_maximal"):
        metadata = metadata_by_label.get(str(row.get(key, "")), {})
        if isinstance(metadata, dict) and metadata.get("boundary_point_kinds"):
            return True
    return False


def affine_sort_key(text: object) -> tuple[object, ...]:
    parts = re.split(r"([,;|])", str(text))
    key: list[object] = []
    for part in parts:
        if part in {",", ";", "|"}:
            key.append(part)
            continue
        try:
            frac = Fraction(part)
        except Exception:
            key.append(part)
        else:
            key.append((frac.numerator, frac.denominator))
    return tuple(key)


def display_row_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("left_display_label") or row.get("left_maximal", "")),
        row_display_path_label(row),
        str(row.get("right_display_label") or row.get("right_maximal", "")),
        tuple(affine_sort_key(value) for value in row.get("shared_copy_affine_uids", []) or []),
        tuple(affine_sort_key(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(affine_sort_key(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        str(row.get("_display_branch_identity", "")),
        str(row.get("display_branch_key", "")),
    )


def display_endpoint(row: dict[str, Any], side: str, coords: dict[str, str]) -> str:
    display_label = str(row.get(f"{side}_display_label") or "")
    display_coord = str(row.get(f"_display_{side}_coord") or "")
    if display_label:
        if display_coord:
            return monodromy_endpoint_cell(display_label, coords, coord=display_coord)
        return manifold_display(display_label, coords)
    label = str(row.get("left_maximal" if side == "left" else "right_maximal", ""))
    if display_coord:
        return monodromy_endpoint_cell(label, coords, coord=display_coord)
    return manifold_display(label, coords)


def manifold_metadata_from_audit(audit_bs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    layer = audit_bs.get("manifold_layer", {})
    if not isinstance(layer, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for manifold in layer.get("manifolds", []) or []:
        if not isinstance(manifold, dict):
            continue
        label = str(manifold.get("base_label", ""))
        if not label or label in out:
            continue
        metadata = manifold.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        geometry_metadata = metadata.get("geometry_metadata", {})
        if not isinstance(geometry_metadata, dict):
            geometry_metadata = {}
        source_labels: set[str] = set()
        point_kinds: set[str] = set()
        if metadata.get("boundary_source_label") is not None:
            source_labels.add(str(metadata["boundary_source_label"]))
        for value in metadata.get("boundary_source_labels", []) or []:
            source_labels.add(str(value))
        for value in geometry_metadata.get("boundary_source_labels", []) or []:
            source_labels.add(str(value))
        if metadata.get("boundary_point_kind") is not None:
            point_kinds.add(str(metadata["boundary_point_kind"]))
        for value in metadata.get("boundary_point_kinds", []) or []:
            point_kinds.add(str(value))
        for value in geometry_metadata.get("boundary_point_kinds", []) or []:
            point_kinds.add(str(value))
        out[label] = {
            "boundary_source_labels": sorted(source_labels),
            "boundary_point_kinds": sorted(point_kinds),
            "source_seed_base_labels": [
                str(value)
                for value in geometry_metadata.get("source_seed_base_labels", []) or []
            ],
            "seed_base_labels": [
                str(value)
                for value in geometry_metadata.get("seed_base_labels", []) or []
            ],
            "seed_orbit_labels": [
                str(value)
                for value in geometry_metadata.get("seed_orbit_labels", []) or []
            ],
            "source_k_labels": [
                str(value)
                for value in geometry_metadata.get("source_k_labels", []) or []
            ],
            "generic_little_cogroup_indices": [
                int(value)
                for value in geometry_metadata.get("generic_little_cogroup_indices", []) or []
            ],
            "maximal_line_boundary_seed_labels": [
                str(value)
                for value in geometry_metadata.get("maximal_line_boundary_seed_labels", []) or []
            ],
            "equivalent_cells": [
                str(value)
                for value in manifold.get("equivalent_cells", []) or []
            ],
        }
    return out


def branch_manifold_metadata(branch: dict[str, Any], audit_bs: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    compact_metadata = branch.get("k_manifold_metadata", {})
    if isinstance(compact_metadata, dict):
        metadata.update(
            {
                str(label): value
                for label, value in compact_metadata.items()
                if isinstance(value, dict)
            }
        )
    if audit_bs is not None:
        metadata.update(manifold_metadata_from_audit(audit_bs))
    return metadata


def is_derived_boundary_path(label: str, metadata_by_label: dict[str, dict[str, Any]]) -> bool:
    metadata = metadata_by_label.get(str(label), {})
    if not isinstance(metadata, dict):
        return False
    source_seed_labels = [
        str(value)
        for value in metadata.get("source_seed_base_labels", []) or []
    ]
    if not source_seed_labels:
        return False
    return all("RDFACE" in value or "BZ" in value for value in source_seed_labels)


def reciprocal_period_endpoint_labels(metadata_by_label: dict[str, dict[str, Any]]) -> set[str]:
    return {
        str(label)
        for label, metadata in metadata_by_label.items()
        if isinstance(metadata, dict)
        and "reciprocal_period" in {
            str(value)
            for value in metadata.get("boundary_point_kinds", []) or []
        }
    }


def boundary_source_root(label: object) -> str:
    return re.sub(r"_RDFACE\d+$", "", str(label))


def boundary_source_roots(
    metadata_by_label: dict[str, dict[str, Any]],
    label: object,
) -> set[str]:
    metadata = metadata_by_label.get(str(label), {})
    if not isinstance(metadata, dict):
        return set()
    return {
        boundary_source_root(value)
        for value in metadata.get("boundary_source_labels", []) or []
    }


def boundary_point_kind_set(
    metadata_by_label: dict[str, dict[str, Any]],
    label: object,
) -> set[str]:
    metadata = metadata_by_label.get(str(label), {})
    if not isinstance(metadata, dict):
        return set()
    return {
        str(value)
        for value in metadata.get("boundary_point_kinds", []) or []
    }


def branch_has_nontrivial_projection_quotient(branch: dict[str, Any]) -> bool:
    graph_variables = {
        (
            str(variable.get("paper_manifold") or variable.get("manifold") or ""),
            str(variable.get("irrep") or ""),
        )
        for variable in branch.get("paper_graph_endpoint_variables", []) or []
        if isinstance(variable, dict)
    }
    projected_variables = {
        (
            str(variable.get("paper_manifold") or variable.get("manifold") or ""),
            str(variable.get("irrep") or ""),
        )
        for variable in branch.get("paper_projected_variables", []) or []
        if isinstance(variable, dict)
    }
    graph_variables.discard(("", ""))
    projected_variables.discard(("", ""))
    return bool(graph_variables and graph_variables - projected_variables)


def boundary_kinds_allow_higher_dim_copy_split(
    kinds: set[str],
    projection_quotient_active: bool,
) -> bool:
    if kinds in (set(), {"reciprocal_period"}):
        return True
    if (kinds - {"fundamental_origin"}) == {"reciprocal_period"}:
        return not projection_quotient_active
    return False


def multi_source_reciprocal_period_endpoint_labels(
    metadata_by_label: dict[str, dict[str, Any]],
) -> set[str]:
    return {
        str(label)
        for label in reciprocal_period_endpoint_labels(metadata_by_label)
        if len(metadata_by_label.get(str(label), {}).get("boundary_source_labels", []) or []) > 1
    }


def multi_cell_endpoint_labels(metadata_by_label: dict[str, dict[str, Any]]) -> set[str]:
    return {
        str(label)
        for label, metadata in metadata_by_label.items()
        if isinstance(metadata, dict)
        and not metadata.get("boundary_point_kinds", [])
        and len(metadata.get("equivalent_cells", []) or []) > 1
    }


def representation_domain_endpoint_copy_labels(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> set[str]:
    if (
        branch.get("dbandrep_monodromy_rows")
        or branch_has_nontrivial_projection_quotient(branch)
        or not branch_has_higher_dim_independent_path_rows(branch)
    ):
        return set()
    projected_counts = projected_irrep_counts_by_manifold(branch)
    return {
        label
        for label in multi_cell_endpoint_labels(metadata_by_label)
        if projected_counts.get(label, 0) > 1
    }


def reciprocal_period_copy_endpoint_labels(metadata_by_label: dict[str, dict[str, Any]]) -> set[str]:
    return {
        str(label)
        for label, metadata in metadata_by_label.items()
        if isinstance(metadata, dict)
        and "reciprocal_period"
        in {
            str(value)
            for value in metadata.get("boundary_point_kinds", []) or []
        }
        and len(metadata.get("equivalent_cells", []) or []) > 1
    }


def true_maximal_rdf_reciprocal_endpoint_labels(
    metadata_by_label: dict[str, dict[str, Any]],
    true_maximal_labels: set[str],
) -> set[str]:
    out: set[str] = set()
    for label, metadata in metadata_by_label.items():
        label = str(label)
        if label not in true_maximal_labels or not isinstance(metadata, dict):
            continue
        point_kinds = {
            str(value)
            for value in metadata.get("boundary_point_kinds", []) or []
        }
        if "reciprocal_period" not in point_kinds:
            continue
        boundary_sources = {
            str(value)
            for value in metadata.get("boundary_source_labels", []) or []
        }
        if any("RDFACE" in value for value in boundary_sources):
            out.add(label)
    return out


def wigner_seitz_face_endpoint_labels(metadata_by_label: dict[str, dict[str, Any]]) -> set[str]:
    return {
        str(label)
        for label, metadata in metadata_by_label.items()
        if isinstance(metadata, dict)
        and "wigner_seitz_face" in {
            str(value)
            for value in metadata.get("boundary_point_kinds", []) or []
        }
    }


def full_bz_boundary_copy_endpoint_labels(metadata_by_label: dict[str, dict[str, Any]]) -> set[str]:
    return {
        str(label)
        for label, metadata in metadata_by_label.items()
        if isinstance(metadata, dict)
        and bool(metadata.get("full_bz_boundary"))
        and not metadata.get("boundary_point_kinds", [])
        and len(metadata.get("equivalent_cells", []) or []) > 1
    }


def parse_fraction_vector(text: str) -> tuple[Fraction, ...]:
    return tuple(Fraction(part.strip()) for part in str(text).split(",") if part.strip())


def affine_constant_vector(affine_uid: object) -> tuple[Fraction, ...]:
    return parse_fraction_vector(str(affine_uid or "").split("|", 1)[0])


def affine_basis_columns(affine_uid: object) -> tuple[tuple[Fraction, ...], ...]:
    text = str(affine_uid or "")
    if "|" not in text:
        return ()
    _, basis_text = text.split("|", 1)
    rows: list[tuple[Fraction, ...]] = []
    for row_text in basis_text.split(";"):
        row_text = row_text.strip()
        if not row_text:
            continue
        rows.append(parse_fraction_vector(row_text))
    if not rows:
        return ()
    width = max(len(row) for row in rows)
    if any(len(row) != width for row in rows):
        return ()
    return tuple(tuple(row[col] for row in rows) for col in range(width))


def normalized_line_direction(affine_uid: object) -> tuple[Fraction, ...] | None:
    columns = affine_basis_columns(affine_uid)
    if len(columns) != 1:
        return None
    direction = columns[0]
    negated = tuple(-value for value in direction)
    return min(direction, negated)


def parse_point_group_rotations(branch: dict[str, Any]) -> list[tuple[tuple[Fraction, ...], ...]]:
    raw = branch.get("point_group_rotations", [])
    if not isinstance(raw, list):
        return []
    rotations: list[tuple[tuple[Fraction, ...], ...]] = []
    for rotation in raw:
        if not isinstance(rotation, list) or len(rotation) != 3:
            continue
        parsed_rows: list[tuple[Fraction, ...]] = []
        ok = True
        for row in rotation:
            if not isinstance(row, list) or len(row) != 3:
                ok = False
                break
            try:
                parsed_rows.append(tuple(Fraction(str(value)) for value in row))
            except Exception:
                ok = False
                break
        if ok:
            rotations.append(tuple(parsed_rows))
    return rotations


def matrix_apply_vector(
    matrix: tuple[tuple[Fraction, ...], ...],
    vector: tuple[Fraction, ...],
) -> tuple[Fraction, ...]:
    return tuple(
        sum(matrix[row][col] * vector[col] for col in range(len(vector)))
        for row in range(len(matrix))
    )


def affine_span_contains_point_mod_lattice(
    constant: tuple[Fraction, ...],
    columns: tuple[tuple[Fraction, ...], ...],
    point: tuple[Fraction, ...],
) -> bool:
    if len(constant) != len(point):
        return False
    if any(len(column) != len(point) for column in columns):
        return False
    displacement = tuple(point[idx] - constant[idx] for idx in range(len(point)))
    for normal in rational_nullspace_basis(list(columns), len(point)):
        value = sum(normal[idx] * displacement[idx] for idx in range(len(point)))
        if value.denominator != 1:
            return False
    return True


def affine_image_equivalent_mod_lattice(
    source_uid: object,
    target_uid: object,
    rotation: tuple[tuple[Fraction, ...], ...],
) -> bool:
    try:
        source_constant = affine_constant_vector(source_uid)
        source_columns = affine_basis_columns(source_uid)
        target_constant = affine_constant_vector(target_uid)
        target_columns = affine_basis_columns(target_uid)
    except Exception:
        return False
    if len(source_constant) != len(target_constant):
        return False
    image_constant = matrix_apply_vector(rotation, source_constant)
    image_columns = tuple(matrix_apply_vector(rotation, column) for column in source_columns)
    if vector_rank(list(image_columns)) != vector_rank(list(target_columns)):
        return False
    image_points = [image_constant] + [
        tuple(image_constant[idx] + column[idx] for idx in range(len(image_constant)))
        for column in image_columns
    ]
    target_points = [target_constant] + [
        tuple(target_constant[idx] + column[idx] for idx in range(len(target_constant)))
        for column in target_columns
    ]
    return all(
        affine_span_contains_point_mod_lattice(target_constant, target_columns, point)
        for point in image_points
    ) and all(
        affine_span_contains_point_mod_lattice(image_constant, image_columns, point)
        for point in target_points
    )


def affine_uid_sets_equivalent_under_rotation(
    source_uids: tuple[str, ...],
    target_uids: tuple[str, ...],
    rotation: tuple[tuple[Fraction, ...], ...],
) -> bool:
    if len(source_uids) != len(target_uids):
        return False
    unused = list(target_uids)
    for source_uid in source_uids:
        match_index = None
        for idx, target_uid in enumerate(unused):
            if affine_image_equivalent_mod_lattice(source_uid, target_uid, rotation):
                match_index = idx
                break
        if match_index is None:
            return False
        unused.pop(match_index)
    return True


def direct_line_copy_record_for_row(row: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
    )


def direct_line_copy_record_contains(
    container: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    member: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
) -> bool:
    return all(set(member[index]).issubset(set(container[index])) for index in range(3))


def direct_line_copy_records_equivalent(
    left: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    right: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    rotations: list[tuple[tuple[Fraction, ...], ...]],
) -> bool:
    if left == right:
        return True
    for rotation in rotations:
        if (
            affine_uid_sets_equivalent_under_rotation(left[0], right[0], rotation)
            and affine_uid_sets_equivalent_under_rotation(left[1], right[1], rotation)
            and affine_uid_sets_equivalent_under_rotation(left[2], right[2], rotation)
        ):
            return True
    return False


def direct_path_copy_records_equivalent_unoriented(
    left: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    right: tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
    rotations: list[tuple[tuple[Fraction, ...], ...]],
) -> bool:
    return direct_line_copy_records_equivalent(
        left,
        right,
        rotations,
    ) or direct_line_copy_records_equivalent(
        (left[2], left[1], left[0]),
        right,
        rotations,
    )


def direct_line_copy_orbit_identities(
    rows_by_base: dict[tuple[str, str, str], list[dict[str, Any]]],
    rotations: list[tuple[tuple[Fraction, ...], ...]],
    metadata_by_label: dict[str, dict[str, Any]],
    *,
    preserve_antiunitary_monodromy_deck_incidences: bool,
) -> dict[tuple[tuple[str, str, str], tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]], str]:
    identities: dict[
        tuple[tuple[str, str, str], tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
        str,
    ] = {}
    if not rotations:
        return identities
    for base, rows in rows_by_base.items():
        records = sorted(
            {direct_line_copy_record_for_row(row) for row in rows},
            key=repr,
        )
        sector_by_record: dict[
            tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]],
            set[tuple[Any, ...]],
        ] = {}
        for row in rows:
            record = direct_line_copy_record_for_row(row)
            sector_by_record.setdefault(record, set()).add(
                (
                    display_restriction_side_key(row, "left"),
                    display_restriction_side_key(row, "right"),
                )
            )
        force_distinct_deck_incidences = False
        for row in rows:
            for endpoint_key in ("left_maximal", "right_maximal"):
                kinds = boundary_point_kind_set(metadata_by_label, str(row.get(endpoint_key, "")))
                if "reciprocal_period" in kinds:
                    force_distinct_deck_incidences = True
                    break
            if force_distinct_deck_incidences:
                break
        if preserve_antiunitary_monodromy_deck_incidences and len(records) > 1:
            force_distinct_deck_incidences = True
        allow_restriction_sector_split = any(
            bool(boundary_point_kind_set(metadata_by_label, str(row.get(endpoint_key, ""))))
            for row in rows
            for endpoint_key in ("left_maximal", "right_maximal")
        )
        if force_distinct_deck_incidences:
            if len(records) <= 1:
                continue
            for orbit_index, record in enumerate(records, start=1):
                identities[(base, record)] = f"direct_path_orbit={orbit_index}"
            continue
        orbits: list[list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]] = []
        for record in records:
            for orbit in orbits:
                if direct_line_copy_records_equivalent(record, orbit[0], rotations):
                    orbit.append(record)
                    break
            else:
                orbits.append([record])
        for orbit_index, orbit in enumerate(orbits, start=1):
            sectors: dict[tuple[Any, ...], list[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]]] = {}
            for record in orbit:
                sector = (
                    tuple(sorted(sector_by_record.get(record, {()}), key=repr))
                    if allow_restriction_sector_split
                    else ()
                )
                sectors.setdefault(sector, []).append(record)
            if len(orbits) <= 1 and len(sectors) <= 1:
                continue
            for sector_index, records_in_sector in enumerate(
                sorted(sectors.values(), key=repr),
                start=1,
            ):
                parts: list[str] = []
                if len(orbits) > 1:
                    parts.append(f"direct_path_orbit={orbit_index}")
                if len(sectors) > 1:
                    parts.append(f"restriction_sector={sector_index}")
                identity = ";".join(parts)
                for record in records_in_sector:
                    identities[(base, record)] = identity
    return identities


def vector_rank(vectors: list[tuple[Fraction, ...]]) -> int:
    rows = [list(vector) for vector in vectors if any(value != 0 for value in vector)]
    if not rows:
        return 0
    ncols = len(rows[0])
    rank = 0
    col = 0
    while rank < len(rows) and col < ncols:
        pivot = None
        for row_index in range(rank, len(rows)):
            if rows[row_index][col] != 0:
                pivot = row_index
                break
        if pivot is None:
            col += 1
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        pivot_value = rows[rank][col]
        rows[rank] = [value / pivot_value for value in rows[rank]]
        for row_index in range(len(rows)):
            if row_index == rank:
                continue
            factor = rows[row_index][col]
            if factor == 0:
                continue
            rows[row_index] = [
                value - factor * pivot_entry
                for value, pivot_entry in _compat.strict_zip(rows[row_index], rows[rank])
            ]
        rank += 1
        col += 1
    return rank


def affine_subspace_contains_coord(affine_uid: object, coord: str) -> bool:
    try:
        constant = affine_constant_vector(affine_uid)
        point = parse_fraction_vector(coord)
    except Exception:
        return False
    if len(constant) != len(point):
        return False
    columns = list(affine_basis_columns(affine_uid))
    displacement = tuple(point[idx] - constant[idx] for idx in range(len(point)))
    return vector_rank(columns) == vector_rank(columns + [displacement])


def rational_nullspace_basis(
    rows: list[tuple[Fraction, ...]],
    width: int,
) -> list[tuple[Fraction, ...]]:
    matrix = [list(row) for row in rows if any(value != 0 for value in row)]
    pivot_cols: list[int] = []
    rank = 0
    for col in range(width):
        pivot = None
        for row_index in range(rank, len(matrix)):
            if matrix[row_index][col] != 0:
                pivot = row_index
                break
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        pivot_value = matrix[rank][col]
        matrix[rank] = [value / pivot_value for value in matrix[rank]]
        for row_index in range(len(matrix)):
            if row_index == rank:
                continue
            factor = matrix[row_index][col]
            if factor == 0:
                continue
            matrix[row_index] = [
                value - factor * pivot_entry
                for value, pivot_entry in _compat.strict_zip(matrix[row_index], matrix[rank])
            ]
        pivot_cols.append(col)
        rank += 1
        if rank == len(matrix):
            break
    free_cols = [col for col in range(width) if col not in set(pivot_cols)]
    basis: list[tuple[Fraction, ...]] = []
    for free_col in free_cols:
        vector = [Fraction(0) for _ in range(width)]
        vector[free_col] = Fraction(1)
        for pivot_row, pivot_col in enumerate(pivot_cols):
            vector[pivot_col] = -matrix[pivot_row][free_col]
        basis.append(tuple(vector))
    return basis


def affine_subspace_contains_coord_mod_lattice(affine_uid: object, coord: str) -> bool:
    try:
        constant = affine_constant_vector(affine_uid)
        point = parse_fraction_vector(coord)
    except Exception:
        return False
    if len(constant) != len(point):
        return False
    columns = list(affine_basis_columns(affine_uid))
    if any(len(column) != len(point) for column in columns):
        return False
    displacement = tuple(point[idx] - constant[idx] for idx in range(len(point)))
    for normal in rational_nullspace_basis(columns, len(point)):
        value = sum(normal[idx] * displacement[idx] for idx in range(len(point)))
        if value.denominator != 1:
            return False
    return True


def higher_dim_edge_directions_by_endpoints(branch: dict[str, Any]) -> dict[tuple[str, str], set[tuple[Fraction, ...]]]:
    out: dict[tuple[str, str], set[tuple[Fraction, ...]]] = {}
    rows = branch.get("paper_direct_path_rows", [])
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        if not left or not right:
            continue
        key = tuple(sorted((left, right)))
        for affine_uid in row.get("shared_copy_affine_uids", []) or []:
            for column in affine_basis_columns(affine_uid):
                negated = tuple(-value for value in column)
                out.setdefault(key, set()).add(min(column, negated))
    return out


def row_is_higher_dim_boundary_edge(
    row: dict[str, Any],
    higher_dim_edge_directions: dict[tuple[str, str], set[tuple[Fraction, ...]]],
    projection_endpoint_labels: set[str],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    left = str(row.get("left_maximal", ""))
    right = str(row.get("right_maximal", ""))
    if not left or not right:
        return False
    if left not in projection_endpoint_labels and right not in projection_endpoint_labels:
        return False
    edge_directions = higher_dim_edge_directions.get(tuple(sorted((left, right))), set())
    if not edge_directions:
        return False
    for affine_uid in row.get("shared_copy_affine_uids", []) or []:
        direction = normalized_line_direction(affine_uid)
        if direction is not None and direction in edge_directions:
            return True
    return False


def affine_subspace_contains_affine(container_uid: object, sub_uid: object) -> bool:
    try:
        sub_constant = affine_constant_vector(sub_uid)
        sub_columns = affine_basis_columns(sub_uid)
    except Exception:
        return False
    test_points = [sub_constant]
    if sub_columns:
        test_points.append(
            tuple(
                sub_constant[idx] + sub_columns[0][idx]
                for idx in range(len(sub_constant))
            )
        )
    for point in test_points:
        coord = ",".join(str(value) for value in point)
        if not affine_subspace_contains_coord(container_uid, coord):
            return False
    return True


def affine_integer_period_between(left_uid: object, right_uid: object) -> tuple[Fraction, ...] | None:
    try:
        left = affine_constant_vector(left_uid)
        right = affine_constant_vector(right_uid)
    except Exception:
        return None
    if len(left) != len(right):
        return None
    period = tuple(right[idx] - left[idx] for idx in range(len(left)))
    if not any(value != 0 for value in period):
        return None
    if not all(value.denominator == 1 for value in period):
        return None
    return period


def affine_displacement_between(left_uid: object, right_uid: object) -> tuple[Fraction, ...] | None:
    try:
        left = affine_constant_vector(left_uid)
        right = affine_constant_vector(right_uid)
    except Exception:
        return None
    if len(left) != len(right):
        return None
    return tuple(right[idx] - left[idx] for idx in range(len(left)))


def line_row_contained_in_higher_dim_same_pair(
    row: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    endpoints = {
        str(row.get("left_maximal", "")),
        str(row.get("right_maximal", "")),
    }
    if "" in endpoints or len(endpoints) != 2:
        return False
    line_copies = [
        value
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    if not line_copies:
        return False
    for candidate in candidate_rows:
        if not isinstance(candidate, dict):
            continue
        if int(candidate.get("path_dim") or -1) <= 1:
            continue
        candidate_endpoints = {
            str(candidate.get("left_maximal", "")),
            str(candidate.get("right_maximal", "")),
        }
        if candidate_endpoints != endpoints:
            continue
        container_copies = [
            value
            for value in candidate.get("shared_copy_affine_uids", []) or []
            if value is not None
        ]
        if not container_copies:
            continue
        if all(
            any(affine_subspace_contains_affine(container_uid, line_uid) for container_uid in container_copies)
            for line_uid in line_copies
        ):
            return True
    return False


def row_is_redundant_lower_dim_same_pair_carrier(
    row: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    endpoints = {
        str(row.get("left_maximal", "")),
        str(row.get("right_maximal", "")),
    }
    if "" in endpoints or len(endpoints) != 2:
        return False
    line_copies = [
        value
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    if not line_copies:
        return False
    try:
        row_restriction_key = paired_restriction_key(row)
    except Exception:
        return False
    for candidate in candidate_rows:
        if not isinstance(candidate, dict) or int(candidate.get("path_dim") or -1) <= 1:
            continue
        candidate_endpoints = {
            str(candidate.get("left_maximal", "")),
            str(candidate.get("right_maximal", "")),
        }
        if candidate_endpoints != endpoints:
            continue
        container_copies = [
            value
            for value in candidate.get("shared_copy_affine_uids", []) or []
            if value is not None
        ]
        if not container_copies:
            continue
        if not all(
            any(affine_subspace_contains_affine(container_uid, line_uid) for container_uid in container_copies)
            for line_uid in line_copies
        ):
            continue
        try:
            candidate_restriction_key = paired_restriction_key(candidate)
        except Exception:
            continue
        if candidate_restriction_key == row_restriction_key:
            return True
    return False


def row_is_redundant_reciprocal_boundary_line(
    row: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
    dbandrep_skeleton_branch: bool,
    has_monodromy_rows: bool,
    has_independent_connection_rows: bool,
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    if not line_row_contained_in_higher_dim_same_pair(row, candidate_rows):
        return False
    left_label = str(row.get("left_maximal", ""))
    right_label = str(row.get("right_maximal", ""))
    left_kinds = boundary_point_kind_set(metadata_by_label, left_label)
    right_kinds = boundary_point_kind_set(metadata_by_label, right_label)
    if "reciprocal_period" not in left_kinds and "reciprocal_period" not in right_kinds:
        return False

    path_sources = boundary_source_roots(metadata_by_label, row.get("path_label", ""))
    left_sources = boundary_source_roots(metadata_by_label, left_label)
    right_sources = boundary_source_roots(metadata_by_label, right_label)
    if not path_sources:
        if row_is_redundant_lower_dim_same_pair_carrier(row, candidate_rows):
            return has_independent_connection_rows and not has_monodromy_rows
        if not dbandrep_skeleton_branch:
            return True
        return not row_has_nontrivial_branching(row)
    if left_sources == right_sources and path_sources <= left_sources:
        return True

    def is_single_reciprocal_source(sources: set[str], kinds: set[str]) -> bool:
        return (
            len(sources) == 1
            and path_sources <= sources
            and "reciprocal_period" in kinds
        )

    if is_single_reciprocal_source(left_sources, left_kinds) and "fundamental_origin" not in right_kinds:
        return True
    if is_single_reciprocal_source(right_sources, right_kinds) and "fundamental_origin" not in left_kinds:
        return True
    return False


def row_is_redundant_same_source_boundary_line(
    row: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
    endpoint_labels: set[str],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    if not line_row_contained_in_higher_dim_same_pair(row, candidate_rows):
        return False
    left_label = str(row.get("left_maximal", ""))
    right_label = str(row.get("right_maximal", ""))
    if not left_label or not right_label or left_label == right_label:
        return False
    left_sources = boundary_source_roots(metadata_by_label, left_label)
    right_sources = boundary_source_roots(metadata_by_label, right_label)
    if not left_sources or left_sources != right_sources:
        return False
    if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
        return False
    return True


def row_is_redundant_same_source_successor_line(
    row: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    left_label = str(row.get("left_maximal", ""))
    right_label = str(row.get("right_maximal", ""))
    if not left_label or not right_label or left_label == right_label:
        return False
    path_sources = boundary_source_roots(metadata_by_label, row.get("path_label", ""))
    left_sources = boundary_source_roots(metadata_by_label, left_label)
    right_sources = boundary_source_roots(metadata_by_label, right_label)
    if not path_sources:
        return False
    if (
        path_sources == left_sources
        and path_sources < right_sources
    ):
        left_equivalent = metadata_by_label.get(left_label, {}).get("equivalent_cells", []) or []
        return isinstance(left_equivalent, list) and len(left_equivalent) > 1
    if path_sources != left_sources or path_sources != right_sources:
        return False
    left_equivalent = metadata_by_label.get(left_label, {}).get("equivalent_cells", []) or []
    return isinstance(left_equivalent, list) and len(left_equivalent) > 1


def row_is_redundant_same_source_target_branch_line(
    row: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
    endpoint_labels: set[str],
) -> bool:
    # Distinct source-root families are distinct DBANDREP incidences. They must
    # not be removed by an ordering convention; exact duplicate display rows are
    # already merged by the row keys.
    return False


def row_is_internal_single_source_carrier_intersection_line(
    row: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    if int(row.get("path_dim") or -1) != 1:
        return False
    if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
        return False
    endpoints = {
        str(row.get("left_maximal", "")),
        str(row.get("right_maximal", "")),
    }
    if "" in endpoints or len(endpoints) != 2:
        return False
    has_target_branch_identity = "target_branch=" in str(row.get("_display_branch_identity") or "")
    if not has_target_branch_identity:
        left_label = str(row.get("left_maximal", ""))
        right_label = str(row.get("right_maximal", ""))
        left_sources = boundary_source_roots(metadata_by_label, left_label)
        right_sources = boundary_source_roots(metadata_by_label, right_label)
        if len(left_sources) != 1 or left_sources != right_sources:
            return False
    line_uids = [
        value
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    if not line_uids:
        return False
    seen_carriers: set[tuple[str, tuple[str, ...]]] = set()
    for candidate in candidate_rows:
        if not isinstance(candidate, dict):
            continue
        if int(candidate.get("path_dim") or -1) <= 1:
            continue
        candidate_endpoints = {
            str(candidate.get("left_maximal", "")),
            str(candidate.get("right_maximal", "")),
        }
        if candidate_endpoints != endpoints:
            continue
        carrier_uids = [
            value
            for value in candidate.get("shared_copy_affine_uids", []) or []
            if value is not None
        ]
        if not carrier_uids:
            continue
        if not all(
            any(affine_subspace_contains_affine(carrier_uid, line_uid) for carrier_uid in carrier_uids)
            for line_uid in line_uids
        ):
            continue
        seen_carriers.add(
            (
                str(candidate.get("path_label", "")),
                tuple(str(value) for value in carrier_uids),
            )
        )
        if len(seen_carriers) >= 2:
            return True
    return False


def branch_has_reciprocal_projection_auxiliary(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    auxiliary_labels = {
        str(value)
        for value in branch.get("paper_projection_auxiliary_manifolds", []) or []
        if value is not None
    }
    if len(auxiliary_labels) <= 1:
        return False
    for label in auxiliary_labels:
        point_kinds = {
            str(value)
            for value in metadata_by_label.get(label, {}).get("boundary_point_kinds", []) or []
        }
        if "reciprocal_period" in point_kinds:
            return True
    return False


def row_is_redundant_projection_slice(
    row: dict[str, Any],
    source_rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
    has_reciprocal_projection_auxiliary: bool,
    multi_source_reciprocal_endpoint_labels: set[str],
) -> bool:
    if (
        not has_reciprocal_projection_auxiliary
        or multi_source_reciprocal_endpoint_labels
        or int(row.get("path_dim") or -1) != 1
    ):
        return False
    path_label = str(row.get("path_label", ""))
    path_metadata = metadata_by_label.get(path_label, {})
    if not path_metadata.get("boundary_source_labels"):
        return False
    return line_row_contained_in_higher_dim_same_pair(row, source_rows)


def row_affine_contained_in_carrier(row: dict[str, Any], carrier: dict[str, Any]) -> bool:
    row_copies = [
        value
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    carrier_copies = [
        value
        for value in carrier.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    if not row_copies or not carrier_copies:
        return False
    return all(
        any(affine_subspace_contains_affine(carrier_uid, row_uid) for carrier_uid in carrier_copies)
        for row_uid in row_copies
    )


def realization_source_key(realization: dict[str, Any]) -> tuple[str, ...]:
    return tuple(irrep_name(value) for value in realization.get("source_irreps", []) or [])


def one_target_restriction_is_rowsum_of_carrier(
    line_realization: dict[str, Any],
    carrier_realization: dict[str, Any],
) -> bool:
    line_matrix = integer_matrix_key(line_realization.get("matrix"))
    carrier_matrix = integer_matrix_key(carrier_realization.get("matrix"))
    if len(line_matrix) != 1 or not carrier_matrix:
        return False
    width = len(line_matrix[0])
    if width == 0 or any(len(row) != width for row in carrier_matrix):
        return False
    return tuple(sum(row[col] for row in carrier_matrix) for col in range(width)) == line_matrix[0]


def side_restriction_is_carrier_coarsening(
    line_row: dict[str, Any],
    carrier_row: dict[str, Any],
    line_side: str,
    carrier_side: str,
) -> bool:
    line_realizations = [
        realization
        for realization in line_row.get(f"{line_side}_realizations", []) or []
        if isinstance(realization, dict)
    ]
    carrier_realizations = [
        realization
        for realization in carrier_row.get(f"{carrier_side}_realizations", []) or []
        if isinstance(realization, dict)
    ]
    if not line_realizations or not carrier_realizations:
        return False
    line_by_source = {realization_source_key(realization): realization for realization in line_realizations}
    carrier_by_source = {realization_source_key(realization): realization for realization in carrier_realizations}
    if not line_by_source or set(line_by_source) != set(carrier_by_source):
        return False
    return all(
        one_target_restriction_is_rowsum_of_carrier(line_by_source[source], carrier_by_source[source])
        for source in line_by_source
    )


def line_relation_is_coarsening_of_higher_dim_carrier(
    line_row: dict[str, Any],
    carrier_row: dict[str, Any],
) -> bool:
    if int(line_row.get("path_dim") or -1) != 1 or int(carrier_row.get("path_dim") or -1) <= 1:
        return False
    line_left = str(line_row.get("left_maximal", ""))
    line_right = str(line_row.get("right_maximal", ""))
    carrier_left = str(carrier_row.get("left_maximal", ""))
    carrier_right = str(carrier_row.get("right_maximal", ""))
    if not line_left or not line_right or line_left == line_right:
        return False
    if {line_left, line_right} != {carrier_left, carrier_right}:
        return False
    if not row_affine_contained_in_carrier(line_row, carrier_row):
        return False
    if line_left == carrier_left and line_right == carrier_right:
        side_pairs = (("left", "left"), ("right", "right"))
    elif line_left == carrier_right and line_right == carrier_left:
        side_pairs = (("left", "right"), ("right", "left"))
    else:
        return False
    return all(
        side_restriction_is_carrier_coarsening(line_row, carrier_row, line_side, carrier_side)
        for line_side, carrier_side in side_pairs
    )


def rational_row_rank(rows: list[list[int]]) -> int:
    matrix = [
        [Fraction(value) for value in row]
        for row in rows
        if any(value != 0 for value in row)
    ]
    if not matrix:
        return 0
    rank = 0
    ncols = max(len(row) for row in matrix)
    for row in matrix:
        if len(row) < ncols:
            row.extend(Fraction(0) for _ in range(ncols - len(row)))
    for col in range(ncols):
        pivot = None
        for idx in range(rank, len(matrix)):
            if matrix[idx][col] != 0:
                pivot = idx
                break
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        pivot_value = matrix[rank][col]
        matrix[rank] = [value / pivot_value for value in matrix[rank]]
        for idx in range(len(matrix)):
            if idx == rank or matrix[idx][col] == 0:
                continue
            factor = matrix[idx][col]
            matrix[idx] = [
                value - factor * pivot_entry
                for value, pivot_entry in zip(matrix[idx], matrix[rank])
            ]
        rank += 1
        if rank == len(matrix):
            break
    return rank


def integer_column_lattice_key(columns: list[list[int]], height: int) -> tuple[tuple[int, ...], ...]:
    if height == 0 or not columns:
        return tuple()
    matrix = sp.Matrix(height, len(columns), lambda i, j: int(columns[j][i]))
    hnf = hermite_normal_form(matrix)
    basis: list[tuple[int, ...]] = []
    for col_idx in range(hnf.cols):
        column = tuple(int(hnf[row_idx, col_idx]) for row_idx in range(hnf.rows))
        if any(value != 0 for value in column):
            basis.append(column)
    return tuple(basis)


def row_vector_in_integer_row_lattice(candidate: list[int], rows: list[list[int]]) -> bool:
    if not any(candidate):
        return True
    width = len(candidate)
    if any(len(row) != width for row in rows):
        raise ValueError("integer row-lattice membership requires equal row widths")
    base_key = integer_column_lattice_key(rows, width)
    extended_key = integer_column_lattice_key(rows + [candidate], width)
    return base_key == extended_key


def display_relation_variable_index(rows: list[dict[str, Any]]) -> dict[tuple[str, str], int]:
    variables: dict[tuple[str, str], int] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for side in ("left", "right"):
            endpoint = str(row.get(f"{side}_maximal", ""))
            if not endpoint:
                continue
            realizations = row.get(f"{side}_realizations", [])
            if not isinstance(realizations, list):
                continue
            for realization in realizations:
                if not isinstance(realization, dict):
                    continue
                for irrep in realization.get("source_irreps", []) or []:
                    key = (endpoint, irrep_name(irrep))
                    if key not in variables:
                        variables[key] = len(variables)
    return variables


def display_relation_equation_vectors(
    row: dict[str, Any],
    variables: dict[tuple[str, str], int],
) -> list[list[int]]:
    width = len(variables)
    max_target_rows = 0
    for side in ("left", "right"):
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            max_target_rows = max(max_target_rows, len(integer_matrix_key(realization.get("matrix"))))
    vectors: list[list[int]] = []
    for target_row in range(max_target_rows):
        vector = [0] * width
        for side, sign in (("left", 1), ("right", -1)):
            endpoint = str(row.get(f"{side}_maximal", ""))
            realizations = row.get(f"{side}_realizations", [])
            if not endpoint or not isinstance(realizations, list):
                continue
            for realization in realizations:
                if not isinstance(realization, dict):
                    continue
                matrix = integer_matrix_key(realization.get("matrix"))
                source_irreps = [irrep_name(value) for value in realization.get("source_irreps", []) or []]
                if target_row >= len(matrix):
                    continue
                for col, coefficient in enumerate(matrix[target_row]):
                    if col >= len(source_irreps):
                        continue
                    variable = variables.get((endpoint, source_irreps[col]))
                    if variable is not None:
                        vector[variable] += sign * int(coefficient)
        if any(vector):
            vectors.append(vector)
    return vectors


def redundant_unbranched_line_keys_by_relation_span(
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
) -> set[tuple[Any, ...]]:
    grouped_by_branch: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {}
    for key, rows_by_group in grouped.items():
        for group_type, row in rows_by_group.items():
            if isinstance(row, dict):
                grouped_by_branch.setdefault(str(group_type), {})[key] = row

    removable_by_branch: dict[str, set[tuple[Any, ...]]] = {}
    for group_type, rows_by_key in grouped_by_branch.items():
        rows = list(rows_by_key.values())
        variables = display_relation_variable_index(rows)
        if not variables:
            continue
        equations_by_key = {
            key: display_relation_equation_vectors(row, variables)
            for key, row in rows_by_key.items()
        }
        all_keys = set(rows_by_key)
        for key, row in rows_by_key.items():
            if (
                int(row.get("path_dim") or -1) != 1
                or row_has_nontrivial_branching(row)
                or row_is_same_maximal_copy_connection(row)
                or display_identity_protects_relation(row)
            ):
                continue
            candidate_equations = equations_by_key.get(key, [])
            if len(candidate_equations) != 1:
                continue
            other_equations = [
                equation
                for other_key in all_keys - {key}
                for equation in equations_by_key.get(other_key, [])
            ]
            if row_vector_in_integer_row_lattice(candidate_equations[0], other_equations):
                removable_by_branch.setdefault(group_type, set()).add(key)

    remove: set[tuple[Any, ...]] = set()
    for key, rows_by_group in grouped.items():
        if rows_by_group and all(
            key in removable_by_branch.get(str(group_type), set())
            for group_type in rows_by_group
        ):
            remove.add(key)
    return remove


def factorable_line_display_keys(
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
    metadata_by_label: dict[str, dict[str, Any]],
) -> set[tuple[Any, ...]]:
    representatives = {
        key: rows_by_group.get("double") or rows_by_group.get("single")
        for key, rows_by_group in grouped.items()
    }

    def all_displayed_branches_preserve_irrep_count(key: tuple[Any, ...]) -> bool:
        rows_by_group = grouped.get(key, {})
        branch_rows = [row for row in rows_by_group.values() if isinstance(row, dict)]
        return (
            bool(branch_rows)
            and len(branch_rows) == len(rows_by_group)
            and all(row_restrictions_preserve_irrep_count(row) for row in branch_rows)
        )

    labels = {
        str(row.get(endpoint_key, ""))
        for row in representatives.values()
        if isinstance(row, dict)
        for endpoint_key in ("left_maximal", "right_maximal")
    }
    labels.discard("")
    remove: set[tuple[Any, ...]] = set()
    full_bz_copy_endpoint_labels = full_bz_boundary_copy_endpoint_labels(metadata_by_label)
    for key, rows_by_group in grouped.items():
        if key in remove:
            continue
        if not rows_by_group:
            continue
        if any(
            isinstance(row, dict)
            and boundary_line_is_exact_source_direct_path(
                row,
                metadata_by_label,
                branch_has_monodromy_rows=bool(row.get("_display_branch_has_monodromy_rows")),
            )
            for row in rows_by_group.values()
        ):
            continue
        if any(
            isinstance(row, dict)
            and str(row.get("_display_branch_identity") or "")
            for row in rows_by_group.values()
        ):
            continue
        implied_for_all_branches = True
        for group_type, row in rows_by_group.items():
            if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
                implied_for_all_branches = False
                break
            found_carrier = False
            for candidate_rows_by_group in grouped.values():
                carrier = candidate_rows_by_group.get(group_type)
                if not isinstance(carrier, dict):
                    continue
                if line_relation_is_coarsening_of_higher_dim_carrier(row, carrier):
                    found_carrier = True
                    break
            if not found_carrier:
                implied_for_all_branches = False
                break
        if implied_for_all_branches:
            remove.add(key)

    for key, rows_by_group in grouped.items():
        if key in remove or not rows_by_group:
            continue
        seam_line_for_all_branches = True
        for group_type, row in rows_by_group.items():
            if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
                seam_line_for_all_branches = False
                break
            path_metadata = metadata_by_label.get(str(row.get("path_label", "")), {})
            if not isinstance(path_metadata, dict):
                seam_line_for_all_branches = False
                break
            parent_labels = {
                str(value)
                for value in path_metadata.get("boundary_source_manifold_labels", []) or []
                if value is not None
            }
            if not parent_labels:
                seam_line_for_all_branches = False
                break
            left = str(row.get("left_maximal", ""))
            right = str(row.get("right_maximal", ""))
            left_kinds = boundary_point_kind_set(metadata_by_label, left)
            right_kinds = boundary_point_kind_set(metadata_by_label, right)
            if not (
                (
                    "reciprocal_period" in left_kinds
                    and "wigner_seitz_face" in right_kinds
                )
                or (
                    "wigner_seitz_face" in left_kinds
                    and "reciprocal_period" in right_kinds
                )
            ):
                seam_line_for_all_branches = False
                break
            found_parent_face = False
            for candidate_rows_by_group in grouped.values():
                carrier = candidate_rows_by_group.get(group_type)
                if not isinstance(carrier, dict):
                    continue
                if int(carrier.get("path_dim") or -1) <= 1:
                    continue
                if str(carrier.get("path_label", "")) not in parent_labels:
                    continue
                if {
                    str(carrier.get("left_maximal", "")),
                    str(carrier.get("right_maximal", "")),
                } != {left, right}:
                    continue
                found_parent_face = True
                break
            if not found_parent_face:
                seam_line_for_all_branches = False
                break
        if seam_line_for_all_branches:
            remove.add(key)

    for key, rows_by_group in grouped.items():
        if key in remove or not rows_by_group:
            continue
        direct_orbit_band_count_for_all_branches = True
        has_direct_orbit_branch = False
        for row in rows_by_group.values():
            if not isinstance(row, dict):
                direct_orbit_band_count_for_all_branches = False
                break
            if int(row.get("path_dim") or -1) != 1:
                direct_orbit_band_count_for_all_branches = False
                break
            has_direct_orbit_branch = (
                has_direct_orbit_branch
                or row_is_collapsible_direct_path_orbit_line(row)
            )
            if len(row_target_irrep_name_set(row)) != 1:
                direct_orbit_band_count_for_all_branches = False
                break
            if row_restrictions_preserve_irrep_count(row):
                direct_orbit_band_count_for_all_branches = False
                break
        if has_direct_orbit_branch and direct_orbit_band_count_for_all_branches:
            remove.add(key)

    for key, row in representatives.items():
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        if key in remove:
            continue
        if row.get("_display_paper_independent_path_row"):
            continue
        if row_is_redundant_same_source_successor_line(row, metadata_by_label):
            remove.add(key)
            continue

    copy_distinguished_source_families = {
        tuple(row.get("_display_same_source_family_key") or ())
        for row in representatives.values()
        if (
            isinstance(row, dict)
            and int(row.get("path_dim") or -1) == 1
            and "path_copy=" in str(row.get("_display_branch_identity") or "")
        )
    }
    copy_distinguished_source_families.discard(())
    if copy_distinguished_source_families:
        for key, row in representatives.items():
            if key in remove or not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
                continue
            if row.get("_display_paper_independent_path_row"):
                continue
            if (
                row.get("_display_internal_single_source_carrier_intersection_line")
                and row.get("_display_redundant_same_source_boundary_line")
                and tuple(row.get("_display_same_source_family_key") or ())
                in copy_distinguished_source_families
            ):
                remove.add(key)

    for key, row in representatives.items():
        if key in remove or not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        if row.get("_display_paper_independent_path_row"):
            continue
        if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
            continue
        if not all_displayed_branches_preserve_irrep_count(key):
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        if not left or not right or left == right:
            continue
        left_sources = boundary_source_roots(metadata_by_label, left)
        if not left_sources or left_sources != boundary_source_roots(metadata_by_label, right):
            continue
        for other_key, other in representatives.items():
            if other_key == key or other_key in remove or not isinstance(other, dict):
                continue
            if int(other.get("path_dim") or -1) != 1:
                continue
            if boundary_source_roots(metadata_by_label, other.get("path_label", "")):
                continue
            if {
                str(other.get("left_maximal", "")),
                str(other.get("right_maximal", "")),
            } != {left, right}:
                continue
            if not all_displayed_branches_preserve_irrep_count(other_key):
                remove.add(key)
                break

    for key, row in representatives.items():
        if key in remove or not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        if row.get("_display_paper_independent_path_row"):
            continue
        if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
            continue
        if not all_displayed_branches_preserve_irrep_count(key):
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        if not left or not right or left == right:
            continue
        left_sources = boundary_source_roots(metadata_by_label, left)
        if not left_sources or left_sources != boundary_source_roots(metadata_by_label, right):
            continue
        carrier_planes = [
            candidate
            for candidate in representatives.values()
            if (
                isinstance(candidate, dict)
                and int(candidate.get("path_dim") or -1) > 1
                and {str(candidate.get("left_maximal", "")), str(candidate.get("right_maximal", ""))}
                == {left, right}
                and row_affine_contained_in_carrier(row, candidate)
            )
        ]
        if not carrier_planes:
            continue
        for carrier in carrier_planes:
            for other_key, other in representatives.items():
                if other_key == key or other_key in remove or not isinstance(other, dict):
                    continue
                if int(other.get("path_dim") or -1) != 1:
                    continue
                other_path_sources = boundary_source_roots(metadata_by_label, other.get("path_label", ""))
                if other_path_sources != left_sources:
                    continue
                other_pair = {
                    str(other.get("left_maximal", "")),
                    str(other.get("right_maximal", "")),
                }
                if len(other_pair) != 2 or not ({left, right} & other_pair):
                    continue
                if not row_affine_contained_in_carrier(other, carrier):
                    continue
                remove.add(key)
                break
            if key in remove:
                break

    for key, row in representatives.items():
        if key in remove or not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        if row.get("_display_paper_independent_path_row"):
            continue
        if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        if not left or not right or left == right:
            continue
        for carrier in representatives.values():
            if not isinstance(carrier, dict) or int(carrier.get("path_dim") or -1) <= 1:
                continue
            if "display_endpoint_copy=" not in str(carrier.get("_display_branch_identity") or ""):
                continue
            if not (
                str(carrier.get("left_maximal", "")) in full_bz_copy_endpoint_labels
                or str(carrier.get("right_maximal", "")) in full_bz_copy_endpoint_labels
            ):
                continue
            if {str(carrier.get("left_maximal", "")), str(carrier.get("right_maximal", ""))} != {left, right}:
                continue
            if row_affine_contained_in_carrier(row, carrier):
                remove.add(key)
                break

    for key, row in representatives.items():
        if key in remove or not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
            continue
        if row.get("_display_paper_direct_path_row"):
            continue
        if row.get("_display_paper_independent_path_row"):
            continue
        if row_has_nontrivial_branching(row):
            continue
        if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
            continue
        for endpoint_key in ("left_maximal", "right_maximal"):
            endpoint = str(row.get(endpoint_key, ""))
            if not endpoint:
                continue
            endpoint_sources = boundary_source_roots(metadata_by_label, endpoint)
            if len(endpoint_sources) != 1:
                continue
            endpoint_metadata = metadata_by_label.get(endpoint, {})
            if not isinstance(endpoint_metadata, dict):
                continue
            if len(endpoint_metadata.get("equivalent_cells", []) or []) <= 1:
                continue
            for other in representatives.values():
                if not isinstance(other, dict):
                    continue
                if other is row or int(other.get("path_dim") or -1) >= int(row.get("path_dim") or -1):
                    continue
                if not row_has_nontrivial_branching(other):
                    continue
                if endpoint not in {
                    str(other.get("left_maximal", "")),
                    str(other.get("right_maximal", "")),
                }:
                    continue
                if row_affine_contained_in_carrier(other, row):
                    continue
                remove.add(key)
                break
            if key in remove:
                break

    for key, row in representatives.items():
        if key in remove or not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        if not left or not right or left == right:
            continue
        left_sources = boundary_source_roots(metadata_by_label, left)
        if not left_sources or left_sources != boundary_source_roots(metadata_by_label, right):
            continue
        if boundary_source_roots(metadata_by_label, row.get("path_label", "")):
            continue
        carrier_planes = [
            candidate
            for candidate in representatives.values()
            if (
                isinstance(candidate, dict)
                and int(candidate.get("path_dim") or -1) > 1
                and {str(candidate.get("left_maximal", "")), str(candidate.get("right_maximal", ""))}
                == {left, right}
                and row_affine_contained_in_carrier(row, candidate)
            )
        ]
        for carrier in carrier_planes:
            for middle in labels - {left, right}:
                has_left_middle = False
                has_middle_right = False
                for candidate_key, candidate in representatives.items():
                    if candidate_key == key or not isinstance(candidate, dict):
                        continue
                    if int(candidate.get("path_dim") or -1) != 1:
                        continue
                    pair = {
                        str(candidate.get("left_maximal", "")),
                        str(candidate.get("right_maximal", "")),
                    }
                    if pair not in ({left, middle}, {middle, right}):
                        continue
                    if not row_affine_contained_in_carrier(candidate, carrier):
                        continue
                    if pair == {left, middle}:
                        has_left_middle = True
                    if pair == {middle, right}:
                        has_middle_right = True
                if has_left_middle and has_middle_right:
                    remove.add(key)
                    break
            if key in remove:
                break
    protected_projection_auxiliary_keys = {
        key
        for key, rows_by_group in grouped.items()
        if any(
            isinstance(row, dict)
            and row.get("_display_projection_auxiliary_line_orbit")
            for row in rows_by_group.values()
        )
    }

    def protects_nonseam_branching_direct_line(row: dict[str, Any]) -> bool:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            return False
        identity = str(row.get("_display_branch_identity") or "")
        if not (
            row.get("_display_paper_independent_path_row")
            or "direct_path_orbit=" in identity
            or "target_branch=" in identity
        ):
            return False
        if not row_has_nontrivial_branching(row):
            return False
        path_metadata = metadata_by_label.get(str(row.get("path_label", "")), {})
        if not isinstance(path_metadata, dict):
            return False
        if (
            path_metadata.get("boundary_source_labels", [])
            or path_metadata.get("boundary_source_manifold_labels", [])
            or path_metadata.get("boundary_point_kinds", [])
        ):
            return False
        touches_plain_boundary_source_endpoint = False
        for endpoint_key in ("left_maximal", "right_maximal"):
            endpoint_metadata = metadata_by_label.get(str(row.get(endpoint_key, "")), {})
            if not isinstance(endpoint_metadata, dict):
                return False
            if endpoint_metadata.get("boundary_point_kinds", []):
                return False
            if endpoint_metadata.get("boundary_source_manifold_labels", []):
                return False
            if endpoint_metadata.get("boundary_source_labels", []):
                touches_plain_boundary_source_endpoint = True
        return touches_plain_boundary_source_endpoint

    protected_branching_direct_line_keys = {
        key
        for key, rows_by_group in grouped.items()
        if any(
            protects_nonseam_branching_direct_line(row)
            for row in rows_by_group.values()
        )
    }
    protected_representation_domain_copy_incidence_keys = {
        key
        for key, rows_by_group in grouped.items()
        if any(
            isinstance(row, dict)
            and row.get("_display_representation_domain_copy_incidence")
            for row in rows_by_group.values()
        )
    }
    return (
        remove
        - protected_projection_auxiliary_keys
        - protected_branching_direct_line_keys
        - protected_representation_domain_copy_incidence_keys
    )


def display_endpoint_label_set(row: dict[str, Any]) -> set[str]:
    labels = {
        str(row.get("left_display_label") or row.get("left_maximal", "")),
        str(row.get("right_display_label") or row.get("right_maximal", "")),
    }
    labels.discard("")
    return labels


def factorable_higher_dim_display_keys(
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
    removed_lower_dim_keys: set[tuple[Any, ...]] | None = None,
) -> set[tuple[Any, ...]]:
    removed_lower_dim_keys = removed_lower_dim_keys or set()
    representatives = {
        key: rows_by_group.get("double") or rows_by_group.get("single")
        for key, rows_by_group in grouped.items()
    }
    remove: set[tuple[Any, ...]] = set()
    for key, row in representatives.items():
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
            continue
        if row.get("_display_paper_independent_path_row"):
            continue
        rows_by_group = grouped.get(key, {})
        if any(row_has_nontrivial_branching(branch_row) for branch_row in rows_by_group.values()):
            continue
        endpoints = display_endpoint_label_set(row)
        if len(endpoints) != 2:
            continue
        for other_key, other in representatives.items():
            if other_key == key or not isinstance(other, dict):
                continue
            if other_key in removed_lower_dim_keys:
                continue
            other_dim = int(other.get("path_dim") or -1)
            if other_dim < 1 or other_dim >= int(row.get("path_dim") or -1):
                continue
            if display_endpoint_label_set(other) != endpoints:
                continue
            if row_affine_contained_in_carrier(other, row):
                remove.add(key)
                break
    return remove


def relation_target_row_count(row: dict[str, Any], side: str) -> int:
    count = 0
    realizations = row.get(f"{side}_realizations", [])
    if not isinstance(realizations, list):
        return 0
    for realization in realizations:
        if not isinstance(realization, dict):
            continue
        count = max(count, len(integer_matrix_key(realization.get("matrix"))))
    return count


def grouped_relation_target_shape(rows_by_group: dict[str, dict[str, Any]]) -> tuple[int, int]:
    left = 0
    right = 0
    for row in rows_by_group.values():
        if not isinstance(row, dict):
            continue
        left = max(left, relation_target_row_count(row, "left"))
        right = max(right, relation_target_row_count(row, "right"))
    return left, right


def display_path_key_for_row(
    row: dict[str, Any],
    coords: dict[str, str],
) -> tuple[str, str, str]:
    return (
        display_endpoint(row, "left", coords),
        path_display(row, coords),
        display_endpoint(row, "right", coords),
    )


def display_coarsened_relation_keys(
    keys: list[tuple[Any, ...]],
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
    coords: dict[str, str],
) -> set[tuple[Any, ...]]:
    by_display_path: dict[tuple[str, str, str], list[tuple[tuple[Any, ...], tuple[int, int]]]] = {}
    for key in keys:
        row = grouped[key].get("double") or grouped[key].get("single") or {}
        if not isinstance(row, dict):
            continue
        row = display_row_for_relative_affine_identity(row, key[4])
        by_display_path.setdefault(display_path_key_for_row(row, coords), []).append(
            (key, grouped_relation_target_shape(grouped[key]))
        )
    remove: set[tuple[Any, ...]] = set()
    for items in by_display_path.values():
        if len(items) <= 1:
            continue
        for key, shape in items:
            if shape[0] != 1 or shape[1] != 1:
                continue
            for other_key, other_shape in items:
                if other_key == key:
                    continue
                if (
                    other_shape[0] >= shape[0]
                    and other_shape[1] >= shape[1]
                    and (other_shape[0] > shape[0] or other_shape[1] > shape[1])
                ):
                    remove.add(key)
                    break
    return remove


def display_path_shared_family_key(row: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    return (
        str(row.get("path_label", "")),
        tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or []),
    )


def display_path_endpoint_pair_key(row: dict[str, Any]) -> tuple[str, str]:
    return (
        str(row.get("left_maximal", "")),
        str(row.get("right_maximal", "")),
    )


def projected_irrep_counts_by_manifold(branch: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, set[str]] = {}
    variables = branch.get("paper_projected_variables", [])
    if not isinstance(variables, list):
        return {}
    for variable in variables:
        if not isinstance(variable, dict):
            continue
        label = str(variable.get("paper_manifold") or variable.get("manifold") or "")
        irrep = str(variable.get("irrep") or "")
        if label and irrep:
            counts.setdefault(label, set()).add(irrep)
    return {label: len(irreps) for label, irreps in counts.items()}


def unordered_endpoint_copy_pair_key(
    label: str,
    left_copies: Any,
    right_copies: Any,
) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
    left = tuple(str(value) for value in left_copies or [] if value is not None)
    right = tuple(str(value) for value in right_copies or [] if value is not None)
    if not label or not left or not right or left == right:
        return None
    if tuple(affine_sort_key(value) for value in right) < tuple(affine_sort_key(value) for value in left):
        left, right = right, left
    return (label, left, right)


def nonperiod_same_copy_line_connection_pairs(
    branch: dict[str, Any],
) -> set[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    out: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    for row in branch.get("paper_direct_connection_rows", []) or []:
        if not isinstance(row, dict):
            continue
        if int(row.get("path_dim") or -1) != 1:
            continue
        if row.get("monodromy_constraint_required"):
            continue
        if not row_is_same_maximal_copy_connection(row):
            continue
        label = str(row.get("left_maximal", ""))
        key = unordered_endpoint_copy_pair_key(
            label,
            row.get("left_endpoint_copy_affine_uids", []),
            row.get("right_endpoint_copy_affine_uids", []),
        )
        if key is not None:
            out.add(key)
    return out


def redundant_independent_family_copy_keys(
    keys: list[tuple[Any, ...]],
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
    metadata_by_label: dict[str, dict[str, Any]],
    projected_irrep_counts: dict[str, int],
) -> set[tuple[Any, ...]]:
    independent_families: set[tuple[str, tuple[str, ...]]] = set()
    independent_endpoint_pairs: set[
        tuple[tuple[str, tuple[str, ...]], tuple[str, str]]
    ] = set()

    def preserves_boundary_copy_incidence(row: dict[str, Any]) -> bool:
        path_label = str(row.get("path_label", ""))
        if not path_label:
            return False
        for endpoint_key in ("left_maximal", "right_maximal"):
            metadata = metadata_by_label.get(str(row.get(endpoint_key, "")), {})
            if not isinstance(metadata, dict):
                return False
            if path_label not in {
                str(value)
                for value in metadata.get("boundary_source_manifold_labels", []) or []
            }:
                return False
            if not metadata.get("maximal_line_boundary_seed_labels"):
                return False
        return True

    def endpoint_has_nontrivial_projected_sector(label: object) -> bool:
        return projected_irrep_counts.get(str(label), 0) > 1

    def preserves_copy_incidence(row: dict[str, Any]) -> bool:
        if preserves_boundary_copy_incidence(row):
            return True
        return (
            endpoint_has_nontrivial_projected_sector(row.get("left_maximal", ""))
            or endpoint_has_nontrivial_projected_sector(row.get("right_maximal", ""))
        )

    def preserves_independent_endpoint_connection(row: dict[str, Any]) -> bool:
        if row.get("_display_representation_domain_same_copy_incidence"):
            return True
        endpoint = str(row.get("left_maximal", ""))
        if not endpoint or endpoint != str(row.get("right_maximal", "")):
            return False
        if (
            row.get("_display_active_same_copy_connection")
            and str(row.get("_display_branch_identity") or "")
        ):
            return True
        if int(row.get("path_dim") or -1) > 1:
            if endpoint_has_nontrivial_projected_sector(endpoint):
                return True
            metadata = metadata_by_label.get(endpoint, {})
            return (
                isinstance(metadata, dict)
                and not metadata.get("boundary_point_kinds", [])
                and len(metadata.get("equivalent_cells", []) or []) > 1
            )
        return False

    for key in keys:
        for row in grouped.get(key, {}).values():
            if not isinstance(row, dict) or not row.get("_display_paper_independent_path_row"):
                continue
            left = str(row.get("left_maximal", ""))
            right = str(row.get("right_maximal", ""))
            if not left or not right or left == right:
                continue
            family_key = display_path_shared_family_key(row)
            independent_families.add(family_key)
            independent_endpoint_pairs.add((family_key, display_path_endpoint_pair_key(row)))

    remove: set[tuple[Any, ...]] = set()
    for key in keys:
        rows_by_group = grouped.get(key, {})
        if any(
            isinstance(row, dict) and row.get("_display_paper_independent_path_row")
            for row in rows_by_group.values()
        ):
            continue
        for row in rows_by_group.values():
            if not isinstance(row, dict):
                continue
            family_key = display_path_shared_family_key(row)
            if row.get("_display_independent_endpoint_connection") and family_key in independent_families:
                branch_rows = [
                    branch_row
                    for branch_row in rows_by_group.values()
                    if isinstance(branch_row, dict)
                ]

                def clean_full_bz_same_copy_endpoint(branch_row: dict[str, Any]) -> bool:
                    endpoint = str(branch_row.get("left_maximal", ""))
                    if not endpoint or endpoint != str(branch_row.get("right_maximal", "")):
                        return False
                    metadata = metadata_by_label.get(endpoint, {})
                    return (
                        isinstance(metadata, dict)
                        and bool(metadata.get("full_bz_boundary"))
                        and not metadata.get("boundary_source_labels", [])
                    )

                sector_consistent_branching_connection = (
                    bool(branch_rows)
                    and all(
                        row_is_distinct_branching_endpoint_path(branch_row)
                        for branch_row in branch_rows
                    )
                    and (
                        len(branch_rows) > 1
                        or all(clean_full_bz_same_copy_endpoint(branch_row) for branch_row in branch_rows)
                    )
                )
                if not (
                    preserves_independent_endpoint_connection(row)
                    or sector_consistent_branching_connection
                ):
                    remove.add(key)
                break
            if (
                row.get("_display_paper_direct_path_row")
                and (family_key, display_path_endpoint_pair_key(row)) in independent_endpoint_pairs
                and not preserves_copy_incidence(row)
            ):
                remove.add(key)
                break
    return remove


def redundant_higher_dim_endpoint_copy_keys(
    keys: list[tuple[Any, ...]],
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]],
) -> set[tuple[Any, ...]]:
    representatives = {
        key: rows_by_group.get("double") or rows_by_group.get("single")
        for key, rows_by_group in grouped.items()
    }
    by_base: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for key in keys:
        by_base.setdefault(tuple(key[:4]), []).append(key)

    def identity_text(key: tuple[Any, ...]) -> str:
        return str(key[4] if len(key) > 4 else "")

    def is_shared_endpoint_copy_split(key: tuple[Any, ...]) -> bool:
        return "display_endpoint_copy=shared=" in identity_text(key)

    def endpoint_copy_count(row: dict[str, Any], side: str) -> int:
        return len([value for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or [] if value is not None])

    remove: set[tuple[Any, ...]] = set()
    for base, base_keys in by_base.items():
        higher_keys = [
            key
            for key in base_keys
            if isinstance(representatives.get(key), dict)
            and int(representatives[key].get("path_dim") or -1) > 1
        ]
        if not higher_keys:
            continue
        has_independent_aggregate = any(
            isinstance(representatives.get(key), dict)
            and representatives[key].get("_display_paper_independent_path_row")
            and not is_shared_endpoint_copy_split(key)
            for key in higher_keys
        )
        if has_independent_aggregate:
            for key in higher_keys:
                rows_by_group = grouped.get(key, {})
                if is_shared_endpoint_copy_split(key) and set(rows_by_group) == {"single"}:
                    remove.add(key)
        has_shared_splits = any(is_shared_endpoint_copy_split(key) for key in higher_keys)
        if has_shared_splits:
            for key in higher_keys:
                row = representatives.get(key)
                if not isinstance(row, dict) or is_shared_endpoint_copy_split(key):
                    continue
                if "copy|display_endpoint_copy=" not in identity_text(key):
                    continue
                split_sides = sum(
                    1 for side in ("left", "right") if endpoint_copy_count(row, side) > 1
                )
                if split_sides == 1:
                    remove.add(key)

    two_sided_split_bases: set[tuple[Any, ...]] = set()
    for base, base_keys in by_base.items():
        left_copies: set[str] = set()
        right_copies: set[str] = set()
        for key in base_keys:
            if not is_shared_endpoint_copy_split(key):
                continue
            row = representatives.get(key)
            if not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
                continue
            left_copies.update(
                str(value)
                for value in row.get("left_endpoint_copy_affine_uids", []) or []
                if value is not None
            )
            right_copies.update(
                str(value)
                for value in row.get("right_endpoint_copy_affine_uids", []) or []
                if value is not None
            )
        if len(left_copies) > 1 and len(right_copies) > 1:
            two_sided_split_bases.add(base)

    if two_sided_split_bases:
        direct_line_pairs: dict[tuple[str, str], set[tuple[tuple[str, ...], tuple[str, ...]]]] = {}
        for key, rows_by_group in grouped.items():
            row = representatives.get(key)
            if (
                not isinstance(row, dict)
                or int(row.get("path_dim") or -1) != 1
                or not row.get("_display_paper_direct_path_row")
            ):
                continue
            left = str(row.get("left_maximal", ""))
            right = str(row.get("right_maximal", ""))
            if not left or not right or left == right:
                continue
            left_copy = tuple(
                str(value)
                for value in row.get("left_endpoint_copy_affine_uids", []) or []
                if value is not None
            )
            right_copy = tuple(
                str(value)
                for value in row.get("right_endpoint_copy_affine_uids", []) or []
                if value is not None
            )
            if left_copy and right_copy:
                direct_line_pairs.setdefault((left, right), set()).add((left_copy, right_copy))
                direct_line_pairs.setdefault((right, left), set()).add((right_copy, left_copy))

        for key in keys:
            if key in remove or tuple(key[:4]) not in two_sided_split_bases:
                continue
            if not is_shared_endpoint_copy_split(key):
                continue
            row = representatives.get(key)
            if not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
                continue
            left = str(row.get("left_maximal", ""))
            right = str(row.get("right_maximal", ""))
            supported_pairs = direct_line_pairs.get((left, right), set())
            if not supported_pairs:
                continue
            left_copy = tuple(
                str(value)
                for value in row.get("left_endpoint_copy_affine_uids", []) or []
                if value is not None
            )
            right_copy = tuple(
                str(value)
                for value in row.get("right_endpoint_copy_affine_uids", []) or []
                if value is not None
            )
            if (
                len(left_copy) == 1
                and len(right_copy) == 1
                and (left_copy, right_copy) not in supported_pairs
            ):
                remove.add(key)

    return remove


def grouped_same_copy_higher_dim_display_allowed(
    rows_by_group: dict[str, dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    branch_rows = [row for row in rows_by_group.values() if isinstance(row, dict)]
    if not branch_rows:
        return False
    representative = branch_rows[0]
    if (
        int(representative.get("path_dim") or -1) <= 1
        or not representative.get("_display_no_projection_auxiliary_branch")
        or not row_is_same_maximal_copy_connection(representative)
    ):
        return True
    if representative.get("_display_path_same_copy_connection_candidate"):
        return any(
            row_connects_distinct_source_endpoint_representatives(row)
            and row_has_nontrivial_branching(row)
            for row in branch_rows
        )
    if any(
        row.get("_display_representation_domain_same_copy_incidence")
        and row_has_nontrivial_branching(row)
        for row in branch_rows
    ):
        return True
    endpoint_kinds: set[str] = set()
    for endpoint_key in ("left_maximal", "right_maximal"):
        endpoint_kinds.update(
            boundary_point_kind_set(metadata_by_label, representative.get(endpoint_key, ""))
        )
    if "reciprocal_period" in endpoint_kinds and not any(
        row_has_nontrivial_restriction_transport(row) for row in branch_rows
    ):
        return False
    if not any(row.get("_display_active_boundary_copy_connection") for row in branch_rows):
        return False
    has_boundary_source_endpoint = False
    for endpoint_key in ("left_maximal", "right_maximal"):
        endpoint_metadata = metadata_by_label.get(str(representative.get(endpoint_key, "")), {})
        if isinstance(endpoint_metadata, dict) and endpoint_metadata.get("boundary_source_labels"):
            has_boundary_source_endpoint = True
            break
    if not has_boundary_source_endpoint:
        return False
    return all(
        row_has_nontrivial_branching(row)
        and (
            not row_restrictions_preserve_irrep_count(row)
            or row_has_nontrivial_restriction_transport(row)
        )
        for row in branch_rows
    )


def row_restrictions_preserve_irrep_count(row: dict[str, Any]) -> bool:
    saw_realization = False
    for side in ("left", "right"):
        realizations = row.get(f"{side}_realizations", [])
        if not isinstance(realizations, list) or not realizations:
            return False
        for realization in realizations:
            if not isinstance(realization, dict):
                return False
            source_irreps = realization.get("source_irreps", [])
            target_irreps = realization.get("target_irreps", [])
            if not isinstance(source_irreps, list) or not isinstance(target_irreps, list):
                return False
            if not source_irreps or len(source_irreps) != len(target_irreps):
                return False
            saw_realization = True
    return saw_realization


def row_has_nontrivial_restriction_transport(row: dict[str, Any]) -> bool:
    return display_restriction_side_key(row, "left") != display_restriction_side_key(row, "right")


def copy_lifted_rows_from_self_connections(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lifted_rows: list[dict[str, Any]] = []
    existing_keys = {
        (
            str(row.get("left_maximal", "")),
            str(row.get("path_label", "")),
            str(row.get("right_maximal", "")),
            tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
            tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
            str(row.get("_display_branch_identity", "")),
        )
        for row in rows
        if isinstance(row, dict)
    }
    self_connections = [
        row
        for row in rows
        if (
            isinstance(row, dict)
            and int(row.get("path_dim") or -1) == 1
            and row_is_same_maximal_copy_connection(row)
            and row_has_nontrivial_restriction_transport(row)
        )
    ]
    self_connection_labels_by_path: dict[str, set[str]] = {}
    for connection in self_connections:
        path_label = str(connection.get("path_label", ""))
        label = str(connection.get("left_maximal", ""))
        if path_label and label:
            self_connection_labels_by_path.setdefault(path_label, set()).add(label)
    for connection in self_connections:
        label = str(connection.get("left_maximal", ""))
        path_label = str(connection.get("path_label", ""))
        left_copy = tuple(str(value) for value in connection.get("left_endpoint_copy_affine_uids", []) or [])
        right_copy = tuple(str(value) for value in connection.get("right_endpoint_copy_affine_uids", []) or [])
        if not label or not path_label or not left_copy or not right_copy:
            continue
        for row in rows:
            if not isinstance(row, dict) or row is connection:
                continue
            if int(row.get("path_dim") or -1) != 1 or str(row.get("path_label", "")) != path_label:
                continue
            if row.get("_display_paper_direct_path_row"):
                continue
            if row_is_same_maximal_copy_connection(row):
                continue
            if row.get("_display_branch_has_monodromy_rows") and row_restrictions_preserve_irrep_count(row):
                continue
            for side, endpoint_key in (("left", "left_maximal"), ("right", "right_maximal")):
                if str(row.get(endpoint_key, "")) != label:
                    continue
                other_key = "right_maximal" if side == "left" else "left_maximal"
                other_label = str(row.get(other_key, ""))
                if other_label not in self_connection_labels_by_path.get(path_label, set()):
                    continue
                copy_key = f"{side}_endpoint_copy_affine_uids"
                row_copy = tuple(str(value) for value in row.get(copy_key, []) or [])
                if row_copy == left_copy:
                    lifted_copy = right_copy
                elif row_copy == right_copy:
                    lifted_copy = left_copy
                else:
                    continue
                lifted = dict(row)
                lifted[copy_key] = list(lifted_copy)
                lifted[f"_display_{side}_coord"] = affine_constant_part(lifted_copy[0])
                identity = str(lifted.get("_display_branch_identity") or "")
                endpoint_copy = (
                    tuple(str(value) for value in lifted.get("left_endpoint_copy_affine_uids", []) or []),
                    tuple(str(value) for value in lifted.get("right_endpoint_copy_affine_uids", []) or []),
                )
                suffix = f"lifted_endpoint_copy={endpoint_copy!r}"
                identity = f"{identity}|{suffix}" if identity else suffix
                lifted["_display_branch_identity"] = identity
                key = (
                    str(lifted.get("left_maximal", "")),
                    str(lifted.get("path_label", "")),
                    str(lifted.get("right_maximal", "")),
                    tuple(str(value) for value in lifted.get("left_endpoint_copy_affine_uids", []) or []),
                    tuple(str(value) for value in lifted.get("right_endpoint_copy_affine_uids", []) or []),
                    identity,
                )
                if key in existing_keys:
                    continue
                lifted["_display_incidence_members"] = list(lifted.get("_display_incidence_members", []) or []) + [
                    "lifted-by-self-copy-connection"
                ]
                branch_key = (dbandrep_branch_incidence_key(lifted), identity)
                lifted["_display_branch_incidence_key"] = repr(branch_key)
                existing_keys.add(key)
                lifted_rows.append(lifted)
    return lifted_rows


def split_boundary_source_line_copy_rows(
    rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) != 1
            or not boundary_source_roots(metadata_by_label, row.get("path_label", ""))
        ):
            out.append(row)
            continue
        shared = [str(value) for value in row.get("shared_copy_affine_uids", []) or []]
        if len(shared) <= 1:
            out.append(row)
            continue
        split_rows: list[dict[str, Any]] = []
        for shared_uid in shared:
            split_row = dict(row)
            split_row["shared_copy_affine_uids"] = [shared_uid]
            valid = True
            for side in ("left", "right"):
                copies = [str(value) for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []]
                selected = [
                    copy_uid
                    for copy_uid in copies
                    if affine_subspace_contains_coord(shared_uid, affine_constant_part(copy_uid))
                ]
                if not selected:
                    valid = False
                    break
                split_row[f"{side}_endpoint_copy_affine_uids"] = selected
                split_row[f"_display_{side}_coord"] = affine_constant_part(selected[0])
            if not valid:
                split_rows = []
                break
            identity = str(split_row.get("_display_branch_identity") or "")
            suffix = f"path_copy={shared_uid}"
            identity = f"{identity}|{suffix}" if identity else suffix
            split_row["_display_branch_identity"] = identity
            branch_key = (dbandrep_branch_incidence_key(split_row), identity)
            split_row["_display_branch_incidence_key"] = repr(branch_key)
            split_rows.append(split_row)
        out.extend(split_rows if split_rows else [row])
    return out


def split_multi_affine_line_copy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) != 1
            or row_is_copy_distinguished_line_path(row)
            or not row.get("_display_multi_affine_line_split_allowed")
        ):
            out.append(row)
            continue
        shared: list[str] = []
        for value in row.get("shared_copy_affine_uids", []) or []:
            uid = str(value)
            if uid and uid not in shared:
                shared.append(uid)
        if len(shared) <= 1:
            out.append(row)
            continue
        split_rows: list[dict[str, Any]] = []
        for shared_uid in shared:
            split_row = dict(row)
            split_row["shared_copy_affine_uids"] = [shared_uid]
            split_row["_display_multi_affine_line_copy"] = True
            split_row["_display_collapse_endpoint_copy_line"] = False
            valid = True
            for side in ("left", "right"):
                copies = [
                    str(value)
                    for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                    if value is not None
                ]
                if not copies:
                    continue
                selected = [
                    copy_uid
                    for copy_uid in copies
                    if affine_subspace_contains_coord_mod_lattice(shared_uid, affine_constant_part(copy_uid))
                ]
                if not selected:
                    valid = False
                    break
                split_row[f"{side}_endpoint_copy_affine_uids"] = selected
                split_row[f"_display_{side}_coord"] = affine_constant_part(selected[0])
            if not valid:
                split_rows = []
                break
            identity = str(split_row.get("_display_branch_identity") or "")
            suffix = f"path_copy={shared_uid}"
            identity = f"{identity}|{suffix}" if identity else suffix
            split_row["_display_branch_identity"] = identity
            branch_key = (dbandrep_branch_incidence_key(split_row), identity)
            split_row["_display_branch_incidence_key"] = repr(branch_key)
            split_rows.append(split_row)
        out.extend(split_rows if split_rows else [row])
    return out


def split_higher_dim_shared_path_copy_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) <= 1
            or not row.get("_display_paper_direct_path_row")
            or not row.get("_display_high_symmetry_path")
            or not row.get("_display_split_shared_path_copies")
        ):
            out.append(row)
            continue
        shared: list[str] = []
        for value in row.get("shared_copy_affine_uids", []) or []:
            uid = str(value)
            if uid and uid not in shared:
                shared.append(uid)
        if len(shared) <= 1:
            out.append(row)
            continue
        split_rows: list[dict[str, Any]] = []
        for shared_uid in shared:
            split_row = dict(row)
            split_row["shared_copy_affine_uids"] = [shared_uid]
            valid = True
            for side in ("left", "right"):
                copies = [
                    str(value)
                    for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                    if value is not None
                ]
                if not copies:
                    continue
                selected = [
                    copy_uid
                    for copy_uid in copies
                    if affine_subspace_contains_coord_mod_lattice(
                        shared_uid,
                        affine_constant_part(copy_uid),
                    )
                ]
                if not selected:
                    valid = False
                    break
                split_row[f"{side}_endpoint_copy_affine_uids"] = selected
                split_row[f"_display_{side}_coord"] = affine_constant_part(selected[0])
            if not valid:
                split_rows = []
                break
            identity = str(split_row.get("_display_branch_identity") or "")
            suffix = f"path_copy={shared_uid}".replace("|", "/")
            identity = f"{identity}|{suffix}" if identity else suffix
            split_row["_display_branch_identity"] = identity
            branch_key = (dbandrep_branch_incidence_key(split_row), identity)
            split_row["_display_branch_incidence_key"] = repr(branch_key)
            split_rows.append(split_row)
        out.extend(split_rows if split_rows else [row])
    return out


def split_line_endpoint_copy_branch_rows(
    rows: list[dict[str, Any]],
    metadata_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) != 1
            or row_is_same_maximal_copy_connection(row)
            or not row.get("_display_paper_direct_path_row")
            or not row.get("_display_endpoint_copy_branch_is_paper_distinct")
            or not row_has_nontrivial_branching(row)
        ):
            out.append(row)
            continue
        side_values = {
            side: [
                str(value)
                for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if value is not None
            ]
            for side in ("left", "right")
        }
        if max((len(values) for values in side_values.values()), default=0) <= 1:
            out.append(row)
            continue
        split_sides = [side for side, values in side_values.items() if len(values) > 1]

        def split_side_is_external_full_bz_boundary(side: str) -> bool:
            metadata = metadata_by_label.get(str(row.get(f"{side}_maximal", "")), {})
            return (
                isinstance(metadata, dict)
                and bool(metadata.get("full_bz_boundary"))
                and not metadata.get("boundary_source_labels", [])
            )

        if not all(split_side_is_external_full_bz_boundary(side) for side in split_sides):
            out.append(row)
            continue
        shared = [
            str(value)
            for value in row.get("shared_copy_affine_uids", []) or []
            if value is not None
        ]
        shared_indices = list(row.get("shared_copy_indices", []) or [])
        side_indices = {
            side: list(row.get(f"{side}_endpoint_copy_indices", []) or [])
            for side in ("left", "right")
        }
        incidence_count = max([len(shared), *(len(values) for values in side_values.values())])

        def indexed_value(values: list[str], indices: list[Any], pos: int) -> str | None:
            if len(values) == incidence_count and (not indices or len(indices) == incidence_count):
                return values[pos]
            if len(values) == 1:
                return values[0]
            return None

        incidence_entries: list[tuple[str | None, dict[str, str]]] = []
        for pos in range(incidence_count):
            shared_uid = indexed_value(shared, shared_indices, pos) if shared else None
            selected_by_side: dict[str, str] = {}
            for side, values in side_values.items():
                copy_uid = indexed_value(values, side_indices.get(side, []), pos)
                if not copy_uid:
                    selected_by_side = {}
                    break
                selected_by_side[side] = copy_uid
            if not selected_by_side:
                incidence_entries = []
                break
            incidence_entries.append((shared_uid, selected_by_side))
        if len(incidence_entries) <= 1:
            out.append(row)
            continue
        split_rows: list[dict[str, Any]] = []
        for shared_uid, selected_by_side in incidence_entries:
            split_row = dict(row)
            if shared_uid:
                split_row["shared_copy_affine_uids"] = [shared_uid]
            for side, copy_uid in selected_by_side.items():
                split_row[f"{side}_endpoint_copy_affine_uids"] = [copy_uid]
                split_row[f"_display_{side}_coord"] = affine_constant_part(copy_uid)
            identity = str(split_row.get("_display_branch_identity") or "")
            suffix = "endpoint_copy=" + repr(absolute_endpoint_copy_identity(split_row)).replace("|", "/")
            identity = f"{identity}|{suffix}" if identity else suffix
            split_row["_display_branch_identity"] = identity
            branch_key = (dbandrep_branch_incidence_key(split_row), identity)
            split_row["_display_branch_incidence_key"] = repr(branch_key)
            split_rows.append(split_row)
        out.extend(split_rows)
    return out


def split_representation_domain_line_incidence_rows(
    rows: list[dict[str, Any]],
    display_copy_labels: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) != 1
            or not row.get("_display_paper_direct_path_row")
            or row_is_same_maximal_copy_connection(row)
            or row_is_copy_distinguished_line_path(row)
            or row_has_nontrivial_branching(row)
            or row_restrictions_preserve_irrep_count(row)
        ):
            out.append(row)
            continue
        split_sides = [
            side
            for side in ("left", "right")
            if str(row.get(f"{side}_maximal", "")) in display_copy_labels
            and len(row.get(f"{side}_endpoint_copy_affine_uids", []) or []) > 1
        ]
        if not split_sides:
            out.append(row)
            continue
        shared = [
            str(value)
            for value in row.get("shared_copy_affine_uids", []) or []
            if value is not None
        ]
        side_values = {
            side: [
                str(value)
                for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if value is not None
            ]
            for side in ("left", "right")
        }
        side_indices = {
            side: list(row.get(f"{side}_endpoint_copy_indices", []) or [])
            for side in ("left", "right")
        }
        shared_indices = list(row.get("shared_copy_indices", []) or [])
        incidence_count = max(
            [len(shared) or 1, *(len(values) or 1 for values in side_values.values())]
        )

        def indexed_value(values: list[str], indices: list[Any], pos: int) -> str | None:
            if len(values) == incidence_count and (not indices or len(indices) == incidence_count):
                return values[pos]
            if len(values) == 1:
                return values[0]
            return None

        split_rows: list[dict[str, Any]] = []
        for pos in range(incidence_count):
            split_row = dict(row)
            shared_uid = indexed_value(shared, shared_indices, pos) if shared else None
            if shared_uid:
                split_row["shared_copy_affine_uids"] = [shared_uid]
            valid = True
            for side, values in side_values.items():
                copy_uid = indexed_value(values, side_indices.get(side, []), pos)
                if not copy_uid:
                    valid = False
                    break
                split_row[f"{side}_endpoint_copy_affine_uids"] = [copy_uid]
                if side in split_sides:
                    split_row[f"_display_{side}_coord"] = affine_constant_part(copy_uid)
            if not valid:
                split_rows = []
                break
            identity = str(split_row.get("_display_branch_identity") or "")
            suffix = "direct_incidence=" + repr(absolute_endpoint_copy_identity(split_row)).replace("|", "/")
            identity = f"{identity}|{suffix}" if identity else suffix
            split_row["_display_branch_identity"] = identity
            branch_key = (dbandrep_branch_incidence_key(split_row), identity)
            split_row["_display_branch_incidence_key"] = repr(branch_key)
            split_rows.append(split_row)
        out.extend(split_rows if len(split_rows) > 1 else [row])
    return out


def split_representation_domain_higher_dim_incidence_rows(
    rows: list[dict[str, Any]],
    display_copy_labels: set[str],
) -> list[dict[str, Any]]:
    if not display_copy_labels:
        return rows
    out: list[dict[str, Any]] = []
    for row in rows:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) <= 1
            or not row.get("_display_paper_direct_path_row")
            or not row.get("_display_high_symmetry_path")
        ):
            out.append(row)
            continue
        same_endpoint = row_is_same_maximal_copy_connection(row)
        left_label = str(row.get("left_maximal", ""))
        right_label = str(row.get("right_maximal", ""))
        if same_endpoint and left_label not in display_copy_labels:
            continue
        shared = [
            str(value)
            for value in row.get("shared_copy_affine_uids", []) or []
            if value is not None
        ] or [""]

        split_rows: list[dict[str, Any]] = []
        for shared_pos, shared_uid in enumerate(shared):
            side_options: dict[str, list[str]] = {}
            valid_shared = True
            for side, label in (("left", left_label), ("right", right_label)):
                copies = [
                    str(value)
                    for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                    if value is not None
                ]
                if label in display_copy_labels and copies:
                    side_options[side] = copies
                elif len(copies) == len(shared):
                    side_options[side] = [copies[shared_pos]]
                elif len(copies) == 1:
                    side_options[side] = [copies[0]]
                elif not copies:
                    side_options[side] = [""]
                else:
                    valid_shared = False
                    break
            if not valid_shared:
                split_rows = []
                break
            if same_endpoint:
                side_pairs = [
                    (
                        side_options["left"][0] if side_options["left"] else "",
                        side_options["right"][0] if side_options["right"] else "",
                    )
                ]
            else:
                side_pairs = [
                    (left_copy, right_copy)
                    for left_copy in side_options["left"]
                    for right_copy in side_options["right"]
                ]
            for left_copy, right_copy in side_pairs:
                split_row = dict(row)
                if shared_uid:
                    split_row["shared_copy_affine_uids"] = [shared_uid]
                if left_copy:
                    split_row["left_endpoint_copy_affine_uids"] = [left_copy]
                    if left_label in display_copy_labels:
                        split_row["_display_left_coord"] = affine_constant_part(left_copy)
                if right_copy:
                    split_row["right_endpoint_copy_affine_uids"] = [right_copy]
                    if right_label in display_copy_labels:
                        split_row["_display_right_coord"] = affine_constant_part(right_copy)
                identity = str(split_row.get("_display_branch_identity") or "")
                suffix = "direct_incidence=" + repr(absolute_endpoint_copy_identity(split_row)).replace("|", "/")
                identity = f"{identity}|{suffix}" if identity else suffix
                split_row["_display_branch_identity"] = identity
                branch_key = (dbandrep_branch_incidence_key(split_row), identity)
                split_row["_display_branch_incidence_key"] = repr(branch_key)
                split_rows.append(split_row)
        out.extend(split_rows if len(split_rows) > 1 else [row])
    return out


def display_row_for_relative_affine_identity(
    row: dict[str, Any],
    display_identity: object,
) -> dict[str, Any]:
    identity_parts = [
        part
        for part in str(display_identity or "").split("|")
        if part.startswith("relative_affine=")
    ]
    if (
        not identity_parts
        or not row_is_copy_distinguished_line_path(row)
        or int(row.get("path_dim") or -1) != 1
    ):
        return row
    target_identity = identity_parts[0]
    shared = [
        str(value)
        for value in row.get("shared_copy_affine_uids", []) or []
        if value is not None
    ]
    if len(shared) <= 1:
        return row
    for shared_uid in shared:
        candidate = dict(row)
        candidate["shared_copy_affine_uids"] = [shared_uid]
        valid = True
        for side in ("left", "right"):
            copies = [
                str(value)
                for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if value is not None
            ]
            if not copies:
                continue
            selected = [
                copy_uid
                for copy_uid in copies
                if affine_subspace_contains_coord(shared_uid, affine_constant_part(copy_uid))
            ]
            if not selected:
                valid = False
                break
            candidate[f"{side}_endpoint_copy_affine_uids"] = selected
            candidate[f"_display_{side}_coord"] = affine_constant_part(selected[0])
        if not valid:
            continue
        candidate_identity = (
            "relative_affine="
            + repr(affine_display_record_identity(candidate)).replace("|", "/")
        )
        if candidate_identity == target_identity:
            return candidate
    return row


def paired_self_connection_labels_by_path(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    self_labels_by_path: dict[str, set[str]] = {}
    for row in rows:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        if not row_is_same_maximal_copy_connection(row):
            continue
        if row_has_nontrivial_branching(row):
            continue
        path_label = str(row.get("path_label", ""))
        label = str(row.get("left_maximal", ""))
        if path_label and label:
            self_labels_by_path.setdefault(path_label, set()).add(label)
    suppressed: set[tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        if row_is_same_maximal_copy_connection(row):
            continue
        path_label = str(row.get("path_label", ""))
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        self_labels = self_labels_by_path.get(path_label, set())
        if left in self_labels and right in self_labels:
            suppressed.add((path_label, left))
            suppressed.add((path_label, right))
    return suppressed


def target_cell_branch_identity(row: dict[str, Any]) -> str:
    branches: set[str] = set()
    for side in ("left_realizations", "right_realizations"):
        realizations = row.get(side, [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if not isinstance(realization, dict):
                continue
            target_cell = str(realization.get("target_cell") or "")
            match = re.search(r"@([0-9]+)$", target_cell)
            if match:
                branches.add(match.group(1))
    return ",".join(sorted(branches))


def is_internal_derived_boundary_edge(
    row: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    path_label = str(row.get("path_label", ""))
    path_metadata = metadata_by_label.get(path_label, {})
    if not isinstance(path_metadata, dict):
        return False
    source_seed_labels = {
        str(value)
        for value in path_metadata.get("source_seed_base_labels", []) or []
    }
    boundary_source_labels = {
        str(value)
        for value in path_metadata.get("boundary_source_labels", []) or []
    }
    if (
        not source_seed_labels
        or not all("RDFACE" in value or "BZ" in value for value in source_seed_labels)
        or not boundary_source_labels
    ):
        return False

    def endpoint_boundary_sources(label: str) -> set[str]:
        endpoint_metadata = metadata_by_label.get(label, {})
        if not isinstance(endpoint_metadata, dict):
            return set()
        return {
            str(value)
            for value in endpoint_metadata.get("boundary_source_labels", []) or []
        }

    return (
        endpoint_boundary_sources(str(row.get("left_maximal", ""))) == boundary_source_labels
        and endpoint_boundary_sources(str(row.get("right_maximal", ""))) == boundary_source_labels
    )


def paper_record_family_identity(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("left_maximal", "")),
        str(row.get("path_label", "")),
        str(row.get("right_maximal", "")),
        tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or []),
        bool(row.get("monodromy_constraint_required", False)),
    )


def independent_member_family_identity_by_record(branch: dict[str, Any]) -> dict[tuple[Any, ...], tuple[Any, ...]]:
    out: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for list_name in ("paper_independent_path_rows", "paper_independent_connection_rows"):
        rows = branch.get(list_name, [])
        if not isinstance(rows, list):
            continue
        for row_index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            family_identity = (list_name, row_index, paper_record_family_identity(row))
            out[paper_record_family_identity(row)] = family_identity
            family_members = row.get("family_member_records")
            if not isinstance(family_members, list) or not family_members:
                family_members = [row]
            for member in family_members:
                if isinstance(member, dict):
                    out[paper_record_family_identity(member)] = family_identity
    return out


def independent_family_fixed_shared_copy_by_record(branch: dict[str, Any]) -> dict[tuple[Any, ...], bool]:
    out: dict[tuple[Any, ...], bool] = {}
    for list_name in ("paper_independent_path_rows", "paper_independent_connection_rows"):
        rows = branch.get(list_name, [])
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            family_members = row.get("family_member_records")
            if not isinstance(family_members, list) or len(family_members) <= 1:
                continue
            shared_keys = {
                tuple(str(value) for value in member.get("shared_copy_affine_uids", []) or [])
                for member in family_members
                if isinstance(member, dict)
            }
            fixed_shared_copy = len(shared_keys) == 1
            for member in family_members:
                if isinstance(member, dict):
                    out[paper_record_family_identity(member)] = fixed_shared_copy
            out[paper_record_family_identity(row)] = fixed_shared_copy
    return out


def independent_family_restriction_sector_by_record(branch: dict[str, Any]) -> dict[tuple[Any, ...], int]:
    out: dict[tuple[Any, ...], int] = {}
    for list_name in ("paper_independent_path_rows", "paper_independent_connection_rows"):
        rows = branch.get(list_name, [])
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if int(row.get("path_dim") or -1) != 1:
                continue
            family_members = row.get("family_member_records")
            if not isinstance(family_members, list) or len(family_members) <= 1:
                continue
            member_sectors: list[tuple[tuple[Any, ...], tuple[Any, ...]]] = []
            for member in family_members:
                if not isinstance(member, dict):
                    continue
                try:
                    realized = exact_realization_row_for_paper_record(branch, member)
                except Exception:
                    continue
                member_sectors.append(
                    (
                        paper_record_family_identity(member),
                        display_restriction_key(realized),
                    )
                )
            sectors = sorted({sector for _record_identity, sector in member_sectors}, key=repr)
            if len(sectors) <= 1:
                continue
            sector_index = {sector: index for index, sector in enumerate(sectors, start=1)}
            for record_identity, sector in member_sectors:
                out[record_identity] = sector_index[sector]
    return out


def display_carrier_mode(row: dict[str, Any]) -> str:
    target_manifolds: list[str] = []
    for side in ("left_realizations", "right_realizations"):
        realizations = row.get(side, [])
        if not isinstance(realizations, list):
            continue
        for realization in realizations:
            if isinstance(realization, dict):
                target_manifolds.append(str(realization.get("target_manifold", "")))
    if any("shared-copy-family" in value for value in target_manifolds):
        return "shared-copy-family"
    if any("|copy=" in value for value in target_manifolds):
        return "copy"
    return ""


def display_branch_identity_for_row(
    row: dict[str, Any],
    reciprocal_endpoint_labels: set[str],
    multi_source_reciprocal_endpoint_labels: set[str],
    wigner_face_endpoint_labels: set[str],
    copy_distinguished_endpoint_labels: set[str],
    independent_family_by_record: dict[tuple[Any, ...], tuple[Any, ...]],
) -> str:
    has_copy_distinguished_endpoint = (
        str(row.get("left_maximal", "")) in copy_distinguished_endpoint_labels
        or str(row.get("right_maximal", "")) in copy_distinguished_endpoint_labels
    )
    needs_branch_identity = (
        str(row.get("left_maximal", "")) in multi_source_reciprocal_endpoint_labels
        or str(row.get("right_maximal", "")) in multi_source_reciprocal_endpoint_labels
    )
    if (
        str(row.get("left_maximal", "")) not in reciprocal_endpoint_labels
        and str(row.get("right_maximal", "")) not in reciprocal_endpoint_labels
        and not has_copy_distinguished_endpoint
    ):
        return ""
    family_identity = independent_family_by_record.get(paper_record_family_identity(row))
    if family_identity is not None:
        if (
            str(row.get("left_maximal", "")) in wigner_face_endpoint_labels
            or str(row.get("right_maximal", "")) in wigner_face_endpoint_labels
        ):
            identity = repr(paper_record_family_identity(row)).replace("|", "/")
        else:
            identity = repr(family_identity).replace("|", "/")
    else:
        identity = display_carrier_mode(row)
    if needs_branch_identity:
        target_branch = target_cell_branch_identity(row)
        if target_branch:
            identity = f"{identity}|target_branch={target_branch.replace('|', '/')}"
    if (
        has_copy_distinguished_endpoint
        and int(row.get("path_dim") or -1) == 1
    ):
        endpoint_copy = (
            tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
            tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        )
        if endpoint_copy[0] or endpoint_copy[1]:
            identity = f"{identity}|" if identity else ""
            identity += f"endpoint_copy={endpoint_copy!r}".replace("|", "/")
    return identity


def branch_maximal_labels(branch: dict[str, Any]) -> set[str]:
    return {
        str(value)
        for value in branch.get("paper_maximal_manifolds", [])
        if value is not None
    }


def branch_graph_endpoint_labels(branch: dict[str, Any]) -> set[str]:
    labels = {
        str(value)
        for value in branch.get("paper_graph_endpoint_manifolds", [])
        if value is not None
    }
    if labels:
        return labels
    variables = branch.get("paper_graph_endpoint_variables", [])
    if isinstance(variables, list):
        for variable in variables:
            if not isinstance(variable, dict):
                continue
            label = variable.get("paper_manifold") or variable.get("manifold")
            if label is not None:
                labels.add(str(label))
    return labels or branch_maximal_labels(branch)


def equivalent_source_bases_for_label(
    metadata_by_label: dict[str, dict[str, Any]],
    label: str,
) -> set[str]:
    out = {label}
    metadata = metadata_by_label.get(label, {})
    if not isinstance(metadata, dict):
        return out
    for cell_label in metadata.get("equivalent_cells", []) or []:
        base = base_cell_label(cell_label)
        if base:
            out.add(base)
    return out


def paper_minimal_graph_maximal_lookup(audit_bs: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(audit_bs, dict):
        return {}
    layer = audit_bs.get("manifold_layer", {})
    if not isinstance(layer, dict):
        return {}
    graph = layer.get("paper_minimal_graph", {})
    if not isinstance(graph, dict):
        return {}
    lookup: dict[str, dict[str, Any]] = {}
    for manifold in graph.get("maximal_manifolds", []) or []:
        if not isinstance(manifold, dict):
            continue
        label = str(manifold.get("label", ""))
        if label and label not in lookup:
            lookup[label] = manifold
    return lookup


def dsitesym_projection_auxiliary_key(
    label: str,
    metadata_by_label: dict[str, dict[str, Any]],
    paper_graph_by_label: dict[str, dict[str, Any]],
) -> tuple[Any, ...] | None:
    metadata = metadata_by_label.get(label, {})
    point_kinds = tuple(sorted(str(value) for value in metadata.get("boundary_point_kinds", []) or []))
    if not point_kinds:
        return None
    source_labels = tuple(sorted(str(value) for value in metadata.get("boundary_source_labels", []) or []))
    maximal_line_sources = tuple(
        sorted(str(value) for value in metadata.get("maximal_line_boundary_seed_labels", []) or [])
    )
    if len(source_labels) != 1 or maximal_line_sources:
        return None
    paper_graph = paper_graph_by_label.get(label, {})
    return (
        point_kinds,
        str(paper_graph.get("kind", "")),
        int(paper_graph.get("dim", 0) or 0),
        tuple(str(value) for value in paper_graph.get("little_cogroup_ops", []) or []),
    )


def branch_dsitesym_endpoint_labels(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
    audit_bs: dict[str, Any] | None = None,
) -> set[str]:
    labels = branch_dbandrep_endpoint_labels(branch, metadata_by_label)
    display_labels = {
        str(value)
        for value in branch.get("paper_display_endpoint_manifolds", []) or []
        if value is not None
    }
    auxiliary_labels = {
        str(value)
        for value in branch.get("paper_projection_auxiliary_manifolds", []) or []
        if value is not None
    }
    extra_auxiliary_labels = set(labels) & auxiliary_labels - display_labels
    if not extra_auxiliary_labels:
        return labels

    paper_graph_by_label = paper_minimal_graph_maximal_lookup(audit_bs)
    auxiliary_by_key: dict[tuple[Any, ...], list[str]] = {}
    ungrouped_labels: set[str] = set()
    for label in sorted(extra_auxiliary_labels, key=k_label_sort_key):
        key = dsitesym_projection_auxiliary_key(label, metadata_by_label, paper_graph_by_label)
        if key is None:
            ungrouped_labels.add(label)
            continue
        auxiliary_by_key.setdefault(key, []).append(label)
    collapsed_labels = set(labels) - extra_auxiliary_labels | ungrouped_labels
    for representatives in auxiliary_by_key.values():
        if representatives:
            collapsed_labels.add(sorted(representatives, key=k_label_sort_key)[0])
    return collapsed_labels or labels


def branch_dbandrep_endpoint_labels(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]] | None = None,
) -> set[str]:
    display_labels = {
        str(value)
        for value in branch.get("paper_display_endpoint_manifolds", [])
        if value is not None
    }
    graph_labels = branch_graph_endpoint_labels(branch)
    if not display_labels:
        display_labels = set(graph_labels)
    auxiliary_labels = {
        str(value)
        for value in branch.get("paper_projection_auxiliary_manifolds", [])
        if value is not None
    }
    projected_display_labels = display_labels - auxiliary_labels
    if (
        projected_display_labels
        and branch_nontrivial_direct_carrier_labels(branch, projected_display_labels)
        == branch_nontrivial_direct_carrier_labels(branch, display_labels)
    ):
        labels = set(projected_display_labels)
    else:
        labels = set(display_labels)

    if metadata_by_label is None:
        metadata_by_label = branch_manifold_metadata(branch)
    graph_carriers = branch_nontrivial_direct_carrier_labels(branch, graph_labels)
    label_carriers = branch_nontrivial_direct_carrier_labels(branch, labels)
    graph_extra = set(graph_labels) - labels
    if (
        label_carriers < graph_carriers
        and graph_extra
        and all(display_endpoint_liftable_boundary(metadata_by_label, label) for label in graph_extra)
    ):
        return set(graph_labels)
    wigner_line_boundary_labels = {
        label
        for label in labels
        if "wigner_seitz_face"
        in {
            str(value)
            for value in metadata_by_label.get(label, {}).get("boundary_point_kinds", []) or []
        }
        and len(metadata_by_label.get(label, {}).get("boundary_source_labels", []) or []) == 1
        and bool(metadata_by_label.get(label, {}).get("maximal_line_boundary_seed_labels", []) or [])
    }
    if wigner_line_boundary_labels:
        collapsed_labels = labels - wigner_line_boundary_labels
        if (
            collapsed_labels
            and branch_nontrivial_direct_carrier_labels(branch, collapsed_labels)
            == branch_nontrivial_direct_carrier_labels(branch, labels)
        ):
            labels = collapsed_labels
    return labels or graph_labels


def branch_nontrivial_direct_carrier_labels(branch: dict[str, Any], endpoint_labels: set[str]) -> set[str]:
    labels: set[str] = set()
    for row in branch.get("paper_direct_path_rows", []) or []:
        if not isinstance(row, dict):
            continue
        if not row_uses_maximal_endpoints(row, endpoint_labels):
            continue
        try:
            realized = exact_realization_row_for_paper_record(branch, row)
        except Exception:
            continue
        if row_has_nontrivial_branching(realized):
            labels.add(str(row.get("path_label", "")))
    labels.discard("")
    return labels


def display_endpoint_liftable_boundary(
    metadata_by_label: dict[str, dict[str, Any]],
    label: str,
) -> bool:
    metadata = metadata_by_label.get(label, {})
    if not isinstance(metadata, dict):
        return False
    point_kinds = {
        str(value)
        for value in metadata.get("boundary_point_kinds", []) or []
    }
    source_count = len(metadata.get("boundary_source_labels", []) or [])
    if "wigner_seitz_face" in point_kinds:
        return source_count == 1
    if "reciprocal_period" in point_kinds:
        return source_count <= 2
    return False


def branch_splits_independent_display_families(
    branch: dict[str, Any],
    endpoint_labels: set[str],
    metadata_by_label: dict[str, dict[str, Any]],
) -> bool:
    auxiliary_labels = {
        str(value)
        for value in branch.get("paper_projection_auxiliary_manifolds", [])
        if value is not None
    }
    if not auxiliary_labels or endpoint_labels & auxiliary_labels:
        return False
    for label in auxiliary_labels:
        point_kinds = {
            str(value)
            for value in metadata_by_label.get(label, {}).get("boundary_point_kinds", []) or []
        }
        if "reciprocal_period" in point_kinds:
            return False
    graph_labels = branch_graph_endpoint_labels(branch)
    return branch_nontrivial_direct_carrier_labels(branch, endpoint_labels) == branch_nontrivial_direct_carrier_labels(
        branch,
        graph_labels,
    )


def display_auxiliary_star_line_rows(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    auxiliary_labels = {
        str(value)
        for value in branch.get("paper_projection_auxiliary_manifolds", [])
        if value is not None
    }
    if not auxiliary_labels:
        return []
    display_auxiliary_labels: set[str] = set()
    all_auxiliaries_are_single_source_wigner = True
    graph_endpoint_irrep_count: dict[str, int] = {}
    for variable in branch.get("paper_graph_endpoint_variables", []) or []:
        if not isinstance(variable, dict):
            continue
        variable_label = str(variable.get("paper_manifold") or variable.get("manifold") or "")
        if variable_label:
            graph_endpoint_irrep_count[variable_label] = graph_endpoint_irrep_count.get(variable_label, 0) + 1
    for label in auxiliary_labels:
        metadata = metadata_by_label.get(label, {})
        if not isinstance(metadata, dict):
            all_auxiliaries_are_single_source_wigner = False
            continue
        point_kinds = {
            str(value)
            for value in metadata.get("boundary_point_kinds", []) or []
        }
        source_count = len(metadata.get("boundary_source_labels", []) or [])
        if point_kinds == {"wigner_seitz_face"} and source_count == 1:
            display_auxiliary_labels.add(label)
        else:
            all_auxiliaries_are_single_source_wigner = False
    if not all_auxiliaries_are_single_source_wigner:
        return []
    auxiliary_irrep_counts = {
        graph_endpoint_irrep_count.get(label, 0)
        for label in display_auxiliary_labels
    }
    if len(auxiliary_irrep_counts) != 1 or 0 in auxiliary_irrep_counts:
        return []
    if not display_auxiliary_labels:
        return []
    rows: list[dict[str, Any]] = []
    for row in branch.get("dbandrep_display_rows", []) or []:
        if not isinstance(row, dict):
            continue
        label = str(row.get("left_maximal", ""))
        if (
            int(row.get("path_dim") or -1) != 1
            or label != str(row.get("right_maximal", ""))
            or label not in display_auxiliary_labels
            or not row.get("left_realizations")
            or not row.get("right_realizations")
        ):
            continue
        if path_is_non_high_symmetry_boundary_component(row, metadata_by_label):
            continue
        rows.append(row)
    return rows


def projection_auxiliary_line_orbit_rows(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    auxiliary_labels = {
        str(value)
        for value in branch.get("paper_projection_auxiliary_manifolds", []) or []
        if value is not None
    }
    if not auxiliary_labels or branch.get("dbandrep_monodromy_rows"):
        return []
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in branch.get("dbandrep_display_rows", []) or []:
        if not isinstance(row, dict):
            continue
        if int(row.get("path_dim") or -1) != 1:
            continue
        if path_is_non_high_symmetry_boundary_component(row, metadata_by_label):
            continue
        left_label = str(row.get("left_maximal", ""))
        right_label = str(row.get("right_maximal", ""))
        if ((left_label in auxiliary_labels) + (right_label in auxiliary_labels)) != 1:
            continue
        key = (
            left_label,
            str(row.get("path_label", "")),
            right_label,
            repr(row.get("compatibility_relation_family_key")),
        )
        grouped[key] = dict(row) if key not in grouped else merge_dbandrep_row(grouped[key], row)
    rows: list[dict[str, Any]] = []
    for row in grouped.values():
        if not row_has_multi_source_irrep_family(row):
            continue
        display_row = dict(row)
        display_row["_display_projection_auxiliary_line_orbit"] = True
        display_row["_display_branch_identity"] = "projection_auxiliary_line_orbit"
        display_row["_display_branch_incidence_key"] = repr(
            (
                "projection_auxiliary_line_orbit",
                display_row.get("left_maximal"),
                display_row.get("path_label"),
                display_row.get("right_maximal"),
            )
        )
        rows.append(display_row)
    return sorted(rows, key=display_row_sort_key)


def row_uses_maximal_endpoints(row: dict[str, Any], maximal_labels: set[str]) -> bool:
    if not maximal_labels:
        return True
    return (
        str(row.get("left_maximal", "")) in maximal_labels
        and str(row.get("right_maximal", "")) in maximal_labels
    )


def row_is_same_maximal_copy_connection(row: dict[str, Any]) -> bool:
    return (
        str(row.get("left_maximal", "")) == str(row.get("right_maximal", ""))
        and tuple(row.get("left_endpoint_copy_affine_uids", []) or ())
        != tuple(row.get("right_endpoint_copy_affine_uids", []) or ())
    )


def normalized_torus_coord(coord: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    return tuple(value - math.floor(value) for value in coord)


def row_is_same_torus_endpoint_copy_connection(row: dict[str, Any]) -> bool:
    if not row_is_same_maximal_copy_connection(row):
        return False
    try:
        left_coords = {
            normalized_torus_coord(affine_constant_vector(uid))
            for uid in row.get("left_endpoint_copy_affine_uids", []) or []
        }
        right_coords = {
            normalized_torus_coord(affine_constant_vector(uid))
            for uid in row.get("right_endpoint_copy_affine_uids", []) or []
        }
    except Exception:
        return False
    return bool(left_coords) and left_coords == right_coords


def compatibility_rows_branch(branch: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(branch, dict):
        return {}
    rows = branch.get("dbandrep_compatibility_rows")
    if not isinstance(rows, list):
        return dict(branch)
    out = dict(branch)
    out["dbandrep_display_rows"] = rows
    return out


def same_maximal_copy_connection_path_labels(rows: list[dict[str, Any]]) -> set[str]:
    return {
        str(row.get("path_label", ""))
        for row in rows
        if isinstance(row, dict)
        and row.get("path_label") is not None
        and row_is_same_maximal_copy_connection(row)
    }


def apply_endpoint_copy_display_labels(
    row: dict[str, Any],
    split_labels: set[str],
) -> dict[str, Any] | None:
    normalized = dict(row)
    for side, maximal_key in (("left", "left_maximal"), ("right", "right_maximal")):
        paper_label = str(normalized.get(maximal_key, ""))
        if paper_label not in split_labels:
            continue
        source_label = unique_source_cell_base(normalized, side)
        if not source_label:
            return None
        normalized[f"{side}_display_label"] = source_label
    collapse_unsplit_endpoint_realizations(normalized, "left", split_labels)
    collapse_unsplit_endpoint_realizations(normalized, "right", split_labels)
    return normalized


def prepared_dbandrep_rows_for_branch(
    branch: dict[str, Any],
    audit_bs: dict[str, Any] | None = None,
    display_monodromy_endpoint_copies: bool | None = None,
    dbandrep_skeleton_branch: bool = True,
) -> list[dict[str, Any]]:
    audit_bs = audit_bs or {}
    if display_monodromy_endpoint_copies is None:
        display_monodromy_endpoint_copies = bool(
            branch.get("dbandrep_monodromy_rows")
        ) and dbandrep_skeleton_branch
    split_labels = copy_display_split_labels(branch, audit_bs)
    metadata_by_label = branch_manifold_metadata(branch, audit_bs)
    maximal_labels = branch_dbandrep_endpoint_labels(branch, metadata_by_label)
    reciprocal_endpoint_labels = reciprocal_period_endpoint_labels(metadata_by_label)
    multi_source_reciprocal_endpoint_labels = multi_source_reciprocal_period_endpoint_labels(metadata_by_label)
    wigner_face_endpoint_labels = wigner_seitz_face_endpoint_labels(metadata_by_label)
    has_representation_domain_source_labels = any(
        isinstance(metadata, dict) and bool(metadata.get("boundary_source_labels"))
        for metadata in metadata_by_label.values()
    )
    projection_quotient_active = branch_has_nontrivial_projection_quotient(branch)
    higher_dim_copy_split_endpoint_labels = (
        {
            str(label)
            for label, metadata in metadata_by_label.items()
            if isinstance(metadata, dict)
            and bool(metadata.get("full_bz_boundary"))
            and len(metadata.get("equivalent_cells", []) or []) > 1
            and boundary_kinds_allow_higher_dim_copy_split(
                boundary_point_kind_set(metadata_by_label, str(label)),
                projection_quotient_active,
            )
        }
        if (has_representation_domain_source_labels or projection_quotient_active)
        else set()
    )
    true_maximal_labels = branch_maximal_labels(branch)
    copy_distinguished_reciprocal_endpoint_labels = true_maximal_rdf_reciprocal_endpoint_labels(
        metadata_by_label,
        true_maximal_labels,
    )
    copy_distinguished_reciprocal_endpoint_labels |= reciprocal_period_copy_endpoint_labels(
        metadata_by_label
    )
    multi_cell_endpoint_copy_labels = multi_cell_endpoint_labels(metadata_by_label)
    projection_endpoint_labels = reciprocal_endpoint_labels | wigner_face_endpoint_labels
    has_reciprocal_projection_auxiliary = branch_has_reciprocal_projection_auxiliary(
        branch,
        metadata_by_label,
    )
    independent_family_by_record = independent_member_family_identity_by_record(branch)
    independent_family_fixed_shared_copy = independent_family_fixed_shared_copy_by_record(branch)
    independent_family_restriction_sector = independent_family_restriction_sector_by_record(branch)
    split_independent_display_families = branch_splits_independent_display_families(
        branch,
        maximal_labels,
        metadata_by_label,
    )
    copy_equivalent_sources = copy_equivalent_source_labels_by_paper(branch)
    copy_distinguished_sources = copy_distinguished_source_labels_by_paper(branch)
    higher_dim_edge_directions = higher_dim_edge_directions_by_endpoints(branch)
    higher_dim_self_connection_labels, line_self_connection_paths = independent_self_connection_data(branch)
    multicarrier_same_copy_line_paths = displayed_multicarrier_same_copy_line_paths(branch)
    rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    source_rows = d_bandrep_main_source_rows(branch, maximal_labels, split_labels, metadata_by_label)

    higher_dim_relation_copy_split_records: set[tuple[Any, ...]] = set()
    higher_dim_direct_rows_by_base: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for source_row in source_rows:
        if (
            not isinstance(source_row, dict)
            or int(source_row.get("path_dim") or -1) <= 1
            or not source_row.get("_display_paper_direct_path_row")
            or row_is_same_maximal_copy_connection(source_row)
        ):
            continue
        base = (
            str(source_row.get("left_maximal", "")),
            str(source_row.get("path_label", "")),
            str(source_row.get("right_maximal", "")),
        )
        higher_dim_direct_rows_by_base.setdefault(base, []).append(source_row)
    for base_rows in higher_dim_direct_rows_by_base.values():
        if len(base_rows) <= 1:
            continue
        if len({display_restriction_key(source_row) for source_row in base_rows}) <= 1:
            continue
        for source_row in base_rows:
            if (
                side_restriction_separates_path_irreps(source_row, "left")
                and side_restriction_separates_path_irreps(source_row, "right")
            ):
                higher_dim_relation_copy_split_records.add(
                    paper_record_family_identity(source_row)
                )

    direct_line_rows_by_base: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for source_row in source_rows:
        if (
            not isinstance(source_row, dict)
            or int(source_row.get("path_dim") or -1) <= 0
            or not source_row.get("_display_paper_direct_path_row")
            or row_is_same_maximal_copy_connection(source_row)
        ):
            continue
        base = (
            str(source_row.get("path_label", "")),
            int(source_row.get("path_dim") or -1),
        )
        direct_line_rows_by_base.setdefault(base, []).append(source_row)
    direct_line_orbit_identity_by_record = (
        direct_line_copy_orbit_identities(
            direct_line_rows_by_base,
            parse_point_group_rotations(branch),
            metadata_by_label,
            preserve_antiunitary_monodromy_deck_incidences=(
                branch_has_antiunitary_symmetry(branch)
                and bool(branch.get("dbandrep_monodromy_rows"))
            ),
        )
        if dbandrep_skeleton_branch
        else {}
    )
    direct_line_orbit_split_bases = {base for base, _record in direct_line_orbit_identity_by_record}

    def nonperiod_line_row(row: dict[str, Any]) -> bool:
        return (
            int(row.get("path_dim") or -1) == 1
            and not row.get("monodromy_constraint_required")
        )

    display_distinct_endpoint_copy_labels: set[str] = set()
    for source_row in source_rows:
        if (
            isinstance(source_row, dict)
            and nonperiod_line_row(source_row)
            and row_is_same_maximal_copy_connection(source_row)
            and (
                row_restrictions_preserve_irrep_count(source_row)
                or source_row.get("_display_same_copy_independent_edge")
            )
        ):
            label = str(source_row.get("left_maximal", ""))
            if label:
                display_distinct_endpoint_copy_labels.add(label)
    changed = True
    while changed:
        changed = False
        for source_row in source_rows:
            if (
                not isinstance(source_row, dict)
                or not nonperiod_line_row(source_row)
                or row_is_same_maximal_copy_connection(source_row)
            ):
                continue
            left = str(source_row.get("left_maximal", ""))
            right = str(source_row.get("right_maximal", ""))
            if left in display_distinct_endpoint_copy_labels and right and right not in display_distinct_endpoint_copy_labels:
                display_distinct_endpoint_copy_labels.add(right)
                changed = True
            if right in display_distinct_endpoint_copy_labels and left and left not in display_distinct_endpoint_copy_labels:
                display_distinct_endpoint_copy_labels.add(left)
                changed = True

    higher_dim_transport_split_endpoint_labels = {
        str(source_row.get("left_maximal", ""))
        for source_row in source_rows
        if isinstance(source_row, dict)
        and int(source_row.get("path_dim") or -1) > 1
        and row_is_same_maximal_copy_connection(source_row)
        and row_has_nontrivial_restriction_transport(source_row)
    }
    higher_dim_transport_split_endpoint_labels.update(
        str(source_row.get("right_maximal", ""))
        for source_row in source_rows
        if isinstance(source_row, dict)
        and int(source_row.get("path_dim") or -1) > 1
        and row_is_same_maximal_copy_connection(source_row)
        and row_has_nontrivial_restriction_transport(source_row)
    )
    higher_dim_endpoint_display_split_labels = set(higher_dim_transport_split_endpoint_labels)
    suppressed_self_connections = paired_self_connection_labels_by_path(source_rows)
    same_copy_connection_paths = same_maximal_copy_connection_path_labels(source_rows)
    same_copy_line_directions_by_label: dict[str, set[tuple[str, ...]]] = {}
    for source_row in source_rows:
        if (
            isinstance(source_row, dict)
            and int(source_row.get("path_dim") or -1) == 1
            and row_is_same_maximal_copy_connection(source_row)
        ):
            label = str(source_row.get("left_maximal", ""))
            if label:
                same_copy_line_directions_by_label.setdefault(label, set()).add(
                    tuple(str(value) for value in source_row.get("shared_copy_affine_uids", []) or [])
                )
    full_bz_copy_endpoint_labels = full_bz_boundary_copy_endpoint_labels(metadata_by_label)
    line_active_same_copy_labels = {
        label
        for label, directions in same_copy_line_directions_by_label.items()
        if len(directions) > 1 and label in full_bz_copy_endpoint_labels
    }
    projected_irrep_counts = projected_irrep_counts_by_manifold(branch)
    representation_domain_copy_labels = (
        set()
        if display_monodromy_endpoint_copies
        else representation_domain_endpoint_copy_labels(
            branch,
            metadata_by_label,
        )
    )
    nonperiod_same_copy_line_pairs = nonperiod_same_copy_line_connection_pairs(branch)
    nonperiod_same_copy_line_labels = {
        label for label, _left, _right in nonperiod_same_copy_line_pairs
    }

    def representation_domain_same_copy_incidence(row: dict[str, Any]) -> bool:
        endpoint = str(row.get("left_maximal", ""))
        return bool(
            endpoint
            and endpoint == str(row.get("right_maximal", ""))
            and endpoint in representation_domain_copy_labels
            and int(row.get("path_dim") or -1) > 0
            and row_is_same_maximal_copy_connection(row)
            and row_connects_distinct_source_endpoint_representatives(row)
        )

    def direct_line_copy_split_has_display_sector(row: dict[str, Any]) -> bool:
        for endpoint_key in ("left_maximal", "right_maximal"):
            endpoint = str(row.get(endpoint_key, ""))
            if projected_irrep_counts.get(endpoint, 0) > 1:
                return True
            if boundary_point_kind_set(metadata_by_label, endpoint):
                return True
            if endpoint and not boundary_source_roots(metadata_by_label, endpoint):
                return True
        return False

    def path_same_copy_connection_candidate(row: dict[str, Any]) -> bool:
        endpoint = str(row.get("left_maximal", ""))
        if not endpoint or endpoint != str(row.get("right_maximal", "")):
            return False
        metadata = metadata_by_label.get(endpoint, {})
        if not isinstance(metadata, dict):
            return False
        if boundary_point_kind_set(metadata_by_label, endpoint):
            return False
        path_dim = int(row.get("path_dim") or -1)
        if path_dim == 1:
            return (
                endpoint in display_distinct_endpoint_copy_labels
                and
                projected_irrep_counts.get(endpoint, 0) > 1
                and row_restrictions_preserve_irrep_count(row)
                and not metadata.get("boundary_source_labels", [])
            )
        if path_dim > 1:
            return (
                endpoint in display_distinct_endpoint_copy_labels
                and
                len(metadata.get("equivalent_cells", []) or []) > 1
                and unordered_endpoint_copy_pair_key(
                    endpoint,
                    row.get("left_endpoint_copy_affine_uids", []),
                    row.get("right_endpoint_copy_affine_uids", []),
                )
                in nonperiod_same_copy_line_pairs
            )
        return False

    def path_preserves_same_copy_connection(row: dict[str, Any]) -> bool:
        if not path_same_copy_connection_candidate(row):
            return False
        if int(row.get("path_dim") or -1) > 1:
            return row_connects_distinct_source_endpoint_representatives(row)
        return True

    def display_identity_is_independent_path_family(identity: object) -> bool:
        text = str(identity or "")
        return "paper_independent_path_rows" in text or text.startswith("independent_family=")

    def direct_line_copy_split_is_independent_representative_only(
        row: dict[str, Any],
        identity: object,
    ) -> bool:
        if not display_identity_is_independent_path_family(identity):
            return False
        return not any(
            boundary_point_kind_set(metadata_by_label, str(row.get(endpoint_key, "")))
            for endpoint_key in ("left_maximal", "right_maximal")
        )

    has_higher_dim_independent_path_rows = branch_has_higher_dim_independent_path_rows(branch)
    higher_dim_independent_path_labels = {
        str(row.get("path_label", ""))
        for row in branch.get("paper_independent_path_rows", []) or []
        if isinstance(row, dict) and int(row.get("path_dim") or -1) > 1
    }
    higher_dim_direct_path_labels_by_endpoint_pair: dict[tuple[str, str], set[str]] = {}
    higher_dim_direct_path_labels: set[str] = set()
    for row in branch.get("paper_direct_path_rows", []) or []:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        path_label = str(row.get("path_label", ""))
        if not left or not right or not path_label:
            continue
        higher_dim_direct_path_labels.add(path_label)
        endpoint_pair = tuple(sorted((left, right)))
        higher_dim_direct_path_labels_by_endpoint_pair.setdefault(endpoint_pair, set()).add(path_label)
    higher_dim_independent_connection_path_labels = {
        str(row.get("path_label", ""))
        for row in branch.get("paper_independent_connection_rows", []) or []
        if isinstance(row, dict) and int(row.get("path_dim") or -1) > 1
    }
    boundary_source_higher_dim_copy_split_enabled = (
        len(higher_dim_direct_path_labels) == 2
        and higher_dim_independent_connection_path_labels == higher_dim_direct_path_labels
    )
    higher_dim_endpoint_pairs_with_exact_boundary_line: set[tuple[tuple[str, str], str]] = set()
    for row in branch.get("paper_direct_path_rows", []) or []:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            continue
        left = str(row.get("left_maximal", ""))
        right = str(row.get("right_maximal", ""))
        path_label = str(row.get("path_label", ""))
        if not left or not right or not path_label:
            continue
        endpoint_pair = tuple(sorted((left, right)))
        if not boundary_line_is_exact_source_direct_path(
            row,
            metadata_by_label,
            branch_has_monodromy_rows=bool(branch.get("dbandrep_monodromy_rows")),
        ):
            continue
        line_metadata = metadata_by_label.get(path_label, {})
        if not isinstance(line_metadata, dict):
            continue
        for carrier_label in line_metadata.get("boundary_source_manifold_labels", []) or []:
            carrier = str(carrier_label)
            if carrier:
                higher_dim_endpoint_pairs_with_exact_boundary_line.add(
                    (endpoint_pair, carrier)
                )
    boundary_source_higher_dim_independent_copy_records: set[tuple[Any, ...]] = set()
    boundary_source_higher_dim_multishared_records: set[tuple[Any, ...]] = set()

    def higher_dim_boundary_endpoint_copy_record(row: dict[str, Any]) -> bool:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) <= 1:
            return False
        path_label = str(row.get("path_label", ""))
        path_metadata = metadata_by_label.get(path_label, {})
        if (
            not isinstance(path_metadata, dict)
            or len(path_metadata.get("equivalent_cells", []) or []) <= 1
        ):
            return False
        for endpoint_key in ("left_maximal", "right_maximal"):
            endpoint_metadata = metadata_by_label.get(str(row.get(endpoint_key, "")), {})
            if (
                not isinstance(endpoint_metadata, dict)
                or not endpoint_metadata.get("boundary_source_labels")
            ):
                return False
        return True

    for row in branch.get("paper_independent_path_rows", []) or []:
        if not boundary_source_higher_dim_copy_split_enabled or not higher_dim_boundary_endpoint_copy_record(row):
            continue
        family_members = [
            member
            for member in row.get("family_member_records", []) or []
            if isinstance(member, dict)
        ]
        if len(family_members) <= 1:
            continue
        for member in family_members:
            boundary_source_higher_dim_independent_copy_records.add(
                paper_record_family_identity(member)
            )
    for row in branch.get("paper_direct_path_rows", []) or []:
        if not boundary_source_higher_dim_copy_split_enabled or not higher_dim_boundary_endpoint_copy_record(row):
            continue
        shared_copy_count = len(
            {
                str(value)
                for value in row.get("shared_copy_affine_uids", []) or []
                if value is not None
            }
        )
        if shared_copy_count <= 1:
            continue
        endpoint_pair = tuple(
            sorted(
                (
                    str(row.get("left_maximal", "")),
                    str(row.get("right_maximal", "")),
                )
            )
        )
        if (
            endpoint_pair,
            str(row.get("path_label", "")),
        ) in higher_dim_endpoint_pairs_with_exact_boundary_line:
            continue
        boundary_source_higher_dim_multishared_records.add(
            paper_record_family_identity(row)
        )
    k_constants = k_manifold_constant_vectors(branch)
    for row_index, row in enumerate(source_rows):
        if not isinstance(row, dict):
            continue
        if (
            set(maximal_labels) < true_maximal_labels
            and is_internal_derived_boundary_edge(row, metadata_by_label)
        ):
            continue
        for source_branch_row in source_cell_branch_rows(row, metadata_by_label):
            source_record_identity = paper_record_family_identity(source_branch_row)
            source_branch_row = narrow_endpoint_copies_to_source_cells(
                source_branch_row,
                k_constants,
            )
            if (
                row_is_same_maximal_copy_connection(source_branch_row)
                and not path_preserves_same_copy_connection(source_branch_row)
                and not representation_domain_same_copy_incidence(source_branch_row)
                and (
                    int(source_branch_row.get("path_dim") or -1) != 1
                    or source_record_identity not in independent_family_by_record
                    or (
                        str(source_branch_row.get("path_label", "")),
                        str(source_branch_row.get("left_maximal", "")),
                    )
                    in suppressed_self_connections
                )
            ):
                continue
            normalized = apply_endpoint_copy_display_labels(source_branch_row, split_labels)
            if normalized is None:
                continue
            copy_distinguished_endpoint_labels = set(copy_distinguished_reciprocal_endpoint_labels)
            if (
                source_record_identity not in independent_family_by_record
                or independent_family_fixed_shared_copy.get(source_record_identity, False)
            ):
                copy_distinguished_endpoint_labels |= multi_cell_endpoint_copy_labels
            display_branch_identity = display_branch_identity_for_row(
                normalized,
                reciprocal_endpoint_labels,
                multi_source_reciprocal_endpoint_labels,
                wigner_face_endpoint_labels,
                copy_distinguished_endpoint_labels,
                independent_family_by_record,
            )
            if split_independent_display_families and not display_branch_identity:
                family_identity = independent_family_by_record.get(
                    paper_record_family_identity(source_branch_row)
                )
                if family_identity is not None:
                    display_branch_identity = f"independent_family={family_identity!r}"
            restriction_sector = independent_family_restriction_sector.get(source_record_identity)
            if restriction_sector is not None:
                sector_identity = f"restriction_sector={restriction_sector}"
                if sector_identity not in str(display_branch_identity).split("|"):
                    display_branch_identity = (
                        f"{display_branch_identity}|{sector_identity}"
                        if display_branch_identity
                        else sector_identity
                    )
            if source_record_identity in boundary_source_higher_dim_independent_copy_records:
                shared_copy_identity = "path_copy=" + ",".join(
                    str(value).replace("|", "/")
                    for value in normalized.get("shared_copy_affine_uids", []) or []
                    if value is not None
                )
                if shared_copy_identity and shared_copy_identity not in str(display_branch_identity).split("|"):
                    display_branch_identity = (
                        f"{display_branch_identity}|{shared_copy_identity}"
                        if display_branch_identity
                        else shared_copy_identity
                    )
            if (
                int(normalized.get("path_dim") or -1) > 1
                and row_has_nontrivial_branching(normalized)
            ):
                display_copy_parts: list[str] = []
                for side in ("left", "right"):
                    endpoint_label = str(normalized.get(f"{side}_maximal", ""))
                    if endpoint_label not in higher_dim_copy_split_endpoint_labels:
                        continue
                    copies = [
                        str(value)
                        for value in normalized.get(f"{side}_endpoint_copy_affine_uids", []) or []
                        if value is not None
                    ]
                    if copies:
                        if display_monodromy_endpoint_copies:
                            display_copy_parts.append(
                                f"{side}={','.join(copies).replace('|', '/')}"
                            )
                        else:
                            display_copy_parts.append(f"{side}={endpoint_label}")
                if display_copy_parts:
                    display_copy_identity = "display_endpoint_copy=" + ";".join(display_copy_parts)
                    if display_copy_identity not in str(display_branch_identity).split("|"):
                        display_branch_identity = (
                            f"{display_branch_identity}|{display_copy_identity}"
                            if display_branch_identity
                            else display_copy_identity
                        )
            if (
                not display_branch_identity
                and branch_has_antiunitary_symmetry(branch)
                and int(normalized.get("path_dim") or -1) == 1
                and row_has_nontrivial_branching(normalized)
                and row_has_multi_source_irrep_family(normalized)
                and row_has_boundary_kind_endpoint(normalized, metadata_by_label)
            ):
                endpoint_copy = (
                    tuple(str(value) for value in normalized.get("left_endpoint_copy_affine_uids", []) or []),
                    tuple(str(value) for value in normalized.get("right_endpoint_copy_affine_uids", []) or []),
                )
                if endpoint_copy[0] or endpoint_copy[1]:
                    display_branch_identity = f"endpoint_copy={endpoint_copy!r}".replace("|", "/")
            display_identity_probe = dict(normalized)
            display_identity_probe["_display_branch_identity"] = display_branch_identity
            is_copy_distinguished_face_line = (
                row_is_copy_distinguished_line_path(display_identity_probe)
                and (
                    str(normalized.get("left_maximal", "")) in wigner_face_endpoint_labels
                    or str(normalized.get("right_maximal", "")) in wigner_face_endpoint_labels
                )
            )
            redundant_same_source_boundary_line = row_is_redundant_same_source_boundary_line(
                normalized,
                source_rows,
                metadata_by_label,
                maximal_labels,
            )
            refined_redundant_same_source_boundary_line = (
                redundant_same_source_boundary_line
                and not row_has_nontrivial_branching(normalized)
                and row_has_multi_source_irrep_family(normalized)
                and not row_restrictions_preserve_irrep_count(normalized)
            )
            if (
                not is_copy_distinguished_face_line
                and
                display_branch_identity
                and "target_branch=" not in display_branch_identity
                and not multi_source_reciprocal_endpoint_labels
                and row_is_higher_dim_boundary_edge(
                    normalized,
                    higher_dim_edge_directions,
                    projection_endpoint_labels,
                )
            ):
                continue
            if (
                not is_copy_distinguished_face_line
                and branch.get("dbandrep_monodromy_rows")
                and dbandrep_skeleton_branch
                and row_is_redundant_same_source_successor_line(
                    normalized,
                    metadata_by_label,
                )
            ):
                continue
            if (
                not is_copy_distinguished_face_line
                and row_is_redundant_reciprocal_boundary_line(
                    normalized,
                    source_rows,
                    metadata_by_label,
                    dbandrep_skeleton_branch,
                    bool(branch.get("dbandrep_monodromy_rows")),
                    bool(branch.get("paper_independent_connection_rows")),
                )
            ):
                continue
            if (
                not is_copy_distinguished_face_line
                and row_restrictions_preserve_irrep_count(normalized)
                and boundary_source_roots(metadata_by_label, normalized.get("left_maximal", ""))
                and boundary_source_roots(metadata_by_label, normalized.get("left_maximal", ""))
                == boundary_source_roots(metadata_by_label, normalized.get("right_maximal", ""))
                and row_is_redundant_lower_dim_same_pair_carrier(normalized, source_rows)
            ):
                continue
            if (
                not is_copy_distinguished_face_line
                and row_is_redundant_projection_slice(
                    normalized,
                    source_rows,
                    metadata_by_label,
                    has_reciprocal_projection_auxiliary,
                    multi_source_reciprocal_endpoint_labels,
                )
            ):
                continue
            explicit_display_identity = str(source_branch_row.get("_display_branch_identity") or "")
            if explicit_display_identity:
                display_branch_identity = f"{display_branch_identity}|" if display_branch_identity else ""
                display_branch_identity += explicit_display_identity
            display_identity_parts = {
                part for part in str(display_branch_identity or "").split("|") if part
            }
            if (
                source_record_identity in higher_dim_relation_copy_split_records
                and bool(display_identity_parts & {"copy", "shared-copy-family"})
            ):
                relation_copy_identity = "relation_copy=" + repr(
                    direct_line_copy_record_for_row(source_branch_row)
                ).replace("|", "/")
                if relation_copy_identity not in str(display_branch_identity).split("|"):
                    display_branch_identity = (
                        f"{display_branch_identity}|{relation_copy_identity}"
                        if display_branch_identity
                        else relation_copy_identity
                    )
                normalized["_display_relation_copy_split"] = True
            direct_line_copy_split_allowed = bool(
                int(normalized.get("path_dim") or -1) > 0
                and normalized.get("_display_paper_direct_path_row")
                and (
                    str(normalized.get("path_label", "")),
                    int(normalized.get("path_dim") or -1),
                )
                in direct_line_orbit_split_bases
            )
            direct_line_orbit_identity = ""
            if direct_line_copy_split_allowed:
                direct_line_orbit_identity = direct_line_orbit_identity_by_record.get(
                    (
                        (
                            str(normalized.get("path_label", "")),
                            int(normalized.get("path_dim") or -1),
                        ),
                        direct_line_copy_record_for_row(normalized),
                    ),
                    "",
                )
                if direct_line_orbit_identity and direct_line_orbit_identity not in str(display_branch_identity).split("|"):
                    display_branch_identity = (
                        f"{display_branch_identity}|{direct_line_orbit_identity}"
                        if display_branch_identity
                        else direct_line_orbit_identity
                    )
            elif (
                int(normalized.get("path_dim") or -1) == 1
                and normalized.get("_display_paper_direct_path_row")
            ):
                path_metadata = metadata_by_label.get(str(normalized.get("path_label", "")), {})
                if (
                    isinstance(path_metadata, dict)
                    and not path_metadata.get("boundary_source_manifold_labels", [])
                ):
                    display_branch_identity = ""
                else:
                    display_branch_identity = strip_display_endpoint_copy_identity(display_branch_identity)
            if direct_line_copy_split_allowed and not display_branch_identity and not direct_line_orbit_identity:
                display_branch_identity = "direct_path_copy=" + repr(
                    (
                        tuple(str(value) for value in normalized.get("left_endpoint_copy_affine_uids", []) or []),
                        tuple(str(value) for value in normalized.get("shared_copy_affine_uids", []) or []),
                        tuple(str(value) for value in normalized.get("right_endpoint_copy_affine_uids", []) or []),
                    )
                ).replace("|", "/")
            if (
                not display_branch_identity
                and boundary_line_is_exact_source_direct_path(
                    normalized,
                    metadata_by_label,
                    branch_has_monodromy_rows=bool(branch.get("dbandrep_monodromy_rows")),
                )
            ):
                display_branch_identity = "exact_boundary_line"
            normalized["_display_branch_identity"] = display_branch_identity
            normalized["_display_direct_line_copy_split_allowed"] = direct_line_copy_split_allowed
            normalized["_display_collapse_copy_endpoint_coords"] = bool(
                int(normalized.get("path_dim") or -1) > 1
                and display_branch_identity == "copy"
            )
            if int(normalized.get("path_dim") or -1) == 1:
                path_label = str(normalized.get("path_label", ""))
                if (
                    source_record_identity not in independent_family_by_record
                    and row_is_copy_distinguished_line_path(normalized)
                    and not boundary_point_kind_set(metadata_by_label, normalized.get("left_maximal", ""))
                    and not boundary_point_kind_set(metadata_by_label, normalized.get("right_maximal", ""))
                    and (
                        line_self_connection_paths.get(str(normalized.get("left_maximal", "")))
                        or line_self_connection_paths.get(str(normalized.get("right_maximal", "")))
                    )
                ):
                    continue
                left_self_paths = line_self_connection_paths.get(str(normalized.get("left_maximal", "")), set())
                right_self_paths = line_self_connection_paths.get(str(normalized.get("right_maximal", "")), set())
                normalized["_display_collapse_endpoint_copy_line"] = bool(
                    (
                        path_label
                        and path_label in left_self_paths
                        and path_label in right_self_paths
                        and not boundary_source_roots(metadata_by_label, path_label)
                        and not boundary_point_kind_set(metadata_by_label, normalized.get("left_maximal", ""))
                        and not boundary_point_kind_set(metadata_by_label, normalized.get("right_maximal", ""))
                    )
                    or (
                        not branch.get("dbandrep_monodromy_rows")
                        and row_is_copy_distinguished_line_path(normalized)
                        and row_restrictions_preserve_irrep_count(normalized)
                    )
                )
                if (
                    normalized["_display_collapse_endpoint_copy_line"]
                    and has_representation_domain_source_labels
                    and not branch.get("paper_projection_auxiliary_manifolds")
                    and not row_is_same_maximal_copy_connection(normalized)
                    and not row_restrictions_preserve_irrep_count(normalized)
                    and not boundary_source_roots(metadata_by_label, path_label)
                    and not boundary_source_roots(metadata_by_label, normalized.get("left_maximal", ""))
                    and not boundary_source_roots(metadata_by_label, normalized.get("right_maximal", ""))
                    and bool(metadata_by_label.get(str(normalized.get("left_maximal", "")), {}).get("full_bz_boundary"))
                    and bool(metadata_by_label.get(str(normalized.get("right_maximal", "")), {}).get("full_bz_boundary"))
                ):
                    endpoint_copy = (
                        tuple(str(value) for value in normalized.get("left_endpoint_copy_affine_uids", []) or []),
                        tuple(str(value) for value in normalized.get("right_endpoint_copy_affine_uids", []) or []),
                    )
                    if endpoint_copy[0] or endpoint_copy[1]:
                        identity = str(normalized.get("_display_branch_identity") or "")
                        suffix = f"endpoint_copy={endpoint_copy!r}".replace("|", "/")
                        normalized["_display_branch_identity"] = f"{identity}|{suffix}" if identity else suffix
                        normalized["_display_collapse_endpoint_copy_line"] = False
            redundant_same_source_target_branch_line = row_is_redundant_same_source_target_branch_line(
                normalized,
                source_rows,
                metadata_by_label,
                maximal_labels,
            )
            same_source_family_key = tuple(
                sorted(boundary_source_roots(metadata_by_label, normalized.get("left_maximal", "")))
            )
            normalized["_display_branch_has_monodromy_rows"] = bool(branch.get("dbandrep_monodromy_rows"))
            normalized["_display_high_symmetry_path"] = not path_is_non_high_symmetry_boundary_component(
                normalized,
                metadata_by_label,
            ) or boundary_line_is_exact_source_direct_path(
                normalized,
                metadata_by_label,
                branch_has_monodromy_rows=bool(branch.get("dbandrep_monodromy_rows")),
            )
            normalized["_display_branch_has_independent_connection_rows"] = bool(
                branch.get("paper_independent_connection_rows")
            )
            normalized["_display_force_collapse_endpoint_copy_line"] = bool(
                int(normalized.get("path_dim") or -1) == 1
                and not row_is_same_maximal_copy_connection(normalized)
                and not boundary_line_is_exact_source_direct_path(
                    normalized,
                    metadata_by_label,
                    branch_has_monodromy_rows=bool(branch.get("dbandrep_monodromy_rows")),
                )
                and not (
                    normalized.get("_display_paper_direct_path_row")
                    and (
                        str(normalized.get("path_label", "")),
                        int(normalized.get("path_dim") or -1),
                    )
                    in direct_line_orbit_split_bases
                )
                and str(normalized.get("left_maximal", "")) not in display_distinct_endpoint_copy_labels
                and str(normalized.get("right_maximal", "")) not in display_distinct_endpoint_copy_labels
            )
            normalized["_display_path_same_copy_connection_candidate"] = (
                path_same_copy_connection_candidate(normalized)
            )
            normalized["_display_endpoint_copy_branch_is_paper_distinct"] = bool(
                str(normalized.get("left_maximal", "")) in display_distinct_endpoint_copy_labels
                or str(normalized.get("right_maximal", "")) in display_distinct_endpoint_copy_labels
            )
            normalized["_display_branch_has_higher_dim_independent_path_rows"] = (
                has_higher_dim_independent_path_rows
            )
            normalized["_display_shared_path_copy_family_is_independent"] = (
                int(normalized.get("path_dim") or -1) > 1
                and str(normalized.get("path_label", "")) in higher_dim_independent_path_labels
            )
            normalized_endpoint_pair = tuple(
                sorted(
                    (
                        str(normalized.get("left_maximal", "")),
                        str(normalized.get("right_maximal", "")),
                    )
                )
            )
            normalized["_display_split_shared_path_copies"] = bool(
                int(normalized.get("path_dim") or -1) > 1
                and normalized.get("_display_paper_direct_path_row")
                and (
                    source_record_identity in boundary_source_higher_dim_multishared_records
                    or (
                        (
                            not normalized.get("_display_shared_path_copy_family_is_independent")
                            or (
                                not branch.get("dbandrep_monodromy_rows")
                                and len(higher_dim_direct_path_labels) == 1
                            )
                        )
                        and (
                            normalized_endpoint_pair,
                            str(normalized.get("path_label", "")),
                        )
                        not in higher_dim_endpoint_pairs_with_exact_boundary_line
                    )
                )
                and len(
                    {
                        str(value)
                        for value in normalized.get("shared_copy_affine_uids", []) or []
                        if value is not None
                    }
                )
                > 1
                and len(
                    higher_dim_direct_path_labels_by_endpoint_pair.get(
                        normalized_endpoint_pair,
                        set(),
                    )
                )
                == 1
            )
            left_roots = boundary_source_roots(
                metadata_by_label,
                normalized.get("left_maximal", ""),
            )
            right_roots = boundary_source_roots(
                metadata_by_label,
                normalized.get("right_maximal", ""),
            )
            left_is_full_bz = bool(
                metadata_by_label.get(str(normalized.get("left_maximal", "")), {}).get("full_bz_boundary")
            )
            right_is_full_bz = bool(
                metadata_by_label.get(str(normalized.get("right_maximal", "")), {}).get("full_bz_boundary")
            )
            left_equivalent_count = len(
                metadata_by_label.get(str(normalized.get("left_maximal", "")), {}).get("equivalent_cells", []) or []
            )
            right_equivalent_count = len(
                metadata_by_label.get(str(normalized.get("right_maximal", "")), {}).get("equivalent_cells", []) or []
            )
            normalized["_display_root_boundary_multisource_line"] = bool(
                int(normalized.get("path_dim") or -1) == 1
                and not row_has_nontrivial_branching(normalized)
                and row_has_multi_source_irrep_family(normalized)
                and not row_restrictions_preserve_irrep_count(normalized)
                and left_roots
                and left_roots == right_roots
                and (left_is_full_bz != right_is_full_bz)
                and (
                    (left_is_full_bz and left_equivalent_count > 1)
                    or (right_is_full_bz and right_equivalent_count > 1)
                )
            )
            normalized["_display_multi_affine_line_split_allowed"] = bool(
                int(normalized.get("path_dim") or -1) == 1
                and bool(branch.get("dbandrep_monodromy_rows"))
                and has_representation_domain_source_labels
                and bool(boundary_source_roots(metadata_by_label, normalized.get("path_label", "")))
                and len({str(value) for value in normalized.get("shared_copy_affine_uids", []) or []}) > 1
            )
            normalized["_display_path_has_boundary_source_roots"] = bool(
                boundary_source_roots(metadata_by_label, normalized.get("path_label", ""))
            )
            normalized["_display_both_endpoints_reciprocal_period"] = (
                "reciprocal_period"
                in boundary_point_kind_set(metadata_by_label, normalized.get("left_maximal", ""))
                and "reciprocal_period"
                in boundary_point_kind_set(metadata_by_label, normalized.get("right_maximal", ""))
            )
            normalized["_display_redundant_same_source_boundary_line"] = (
                redundant_same_source_boundary_line
            )
            normalized["_display_redundant_same_source_boundary_line_refined"] = (
                refined_redundant_same_source_boundary_line
            )
            normalized["_display_redundant_same_source_target_branch_line"] = (
                redundant_same_source_target_branch_line
            )
            normalized["_display_internal_single_source_carrier_intersection_line"] = (
                row_is_internal_single_source_carrier_intersection_line(
                    normalized,
                    source_rows,
                    metadata_by_label,
                )
            )
            normalized["_display_active_boundary_copy_connection"] = bool(
                int(normalized.get("path_dim") or -1) > 1
                and row_is_same_maximal_copy_connection(normalized)
                and (
                    str(normalized.get("left_maximal", "")) in higher_dim_endpoint_display_split_labels
                    or str(normalized.get("right_maximal", "")) in higher_dim_endpoint_display_split_labels
                )
            )
            normalized["_display_active_same_copy_connection"] = bool(
                int(normalized.get("path_dim") or -1) == 1
                and row_is_same_maximal_copy_connection(normalized)
                and (
                    str(normalized.get("left_maximal", "")) in line_active_same_copy_labels
                    or str(normalized.get("right_maximal", "")) in line_active_same_copy_labels
                )
            )
            normalized["_display_representation_domain_same_copy_incidence"] = (
                representation_domain_same_copy_incidence(normalized)
            )
            normalized["_display_representation_domain_copy_incidence"] = bool(
                int(normalized.get("path_dim") or -1) > 0
                and row_connects_distinct_source_endpoint_representatives(normalized)
                and (
                    str(normalized.get("left_maximal", "")) in representation_domain_copy_labels
                    or str(normalized.get("right_maximal", "")) in representation_domain_copy_labels
                )
            )
            if normalized["_display_representation_domain_same_copy_incidence"]:
                direct_incidence_identity = (
                    "direct_incidence="
                    + repr(absolute_endpoint_copy_identity(normalized)).replace("|", "/")
                )
                if direct_incidence_identity not in str(display_branch_identity).split("|"):
                    display_branch_identity = (
                        f"{display_branch_identity}|{direct_incidence_identity}"
                        if display_branch_identity
                        else direct_incidence_identity
                    )
                normalized["_display_branch_identity"] = display_branch_identity
            normalized["_display_same_source_family_key"] = same_source_family_key
            normalized["_display_dbandrep_skeleton_branch"] = bool(
                dbandrep_skeleton_branch
            )
            for side in ("left", "right"):
                copies = source_branch_row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if isinstance(copies, list) and copies:
                    if normalized.get("_display_collapse_copy_endpoint_coords"):
                        normalized.pop(f"_display_{side}_coord", None)
                    elif normalized.get(f"{side}_display_label"):
                        normalized.pop(f"_display_{side}_coord", None)
                    else:
                        normalized[f"_display_{side}_coord"] = affine_constant_part(copies[0])
            normalized["_display_incidence_members"] = [
                "|".join(
                    [
                        str(source_branch_row.get("left_maximal", "")),
                        str(source_branch_row.get("path_label", "")),
                        str(source_branch_row.get("right_maximal", "")),
                        ",".join(str(value) for value in source_branch_row.get("shared_copy_affine_uids", []) or []),
                        str(source_branch_row.get("_display_source_cell_branch", "")),
                    ]
                )
            ]
            path_copy_split_endpoint_labels = (
                multi_cell_endpoint_labels(metadata_by_label)
                & display_distinct_endpoint_copy_labels
            )
            copy_split_endpoint_labels = set(path_copy_split_endpoint_labels)
            copy_split_endpoint_labels.update(
                higher_dim_copy_split_endpoint_labels
                & multi_source_reciprocal_endpoint_labels
            )
            if (
                representation_domain_copy_labels
                and not branch.get("dbandrep_monodromy_rows")
                and int(normalized.get("path_dim") or -1) > 1
            ):
                copy_split_endpoint_labels = set()
            for display_row in expand_higher_dim_endpoint_display_copies(
                normalized,
                copy_split_endpoint_labels,
                k_constants,
                preserve_equivalent_copy_labels=copy_split_endpoint_labels,
            ):
                display_identity = str(display_row.get("_display_branch_identity") or "")
                key = (dbandrep_branch_incidence_key(display_row), display_identity)
                display_row["_display_branch_incidence_key"] = repr(key)
                if key in rows_by_key:
                    rows_by_key[key] = merge_equivalent_dbandrep_representative(rows_by_key[key], display_row)
                else:
                    rows_by_key[key] = display_row
    prepared_rows = list(rows_by_key.values())
    lifted_rows = copy_lifted_rows_from_self_connections(prepared_rows)
    if lifted_rows:
        prepared_rows.extend(lifted_rows)
    prepared_rows = split_higher_dim_shared_path_copy_rows(prepared_rows)
    prepared_rows = split_line_endpoint_copy_branch_rows(prepared_rows, metadata_by_label)
    prepared_rows = split_representation_domain_line_incidence_rows(
        prepared_rows,
        representation_domain_copy_labels,
    )
    if not display_monodromy_endpoint_copies and not branch.get("dbandrep_monodromy_rows"):
        prepared_rows = split_representation_domain_higher_dim_incidence_rows(
            prepared_rows,
            representation_domain_copy_labels,
        )
    prepared_rows = split_multi_affine_line_copy_rows(prepared_rows)
    prepared_rows = split_boundary_source_line_copy_rows(prepared_rows, metadata_by_label)
    if not branch.get("paper_projection_auxiliary_manifolds"):
        for row in prepared_rows:
            if not isinstance(row, dict):
                continue
            row["_display_no_projection_auxiliary_branch"] = True
            if (
                int(row.get("path_dim") or -1) == 1
                and not row_is_same_maximal_copy_connection(row)
            ):
                left_label = str(row.get("left_maximal", ""))
                right_label = str(row.get("right_maximal", ""))
                left_metadata = metadata_by_label.get(left_label, {})
                right_metadata = metadata_by_label.get(right_label, {})
                if isinstance(left_metadata, dict) and isinstance(right_metadata, dict):
                    left_is_reciprocal_boundary = bool(
                        left_metadata.get("full_bz_boundary")
                        and "reciprocal_period"
                        in boundary_point_kind_set(metadata_by_label, left_label)
                        and len(left_metadata.get("equivalent_cells", []) or []) > 1
                        and len(left_metadata.get("boundary_source_labels", []) or []) > 1
                    )
                    right_is_reciprocal_boundary = bool(
                        right_metadata.get("full_bz_boundary")
                        and "reciprocal_period"
                        in boundary_point_kind_set(metadata_by_label, right_label)
                        and len(right_metadata.get("equivalent_cells", []) or []) > 1
                        and len(right_metadata.get("boundary_source_labels", []) or []) > 1
                    )
                    left_is_source_representative = bool(
                        not left_metadata.get("full_bz_boundary")
                        and left_metadata.get("boundary_source_labels")
                    )
                    right_is_source_representative = bool(
                        not right_metadata.get("full_bz_boundary")
                        and right_metadata.get("boundary_source_labels")
                    )
                    if (
                        left_is_reciprocal_boundary
                        and right_is_source_representative
                        and boundary_source_roots(metadata_by_label, right_label).issubset(
                            boundary_source_roots(metadata_by_label, left_label)
                        )
                    ) or (
                        right_is_reciprocal_boundary
                        and left_is_source_representative
                        and boundary_source_roots(metadata_by_label, left_label).issubset(
                            boundary_source_roots(metadata_by_label, right_label)
                        )
                    ):
                        row["_display_collapse_origin_reciprocal_line_copy"] = True
            if (
                int(row.get("path_dim") or -1) <= 1
                or row_is_same_maximal_copy_connection(row)
            ):
                continue
            for side in ("left", "right"):
                endpoint_label = str(row.get(f"{side}_maximal", ""))
                endpoint_metadata = metadata_by_label.get(endpoint_label, {})
                if (
                    isinstance(endpoint_metadata, dict)
                    and len(endpoint_metadata.get("equivalent_cells", []) or []) > 2
                    and endpoint_metadata.get("boundary_source_labels")
                ):
                    row["_display_collapse_multi_copy_boundary_endpoint"] = True
                    break
    copy_face_family_counts: dict[tuple[Any, ...], int] = {}
    for row in prepared_rows:
        if not row_is_copy_distinguished_line_path(row):
            continue
        if (
            str(row.get("left_maximal", "")) not in wigner_face_endpoint_labels
            and str(row.get("right_maximal", "")) not in wigner_face_endpoint_labels
        ):
            continue
        family_key = copy_distinguished_face_line_family_key(row)
        copy_face_family_counts[family_key] = copy_face_family_counts.get(family_key, 0) + 1
    covered_copy_face_families: set[tuple[Any, ...]] = set()
    for row in prepared_rows:
        if not row_is_copy_distinguished_line_path(row):
            continue
        if (
            str(row.get("left_maximal", "")) not in wigner_face_endpoint_labels
            and str(row.get("right_maximal", "")) not in wigner_face_endpoint_labels
        ):
            continue
        if row_is_redundant_lower_dim_same_pair_carrier(row, prepared_rows):
            family_key = copy_distinguished_face_line_family_key(row)
            if copy_face_family_counts.get(family_key, 0) > 1:
                covered_copy_face_families.add(family_key)
    if covered_copy_face_families:
        keep_covered_copy_face_row_ids: set[int] = set()
        for family_key in covered_copy_face_families:
            family_rows = [
                row
                for row in prepared_rows
                if (
                    row_is_copy_distinguished_line_path(row)
                    and copy_distinguished_face_line_family_key(row) == family_key
                )
            ]
            if family_rows:
                keep_covered_copy_face_row_ids.add(
                    id(sorted(family_rows, key=display_row_sort_key)[0])
                )
        prepared_rows = [
            row
            for row in prepared_rows
            if not (
                row_is_copy_distinguished_line_path(row)
                and copy_distinguished_face_line_family_key(row) in covered_copy_face_families
                and id(row) not in keep_covered_copy_face_row_ids
            )
        ]
    copy_line_family_rows: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in prepared_rows:
        if not (
            row_is_collapsible_path_copy_line(row)
            or row_is_collapsible_direct_path_orbit_line(row)
        ):
            continue
        copy_line_family_rows.setdefault(
            copy_line_orbit_collapse_family_key(
                row,
                multicarrier_same_copy_line_paths,
            ),
            [],
        ).append(row)
    if any(len(rows) > 1 for rows in copy_line_family_rows.values()):
        rotations = parse_point_group_rotations(branch)
        keep_copy_line_row_ids: set[int] = set()
        for rows in copy_line_family_rows.values():
            orbit_representatives: list[tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], dict[str, Any]]] = []
            for row in sorted(rows, key=display_row_sort_key):
                record = direct_line_copy_record_for_row(row)
                if any(
                    direct_path_copy_records_equivalent_unoriented(record, representative_record, rotations)
                    for representative_record, _representative_row in orbit_representatives
                ):
                    continue
                orbit_representatives.append((record, row))
                keep_copy_line_row_ids.add(id(row))
        prepared_rows = [
            row
            for row in prepared_rows
            if not (
                row_is_collapsible_path_copy_line(row)
                or row_is_collapsible_direct_path_orbit_line(row)
            )
            or id(row) in keep_copy_line_row_ids
        ]
    prepared_rows = merge_dbandrep_table_display_rows(prepared_rows)
    mark_absolute_endpoint_copy_display_collisions(prepared_rows)
    return sorted(prepared_rows, key=display_row_sort_key)


def parse_branch_key(branch_key: object) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for part in re.split(r"\|(?=(?:left|right|copy|mono|interval)=)", str(branch_key or "")):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if key in {"left", "right"}:
            value = value.split("|", 1)[0]
        parsed[key] = value
    return parsed


def monodromy_path_dims(bs_web: dict[str, Any]) -> dict[str, int]:
    dims: dict[str, int] = {}
    for branch in bs_web.get("branches", {}).values():
        if not isinstance(branch, dict):
            continue
        for list_name in (
            "dbandrep_display_rows",
            "dbandrep_compatibility_rows",
            "paper_direct_path_rows",
            "paper_independent_path_rows",
        ):
            rows = branch.get(list_name, [])
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict):
                    continue
                label = row.get("path_label")
                dim = row.get("path_dim")
                if label is not None and dim is not None:
                    dims[str(label)] = int(dim)
    return dims


def monodromy_rows_for_branch(
    branch: dict[str, Any],
    audit_branch: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    rows = branch.get("dbandrep_monodromy_rows", [])
    if isinstance(rows, list) and any(isinstance(row, dict) and row.get("derivations") for row in rows):
        return [row for row in rows if isinstance(row, dict)]
    if isinstance(audit_branch, dict):
        audit_rows = audit_branch.get("bs", {}).get("dbandrep_point_monodromy_constraints", [])
        if isinstance(audit_rows, list):
            return [row for row in audit_rows if isinstance(row, dict)]
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def nonroot_monodromy_paths_for_branch(
    branch: dict[str, Any],
    audit_branch: dict[str, Any] | None,
    metadata_by_label: dict[str, dict[str, Any]],
) -> set[str]:
    roots = carrier_root_label_by_path(branch)
    multi_source_labels = multi_source_reciprocal_period_endpoint_labels(metadata_by_label)
    out: set[str] = set()
    for row in monodromy_rows_for_branch(branch, audit_branch):
        if not isinstance(row, dict):
            continue
        lhs = row.get("lhs_terms", [])
        rhs = row.get("rhs_terms", [])
        base_label = term_k_label(lhs) or term_k_label(rhs) or ""
        if not base_label:
            continue
        for derivation in monodromy_derivations_for_display(row, base_label, multi_source_labels, branch):
            branch_key = parse_branch_key(derivation.get("paper_branch_key")) if isinstance(derivation, dict) else {}
            path_label = monodromy_display_path_label_for_derivation(
                branch,
                base_label,
                monodromy_path_label_for_derivation(row, derivation),
                branch_key,
            )
            if roots.get(path_label) != base_label:
                out.add(path_label)
    return out


def one_family_terms(terms: Any) -> tuple[str, int] | None:
    if not isinstance(terms, list) or not terms:
        return None
    label = ""
    multiplicity = 0
    for term in terms:
        if isinstance(term, dict):
            coefficient = int(term.get("coefficient", term.get("multiplicity", 1)) or 1)
            variable = str(term.get("variable_label", term.get("label", "")))
        else:
            coefficient = 1
            variable = str(term)
        if not variable:
            return None
        if not label:
            label = variable
        elif variable != label:
            return None
        multiplicity += coefficient
    return (label, multiplicity)


def expression_terms_key(terms: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(terms, list):
        return tuple()
    coeffs: dict[str, int] = {}
    for term in terms:
        if isinstance(term, dict):
            coefficient = int(term.get("coefficient", term.get("multiplicity", 1)) or 1)
            variable = str(term.get("variable_label", term.get("label", "")))
        else:
            coefficient = 1
            variable = str(term)
        if not variable:
            continue
        coeffs[variable] = coeffs.get(variable, 0) + coefficient
    return tuple(sorted((variable, coeff) for variable, coeff in coeffs.items() if coeff))


def monodromy_constraint_key(row: dict[str, Any], group_type: str) -> tuple[Any, ...]:
    lhs_key = expression_terms_key(row.get("lhs_terms", []))
    rhs_key = expression_terms_key(row.get("rhs_terms", []))
    if lhs_key or rhs_key:
        sides = tuple(sorted((lhs_key, rhs_key), key=repr))
        return (group_type, sides)
    return (group_type, str(row.get("constraint", "")))


def monodromy_constraint_is_identity(row: dict[str, Any]) -> bool:
    lhs_key = expression_terms_key(row.get("lhs_terms", []))
    rhs_key = expression_terms_key(row.get("rhs_terms", []))
    return bool(lhs_key or rhs_key) and lhs_key == rhs_key


def is_one_family_monodromy(row: dict[str, Any]) -> bool:
    lhs = one_family_terms(row.get("lhs_terms", []))
    rhs = one_family_terms(row.get("rhs_terms", []))
    return lhs is not None and rhs is not None and lhs[1] == rhs[1]


def affine_constant_part(uid: object) -> str:
    return str(uid or "").split("|", 1)[0]


def monodromy_path_label_for_derivation(row: dict[str, Any], derivation: dict[str, Any] | None) -> str:
    if isinstance(derivation, dict) and derivation.get("paper_path_label") is not None:
        return str(derivation["paper_path_label"])
    paths = row.get("path_labels", [])
    if isinstance(paths, list) and paths:
        return str(paths[0])
    return ""


def monodromy_derivation_has_path_data(derivation: dict[str, Any] | None) -> bool:
    if not isinstance(derivation, dict):
        return False
    return derivation.get("paper_path_label") is not None or derivation.get("paper_branch_key") is not None


def monodromy_display_path_label_for_derivation(
    branch: dict[str, Any],
    base_label: str,
    default_path_label: str,
    branch_key: dict[str, str],
) -> str:
    left_coord = branch_key.get("left", "")
    right_coord = branch_key.get("right", "")
    copy_uid = branch_key.get("copy", "")
    direction = normalized_line_direction(copy_uid)
    if not base_label or not left_coord or not right_coord:
        return default_path_label
    best: tuple[int, str] | None = None
    rows = branch.get("paper_direct_connection_rows", [])
    if not isinstance(rows, list):
        return default_path_label
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("left_maximal", "")) != base_label or str(row.get("right_maximal", "")) != base_label:
            continue
        if direction is not None:
            contains_direction = any(
                direction in {
                    min(column, tuple(-value for value in column))
                    for column in affine_basis_columns(affine_uid)
                }
                for affine_uid in row.get("shared_copy_affine_uids", []) or []
            )
            if not contains_direction:
                continue
        elif not any(
            affine_subspace_contains_coord(affine_uid, left_coord)
            and affine_subspace_contains_coord(affine_uid, right_coord)
            for affine_uid in row.get("shared_copy_affine_uids", []) or []
        ):
            continue
        path_label = str(row.get("path_label", ""))
        path_dim = int(row.get("path_dim") or -1)
        candidate = (path_dim, path_label)
        if best is None or candidate < best:
            best = candidate
    return best[1] if best is not None else default_path_label


def boundary_line_path_label_for_point(
    metadata_by_label: dict[str, dict[str, Any]],
    base_label: str,
) -> str:
    metadata = metadata_by_label.get(base_label, {})
    boundary_sources = {
        str(value)
        for value in metadata.get("boundary_source_labels", []) or []
    }
    if not boundary_sources:
        return ""
    candidates: list[str] = []
    for label, candidate_metadata in metadata_by_label.items():
        if not str(label).startswith("KLINE_"):
            continue
        source_labels = {
            str(value)
            for value in candidate_metadata.get("source_seed_base_labels", []) or []
        }
        if boundary_sources & source_labels:
            candidates.append(str(label))
    candidates = sorted(set(candidates), key=k_label_sort_key)
    return candidates[0] if len(candidates) == 1 else ""


def carrier_root_label_by_path(branch: dict[str, Any]) -> dict[str, str]:
    roots: dict[str, str] = {}
    rows = branch.get("paper_direct_path_rows", [])
    if not isinstance(rows, list):
        return roots
    for row in rows:
        if not isinstance(row, dict):
            continue
        path_label = str(row.get("path_label", ""))
        left_label = str(row.get("left_maximal", ""))
        if path_label and left_label:
            roots.setdefault(path_label, left_label)
    return roots


def monodromy_derivations_for_display(
    row: dict[str, Any],
    base_label: str,
    multi_source_reciprocal_endpoint_labels: set[str],
    branch: dict[str, Any] | None = None,
) -> list[dict[str, Any] | None]:
    raw_derivations = [
        derivation
        for derivation in row.get("derivations", [])
        if isinstance(derivation, dict)
    ]
    derivations: list[dict[str, Any]] = []
    for derivation in raw_derivations:
        connection_derivations = monodromy_connection_derivations_from_independent_lines(
            branch,
            base_label,
            derivation,
        )
        if connection_derivations:
            derivations.extend(connection_derivations)
    if raw_derivations and not derivations:
        return []
    if base_label in multi_source_reciprocal_endpoint_labels:
        return [
            derivation
            for derivation in derivations
            if derivation.get("paper_path_label") is not None
        ]
    by_path: dict[str, dict[str, Any]] = {}
    for derivation in derivations:
        by_path.setdefault(monodromy_path_label_for_derivation(row, derivation), derivation)
    return list(by_path.values()) if by_path else [None]


def matching_monodromy_display_rows(
    branch: dict[str, Any],
    base_label: str,
    path_label: str,
    branch_key: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    display_rows = branch.get("dbandrep_display_rows") or branch.get("dbandrep_compatibility_rows", [])
    if not isinstance(display_rows, list):
        return rows
    left_coord = branch_key.get("left", "")
    right_coord = branch_key.get("right", "")
    for row in display_rows:
        if not isinstance(row, dict):
            continue
        if (
            str(row.get("left_maximal", "")) != base_label
            or str(row.get("right_maximal", "")) != base_label
            or str(row.get("path_label", "")) != path_label
        ):
            continue
        left_copies = {
            affine_constant_part(value)
            for value in row.get("left_endpoint_copy_affine_uids", []) or []
        }
        right_copies = {
            affine_constant_part(value)
            for value in row.get("right_endpoint_copy_affine_uids", []) or []
        }
        if left_coord in left_copies and right_coord in right_copies:
            rows.append(row)
    return rows


def monodromy_display_branch_identity(
    branch: dict[str, Any],
    metadata_by_label: dict[str, dict[str, Any]],
    base_label: str,
    path_label: str,
    branch_key: dict[str, str],
) -> str:
    if base_label not in multi_source_reciprocal_period_endpoint_labels(metadata_by_label):
        return ""
    identities = {
        target_cell_branch_identity(row)
        for row in matching_monodromy_display_rows(branch, base_label, path_label, branch_key)
    }
    identities.discard("")
    return ",".join(sorted(identities))


def monodromy_connection_derivations_from_independent_lines(
    branch: dict[str, Any] | None,
    base_label: str,
    derivation: dict[str, Any],
) -> list[dict[str, Any]]:
    if not isinstance(branch, dict) or not base_label:
        return []
    branch_key = parse_branch_key(derivation.get("paper_branch_key"))
    carrier_uid = branch_key.get("copy", "")
    if not carrier_uid:
        return []
    rows = branch.get("paper_independent_connection_rows", [])
    if not isinstance(rows, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if int(row.get("path_dim") or -1) != 1:
            continue
        if str(row.get("left_maximal", "")) != base_label or str(row.get("right_maximal", "")) != base_label:
            continue
        line_uids = [
            value
            for value in row.get("shared_copy_affine_uids", []) or []
            if value is not None
        ]
        contained_lines = [
            line_uid
            for line_uid in line_uids
            if affine_subspace_contains_affine(carrier_uid, line_uid)
        ]
        if not contained_lines:
            continue
        left_copies = [
            value
            for value in row.get("left_endpoint_copy_affine_uids", []) or []
            if value is not None
        ]
        right_copies = [
            value
            for value in row.get("right_endpoint_copy_affine_uids", []) or []
            if value is not None
        ]
        for line_uid in contained_lines:
            for left_uid in left_copies:
                for right_uid in right_copies:
                    if affine_integer_period_between(left_uid, right_uid) is None:
                        continue
                    left = affine_constant_part(left_uid)
                    right = affine_constant_part(right_uid)
                    path_label = str(row.get("path_label", ""))
                    key = (path_label, left, right, str(line_uid))
                    if key in seen:
                        continue
                    seen.add(key)
                    display_key = (
                        f"left={left}|;;|right={right}|;;|copy={line_uid}"
                        + (f"|mono={branch_key['mono']}" if "mono" in branch_key else "")
                    )
                    display_derivation = dict(derivation)
                    display_derivation["paper_path_label"] = path_label
                    display_derivation["paper_branch_key"] = display_key
                    out.append(display_derivation)
    return out


def monodromy_endpoint_cell(
    label: str,
    coords: dict[str, str],
    *,
    coord: str = "",
    group_type: str = "single",
) -> str:
    rendered_coord = coord if coord.startswith("(") else affine_uid_to_coord(f"{coord}|;;") if coord else coords.get(label, "")
    return label_html(label, group_type=group_type) + (f":{h(rendered_coord)}" if rendered_coord else "")


def split_copy_monodromy_display_rows(
    branch: dict[str, Any],
    audit_bs: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in prepared_dbandrep_rows_for_branch(branch, audit_bs):
        if not isinstance(row, dict):
            continue
        if str(row.get("left_maximal", "")) != str(row.get("right_maximal", "")):
            continue
        left_label = str(row.get("left_display_label") or "")
        right_label = str(row.get("right_display_label") or "")
        if not left_label or not right_label or left_label == right_label:
            continue
        left_irreps: set[str] = set()
        right_irreps: set[str] = set()
        for realization in row.get("left_realizations", []) or []:
            if isinstance(realization, dict):
                left_irreps.update(str(value) for value in realization.get("source_irreps", []) or [])
        for realization in row.get("right_realizations", []) or []:
            if isinstance(realization, dict):
                right_irreps.update(str(value) for value in realization.get("source_irreps", []) or [])
        irreps = sorted(left_irreps & right_irreps, key=label_sort_key)
        if not irreps:
            continue
        if left_irreps == right_irreps == set(irreps):
            continue
        key = (str(row.get("left_maximal", "")), left_label, right_label)
        rows.setdefault(
            key,
            {
                "left_label": left_label,
                "right_label": right_label,
                "irreps": [],
            },
        )
        for irrep in irreps:
            if irrep not in rows[key]["irreps"]:
                rows[key]["irreps"].append(irrep)
    return list(rows.values())


def branch_irrep_labels_for_manifold(
    branch: dict[str, Any],
    audit_bs: dict[str, Any],
    label: str,
) -> list[str]:
    lookup = irrep_dimension_lookup_from_audit({"branches": {str(branch.get("group_type", "")): {"bs": audit_bs}}}, str(branch.get("group_type", "")))
    labels = sorted(
        {
            str(irrep_label)
            for k_label, irrep_label in lookup
            if base_cell_label(k_label) == base_cell_label(label)
        },
        key=label_sort_key,
    )
    if labels:
        return labels
    out: list[str] = []
    for variable in branch.get("paper_projected_variables", []) or []:
        if not isinstance(variable, dict):
            continue
        variable_label = str(variable.get("paper_manifold") or variable.get("manifold") or "")
        if variable_label != label:
            continue
        irrep = str(variable.get("irrep", ""))
        if irrep and irrep not in out:
            out.append(irrep)
    return sorted(out, key=label_sort_key)


def render_dbandrep_legacy(
    label: str,
    bs_web: dict[str, Any],
    ebr_web: dict[str, Any],
    audit: dict[str, Any] | None = None,
) -> str:
    double_branch = bs_web.get("branches", {}).get("double", {})
    double_branch_has_monodromy_rows = (
        isinstance(double_branch, dict)
        and bool(double_branch.get("dbandrep_monodromy_rows"))
    )
    irrep_lookups = {
        group_type: irrep_dimension_lookup_from_audit(audit, group_type)
        for group_type in ("single", "double")
    }
    coords = build_k_coord_map(bs_web, ebr_web)
    branch_names = {
        str(group_type)
        for group_type, branch in bs_web.get("branches", {}).items()
        if isinstance(branch, dict)
    }
    dbandrep_skeleton_branches = {"double"} if "double" in branch_names else branch_names
    prepared_rows_by_group: dict[str, list[dict[str, Any]]] = {}
    skeleton_direct_path_keys: dict[
        tuple[str, str, str, int],
        list[tuple[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], tuple[Any, ...]]],
    ] = {}
    skeleton_display_path_keys: set[tuple[Any, ...]] = set()
    skeleton_path_labels_by_endpoints: dict[tuple[str, str], set[str]] = {}
    raw_grouped: dict[tuple[Any, ...], dict[str, dict[tuple[Any, ...], dict[str, Any]]]] = {}
    skeleton_paper_distinct_endpoint_labels: set[str] = set()
    metadata_by_group: dict[str, dict[str, dict[str, Any]]] = {}

    def direct_path_skeleton_base(row: dict[str, Any]) -> tuple[str, str, str, int] | None:
        if (
            int(row.get("path_dim") or -1) < 1
            or not row.get("_display_paper_direct_path_row")
        ):
            return None
        return (
            str(row.get("left_maximal", "")),
            str(row.get("path_label", "")),
            str(row.get("right_maximal", "")),
            int(row.get("path_dim") or -1),
        )

    for group_type, branch in bs_web.get("branches", {}).items():
        if not isinstance(branch, dict):
            continue
        is_skeleton_branch = str(group_type) in dbandrep_skeleton_branches
        audit_bs = audit_bs_for_group(audit, str(group_type))
        metadata_by_group[str(group_type)] = branch_manifold_metadata(branch, audit_bs)
        prepared_rows = prepared_dbandrep_rows_for_branch(
            branch,
            audit_bs,
            display_monodromy_endpoint_copies=double_branch_has_monodromy_rows,
            dbandrep_skeleton_branch=is_skeleton_branch,
        )
        mark_colliding_affine_display_copies(prepared_rows)
        prepared_rows_by_group[str(group_type)] = prepared_rows
        for row in prepared_rows:
            if isinstance(row, dict):
                if is_skeleton_branch and row.get("_display_endpoint_copy_branch_is_paper_distinct"):
                    for endpoint_key in ("left_maximal", "right_maximal"):
                        endpoint_label = str(row.get(endpoint_key, ""))
                        if endpoint_label:
                            skeleton_paper_distinct_endpoint_labels.add(endpoint_label)
                if is_skeleton_branch:
                    if int(row.get("path_dim") or -1) >= 1:
                        skeleton_display_path_keys.add(dbandrep_path_copy_row_key(row))
                    if (
                        int(row.get("path_dim") or -1) >= 1
                        and row.get("_display_paper_direct_path_row")
                    ):
                        left_endpoint = str(row.get("left_maximal", ""))
                        right_endpoint = str(row.get("right_maximal", ""))
                        path_label = str(row.get("path_label", ""))
                        skeleton_path_labels_by_endpoints.setdefault(
                            (left_endpoint, right_endpoint),
                            set(),
                        ).add(path_label)
                    base = direct_path_skeleton_base(row)
                    if base is not None:
                        skeleton_direct_path_keys.setdefault(base, []).append(
                            (direct_line_copy_record_for_row(row), dbandrep_path_copy_row_key(row))
                        )

    def skeleton_direct_path_key_for_row(row: dict[str, Any]) -> tuple[Any, ...] | None:
        base = direct_path_skeleton_base(row)
        if base is None:
            return None
        entries = skeleton_direct_path_keys.get(base, [])
        if not entries:
            return None
        distinct_keys = sorted({entry_key for _record, entry_key in entries}, key=repr)
        if len(distinct_keys) == 1:
            return distinct_keys[0]
        record = direct_line_copy_record_for_row(row)
        matched_keys = sorted(
            {entry_key for entry_record, entry_key in entries if entry_record == record},
            key=repr,
        )
        if len(matched_keys) == 1:
            return matched_keys[0]
        if int(row.get("path_dim") or -1) > 1:
            endpoint_matched_keys = sorted(
                {
                    entry_key
                    for entry_record, entry_key in entries
                    if entry_record[0] == record[0] and entry_record[2] == record[2]
                },
                key=repr,
            )
            if len(endpoint_matched_keys) == 1:
                return endpoint_matched_keys[0]
        return None

    def skeleton_direct_path_keys_contained_by_row(row: dict[str, Any]) -> list[tuple[Any, ...]]:
        base = direct_path_skeleton_base(row)
        if base is None:
            return []
        entries = skeleton_direct_path_keys.get(base, [])
        if not entries:
            return []
        record = direct_line_copy_record_for_row(row)
        return sorted(
            {
                entry_key
                for entry_record, entry_key in entries
                if direct_line_copy_record_contains(record, entry_record)
            },
            key=repr,
        )

    def row_is_boundary_carrier_of_skeleton_path(
        row: dict[str, Any],
        metadata_by_label: dict[str, dict[str, Any]],
    ) -> bool:
        if (
            int(row.get("path_dim") or -1) < 1
            or not row.get("_display_paper_direct_path_row")
        ):
            return False
        path_label = str(row.get("path_label", ""))
        metadata = metadata_by_label.get(path_label, {})
        if not isinstance(metadata, dict):
            return False
        if not str(row.get("_display_branch_identity") or ""):
            return False
        parent_path_labels = {
            str(value)
            for value in metadata.get("boundary_source_manifold_labels", []) or []
            if value is not None
        }
        if not parent_path_labels:
            return False
        left_endpoint = str(row.get("left_maximal", ""))
        right_endpoint = str(row.get("right_maximal", ""))
        skeleton_paths = skeleton_path_labels_by_endpoints.get((left_endpoint, right_endpoint), set())
        return bool(parent_path_labels & skeleton_paths)

    for group_type, prepared_rows in prepared_rows_by_group.items():
        is_skeleton_branch = str(group_type) in dbandrep_skeleton_branches
        metadata_by_label = metadata_by_group.get(str(group_type), {})
        for row in prepared_rows:
            if not isinstance(row, dict):
                continue
            key = dbandrep_path_copy_row_key(row)
            if (
                not is_skeleton_branch
                and not double_branch_has_monodromy_rows
                and row_is_same_maximal_copy_connection(row)
                and key not in skeleton_display_path_keys
            ):
                continue
            target_keys = [key]
            if not is_skeleton_branch:
                if direct_path_skeleton_base(row) is not None:
                    skeleton_key = skeleton_direct_path_key_for_row(row)
                    if (
                        skeleton_key is not None
                        and not row.get("_display_relation_copy_split")
                    ):
                        target_keys = [skeleton_key]
                    else:
                        contained_skeleton_keys = skeleton_direct_path_keys_contained_by_row(row)
                        if (
                            len(contained_skeleton_keys) > 1
                            and not row.get("_display_relation_copy_split")
                        ):
                            target_keys = contained_skeleton_keys
                        elif row_is_boundary_carrier_of_skeleton_path(row, metadata_by_label):
                            continue
                else:
                    skeleton_key = None
            else:
                skeleton_key = skeleton_direct_path_key_for_row(row)
                if skeleton_key is not None:
                    target_keys = [skeleton_key]
            incidence_key = row.get("_display_branch_incidence_key")
            if incidence_key is None:
                incidence_key = dbandrep_branch_incidence_key(row)
            for target_key in target_keys:
                branch_rows = raw_grouped.setdefault(target_key, {}).setdefault(str(group_type), {})
                if incidence_key in branch_rows:
                    branch_rows[incidence_key] = merge_equivalent_dbandrep_representative(
                        branch_rows[incidence_key],
                        row,
                    )
                else:
                    branch_rows[incidence_key] = row
    grouped_by_base: dict[
        tuple[Any, ...],
        dict[str, dict[str, dict[tuple[Any, ...], dict[str, Any]]]],
    ] = {}
    for key, rows_by_group in raw_grouped.items():
        grouped_by_base.setdefault(tuple(key[:4]), {})[str(key[4])] = rows_by_group

    def merge_raw_group_rows(
        target: dict[str, dict[tuple[Any, ...], dict[str, Any]]],
        incoming: dict[str, dict[tuple[Any, ...], dict[str, Any]]],
    ) -> None:
        for group_type, incidence_rows in incoming.items():
            target_rows = target.setdefault(group_type, {})
            for incidence_key, row in incidence_rows.items():
                if incidence_key in target_rows:
                    target_rows[incidence_key] = merge_equivalent_dbandrep_representative(
                        target_rows[incidence_key],
                        row,
                    )
                else:
                    target_rows[incidence_key] = row

    def single_only_preserve_count_split(
        rows_by_identity: dict[str, dict[str, dict[tuple[Any, ...], dict[str, Any]]]],
        split_identities: list[str],
    ) -> bool:
        if not split_identities:
            return False
        saw_row = False
        for identity in split_identities:
            rows_by_group = rows_by_identity.get(identity, {})
            if set(rows_by_group) != {"single"}:
                return False
            for row in rows_by_group.get("single", {}).values():
                if not isinstance(row, dict):
                    return False
                if int(row.get("path_dim") or -1) != 1:
                    return False
                if not row_is_copy_distinguished_line_path(row):
                    return False
                if not row_restrictions_preserve_irrep_count(row):
                    return False
            saw_row = True
        return saw_row

    normalized_raw_grouped: dict[tuple[Any, ...], dict[str, dict[tuple[Any, ...], dict[str, Any]]]] = {}
    for base_key, rows_by_identity in grouped_by_base.items():
        split_identities = sorted(identity for identity in rows_by_identity if identity)
        relation_copy_identities = [
            identity for identity in split_identities if "relation_copy=" in identity
        ]
        if split_identities and single_only_preserve_count_split(rows_by_identity, split_identities):
            out_key = (*base_key, "")
            target_rows = normalized_raw_grouped.setdefault(out_key, {})
            for rows_by_group in rows_by_identity.values():
                merge_raw_group_rows(target_rows, rows_by_group)
        elif relation_copy_identities:
            aggregate_identities = [
                identity for identity in split_identities if identity not in relation_copy_identities
            ]
            for identity in relation_copy_identities:
                out_key = (*base_key, identity)
                target_rows = normalized_raw_grouped.setdefault(out_key, {})
                merge_raw_group_rows(target_rows, rows_by_identity[identity])
                if "" in rows_by_identity:
                    merge_raw_group_rows(target_rows, rows_by_identity[""])
                for aggregate_identity in aggregate_identities:
                    merge_raw_group_rows(target_rows, rows_by_identity[aggregate_identity])
        elif split_identities:
            for identity in split_identities:
                out_key = (*base_key, identity)
                target_rows = normalized_raw_grouped.setdefault(out_key, {})
                if identity in rows_by_identity:
                    merge_raw_group_rows(target_rows, rows_by_identity[identity])
                if "" in rows_by_identity:
                    merge_raw_group_rows(target_rows, rows_by_identity[""])
        else:
            out_key = (*base_key, "")
            target_rows = normalized_raw_grouped.setdefault(out_key, {})
            for rows_by_group in rows_by_identity.values():
                merge_raw_group_rows(target_rows, rows_by_group)
    raw_grouped = normalized_raw_grouped
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for key, rows_by_group in raw_grouped.items():
        branch_rows: dict[str, dict[str, Any]] = {}
        for group_type, incidence_rows in rows_by_group.items():
            ordered = [
                incidence_rows[incidence_key]
                for incidence_key in sorted(incidence_rows, key=lambda value: repr(value))
            ]
            if not ordered:
                continue
            merged_row = ordered[0]
            for row in ordered[1:]:
                merged_row = merge_equivalent_dbandrep_representative(merged_row, row)
            branch_rows[group_type] = merged_row
        grouped[key] = branch_rows
    flagged_same_source_keys: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for key in sorted(grouped):
        row = grouped[key].get("double") or grouped[key].get("single") or {}
        if (
            isinstance(row, dict)
            and row.get("_display_redundant_same_source_target_branch_line")
            and not row_is_copy_distinguished_line_path(row)
        ):
            family_key = tuple(row.get("_display_same_source_family_key") or ())
            flagged_same_source_keys.setdefault(family_key, []).append(key)
    keep_flagged_same_source_keys = {
        keys[0]
        for keys in flagged_same_source_keys.values()
        if len(keys) > 1
    }
    for key, rows_by_group in grouped.items():
        keep_flagged = key in keep_flagged_same_source_keys
        for row in rows_by_group.values():
            if isinstance(row, dict):
                row["_display_keep_redundant_same_source_target_branch_line"] = keep_flagged
    metadata_branch = (
        bs_web.get("branches", {}).get("double")
        or bs_web.get("branches", {}).get("single")
        or {}
    )
    metadata_by_label_for_display = (
        branch_manifold_metadata(metadata_branch, {})
        if isinstance(metadata_branch, dict)
        else {}
    )
    display_source_roots = {
        root
        for rows_by_group in grouped.values()
        for row in rows_by_group.values()
        if isinstance(row, dict)
        for endpoint_key in ("left_maximal", "right_maximal")
        for root in boundary_source_roots(
            metadata_by_label_for_display,
            row.get(endpoint_key, ""),
        )
    }
    single_display_source_root = len(display_source_roots) == 1
    redundant_same_source_boundary_keys = {
        key
        for key, rows_by_group in grouped.items()
        if not single_display_source_root
        if (
            isinstance(rows_by_group.get("double"), dict)
            and rows_by_group["double"].get("_display_redundant_same_source_boundary_line_refined")
            and not rows_by_group["double"].get("_display_paper_independent_path_row")
        )
        or (
            "double" not in rows_by_group
            and rows_by_group
            and all(
                isinstance(row, dict)
                and row.get("_display_redundant_same_source_boundary_line_refined")
                and not row.get("_display_paper_independent_path_row")
                for row in rows_by_group.values()
            )
        )
    }
    qualified_grouped = {
        key: rows_by_group
        for key, rows_by_group in grouped.items()
        if key not in redundant_same_source_boundary_keys
        if grouped_same_copy_higher_dim_display_allowed(
            rows_by_group,
            metadata_by_label_for_display,
        )
        if any(
            row_qualifies_dbandrep_path_display(
                group_type,
                row,
                double_branch_has_monodromy_rows,
            )
            for group_type, row in rows_by_group.items()
        )
    }
    if isinstance(metadata_branch, dict):
        factorable_line_keys = factorable_line_display_keys(
            qualified_grouped,
            metadata_by_label_for_display,
        )
        factorable_line_keys.update(
            redundant_unbranched_line_keys_by_relation_span(qualified_grouped)
        )
    else:
        factorable_line_keys = set()
    factorable_higher_dim_keys = factorable_higher_dim_display_keys(
        qualified_grouped,
        factorable_line_keys,
    )
    visible_path_keys = [
        key
        for key in sorted(qualified_grouped)
        if key not in factorable_line_keys and key not in factorable_higher_dim_keys
    ]
    independent_family_copy_keys = redundant_independent_family_copy_keys(
        visible_path_keys,
        qualified_grouped,
        metadata_by_label_for_display,
        projected_irrep_counts_by_manifold(metadata_branch)
        if isinstance(metadata_branch, dict)
        else {},
    )
    visible_path_keys = [
        key
        for key in visible_path_keys
        if key not in independent_family_copy_keys
    ]
    higher_dim_endpoint_copy_keys = redundant_higher_dim_endpoint_copy_keys(
        visible_path_keys,
        qualified_grouped,
    )
    visible_path_keys = [
        key
        for key in visible_path_keys
        if key not in higher_dim_endpoint_copy_keys
    ]
    display_grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {
        key: dict(rows_by_group)
        for key, rows_by_group in qualified_grouped.items()
    }
    monodromy_same_copy_endpoint_labels_by_path: dict[str, set[str]] = {}
    if isinstance(metadata_branch, dict):
        for connection_row in metadata_branch.get("paper_direct_connection_rows", []) or []:
            if (
                isinstance(connection_row, dict)
                and int(connection_row.get("path_dim") or -1) == 1
                and row_is_same_maximal_copy_connection(connection_row)
                and connection_row.get("monodromy_constraint_required")
            ):
                path_label = str(connection_row.get("path_label", ""))
                endpoint = str(connection_row.get("left_maximal", ""))
                if path_label and endpoint:
                    monodromy_same_copy_endpoint_labels_by_path.setdefault(
                        path_label,
                        set(),
                    ).add(endpoint)

    def row_is_monodromy_generated_direct_family_member(row: dict[str, Any]) -> bool:
        if (
            not isinstance(row, dict)
            or int(row.get("path_dim") or -1) != 1
            or not row.get("_display_paper_direct_path_row")
            or row.get("_display_paper_independent_path_row")
            or row_is_same_maximal_copy_connection(row)
        ):
            return False
        identity = str(row.get("_display_branch_identity") or "")
        if "direct_path_orbit=" not in identity and "target_branch=" not in identity:
            return False
        if row.get("_display_preserve_absolute_endpoint_copy") or "endpoint_copy_abs=" in identity:
            return False
        endpoint_labels = monodromy_same_copy_endpoint_labels_by_path.get(
            str(row.get("path_label", "")),
            set(),
        )
        return bool(endpoint_labels) and all(
            str(row.get(f"{side}_maximal", "")) in endpoint_labels
            for side in ("left", "right")
        )

    monodromy_generated_direct_family_member_keys = {
        key
        for key in visible_path_keys
        if any(
            row_is_monodromy_generated_direct_family_member(row)
            for row in display_grouped.get(key, {}).values()
        )
    }
    if monodromy_generated_direct_family_member_keys:
        visible_path_keys = [
            key
            for key in visible_path_keys
            if key not in monodromy_generated_direct_family_member_keys
        ]
    nontrivial_copy_branch_endpoint_labels = {
        str(row.get("left_maximal", ""))
        for rows_by_group in qualified_grouped.values()
        for row in rows_by_group.values()
        if isinstance(row, dict)
        and row_is_same_maximal_copy_connection(row)
        and row_is_distinct_branching_endpoint_path(row)
    }
    nontrivial_copy_branch_endpoint_labels.update(
        str(row.get("right_maximal", ""))
        for rows_by_group in qualified_grouped.values()
        for row in rows_by_group.values()
        if isinstance(row, dict)
        and row_is_same_maximal_copy_connection(row)
        and row_is_distinct_branching_endpoint_path(row)
    )

    def merge_display_group_rows(
        target: dict[str, dict[str, Any]],
        incoming: dict[str, dict[str, Any]],
    ) -> None:
        for group_type, row in incoming.items():
            if not isinstance(row, dict):
                continue
            if group_type in target and isinstance(target[group_type], dict):
                target[group_type] = merge_dbandrep_row(target[group_type], row)
            else:
                target[group_type] = row

    def display_groups_have_compatible_overlap(
        left_rows: dict[str, dict[str, Any]],
        right_rows: dict[str, dict[str, Any]],
    ) -> bool:
        for group_type in set(left_rows) & set(right_rows):
            left_row = left_rows.get(group_type)
            right_row = right_rows.get(group_type)
            if not isinstance(left_row, dict) or not isinstance(right_row, dict):
                return False
            if display_restriction_key(left_row) != display_restriction_key(right_row):
                return False
        return True

    def merged_display_group_preview(
        left_rows: dict[str, dict[str, Any]],
        right_rows: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        merged = dict(left_rows)
        for group_type, row in right_rows.items():
            if not isinstance(row, dict):
                continue
            if group_type in merged and isinstance(merged[group_type], dict):
                merged[group_type] = merge_dbandrep_row(merged[group_type], row)
            else:
                merged[group_type] = row
        return merged

    endpoint_copy_siblings: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for key in visible_path_keys:
        stripped_identity = strip_display_endpoint_copy_identity(key[4])
        if stripped_identity == key[4]:
            continue
        endpoint_copy_siblings.setdefault((*key[:4], stripped_identity), []).append(key)

    endpoint_copy_aliases: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    visible_key_set = set(visible_path_keys)
    endpoint_copy_alias_protected_bases = {
        tuple(key[:4])
        for key in higher_dim_endpoint_copy_keys
        if str(key[4]).startswith("copy|display_endpoint_copy=")
    }

    def row_endpoint_copy_alias_must_stay_distinct(row: dict[str, Any]) -> bool:
        if isinstance(row, dict) and row.get("_display_representation_domain_copy_incidence"):
            return True
        if (
            not isinstance(row, dict)
            or not row.get("_display_endpoint_copy_branch_is_paper_distinct")
            or int(row.get("path_dim") or -1) != 1
            or not row.get("_display_paper_direct_path_row")
            or row_is_same_maximal_copy_connection(row)
        ):
            return False
        saw_endpoint_copy = False
        for side in ("left", "right"):
            copies = [
                value
                for value in row.get(f"{side}_endpoint_copy_affine_uids", []) or []
                if value is not None
            ]
            if not copies:
                continue
            endpoint = str(row.get(f"{side}_maximal", ""))
            metadata = metadata_by_label_for_display.get(endpoint, {})
            saw_endpoint_copy = True
            if (
                endpoint in nontrivial_copy_branch_endpoint_labels
                and isinstance(metadata, dict)
                and metadata.get("full_bz_boundary")
                and not metadata.get("boundary_source_labels", [])
            ):
                return True
        return False

    for base_key, sibling_keys in endpoint_copy_siblings.items():
        if (
            tuple(base_key[:4]) in endpoint_copy_alias_protected_bases
            and any(str(sibling_key[4]).startswith("copy|display_endpoint_copy=") for sibling_key in sibling_keys)
        ):
            continue
        if any(
            row_endpoint_copy_alias_must_stay_distinct(row)
            for sibling_key in sibling_keys
            for row in display_grouped.get(sibling_key, {}).values()
        ):
            continue
        if (
            base_key not in visible_key_set
            and all(
                "display_endpoint_copy=" in str(sibling_key[4])
                for sibling_key in sibling_keys
            )
            and any(
                set(display_grouped.get(sibling_key, {})) & dbandrep_skeleton_branches
                for sibling_key in sibling_keys
            )
        ):
            continue
        ordered_candidates = sorted(sibling_keys)
        if base_key in visible_key_set:
            ordered_candidates = [base_key] + [
                key for key in ordered_candidates if key != base_key
            ]
        buckets: list[tuple[tuple[Any, ...], dict[str, dict[str, Any]]]] = []
        for sibling_key in ordered_candidates:
            sibling_rows = display_grouped.get(sibling_key, {})
            placed = False
            for bucket_index, (representative_key, representative_rows) in enumerate(buckets):
                if not display_groups_have_compatible_overlap(
                    representative_rows,
                    sibling_rows,
                ):
                    continue
                if sibling_key != representative_key:
                    endpoint_copy_aliases[sibling_key] = representative_key
                buckets[bucket_index] = (
                    representative_key,
                    merged_display_group_preview(representative_rows, sibling_rows),
                )
                placed = True
                break
            if not placed:
                buckets.append((sibling_key, dict(sibling_rows)))

    for key, representative_key in endpoint_copy_aliases.items():
        merge_display_group_rows(display_grouped[representative_key], display_grouped.get(key, {}))
    if endpoint_copy_aliases:
        visible_path_keys = [
            key for key in visible_path_keys if key not in endpoint_copy_aliases
        ]

    nonmonodromy_same_copy_connection_labels_by_path: dict[str, set[str]] = {}
    if isinstance(metadata_branch, dict):
        for connection_row in metadata_branch.get("paper_direct_connection_rows", []) or []:
            if not isinstance(connection_row, dict):
                continue
            if (
                row_is_same_maximal_copy_connection(connection_row)
                and not connection_row.get("monodromy_constraint_required")
            ):
                path_label = str(connection_row.get("path_label", ""))
                endpoint = str(connection_row.get("left_maximal", ""))
                if path_label and endpoint:
                    nonmonodromy_same_copy_connection_labels_by_path.setdefault(
                        path_label,
                        set(),
                    ).add(endpoint)

    def row_has_nonmonodromy_same_copy_connection_on_path(row: dict[str, Any]) -> bool:
        path_label = str(row.get("path_label", ""))
        if not path_label:
            return False
        endpoint_labels = nonmonodromy_same_copy_connection_labels_by_path.get(path_label, set())
        return any(
            str(row.get(f"{side}_maximal", "")) in endpoint_labels
            for side in ("left", "right")
        )

    def strip_collapsible_relative_affine_identity(
        identity: object,
        row: dict[str, Any] | None = None,
    ) -> str:
        text = str(identity or "")
        if "relative_affine=" not in text or "endpoint_copy_abs=" in text:
            return text
        strip_direct_path_orbit = False
        parts = [
            part
            for part in text.split("|")
            if part and not part.startswith("relative_affine=")
            and not (strip_direct_path_orbit and part.startswith("direct_path_orbit="))
        ]
        return "|".join(parts)

    def row_relative_affine_alias_must_stay_distinct(row: dict[str, Any]) -> bool:
        if not isinstance(row, dict) or int(row.get("path_dim") or -1) != 1:
            return False
        identity = str(row.get("_display_branch_identity") or "")
        if "target_branch=" in identity:
            return True
        if "direct_path_orbit=" in identity:
            return True
        for side in ("left", "right"):
            endpoint = str(row.get(f"{side}_maximal", ""))
            if endpoint in nontrivial_copy_branch_endpoint_labels:
                return True
        return False

    direct_path_orbit_split_bases = {
        tuple(key[:4])
        for key, rows_by_group in display_grouped.items()
        for row in rows_by_group.values()
        if isinstance(row, dict)
        and (
            (
                "direct_path_orbit=" in str(row.get("_display_branch_identity") or "")
                and row_relative_affine_alias_must_stay_distinct(row)
            )
            or "target_branch=" in str(row.get("_display_branch_identity") or "")
        )
    }
    relative_affine_siblings: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for key in visible_path_keys:
        row_for_key = display_grouped.get(key, {}).get("double") or display_grouped.get(key, {}).get("single")
        stripped_identity = strip_collapsible_relative_affine_identity(
            key[4],
            row_for_key if isinstance(row_for_key, dict) else None,
        )
        if stripped_identity == key[4]:
            continue
        relative_affine_siblings.setdefault((*key[:4], stripped_identity), []).append(key)

    relative_affine_aliases: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    visible_key_set = set(visible_path_keys)
    for base_key, sibling_keys in relative_affine_siblings.items():
        if tuple(base_key[:4]) in direct_path_orbit_split_bases:
            continue
        if any(
            row_relative_affine_alias_must_stay_distinct(row)
            for sibling_key in sibling_keys
            for row in display_grouped.get(sibling_key, {}).values()
        ):
            continue
        ordered_candidates = sorted(sibling_keys)
        if base_key in visible_key_set:
            ordered_candidates = [base_key] + [
                key for key in ordered_candidates if key != base_key
            ]
        buckets: list[tuple[tuple[Any, ...], dict[str, dict[str, Any]]]] = []
        for sibling_key in ordered_candidates:
            sibling_rows = display_grouped.get(sibling_key, {})
            placed = False
            for bucket_index, (representative_key, representative_rows) in enumerate(buckets):
                if not display_groups_have_compatible_overlap(
                    representative_rows,
                    sibling_rows,
                ):
                    continue
                if sibling_key != representative_key:
                    relative_affine_aliases[sibling_key] = representative_key
                buckets[bucket_index] = (
                    representative_key,
                    merged_display_group_preview(representative_rows, sibling_rows),
                )
                placed = True
                break
            if not placed:
                buckets.append((sibling_key, dict(sibling_rows)))

    for key, representative_key in relative_affine_aliases.items():
        merge_display_group_rows(display_grouped[representative_key], display_grouped.get(key, {}))
    if relative_affine_aliases:
        visible_path_keys = [
            key for key in visible_path_keys if key not in relative_affine_aliases
        ]
    coarsened_relation_keys = display_coarsened_relation_keys(
        visible_path_keys,
        display_grouped,
        coords,
    )
    rows: list[list[str]] = []
    for key in visible_path_keys:
        if key in coarsened_relation_keys:
            continue
        row = display_grouped[key].get("double") or display_grouped[key].get("single") or {}
        if isinstance(row, dict):
            row = display_row_for_relative_affine_identity(row, key[4])
        rendered_row = [
            display_endpoint(row, "left", coords),
            combined_relation_cell(display_grouped[key], "left", irrep_lookups),
            path_display(row, coords),
            combined_relation_cell(display_grouped[key], "right", irrep_lookups),
            display_endpoint(row, "right", coords),
        ]
        rows.append(rendered_row)
    body = table(
        [
            "Maximal k-vector",
            "Compatibility relations",
            "Intermediate path",
            "Compatibility relations",
            "Maximal k-vector",
        ],
        rows,
    )

    mono_grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    point_mono_grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    monodromy_labels_with_rows: set[tuple[str, str]] = set()
    monodromy_endpoint_metadata: dict[str, dict[str, Any]] = {}
    path_dims = monodromy_path_dims(bs_web)
    global_nonroot_monodromy_paths: set[str] = set()
    seen_monodromy_constraints: set[tuple[Any, ...]] = set()
    seen_point_monodromy_constraints: set[tuple[Any, ...]] = set()
    for group_type, branch in bs_web.get("branches", {}).items():
        if not isinstance(branch, dict):
            continue
        audit_branch = None
        if isinstance(audit, dict):
            audit_branch = audit.get("branches", {}).get(str(group_type), {})
        metadata_by_label = branch_manifold_metadata(branch, audit_bs_for_group(audit, str(group_type)))
        global_nonroot_monodromy_paths.update(
            nonroot_monodromy_paths_for_branch(branch, audit_branch, metadata_by_label)
        )
    for group_type, branch in bs_web.get("branches", {}).items():
        if not isinstance(branch, dict):
            continue
        audit_branch = None
        if isinstance(audit, dict):
            audit_branch = audit.get("branches", {}).get(str(group_type), {})
        metadata_by_label = branch_manifold_metadata(branch, audit_bs_for_group(audit, str(group_type)))
        for endpoint_label, metadata in metadata_by_label.items():
            if isinstance(metadata, dict):
                monodromy_endpoint_metadata.setdefault(str(endpoint_label), metadata)
        reciprocal_endpoint_labels = reciprocal_period_endpoint_labels(metadata_by_label)
        multi_source_reciprocal_endpoint_labels = multi_source_reciprocal_period_endpoint_labels(metadata_by_label)
        wigner_face_endpoint_labels = wigner_seitz_face_endpoint_labels(metadata_by_label)
        projection_auxiliary_labels = {
            str(value)
            for value in branch.get("paper_projection_auxiliary_manifolds", [])
            if value is not None
        }
        carrier_roots = carrier_root_label_by_path(branch)
        for row in monodromy_rows_for_branch(branch, audit_branch):
            if not isinstance(row, dict):
                continue
            if monodromy_constraint_is_identity(row):
                continue
            constraint_key = monodromy_constraint_key(row, str(group_type))
            if constraint_key in seen_monodromy_constraints:
                continue
            seen_monodromy_constraints.add(constraint_key)
            lhs = row.get("lhs_terms", [])
            rhs = row.get("rhs_terms", [])
            left_label = term_k_label(lhs) or ""
            right_label = term_k_label(rhs) or left_label
            base_label = left_label or right_label
            for derivation in monodromy_derivations_for_display(
                row,
                base_label,
                multi_source_reciprocal_endpoint_labels,
                branch,
            ):
                branch_key = parse_branch_key(derivation.get("paper_branch_key")) if isinstance(derivation, dict) else {}
                path_label = monodromy_display_path_label_for_derivation(
                    branch,
                    base_label,
                    monodromy_path_label_for_derivation(row, derivation),
                    branch_key,
                )
                inferred_boundary_path = False
                if not path_label:
                    path_label = boundary_line_path_label_for_point(metadata_by_label, base_label)
                    inferred_boundary_path = bool(path_label)
                is_carrier_root = carrier_roots.get(path_label) == base_label
                path_dim = path_dims.get(path_label, -1)
                if (
                    base_label in wigner_face_endpoint_labels
                    and base_label not in projection_auxiliary_labels
                    and reciprocal_endpoint_labels
                    and not projection_auxiliary_labels
                    and not multi_source_reciprocal_endpoint_labels
                    and not is_carrier_root
                    and monodromy_derivation_has_path_data(derivation)
                ):
                    continue
                branch_identity = monodromy_display_branch_identity(
                    branch,
                    metadata_by_label,
                    base_label,
                    path_label,
                    branch_key,
                )
                connection = h(row.get("constraint", ""))
                if isinstance(lhs, list) or isinstance(rhs, list):
                    connection = format_expression_terms(lhs, group_type) + "&harr;" + format_expression_terms(rhs, group_type)
                left_coord = branch_key.get("left", "")
                right_coord = branch_key.get("right", "")
                display_key = (left_label, left_coord, path_label, right_label, right_coord, 0)
                if base_label in multi_source_reciprocal_endpoint_labels:
                    group_key: tuple[Any, ...] = (left_label, path_label, right_label, branch_identity, 0)
                else:
                    group_key = display_key
                entry = mono_grouped.setdefault(group_key, {"display_key": display_key, "items": []})
                item = (str(group_type), connection)
                if item not in entry["items"]:
                    entry["items"].append(item)
                if base_label:
                    monodromy_labels_with_rows.add((str(group_type), base_label))
        for split_row in split_copy_monodromy_display_rows(branch, audit_bs_for_group(audit, str(group_type))):
            left_label = str(split_row.get("left_label", ""))
            right_label = str(split_row.get("right_label", ""))
            irreps = [str(value) for value in split_row.get("irreps", []) or []]
            if not left_label or not right_label or not irreps:
                continue
            if left_label == right_label:
                continue
            constraint_key = (
                str(group_type),
                tuple(sorted((left_label, right_label))),
                tuple(sorted(irreps)),
            )
            if constraint_key in seen_point_monodromy_constraints:
                continue
            seen_point_monodromy_constraints.add(constraint_key)
            display_key = (left_label, right_label)
            entry = point_mono_grouped.setdefault(display_key, {"display_key": display_key, "items": []})
            connection = "<br>".join(
                label_html(left_label, group_type=str(group_type), irrep=irrep)
                + "&harr;"
                + label_html(right_label, group_type=str(group_type), irrep=irrep)
                for irrep in irreps
            )
            item = (str(group_type), connection)
            if item not in entry["items"]:
                entry["items"].append(item)
            monodromy_labels_with_rows.add((str(group_type), left_label))
            monodromy_labels_with_rows.add((str(group_type), right_label))
    mono_rows: list[list[str]] = []
    entries = sorted(
        mono_grouped.values(),
        key=lambda entry: (
            k_label_sort_key(entry["display_key"][0]),
            entry["display_key"][1],
            k_label_sort_key(entry["display_key"][3]),
            entry["display_key"][4],
            entry["display_key"][2],
            entry["display_key"][5],
        ),
    )
    for entry in entries:
        key = entry["display_key"]
        left_label, left_coord, path_label, right_label, right_coord, _display_index = key
        items = entry["items"]
        connections = "<br>".join(connection for _group_type, connection in items)
        display_group = items[0][0] if items else "single"
        mono_rows.append(
            [
                monodromy_endpoint_cell(left_label, coords, coord=left_coord, group_type=display_group) if left_label else "",
                label_html(path_label, group_type=display_group) if path_label else "",
                monodromy_endpoint_cell(right_label, coords, coord=right_coord, group_type=display_group) if right_label else "",
                connections,
            ]
        )
    if mono_rows:
        body += "<center><h3 class=\"darkblue\">Monodromy constraints</h3></center>"
        body += table(["Maximal k-vector", "Intermediate path", "Maximal k-vector", "Connections"], mono_rows)
    point_mono_rows: list[list[str]] = []
    point_entries = sorted(
        point_mono_grouped.values(),
        key=lambda entry: (
            k_label_sort_key(entry["display_key"][0]),
            str(entry["display_key"][1]),
            k_label_sort_key(entry["display_key"][2] if len(entry["display_key"]) > 2 else entry["display_key"][1]),
            str(entry["display_key"][3] if len(entry["display_key"]) > 3 else ""),
        ),
    )
    for entry in point_entries:
        display_key = entry["display_key"]
        if len(display_key) == 4:
            left_label, left_coord, right_label, right_coord = display_key
        else:
            left_label, right_label = display_key
            left_coord = ""
            right_coord = ""
        items = entry["items"]
        connections = "<br>".join(connection for _group_type, connection in items)
        point_mono_rows.append(
            [
                monodromy_endpoint_cell(left_label, coords, coord=left_coord, group_type="single") if left_label else "",
                monodromy_endpoint_cell(right_label, coords, coord=right_coord, group_type="single") if right_label else "",
                connections,
            ]
        )
    if point_mono_rows:
        if not mono_rows:
            body += "<center><h3 class=\"darkblue\">Monodromy constraints</h3></center>"
        body += table(["Maximal k-vector", "Maximal k-vector", "Connections"], point_mono_rows)
    return page(f"Self-computed DBANDREP-style output for SSG {label}", body)


def canonical_paper_path_rows(
    branch: dict[str, Any],
    *,
    group_type: str,
    irrep_lookup: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_base: dict[tuple[str, str, str], dict[str, Any]] = {}
    display_rows = branch.get("dbandrep_display_rows") or branch.get("dbandrep_compatibility_rows", [])
    if not isinstance(display_rows, list):
        display_rows = []
    for row in display_rows:
        if not isinstance(row, dict):
            continue
        if int(row.get("path_dim") or -1) < 1:
            continue
        if str(row.get("left_maximal", "")) == str(row.get("right_maximal", "")):
            continue
        if not row_preserves_subduction_dimensions(row, group_type, irrep_lookup):
            continue
        key = (
            str(row.get("left_maximal", "")),
            str(row.get("path_label", "")),
            str(row.get("right_maximal", "")),
        )
        if key not in rows_by_base:
            rows_by_base[key] = row
            continue
        rows_by_base[key] = min(
            (rows_by_base[key], row),
            key=canonical_paper_row_sort_key,
        )
    return sorted(rows_by_base.values(), key=canonical_paper_row_sort_key)


def canonical_paper_row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("left_maximal", "")),
        str(row.get("path_label", "")),
        str(row.get("right_maximal", "")),
        int(row.get("path_dim") or -1),
        tuple(str(value) for value in row.get("shared_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(str(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        int(row.get("compatibility_relation_set_count") or 1),
        bool(row.get("monodromy_constraint_required", False)),
    )


def canonical_paper_row_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        k_label_sort_key(str(row.get("left_maximal", ""))),
        k_label_sort_key(str(row.get("right_maximal", ""))),
        int(row.get("path_dim") or -1),
        k_label_sort_key(str(row.get("path_label", ""))),
        tuple(affine_sort_key(value) for value in row.get("shared_copy_affine_uids", []) or []),
        tuple(affine_sort_key(value) for value in row.get("left_endpoint_copy_affine_uids", []) or []),
        tuple(affine_sort_key(value) for value in row.get("right_endpoint_copy_affine_uids", []) or []),
        int(row.get("compatibility_relation_set_count") or 1),
    )


def canonical_dbandrep_rows_by_key(
    bs_web: dict[str, Any],
    audit: dict[str, Any] | None = None,
) -> dict[tuple[Any, ...], dict[str, dict[str, Any]]]:
    grouped: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for group_type, branch in bs_web.get("branches", {}).items():
        if not isinstance(branch, dict):
            continue
        irrep_lookup = irrep_dimension_lookup_from_audit(audit, str(group_type))
        for paper_row in canonical_paper_path_rows(
            branch,
            group_type=str(group_type),
            irrep_lookup=irrep_lookup,
        ):
            realized = merged_realization_row_for_paper_record(branch, paper_row)
            grouped.setdefault(canonical_paper_row_key(paper_row), {})[str(group_type)] = realized
    return grouped


def canonical_representative_row(rows_by_group: dict[str, dict[str, Any]]) -> dict[str, Any]:
    for group_type in ("double", "single"):
        row = rows_by_group.get(group_type)
        if isinstance(row, dict):
            return row
    return {}


def canonical_monodromy_rows(
    bs_web: dict[str, Any],
    audit: dict[str, Any] | None,
) -> list[list[str]]:
    rows_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for group_type, branch in bs_web.get("branches", {}).items():
        if not isinstance(branch, dict):
            continue
        audit_branch = None
        if isinstance(audit, dict):
            audit_branch = audit.get("branches", {}).get(str(group_type), {})
        for row in monodromy_rows_for_branch(branch, audit_branch):
            if not isinstance(row, dict):
                continue
            if monodromy_constraint_is_identity(row):
                continue
            lhs = row.get("lhs_terms", [])
            rhs = row.get("rhs_terms", [])
            left_label = term_k_label(lhs) or ""
            right_label = term_k_label(rhs) or left_label
            path_labels = [
                str(value)
                for value in row.get("path_labels", []) or []
                if value is not None
            ]
            if not path_labels:
                path_labels = sorted(
                    {
                        str(derivation.get("paper_path_label"))
                        for derivation in row.get("derivations", []) or []
                        if isinstance(derivation, dict)
                        and derivation.get("paper_path_label") is not None
                    },
                    key=k_label_sort_key,
                )
            key = (
                str(group_type),
                expression_terms_key(lhs),
                expression_terms_key(rhs),
                tuple(path_labels),
            )
            if key in rows_by_key:
                continue
            rows_by_key[key] = {
                "group_type": str(group_type),
                "left_label": left_label,
                "right_label": right_label,
                "path_labels": path_labels,
                "connection": format_expression_terms(lhs, str(group_type))
                + "&harr;"
                + format_expression_terms(rhs, str(group_type)),
            }
    out: list[list[str]] = []
    for entry in sorted(
        rows_by_key.values(),
        key=lambda item: (
            k_label_sort_key(str(item["left_label"])),
            k_label_sort_key(str(item["right_label"])),
            tuple(k_label_sort_key(label) for label in item["path_labels"]),
            str(item["group_type"]),
        ),
    ):
        group_type = str(entry["group_type"])
        out.append(
            [
                label_html(str(entry["left_label"]), group_type=group_type) if entry["left_label"] else "",
                "<br>".join(
                    label_html(path_label, group_type=group_type)
                    for path_label in entry["path_labels"]
                ),
                label_html(str(entry["right_label"]), group_type=group_type) if entry["right_label"] else "",
                str(entry["connection"]),
            ]
        )
    return out


def render_dbandrep(
    label: str,
    bs_web: dict[str, Any],
    ebr_web: dict[str, Any],
    audit: dict[str, Any] | None = None,
) -> str:
    coords = build_k_coord_map(bs_web, ebr_web)
    irrep_lookups = {
        group_type: irrep_dimension_lookup_from_audit(audit, group_type)
        for group_type in ("single", "double")
    }
    grouped = canonical_dbandrep_rows_by_key(bs_web, audit)
    body_rows: list[list[str]] = []
    for _key, rows_by_group in sorted(
        grouped.items(),
        key=lambda item: canonical_paper_row_sort_key(canonical_representative_row(item[1])),
    ):
        row = canonical_representative_row(rows_by_group)
        body_rows.append(
            [
                display_endpoint(row, "left", coords),
                combined_relation_cell(rows_by_group, "left", irrep_lookups),
                path_display(row, coords),
                combined_relation_cell(rows_by_group, "right", irrep_lookups),
                display_endpoint(row, "right", coords),
            ]
        )
    body = table(
        [
            "Maximal k-vector",
            "Compatibility relations",
            "Intermediate path",
            "Compatibility relations",
            "Maximal k-vector",
        ],
        body_rows,
    )
    mono_rows = canonical_monodromy_rows(bs_web, audit)
    if mono_rows:
        body += "<center><h3 class=\"darkblue\">Monodromy constraints</h3></center>"
        body += table(
            ["Maximal k-vector", "Intermediate path", "Maximal k-vector", "Connections"],
            mono_rows,
        )
    return page(f"Canonical PRE DBANDREP output for SSG {label}", body)


def format_expression_terms(terms: Any, group_type: str) -> str:
    if not isinstance(terms, list):
        return ""
    out: list[str] = []
    for term in terms:
        if isinstance(term, dict):
            coeff = int(term.get("coefficient", term.get("multiplicity", 1)) or 1)
            variable = str(term.get("variable_label", term.get("label", "")))
        else:
            coeff = 1
            variable = str(term)
        if ":" in variable:
            k_label, ir = variable.split(":", 1)
            rendered = label_html(k_label, group_type=group_type, irrep=ir)
        else:
            rendered = h(variable)
        out.append(rendered if coeff == 1 else f"{coeff}{rendered}")
    return " + ".join(out)


def term_k_label(terms: Any) -> str | None:
    if not isinstance(terms, list):
        return None
    for term in terms:
        variable = ""
        if isinstance(term, dict):
            variable = str(term.get("variable_label", term.get("label", "")))
        else:
            variable = str(term)
        if ":" in variable:
            return variable.split(":", 1)[0]
    return None


def indicator_k_labels(indicator: dict[str, Any]) -> list[str]:
    labels: set[str] = set()
    for branch in indicator.get("branches", {}).values():
        if not isinstance(branch, dict):
            continue
        for variable in branch.get("variables", []):
            if not isinstance(variable, dict):
                continue
            if variable.get("is_maximal", True) is False:
                continue
            k_label = variable.get("k_label") or variable.get("paper_manifold") or variable.get("manifold")
            if k_label is not None:
                labels.add(str(k_label))
    return sorted(labels, key=k_label_sort_key)


def k_label_sort_key(label: str) -> tuple[str, int | str]:
    symbol, sub = parse_label(label)
    return symbol, int(sub) if sub.isdigit() else sub


def position_has_antiunitary_only_site_generator(position: dict[str, Any]) -> bool:
    ops = position.get("site_symmetry_ops", [])
    if not isinstance(ops, list):
        return False
    has_antiunitary = False
    has_nontrivial_unitary = False
    for op in ops:
        if not isinstance(op, dict):
            continue
        if bool(op.get("time_reversal", False)):
            has_antiunitary = True
        elif str(op.get("kind") or "") != "identity":
            has_nontrivial_unitary = True
    return has_antiunitary and not has_nontrivial_unitary


def position_has_antiunitary_site_generator(position: dict[str, Any]) -> bool:
    ops = position.get("site_symmetry_ops", [])
    if not isinstance(ops, list):
        return False
    return any(isinstance(op, dict) and bool(op.get("time_reversal", False)) for op in ops)


def site_irrep_labels_by_letter(branch: dict[str, Any]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    site_entries = branch.get("site_irreps", {}).get("wyckoff_site_irreps", [])
    if not isinstance(site_entries, list):
        return out
    for site_entry in site_entries:
        if not isinstance(site_entry, dict):
            continue
        letter = str(site_entry.get("letter") or "")
        irreps = site_entry.get("irreps", [])
        if not letter or not isinstance(irreps, list):
            continue
        for irrep in irreps:
            if not isinstance(irrep, dict):
                continue
            label = str(irrep.get("label") or "")
            if label:
                out.setdefault(letter, []).append(label)
    return out


def ebr_vector_signature_for_letter(
    vectors: dict[tuple[str, str], tuple[int, ...]],
    irrep_labels_by_letter: dict[str, list[str]],
    letter: str,
) -> tuple[tuple[int, ...], ...]:
    signature: list[tuple[int, ...]] = []
    for site_irrep in irrep_labels_by_letter.get(letter, []):
        vector = vectors.get((letter, site_irrep))
        if vector is not None:
            signature.append(vector)
    return tuple(sorted(signature))


def displayed_zero_dim_sites_are_proper_rotational(
    positions: list[Any],
    display_letters: set[str],
    dimensions: dict[str, int],
) -> bool:
    found = False
    for position in positions:
        if not isinstance(position, dict) or position.get("letter") is None:
            continue
        letter = str(position["letter"])
        if letter not in display_letters or dimensions.get(letter, 0) != 0:
            continue
        found = True
        site = str(position.get("site_symmetry") or position.get("site_symmetry_custom") or "")
        if "m" in site or "/" in site or "'" in site or re.search(r"(^|[\s*])-1($|[\s*])", site):
            return False
    return found


def displayed_zero_dim_sites_include_proper_rotational(
    positions: list[Any],
    display_letters: set[str],
    dimensions: dict[str, int],
) -> bool:
    for position in positions:
        if not isinstance(position, dict) or position.get("letter") is None:
            continue
        letter = str(position["letter"])
        if letter not in display_letters or dimensions.get(letter, 0) != 0:
            continue
        site = str(position.get("site_symmetry") or position.get("site_symmetry_custom") or "")
        if "m" not in site and "/" not in site and "'" not in site and not re.search(r"(^|[\s*])-1($|[\s*])", site):
            return True
    return False


def coordinate_parts(value: Any) -> list[str]:
    text = str(value or "")
    return [part.strip() for part in text.split(",") if part.strip()]


def coordinate_part_is_free(value: str) -> bool:
    return bool(re.search(r"[a-zA-Z]", str(value)))


def parse_affine_coordinate_part(value: str) -> tuple[dict[str, Fraction], Fraction] | None:
    text = str(value or "").replace(" ", "")
    if not text:
        return None
    coeffs: dict[str, Fraction] = {}
    const = Fraction(0)
    for token in re.findall(r"[+-]?[^+-]+", text):
        if not token:
            continue
        variable_match = re.fullmatch(
            r"([+-]?(?:\d+(?:/\d+)?)?)\*?([A-Za-z]+)",
            token,
        )
        if variable_match:
            raw_coeff, variable = variable_match.groups()
            if raw_coeff in ("", "+"):
                coeff = Fraction(1)
            elif raw_coeff == "-":
                coeff = Fraction(-1)
            else:
                coeff = Fraction(raw_coeff)
            coeffs[variable] = coeffs.get(variable, Fraction(0)) + coeff
            continue
        try:
            const += Fraction(token)
        except Exception:
            return None
    coeffs = {variable: coeff for variable, coeff in coeffs.items() if coeff}
    return coeffs, const


def fraction_is_integer(value: Fraction) -> bool:
    return value.denominator == 1


def line_contains_point_coordinate(line_coordinate: Any, point_coordinate: Any) -> bool:
    line_parts = coordinate_parts(line_coordinate)
    point_parts = coordinate_parts(point_coordinate)
    if len(line_parts) != len(point_parts) or not line_parts:
        return False
    equations: list[tuple[dict[str, Fraction], Fraction]] = []
    for line_part, point_part in zip(line_parts, point_parts):
        parsed_line = parse_affine_coordinate_part(line_part)
        parsed_point = parse_affine_coordinate_part(point_part)
        if parsed_line is None or parsed_point is None:
            return False
        line_coeffs, line_const = parsed_line
        point_coeffs, point_const = parsed_point
        if point_coeffs:
            return False
        equations.append((line_coeffs, point_const - line_const))

    variables = sorted({variable for coeffs, _rhs in equations for variable in coeffs})
    if not variables:
        return all(fraction_is_integer(rhs) for _coeffs, rhs in equations)
    if len(variables) != 1:
        return False
    variable = variables[0]
    required_residue: Fraction | None = None
    for coeffs, rhs in equations:
        coeff = coeffs.get(variable, Fraction(0))
        if not coeff:
            if not fraction_is_integer(rhs):
                return False
            continue
        if coeff not in (Fraction(1), Fraction(-1)):
            return False
        residue = rhs / coeff
        if required_residue is None:
            required_residue = residue
        elif not fraction_is_integer(residue - required_residue):
            return False
    return True



def line_contains_displayed_proper_zero_site(
    line_position: dict[str, Any],
    positions: list[Any],
    display_letters: set[str],
    dimensions: dict[str, int],
) -> bool:
    line_coordinate = line_position.get("representative_coordinate")
    for position in positions:
        if not isinstance(position, dict) or position.get("letter") is None:
            continue
        letter = str(position["letter"])
        if letter not in display_letters or dimensions.get(letter, 0) != 0:
            continue
        site = str(position.get("site_symmetry") or position.get("site_symmetry_custom") or "")
        if "m" in site or "/" in site or "'" in site or re.search(r"(^|[\s*])-1($|[\s*])", site):
            continue
        if line_contains_point_coordinate(line_coordinate, position.get("representative_coordinate")):
            return True
    return False


def displayed_zero_dim_sites_have_primitive_multiplicity(
    positions: list[Any],
    display_letters: set[str],
    dimensions: dict[str, int],
) -> bool:
    found = False
    for position in positions:
        if not isinstance(position, dict) or position.get("letter") is None:
            continue
        letter = str(position["letter"])
        if letter not in display_letters or dimensions.get(letter, 0) != 0:
            continue
        found = True
        if int(position.get("multiplicity", 0) or 0) != 1:
            return False
    return found


def branch_conventional_lattice(branch: dict[str, Any]) -> str:
    try:
        lattice, _basis = identify_sg_lattice(int(branch.get("sgnum")))
    except Exception:
        return ""
    return str(lattice).upper()


def branch_has_centered_conventional_lattice(branch: dict[str, Any]) -> bool:
    lattice = branch_conventional_lattice(branch)
    return bool(lattice) and lattice != "P"


def branch_has_single_centering_translation(branch: dict[str, Any]) -> bool:
    return branch_conventional_lattice(branch) in {"A", "B", "C"}


def branch_has_antiunitary_symmetry(branch: dict[str, Any]) -> bool:
    parts = str(branch.get("ssgnum") or "").split(".")
    if len(parts) >= 2:
        try:
            return int(parts[1]) != 1
        except Exception:
            pass
    positions = branch.get("real_space_wyckoff", {}).get("wyckoff_positions", [])
    if isinstance(positions, list):
        for position in positions:
            if not isinstance(position, dict):
                continue
            ops = position.get("site_symmetry_ops", [])
            if isinstance(ops, list) and any(
                isinstance(op, dict) and bool(op.get("time_reversal", False))
                for op in ops
            ):
                return True
            for key in ("site_symmetry", "site_symmetry_custom", "unitary_site_symmetry"):
                if "'" in str(position.get(key) or ""):
                    return True
    site_entries = branch.get("site_irreps", {}).get("wyckoff_site_irreps", [])
    if isinstance(site_entries, list):
        for site_entry in site_entries:
            if not isinstance(site_entry, dict):
                continue
            for key in ("site_symmetry", "site_symmetry_custom", "unitary_site_symmetry"):
                if "'" in str(site_entry.get(key) or ""):
                    return True
    return False


def site_record_has_antiunitary_symmetry(*records: dict[str, Any]) -> bool:
    for record in records:
        if not isinstance(record, dict):
            continue
        ops = record.get("site_symmetry_ops", [])
        if isinstance(ops, list) and any(
            isinstance(op, dict) and bool(op.get("time_reversal", False))
            for op in ops
        ):
            return True
        for key in ("site_symmetry", "site_symmetry_custom", "unitary_site_symmetry"):
            if "'" in str(record.get(key) or ""):
                return True
    return False


def has_matching_displayed_antiunitary_source(
    letter: str,
    display_letters: set[str],
    position_by_letter: dict[str, dict[str, Any]],
) -> bool:
    position = position_by_letter.get(letter, {})
    if not isinstance(position, dict):
        return False
    try:
        multiplicity = int(position.get("multiplicity", 0) or 0)
        dimension = int(position.get("dimension", 0) or 0)
    except Exception:
        return False
    for other_letter in display_letters:
        if other_letter == letter:
            continue
        other_position = position_by_letter.get(other_letter, {})
        if not isinstance(other_position, dict):
            continue
        try:
            other_multiplicity = int(other_position.get("multiplicity", 0) or 0)
            other_dimension = int(other_position.get("dimension", 0) or 0)
        except Exception:
            continue
        if (
            other_multiplicity == multiplicity
            and other_dimension == dimension
            and site_record_has_antiunitary_symmetry(other_position)
        ):
            return True
    return False


def display_wyckoff_letters(branch: dict[str, Any]) -> set[str]:
    positions = branch.get("real_space_wyckoff", {}).get("wyckoff_positions", [])
    if not isinstance(positions, list) or not positions:
        return set()
    stabilizers: dict[str, set[int]] = {}
    dimensions: dict[str, int] = {}
    for position in positions:
        if (
            not isinstance(position, dict)
            or position.get("letter") is None
            or not isinstance(position.get("stabilizer_operation_indices"), list)
        ):
            continue
        letter = str(position["letter"])
        stabilizers[letter] = {
            int(index) for index in position["stabilizer_operation_indices"]
        }
        dimensions[letter] = int(position.get("dimension", 0) or 0)
    if stabilizers:
        return {
            letter
            for letter, stabilizer in stabilizers.items()
            if not any(
                stabilizer < other_stabilizer
                and dimensions.get(letter, 0) > dimensions.get(other_letter, 0)
                for other_letter, other_stabilizer in stabilizers.items()
                if other_letter != letter
            )
        }
    return {
        str(position["letter"])
        for position in positions
        if isinstance(position, dict)
        and position.get("letter") is not None
    }


def wyckoff_multiplicity_by_letter(branch: dict[str, Any]) -> dict[str, int]:
    positions = branch.get("real_space_wyckoff", {}).get("wyckoff_positions", [])
    out: dict[str, int] = {}
    if isinstance(positions, list):
        for position in positions:
            if not isinstance(position, dict) or position.get("letter") is None:
                continue
            try:
                out[str(position["letter"])] = int(position.get("multiplicity", 0))
            except Exception:
                pass
    return out


def wyckoff_position_by_letter(branch: dict[str, Any]) -> dict[str, dict[str, Any]]:
    positions = branch.get("real_space_wyckoff", {}).get("wyckoff_positions", [])
    out: dict[str, dict[str, Any]] = {}
    if isinstance(positions, list):
        for position in positions:
            if isinstance(position, dict) and position.get("letter") is not None:
                out[str(position["letter"])] = position
    return out


def ebr_vectors_for_branch(branch: dict[str, Any]) -> dict[tuple[str, str], tuple[int, ...]]:
    vectors: dict[tuple[str, str], list[int]] = {}
    for k_entry in branch.get("k_labels", []) or []:
        if not isinstance(k_entry, dict):
            continue
        irreps = k_entry.get("irreps", [])
        if not isinstance(irreps, list):
            continue
        irrep_count = len(irreps)
        entries_by_source: dict[tuple[str, str], list[int]] = {}
        for ebr in k_entry.get("wyckoff_ebrs", []) or []:
            if not isinstance(ebr, dict):
                continue
            letter = str(ebr.get("wyckoff_letter", ""))
            site_irrep = str(ebr.get("site_irrep", ""))
            multiplicities = ebr.get("multiplicities", [])
            if not letter or not site_irrep or not isinstance(multiplicities, list):
                continue
            entries_by_source[(letter, site_irrep)] = [
                int(value) for value in multiplicities[:irrep_count]
            ]
        all_sources = set(vectors) | set(entries_by_source)
        for source in all_sources:
            vectors.setdefault(source, [])
            vectors[source].extend(entries_by_source.get(source, [0] * irrep_count))
    return {source: tuple(vector) for source, vector in vectors.items()}


def vector_leq(left: tuple[int, ...], right: tuple[int, ...]) -> bool:
    return len(left) == len(right) and all(left[idx] <= right[idx] for idx in range(len(left)))


def vector_subtract(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(left[idx] - right[idx] for idx in range(len(left)))


def is_proper_nonnegative_sum(
    target: tuple[int, ...],
    source_vectors: list[tuple[int, ...]],
) -> bool:
    if not target or not any(target):
        return False
    candidates = [
        vector
        for vector in source_vectors
        if vector
        and vector != target
        and any(vector)
        and vector_leq(vector, target)
    ]
    candidates.sort(key=lambda vector: (sum(vector), vector), reverse=True)
    memo: set[tuple[tuple[int, ...], int, int]] = set()

    def search(remaining: tuple[int, ...], start: int, used: int) -> bool:
        if not any(remaining):
            return used >= 2
        state = (remaining, start, min(used, 2))
        if state in memo:
            return False
        for idx in range(start, len(candidates)):
            candidate = candidates[idx]
            if vector_leq(candidate, remaining) and search(
                vector_subtract(remaining, candidate),
                idx,
                used + 1,
            ):
                return True
        memo.add(state)
        return False

    return search(target, 0, 0)


def is_nonprimitive_multiple_of_source_vector(
    target: tuple[int, ...],
    source_entries: list[tuple[tuple[str, str], tuple[int, ...], int, int]],
    target_key: tuple[str, str],
) -> bool:
    if not target or not any(target):
        return False
    for key, vector, _dimension, _multiplicity in source_entries:
        if key == target_key or not vector or not any(vector):
            continue
        if len(vector) != len(target) or vector == target:
            continue
        multiplier: int | None = None
        valid = True
        for left, right in zip(target, vector):
            if right == 0:
                if left != 0:
                    valid = False
                    break
                continue
            if left % right != 0:
                valid = False
                break
            ratio = left // right
            if ratio <= 1:
                valid = False
                break
            if multiplier is None:
                multiplier = ratio
            elif multiplier != ratio:
                valid = False
                break
        if valid and multiplier is not None and multiplier > 1:
            return True
    return False


def is_proper_nonnegative_sum_from_entries(
    target: tuple[int, ...],
    source_entries: list[tuple[tuple[str, str], tuple[int, ...], int, int]],
) -> bool:
    return is_proper_nonnegative_sum(target, [entry[1] for entry in source_entries])


def annotate_decomposable_source_columns(
    branch: dict[str, Any],
    columns: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    vectors = ebr_vectors_for_branch(branch)
    if not vectors:
        return columns
    source_entries = [
        (
            (str(column["wyckoff_letter"]), str(column["site_irrep"])),
            vectors[(str(column["wyckoff_letter"]), str(column["site_irrep"]))],
            int(column.get("wyckoff_dimension", 0) or 0),
            int(column.get("wyckoff_multiplicity", 0) or 0),
        )
        for column in columns
        if (str(column["wyckoff_letter"]), str(column["site_irrep"])) in vectors
    ]
    out: list[dict[str, Any]] = []
    for column in columns:
        key = (str(column["wyckoff_letter"]), str(column["site_irrep"]))
        vector = vectors.get(key)
        is_source_reducible = (
            vector is not None
            and is_proper_nonnegative_sum(
                vector,
                [entry[1] for entry in source_entries if entry[0] != key],
            )
        )
        wyckoff_dimension = int(column.get("wyckoff_dimension", 0) or 0)
        wyckoff_multiplicity = int(column.get("wyckoff_multiplicity", 0) or 0)
        site_irrep_dimension = int(column.get("site_irrep_dimension", 1) or 1)
        has_lower_dimensional_decomposition = (
            vector is not None
            and wyckoff_dimension > 0
            and is_proper_nonnegative_sum_from_entries(
                vector,
                [
                    entry
                    for entry in source_entries
                    if entry[0] != key and entry[2] < wyckoff_dimension
                ],
            )
        )
        has_same_multiplicity_decomposition = (
            vector is not None
            and is_proper_nonnegative_sum_from_entries(
                vector,
                [
                    entry
                    for entry in source_entries
                    if entry[0] != key and entry[3] == wyckoff_multiplicity
                ],
            )
        )
        has_positive_dimensional_decomposition = (
            vector is not None
            and is_proper_nonnegative_sum_from_entries(
                vector,
                [
                    entry
                    for entry in source_entries
                    if entry[0] != key and entry[2] > 0
                ],
            )
        )
        is_nonprimitive_source_multiple = (
            vector is not None
            and is_nonprimitive_multiple_of_source_vector(vector, source_entries, key)
        )
        if (
            vector is not None
            and is_source_reducible
            and (
                (
                    wyckoff_dimension == 0
                    and (
                        site_irrep_dimension > 1
                        or has_same_multiplicity_decomposition
                        or has_positive_dimensional_decomposition
                    )
                )
                or has_lower_dimensional_decomposition
            )
        ):
            continue
        column = dict(column)
        column["is_decomposable"] = bool(is_source_reducible)
        if is_source_reducible and is_nonprimitive_source_multiple:
            column["decomposable_status"] = ""
        out.append(column)
    return out


def source_columns_for_dsitesym(ebr_web: dict[str, Any]) -> list[dict[str, Any]]:
    branches = ebr_web.get("branches", {})
    columns: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for group_type in ("single", "double"):
        branch = branches.get(group_type)
        if not isinstance(branch, dict):
            continue
        display_letters = display_wyckoff_letters(branch)
        multiplicity_by_letter = wyckoff_multiplicity_by_letter(branch)
        position_by_letter = wyckoff_position_by_letter(branch)
        site_entries = branch.get("site_irreps", {}).get("wyckoff_site_irreps", [])
        if not isinstance(site_entries, list):
            continue
        for site_entry in site_entries:
            if not isinstance(site_entry, dict):
                continue
            letter = str(site_entry.get("letter", ""))
            if display_letters and letter not in display_letters:
                continue
            irreps = site_entry.get("irreps", [])
            if not isinstance(irreps, list):
                continue
            for irrep in irreps:
                if not isinstance(irrep, dict):
                    continue
                position = position_by_letter.get(letter, {})
                site_irrep = str(irrep.get("label", ""))
                site_dim = int(irrep.get("dimension", 1) or 1)
                site_symmetry = str(
                    site_entry.get(
                        "site_symmetry",
                        position.get("site_symmetry", ""),
                    )
                )
                unitary_site_symmetry = str(
                    site_entry.get(
                        "unitary_site_symmetry",
                        position.get("unitary_site_symmetry", ""),
                    )
                )
                key = (group_type, letter, site_irrep)
                if key in seen:
                    continue
                seen.add(key)
                columns.append(
                    {
                        "group_type": group_type,
                        "wyckoff_letter": letter,
                        "site_irrep": site_irrep,
                        "site_irrep_dimension": site_dim,
                        "site_irrep_torsion": int(irrep.get("torsion", 0) or 0),
                        "wyckoff_multiplicity": multiplicity_by_letter.get(letter, 0),
                        "wyckoff_dimension": int(position.get("dimension", 0) or 0)
                        if isinstance(position, dict)
                        else 0,
                        "site_symmetry": site_symmetry,
                        "site_symmetry_custom": site_entry.get(
                        "site_symmetry_custom",
                            position.get("site_symmetry_custom", ""),
                        ),
                        "unitary_site_symmetry": unitary_site_symmetry,
                        "spatial_site_symmetry_custom": site_entry.get(
                            "spatial_site_symmetry_custom",
                            position.get("spatial_site_symmetry_custom", ""),
                        ),
                        "band_dimension": multiplicity_by_letter.get(letter, 0) * site_dim,
                    }
                )
        branch_columns = [column for column in columns if column["group_type"] == group_type]
        annotated_branch_columns = annotate_decomposable_source_columns(
            branch,
            branch_columns,
        )
        columns = [
            column
            for column in columns
            if column["group_type"] != group_type
        ] + annotated_branch_columns
    return sorted(
        columns,
        key=lambda column: (
            str(column["wyckoff_letter"]),
            str(column["group_type"]) != "single",
            int(irrep_index(column["site_irrep"]))
            if str(irrep_index(column["site_irrep"])).isdigit()
            else str(irrep_index(column["site_irrep"])),
        ),
    )


def ebr_lookup_by_branch(ebr_web: dict[str, Any]) -> dict[str, dict[tuple[str, str, str], dict[str, Any]]]:
    branches = ebr_web.get("branches", {})
    lookup: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for group_type, branch in branches.items():
        if not isinstance(branch, dict):
            continue
        branch_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
        for entry in branch.get("k_labels", []):
            if not isinstance(entry, dict):
                continue
            k_label = str(entry.get("label", ""))
            for ebr in entry.get("wyckoff_ebrs", []):
                if not isinstance(ebr, dict):
                    continue
                branch_lookup[
                    (
                        k_label,
                        str(ebr.get("wyckoff_letter", "")),
                        str(ebr.get("site_irrep", "")),
                    )
                ] = ebr
        lookup[str(group_type)] = branch_lookup
    return lookup


def format_ebr_decomposition(k_label: str, group_type: str, k_irreps: list[Any], multiplicities: Any) -> str:
    if not isinstance(multiplicities, list):
        return h(multiplicities)
    terms: list[str] = []
    for idx, raw_mult in enumerate(multiplicities):
        mult = int(raw_mult)
        if mult == 0:
            continue
        irrep = k_irreps[idx] if idx < len(k_irreps) else f"IR{idx + 1}"
        term = label_html(k_label, group_type=group_type, irrep=irrep, dim=irrep_dim(irrep))
        terms.append(term if mult == 1 else f"{mult}&nbsp;{term}")
    return "&nbsp;&oplus;&nbsp;".join(terms) if terms else "0"


def wyckoff_column_header(column: dict[str, Any]) -> str:
    multiplicity = column.get("wyckoff_multiplicity", "")
    letter = column.get("wyckoff_letter", "")
    site_symmetry = column.get("site_symmetry") or column.get("site_symmetry_custom", "")
    unitary_site_symmetry = column.get("unitary_site_symmetry", "")
    base = f"{h(multiplicity)}{h(letter)}"
    if site_symmetry not in (None, ""):
        if unitary_site_symmetry not in (None, "", "?", site_symmetry):
            base += f"({h(site_symmetry)},{h(unitary_site_symmetry)})"
        else:
            base += f"({h(site_symmetry)})"
    return base


def render_dsitesym(
    label: str,
    ebr_web: dict[str, Any],
    indicator: dict[str, Any] | None = None,
    bs_web: dict[str, Any] | None = None,
    audit: dict[str, Any] | None = None,
) -> str:
    if indicator is None:
        indicator = {}
    if bs_web is None:
        bs_web = {}
    branches = ebr_web.get("branches", {})
    k_coords: dict[str, str] = {}
    k_irreps: dict[str, dict[str, list[Any]]] = {"single": {}, "double": {}}
    irrep_lookups = {
        group_type: irrep_dimension_lookup_from_audit(audit, group_type)
        for group_type in ("single", "double")
    }
    for group_type, branch in branches.items():
        if not isinstance(branch, dict):
            continue
        for entry in branch.get("k_labels", []):
            if isinstance(entry, dict) and entry.get("label") is not None:
                k_label = str(entry["label"])
                k_coords[k_label] = coord_from_k_entry(entry)
                raw_irreps = entry.get("irreps", [])
                if not isinstance(raw_irreps, list):
                    raw_irreps = []
                group_type_text = str(group_type)
                lookup = irrep_lookups.get(group_type_text, {})
                k_irreps.setdefault(group_type_text, {})[k_label] = [
                    irrep_with_metadata(k_label, irrep, lookup)
                    for irrep in raw_irreps
                ]
    k_labels_from_bs: set[str] = set()
    for group_type, branch in bs_web.get("branches", {}).items():
        if isinstance(branch, dict):
            audit_bs = audit_bs_for_group(audit, str(group_type))
            branch_for_dsitesym = compatibility_rows_branch(branch)
            metadata_by_label = branch_manifold_metadata(branch_for_dsitesym, audit_bs)
            k_labels_from_bs.update(
                branch_dsitesym_endpoint_labels(branch_for_dsitesym, metadata_by_label, audit_bs)
            )
    k_labels = sorted(k_labels_from_bs, key=k_label_sort_key)
    if not k_labels:
        k_labels = sorted(set(indicator_k_labels(indicator)), key=k_label_sort_key)
    if not k_labels:
        k_labels = sorted(k_coords, key=k_label_sort_key)
    displayed_endpoint_labels: set[str] = set()
    double_branch = bs_web.get("branches", {}).get("double", {})
    double_branch_has_monodromy_rows = (
        isinstance(double_branch, dict)
        and bool(double_branch.get("dbandrep_monodromy_rows"))
    )
    for group_type, branch in bs_web.get("branches", {}).items():
        if not isinstance(branch, dict):
            continue
        branch_for_dsitesym = compatibility_rows_branch(branch)
        prepared_rows = prepared_dbandrep_rows_for_branch(
            branch_for_dsitesym,
            audit_bs_for_group(audit, str(group_type)),
            display_monodromy_endpoint_copies=double_branch_has_monodromy_rows,
        )
        mark_colliding_affine_display_copies(prepared_rows)
        for row in prepared_rows:
            if not isinstance(row, dict):
                continue
            if not row_qualifies_dbandrep_path_display(
                str(group_type),
                row,
                double_branch_has_monodromy_rows,
            ):
                continue
            for side, maximal_key in (("left", "left_maximal"), ("right", "right_maximal")):
                display_label = str(row.get(f"{side}_display_label") or row.get(maximal_key) or "")
                if display_label:
                    displayed_endpoint_labels.add(display_label)
    display_k_rows: list[dict[str, Any]] = []
    seen_display_k_rows: set[tuple[str, str, tuple[str, ...]]] = set()
    selected_k_labels = set(k_labels) | displayed_endpoint_labels
    for branch in bs_web.get("branches", {}).values():
        if not isinstance(branch, dict):
            continue
        for row in branch.get("boundary_display_k_rows", []) or []:
            if not isinstance(row, dict):
                continue
            base_label = str(row.get("base_label") or row.get("display_label") or "")
            display_label = str(row.get("display_label") or base_label)
            if base_label not in selected_k_labels and display_label not in selected_k_labels:
                continue
            coord_values = row.get("coord")
            coord = coord_from_vector_values(coord_values)
            shift = tuple(str(value) for value in row.get("reciprocal_shift", []) or [])
            if not base_label or not coord:
                continue
            key = (base_label, coord, shift)
            if key in seen_display_k_rows:
                continue
            seen_display_k_rows.add(key)
            display_k_rows.append(
                {
                    "base_label": base_label,
                    "display_label": display_label,
                    "coord": coord,
                    "is_deck_copy": bool(row.get("is_deck_copy", False)),
                    "reciprocal_shift": shift,
                }
            )
    if display_k_rows:
        display_k_rows.sort(
            key=lambda row: (
                k_label_sort_key(str(row["base_label"])),
                1 if row.get("is_deck_copy") else 0,
                str(row.get("coord", "")),
                tuple(row.get("reciprocal_shift", ())),
            )
        )
    known_display_labels = {
        str(row.get("display_label") or row.get("base_label") or "")
        for row in display_k_rows
    }
    missing_k_rows = [
            {
                "base_label": k_label,
                "display_label": k_label,
                "coord": k_coords.get(k_label, ""),
                "is_deck_copy": False,
                "reciprocal_shift": (),
            }
            for k_label in sorted(selected_k_labels, key=k_label_sort_key)
            if k_label not in known_display_labels
        ]
    display_k_rows.extend(missing_k_rows)
    display_k_rows.sort(
        key=lambda row: (
            k_label_sort_key(str(row["base_label"])),
            1 if row.get("is_deck_copy") else 0,
            str(row.get("coord", "")),
            tuple(row.get("reciprocal_shift", ())),
        )
    )
    columns = source_columns_for_dsitesym(ebr_web)
    lookup = ebr_lookup_by_branch(ebr_web)

    headers = ["Wyckoff pos."] + [wyckoff_column_header(column) for column in columns]
    band_row = ["Band-rep."] + [
        site_irrep_html(
            str(column["site_irrep"]),
            group_type=str(column["group_type"]),
        )
        + f"&uarr;G({h(column.get('band_dimension', ''))})"
        for column in columns
    ]
    decomposable_row = ["Decomposable\\Indecomposable"] + [
        str(column.get(
            "decomposable_status",
            "Decomposable" if column.get("is_decomposable") else "Indecomposable",
        ))
        for column in columns
    ]
    rows: list[list[str]] = []
    for display_row in display_k_rows:
        k_label = str(display_row["base_label"])
        display_label = str(display_row.get("display_label") or k_label)
        coord = str(display_row.get("coord") or k_coords.get(k_label, ""))
        k_cell = label_html(display_label) + (f":{h(coord)}" if coord else "")
        cells = [k_cell, k_cell]
        for column in columns:
            group_type = str(column["group_type"])
            ebr = lookup.get(group_type, {}).get(
                (k_label, str(column["wyckoff_letter"]), str(column["site_irrep"]))
            )
            if not isinstance(ebr, dict):
                cells.append("")
                continue
            cells.append(
                format_ebr_decomposition(
                    k_label,
                    group_type,
                    k_irreps.get(group_type, {}).get(k_label, []),
                    ebr.get("multiplicities", []),
                )
            )
        rows.append(cells)
    body = dsitesym_table([headers, band_row, decomposable_row], rows)
    return page(f"Self-computed Dsitesym-style output for SSG {label}", body)


def render_indicator(label: str, indicator: dict[str, Any]) -> str:
    headers = ["Branch", "d<sub>BS</sub>", "d<sub>AI</sub>", "Indicator", "Expressions"]
    rows: list[list[str]] = []
    for group_type in ("single", "double"):
        branch = indicator.get("branches", {}).get(group_type, {})
        if not isinstance(branch, dict):
            continue
        expressions: list[str] = []
        for expr in branch.get("indicator_expressions", []):
            if not isinstance(expr, dict):
                continue
            modulus = expr.get("modulus")
            var_expr = expr.get("variable_expression", {})
            text = ""
            if isinstance(var_expr, dict):
                text = str(var_expr.get("expression", ""))
            expressions.append(f"{format_indicator_expression(text, group_type)} mod {h(modulus)}")
        rows.append(
            [
                h(group_type),
                h(branch.get("dBS", "")),
                h(branch.get("dAI", "")),
                h(branch.get("indicator_group", "")),
                "<br>".join(expressions) if expressions else "0",
            ]
        )
    return page(f"Self-computed topological indicators for SSG {label}", table(headers, rows))


def format_indicator_expression(text: str, group_type: str) -> str:
    def repl(match: re.Match[str]) -> str:
        sign = match.group(1) or ""
        k_label = match.group(2)
        ir = match.group(3)
        rendered = label_html(k_label, group_type=group_type, irrep=ir)
        return f"{sign} {rendered}" if sign else rendered

    text = re.sub(r"([+-])?\s*(K(?:PT|LINE|PLANE)_\d+):([A-Za-z]+\d+)", repl, text)
    return text.strip()


def render_characters(label: str, audit: dict[str, Any]) -> str:
    body_parts: list[str] = []
    for group_type in ("single", "double"):
        branch = audit.get("branches", {}).get(group_type, {})
        if not isinstance(branch, dict):
            continue
        bs = branch.get("bs", {})
        ebr = branch.get("ebr", {})
        body_parts.append(f'<center><h3 class="darkblue">{h(group_type)} k-vector characters</h3></center>')
        if isinstance(bs, dict):
            for entry in bs.get("k_irrep_character_tables", []):
                if not isinstance(entry, dict):
                    continue
                irreps = entry.get("basis", {}).get("irreps", []) if isinstance(entry.get("basis"), dict) else []
                ops = entry.get("basis", {}).get("little_group_ops", []) if isinstance(entry.get("basis"), dict) else []
                headers = [label_html(str(entry.get("label", "")), group_type=group_type)] + [
                    f"op {idx + 1}" for idx, _ in enumerate(ops)
                ]
                rows = []
                for irrep in irreps:
                    if not isinstance(irrep, dict):
                        continue
                    chars = irrep.get("characters_zero", [])
                    rows.append(
                        [
                            label_html(
                                str(entry.get("label", "")),
                                group_type=group_type,
                                irrep=irrep.get("label"),
                                dim=irrep_dim(irrep),
                            )
                        ]
                        + [h(value) for value in chars]
                    )
                if rows:
                    body_parts.append(table(headers, rows))
        body_parts.append(f'<center><h3 class="darkblue">{h(group_type)} site characters</h3></center>')
        if isinstance(ebr, dict):
            headers = ["Source", "Characters"]
            rows = []
            for entry in ebr.get("site_irrep_character_tables", []):
                if not isinstance(entry, dict):
                    continue
                for irrep in entry.get("irreps", []):
                    if not isinstance(irrep, dict):
                        continue
                    rows.append(
                        [
                            site_irrep_html(
                                str(irrep.get("label", "")),
                                group_type=group_type,
                                dim=irrep.get("dimension"),
                            ),
                            h(irrep.get("characters", irrep.get("characters_zero", ""))),
                        ]
                    )
            if rows:
                body_parts.append(table(headers, rows))
    return page(f"Self-computed character tables for SSG {label}", "\n".join(body_parts))


def generate_group(group_dir: Path, out_dir: Path) -> tuple[str, str, str, str, str]:
    label = _compat.remove_prefix(group_dir.name, "ssg_").replace("_", ".")
    bs_web = read_json(group_dir / "bs_web.json")
    ebr_web = read_json(group_dir / "ebr_web.json")
    indicator = read_json(group_dir / "indicator_summary.json")
    audit = read_json(group_dir / "audit.json")
    stem = f"ssg_{safe_label(label)}"
    db_file = f"DBANDREP-self-{stem}.html"
    ds_file = f"Dsitesym-self-{stem}.html"
    ind_file = f"Indicator-self-{stem}.html"
    ch_file = f"Characters-self-{stem}.html"
    (out_dir / db_file).write_text(render_dbandrep(label, bs_web, ebr_web, audit), encoding="utf-8")
    (out_dir / ds_file).write_text(render_dsitesym(label, ebr_web, indicator, bs_web, audit), encoding="utf-8")
    (out_dir / ind_file).write_text(render_indicator(label, indicator), encoding="utf-8")
    (out_dir / ch_file).write_text(render_characters(label, audit), encoding="utf-8")
    return label, db_file, ds_file, ind_file, ch_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    groups = []
    for group_dir in sorted(args.input_root.glob("ssg_*"), key=lambda p: label_sort_key(_compat.remove_prefix(p.name, "ssg_").replace("_", "."))):
        required = ["bs_web.json", "ebr_web.json", "indicator_summary.json", "audit.json"]
        if all((group_dir / name).exists() for name in required):
            groups.append(generate_group(group_dir, args.out))

    index_rows = [
        [
            h(label),
            f'<a href="{h(db)}">open</a>',
            f'<a href="{h(ds)}">open</a>',
            f'<a href="{h(ind)}">open</a>',
            f'<a href="{h(ch)}">open</a>',
        ]
        for label, db, ds, ind, ch in groups
    ]
    index = page(
        "Self-computed SSG web output index",
        table(
            [
                "SSG",
                "Canonical PRE DBANDREP",
                "Dsitesym",
                "Indicator self",
                "Character tables self",
            ],
            index_rows,
        ),
    )
    (args.out / "index.html").write_text(index, encoding="utf-8")
    print(f"wrote {len(groups)} groups to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
