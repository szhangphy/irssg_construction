#!/usr/bin/env python3
"""Final IRSSG/TQC compatibility and symmetry-indicator postprocessing."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import zlib
from pathlib import Path
from typing import Any

import sympy as sp

if __package__:
    from .tqc_fragile import analyze_atomic_decomposition
else:
    from tqc_fragile import analyze_atomic_decomposition


SPIN_OPERATION_KIND = "ssg"
MAGNETIC_OPERATION_KIND = "msg"
OPERATION_KINDS = (SPIN_OPERATION_KIND, MAGNETIC_OPERATION_KIND)
OPERATION_KIND_CHOICES = ("auto", "both", *OPERATION_KINDS)
MATERIAL_TOPOLOGY_DATA_NAME = "tqc.data"
MATERIAL_TOPOLOGY_DATA_MAGIC = b"IRSSG_MATERIAL_TOPOLOGY_DATA_V1\0"
TQC_REPRESENTATION_DATA_MAGIC = b"IRSSG_TQC_REPRESENTATION_DATA_V1\0"
DEFAULT_RESULT_FILES = {
    SPIN_OPERATION_KIND: {
        "representation_data": "tqc_reps.data",
        "band_reps": "tqc_band_representations.json",
        "multiplicities": "tqc_compatibility_multiplicities.json",
        "requirements": "compatibility_requirements.json",
        "output": "tqc_topology_results.json",
    },
    MAGNETIC_OPERATION_KIND: {
        "representation_data": "msg_tqc_reps.data",
        "band_reps": "msg_tqc_band_representations.json",
        "multiplicities": "msg_tqc_compatibility_multiplicities.json",
        "requirements": "msg_compatibility_requirements.json",
        "output": "msg_tqc_topology_results.json",
    },
}


def _operation_result_files(operation_kind: str) -> dict[str, str]:
    try:
        return DEFAULT_RESULT_FILES[operation_kind]
    except KeyError as exc:
        raise ValueError(f"unsupported operation kind {operation_kind!r}") from exc


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_compressed_json_data(path: Path, magic: bytes, *, label: str) -> dict[str, Any]:
    raw = path.read_bytes()
    if not raw.startswith(magic):
        raise ValueError(f"{path} is not an IRSSG {label} data file")
    payload = zlib.decompress(raw[len(magic):])
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a data object")
    return data


def _load_tqc_representation_data(path: Path) -> dict[str, Any]:
    return _load_compressed_json_data(path, TQC_REPRESENTATION_DATA_MAGIC, label="TQC representation")


def _load_material_topology_data(path: Path) -> dict[str, Any]:
    return _load_compressed_json_data(path, MATERIAL_TOPOLOGY_DATA_MAGIC, label="material topology")


def _operation_definition_from_material_data(
    material_data: dict[str, Any] | None,
    operation_kind: str,
) -> dict[str, Any]:
    if not isinstance(material_data, dict):
        return {}
    operations = material_data.get("operations")
    if not isinstance(operations, dict):
        return {}
    payload = operations.get(operation_kind)
    return payload if isinstance(payload, dict) else {}


def _path_from_json(value: Any, *, base: Path | None = None) -> Path | None:
    if not value:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute() and base is not None:
        path = base / path
    return path.resolve()


def _path_exists(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.exists()
    except OSError:
        return False


def _int_value(value: Any, *, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, not a boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if stripped:
            return int(stripped)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(f"{label} must be an integer, got {value!r}")


def _group_payload(multiplicities: Any, group_type: str) -> Any:
    if not isinstance(multiplicities, dict):
        return multiplicities
    groups = multiplicities.get("groups")
    if isinstance(groups, dict) and group_type in groups:
        return groups[group_type]
    if group_type in multiplicities and isinstance(multiplicities[group_type], (dict, list)):
        return multiplicities[group_type]
    if "multiplicities" in multiplicities:
        nested = multiplicities["multiplicities"]
        if isinstance(nested, dict) and group_type in nested:
            return nested[group_type]
    return multiplicities


def _looks_like_label_map(data: dict[str, Any]) -> bool:
    return any(":" in str(key) for key in data)


def _looks_like_nested_map(data: dict[str, Any]) -> bool:
    return any(isinstance(value, dict) for value in data.values())


def _vector_from_payload(
    payload: Any,
    variables: list[dict[str, Any]],
    *,
    missing_zero: bool,
    allow_negative: bool,
) -> tuple[list[int], list[str]]:
    if isinstance(payload, list):
        if len(payload) != len(variables):
            raise ValueError(
                f"vector length {len(payload)} does not match variable count {len(variables)}"
            )
        vector = [
            _int_value(value, label=f"vector[{idx}]")
            for idx, value in enumerate(payload)
        ]
        missing: list[str] = []
    elif isinstance(payload, dict):
        if isinstance(payload.get("vector"), list):
            return _vector_from_payload(
                payload["vector"],
                variables,
                missing_zero=missing_zero,
                allow_negative=allow_negative,
            )
        by_label = payload.get("by_label") or payload.get("multiplicities_by_label")
        by_display_label = payload.get("by_display_label") or payload.get("multiplicities_by_display_label")
        nested = (
            payload.get("nested_by_k")
            or payload.get("by_k")
            or payload.get("multiplicities_by_k")
        )
        if by_label is None and _looks_like_label_map(payload):
            by_label = payload
        if nested is None and _looks_like_nested_map(payload):
            nested = payload
        if by_label is not None and not isinstance(by_label, dict):
            raise ValueError("by_label multiplicities must be an object")
        if by_display_label is not None and not isinstance(by_display_label, dict):
            raise ValueError("by_display_label multiplicities must be an object")
        if nested is not None and not isinstance(nested, dict):
            raise ValueError("nested_by_k multiplicities must be an object")
        vector = []
        missing = []
        for variable in variables:
            label = str(variable.get("label"))
            display_label = str(variable.get("display_label") or "")
            k_label = str(
                variable.get("k_label")
                or variable.get("paper_manifold")
                or variable.get("manifold")
            )
            irrep = str(variable.get("irrep"))
            value: Any | None = None
            if isinstance(by_label, dict) and label in by_label:
                value = by_label[label]
            elif display_label and isinstance(by_display_label, dict) and display_label in by_display_label:
                value = by_display_label[display_label]
            elif isinstance(nested, dict):
                k_payload = nested.get(k_label)
                if isinstance(k_payload, dict) and irrep in k_payload:
                    value = k_payload[irrep]
            if value is None:
                if missing_zero:
                    value = 0
                else:
                    missing.append(label)
                    value = 0
            vector.append(_int_value(value, label=label))
    else:
        raise ValueError("multiplicities must be a vector, by_label object, or nested_by_k object")

    if not allow_negative:
        negative = [
            str(variable.get("label"))
            for variable, value in zip(variables, vector)
            if value < 0
        ]
        if negative:
            raise ValueError(f"negative multiplicities are not allowed: {negative}")
    return vector, missing


def _check_lattice_membership(
    basis_columns: list[list[int]],
    vector: list[int],
) -> dict[str, Any]:
    height = len(vector)
    if not basis_columns:
        return {
            "compatible": all(value == 0 for value in vector),
            "reason": "zero BS lattice" if any(value != 0 for value in vector) else "zero vector",
            "basis_coordinates": [],
        }
    for col_idx, column in enumerate(basis_columns):
        if len(column) != height:
            raise ValueError(
                f"basis column {col_idx} has height {len(column)}, expected {height}"
            )
    matrix = sp.Matrix(height, len(basis_columns), lambda i, j: int(basis_columns[j][i]))
    rhs = sp.Matrix([int(value) for value in vector])
    try:
        solution, params = matrix.gauss_jordan_solve(rhs)
    except ValueError:
        return {
            "compatible": False,
            "reason": "multiplicity vector is not in the rational span of the BS lattice",
            "basis_coordinates": None,
        }
    if params.rows:
        return {
            "compatible": False,
            "reason": "BS lattice basis is not independent; cannot make a unique integer-membership check",
            "basis_coordinates": None,
        }
    coordinates: list[int] = []
    for value in solution:
        rational = sp.Rational(value)
        if rational.q != 1:
            return {
                "compatible": False,
                "reason": "multiplicity vector needs non-integer BS lattice coordinates",
                "basis_coordinates_rational": [str(sp.Rational(item)) for item in solution],
            }
        coordinates.append(int(rational))
    if matrix * sp.Matrix(coordinates) != rhs:
        raise ValueError("internal error: solved coordinates do not reconstruct the vector")
    return {
        "compatible": True,
        "reason": "integer vector lies in the BS lattice",
        "basis_coordinates": coordinates,
    }


PATH_ROW_META_KEYS = (
    "constraint",
    "source_manifold",
    "target_manifold",
    "source_k_label",
    "target_k_label",
    "source_cell",
    "target_cell",
    "paper_path_label",
    "paper_path_uid",
    "paper_branch_key",
    "irrep",
    "left_irrep",
    "right_irrep",
    "monodromy_source",
    "source_line_manifold",
    "source_line_cell",
    "parent_exact_manifold",
    "exact_manifold",
    "reference_segment_manifold",
    "reciprocal_shift",
)


def _summarize_path_row_meta(meta: Any) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    return {key: meta[key] for key in PATH_ROW_META_KEYS if key in meta}


def _manifold_dimension_map(full_variables: list[Any]) -> dict[str, int]:
    dimensions: dict[str, int] = {}
    for variable in full_variables:
        if not isinstance(variable, dict):
            continue
        manifold = variable.get("manifold")
        if manifold is None:
            continue
        try:
            dimensions.setdefault(str(manifold), int(variable.get("nfree", 0)))
        except Exception:
            continue
    return dimensions


def _dimension_kind(nfree: Any) -> str | None:
    try:
        value = int(nfree)
    except Exception:
        return None
    if value == 1:
        return "line"
    if value == 2:
        return "surface"
    if value > 2:
        return "volume"
    return None


def _coord_text(values: Any) -> str | None:
    if not isinstance(values, list) or len(values) != 3:
        return None
    return "(" + ",".join(str(value) for value in values) + ")"


def _coord_value_text(value: Any) -> str:
    try:
        rational = sp.Rational(str(value)).limit_denominator(24)
    except Exception:
        return str(value)
    if rational.q == 1:
        return str(rational.p)
    return f"{rational.p}/{rational.q}"


def _band_coordinate_text(values: Any) -> str:
    if not isinstance(values, list) or len(values) != 3:
        return ""
    return "(" + ",".join(_coord_value_text(value) for value in values) + ")"


def _semimetal_cutoff_text(cutoff: dict[str, Any]) -> str:
    k_symbol = str(
        cutoff.get("k_symbol")
        or cutoff.get("kname")
        or cutoff.get("k_label")
        or f"k{cutoff.get('knum')}"
    )
    coordinate = _band_coordinate_text(cutoff.get("coordinate"))
    band_start = cutoff.get("band_start")
    band_end = cutoff.get("band_end")
    if band_start == band_end or band_end is None:
        band_text = f"band {band_start}"
    else:
        band_text = f"bands {band_start}-{band_end}"
    return f"{k_symbol}{coordinate}: {band_text}"


def _semimetal_cutoff_lines(cutoffs: Any) -> list[str]:
    if not isinstance(cutoffs, list):
        return []
    lines: list[str] = []
    seen: set[str] = set()
    for cutoff in cutoffs:
        if not isinstance(cutoff, dict):
            continue
        text = _semimetal_cutoff_text(cutoff)
        if text in seen:
            continue
        seen.add(text)
        lines.append(text)
    return lines


def _branch_kpoint_labels(branch: dict[str, Any]) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    for row in branch.get("required_k", []) or []:
        if not isinstance(row, dict):
            continue
        label = row.get("k_label")
        if not label:
            continue
        k_payload = row.get("k") if isinstance(row.get("k"), dict) else {}
        coord = _coord_text(k_payload.get("constant_vector"))
        display = str(row.get("fortran_k_label") or label)
        labels[str(label)] = {
            "display": display,
            "coordinate": coord or "",
        }
    return labels


def _line_surface_objects_from_meta(meta: dict[str, Any]) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for key in (
        "source_manifold",
        "target_manifold",
        "source_line_manifold",
        "parent_exact_manifold",
        "exact_manifold",
        "reference_segment_manifold",
    ):
        label = meta.get(key)
        if not label:
            continue
        kind = _dimension_kind(meta.get(f"{key}_nfree"))
        if kind is None:
            continue
        item_key = (kind, str(label))
        if item_key in seen:
            continue
        seen.add(item_key)
        objects.append({"kind": kind, "label": str(label)})
    path_label = meta.get("paper_path_label")
    if path_label:
        item_key = ("line", str(path_label))
        if item_key not in seen:
            objects.append({"kind": "line", "label": str(path_label)})
    return objects


def _with_manifold_dimensions(meta: dict[str, Any], dimensions: dict[str, int]) -> dict[str, Any]:
    out = dict(meta)
    for key in (
        "source_manifold",
        "target_manifold",
        "source_line_manifold",
        "parent_exact_manifold",
        "exact_manifold",
        "reference_segment_manifold",
    ):
        label = out.get(key)
        if label is not None and str(label) in dimensions:
            out[f"{key}_nfree"] = int(dimensions[str(label)])
    objects = _line_surface_objects_from_meta(out)
    if objects:
        out["line_surface_objects"] = objects
    return out


def _path_label_from_meta(meta: dict[str, Any]) -> str:
    path = meta.get("paper_path_label")
    source = meta.get("source_k_label") or meta.get("source_manifold")
    target = meta.get("target_k_label") or meta.get("target_manifold")
    if path and source and target:
        return f"{source}-{path}-{target}"
    if path:
        return str(path)
    if source and target:
        return f"{source}-{target}"
    if meta.get("source_line_manifold") and meta.get("exact_manifold"):
        return f"{meta['source_line_manifold']}->{meta['exact_manifold']}"
    if meta.get("parent_exact_manifold"):
        return str(meta["parent_exact_manifold"])
    return str(meta.get("constraint") or "unknown_path")


def _add_unique_line_surface(
    target: list[dict[str, Any]],
    seen: set[tuple[str, str]],
    objects: Any,
) -> None:
    if not isinstance(objects, list):
        return
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        kind = str(obj.get("kind") or "")
        label = str(obj.get("label") or "")
        if not kind or not label:
            continue
        key = (kind, label)
        if key in seen:
            continue
        seen.add(key)
        target.append({"kind": kind, "label": label})


def _sparse_rows_to_maps(
    rows: Any,
    *,
    row_count: int,
    column_count: int,
) -> list[dict[int, int]]:
    if not isinstance(rows, list):
        return []
    out: list[dict[int, int]] = []
    for raw_row in rows[:row_count]:
        row: dict[int, int] = {}
        if isinstance(raw_row, list):
            for item in raw_row:
                if not (isinstance(item, list) and len(item) == 2):
                    continue
                idx = int(item[0])
                value = int(item[1])
                if 0 <= idx < column_count and value:
                    row[idx] = row.get(idx, 0) + value
        out.append(row)
    while len(out) < row_count:
        out.append({})
    return out


def _compatibility_path_diagnostics(
    branch: dict[str, Any],
    vector: list[int],
    *,
    max_certificates: int = 6,
    max_rows_per_certificate: int = 12,
) -> dict[str, Any]:
    compatibility = branch.get("compatibility_check", {})
    diagnostics = compatibility.get("path_diagnostics") if isinstance(compatibility, dict) else None
    if not isinstance(diagnostics, dict):
        return {
            "status": "unavailable",
            "reason": "path diagnostics are not embedded in compatibility requirements",
        }
    full_variables = diagnostics.get("full_variables")
    projection_indices = diagnostics.get("projection_indices")
    sparse_rows = diagnostics.get("full_c_sparse_rows")
    shape = diagnostics.get("full_c_matrix_shape")
    if not (isinstance(full_variables, list) and isinstance(projection_indices, list) and isinstance(sparse_rows, list)):
        return {"status": "unavailable", "reason": "path diagnostics are incomplete"}
    full_count = len(full_variables)
    if isinstance(shape, list) and len(shape) >= 2:
        row_count = int(shape[0])
        full_count = int(shape[1])
    else:
        row_count = len(sparse_rows)
    projection = [int(value) for value in projection_indices]
    if len(projection) != len(vector):
        return {
            "status": "unavailable",
            "reason": "projection index count does not match multiplicity vector length",
        }
    if any(idx < 0 or idx >= full_count for idx in projection):
        return {"status": "unavailable", "reason": "projection index is outside the full variable range"}

    projected_by_full = {full_idx: int(vector[pos]) for pos, full_idx in enumerate(projection)}
    unknown_indices = [idx for idx in range(full_count) if idx not in projected_by_full]
    row_maps = _sparse_rows_to_maps(sparse_rows, row_count=row_count, column_count=full_count)
    if not row_maps:
        return {"status": "unavailable", "reason": "full compatibility matrix has no rows"}

    kpoint_labels = _branch_kpoint_labels(branch)
    known_values: list[int] = []
    matrix = sp.zeros(row_count, len(unknown_indices))
    unknown_pos = {full_idx: pos for pos, full_idx in enumerate(unknown_indices)}
    for row_idx, row in enumerate(row_maps):
        known = 0
        for col_idx, coeff in row.items():
            if col_idx in projected_by_full:
                known += int(coeff) * int(projected_by_full[col_idx])
            else:
                matrix[row_idx, unknown_pos[col_idx]] = int(coeff)
        known_values.append(known)
    rhs = sp.Matrix([-value for value in known_values])
    try:
        matrix.gauss_jordan_solve(rhs)
        return {
            "status": "rational_extension_exists",
            "reason": "path equations can be solved over rationals; incompatibility is an integer-lattice condition",
        }
    except ValueError:
        pass

    row_meta = diagnostics.get("row_meta")
    row_meta_list = row_meta if isinstance(row_meta, list) else []
    manifold_dimensions = _manifold_dimension_map(full_variables)
    certificates = []
    for cert in matrix.T.nullspace():
        violation = sum(sp.Rational(cert[row_idx]) * rhs[row_idx] for row_idx in range(row_count))
        if violation == 0:
            continue
        rows = []
        labels: list[str] = []
        endpoint_labels: dict[str, dict[str, str]] = {}
        line_surface_objects: list[dict[str, Any]] = []
        line_surface_seen: set[tuple[str, str]] = set()
        for row_idx in range(row_count):
            coeff = sp.Rational(cert[row_idx])
            if coeff == 0:
                continue
            meta = (
                row_meta_list[row_idx]
                if row_idx < len(row_meta_list) and isinstance(row_meta_list[row_idx], dict)
                else {}
            )
            summary = _with_manifold_dimensions(
                _summarize_path_row_meta(meta),
                manifold_dimensions,
            )
            label = _path_label_from_meta(summary)
            if label not in labels:
                labels.append(label)
            for key in ("source_k_label", "target_k_label"):
                endpoint = summary.get(key)
                if endpoint is not None and str(endpoint) in kpoint_labels:
                    endpoint_labels[str(endpoint)] = kpoint_labels[str(endpoint)]
            _add_unique_line_surface(
                line_surface_objects,
                line_surface_seen,
                summary.get("line_surface_objects"),
            )
            if len(rows) < max_rows_per_certificate:
                rows.append(
                    {
                        "row_index": row_idx,
                        "coefficient": str(coeff),
                        "path_label": label,
                        "row_meta": summary,
                    }
                )
        certificates.append(
            {
                "certificate_index": len(certificates) + 1,
                "value": str(violation),
                "path_labels": labels,
                "endpoint_labels": endpoint_labels,
                "line_surface_objects": line_surface_objects,
                "row_count": sum(1 for value in cert if value != 0),
                "rows": rows,
            }
        )
        if len(certificates) >= max_certificates:
            break
    if not certificates:
        return {
            "status": "unavailable",
            "reason": "no violated left-nullspace certificate was found",
        }
    return {
        "status": "violated_path_constraints",
        "meaning": "Each certificate is a linear combination of exact-layer compatibility rows whose eliminated-variable terms cancel but whose endpoint multiplicities do not.",
        "failed_paths": certificates,
    }


def _check_branch(
    branch: dict[str, Any],
    payload: Any,
    *,
    missing_zero: bool,
    allow_negative: bool,
) -> dict[str, Any]:
    variables = list(branch.get("variables", []))
    compatibility = branch.get("compatibility_check", {})
    basis_columns = [
        [int(value) for value in column]
        for column in compatibility.get("integer_lattice_basis_columns", [])
    ]
    vector, missing = _vector_from_payload(
        payload,
        variables,
        missing_zero=missing_zero,
        allow_negative=allow_negative,
    )
    if missing:
        return {
            "compatible": False,
            "input_error": "missing multiplicities",
            "missing_labels": missing,
            "variable_count": len(variables),
        }
    result = _check_lattice_membership(basis_columns, vector)
    result.update(
        {
            "variable_count": len(variables),
            "basis_column_count": len(basis_columns),
            "vector": vector,
        }
    )
    if not result.get("compatible"):
        result["path_diagnostics"] = _compatibility_path_diagnostics(branch, vector)
    return result


def _default_paths(operation_kind: str, cwd: Path) -> dict[str, Path]:
    return {role: cwd / name for role, name in _operation_result_files(operation_kind).items()}


def _screen_group_prefix(group: str, branch_count: int) -> str:
    if branch_count <= 1 or group == "double":
        return ""
    return f"{group} "


def _indicator_label(expression: dict[str, Any]) -> str:
    factor = str(expression.get("factor") or "").strip()
    if factor:
        return factor
    modulus = expression.get("modulus")
    if modulus:
        return f"Z_{int(modulus)}"
    index = expression.get("index")
    return f"I{index}" if index is not None else "I"


def _indicator_result_text(expression: dict[str, Any]) -> str:
    label = _indicator_label(expression)
    text = str(expression.get("expression_text") or "0")
    value = expression.get("value")
    if value is None:
        return f"{label} = {text}"
    return f"{label} = {text} = {value}"


def _parse_coordinate_row(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",")]


def _format_parameter_coordinate(origin: str, basis: str) -> str | None:
    origin_values = _parse_coordinate_row(origin)
    basis_rows = [_parse_coordinate_row(row) for row in basis.split(";")]
    if len(origin_values) != 3 or len(basis_rows) != 3:
        return None
    widths = {len(row) for row in basis_rows}
    if len(widths) != 1:
        return None
    variables = ("u", "v", "w")
    width = widths.pop()
    if width > len(variables):
        return None
    expressions: list[str] = []
    for row_index, constant in enumerate(origin_values):
        value = sp.Rational(constant)
        terms: list[sp.Expr] = [value] if value else []
        for col_index in range(width):
            coeff = sp.Rational(basis_rows[row_index][col_index])
            if coeff:
                terms.append(coeff * sp.Symbol(variables[col_index]))
        expression = sum(terms, sp.Integer(0))
        expressions.append(str(expression).replace(" ", ""))
    return ",".join(expressions)


def _path_object_coordinate(label: Any) -> str | None:
    text = str(label or "")
    match = re.search(r"paper_path=exact-star:([^|]+)\|([^|]+)", text)
    if not match:
        return None
    return _format_parameter_coordinate(match.group(1), match.group(2))


def _display_kpoint(label: str, endpoint_labels: dict[str, Any]) -> str:
    payload = endpoint_labels.get(label)
    if isinstance(payload, dict):
        display = str(payload.get("display") or label)
        coord = str(payload.get("coordinate") or "")
        return f"{display}{coord}" if coord else display
    return label


def _certificate_endpoint_list(certificate: dict[str, Any]) -> list[str]:
    endpoint_labels = certificate.get("endpoint_labels")
    if not isinstance(endpoint_labels, dict):
        endpoint_labels = {}
    endpoints: list[str] = []
    for row in certificate.get("rows", []) or []:
        if not isinstance(row, dict):
            continue
        meta = row.get("row_meta")
        if not isinstance(meta, dict):
            continue
        source = meta.get("source_k_label")
        if source is not None and str(source).startswith("KPT_"):
            display = _display_kpoint(str(source), endpoint_labels)
            if display not in endpoints:
                endpoints.append(display)
    return endpoints


def _primary_line_surface_object(certificate: dict[str, Any]) -> tuple[str, str]:
    objects = certificate.get("line_surface_objects")
    if not isinstance(objects, list):
        return "", ""
    first_object: tuple[str, str] | None = None
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        kind = str(obj.get("kind") or "")
        label = str(obj.get("label") or "")
        if kind not in {"line", "surface"} or not label:
            continue
        if first_object is None:
            first_object = (kind, label)
        if "#" in label:
            return kind, label
    return first_object or ("", "")


def _path_object_alias(
    kind: str,
    label: str,
    aliases: dict[tuple[str, str], str],
    counts: dict[str, int],
) -> str:
    coordinate = _path_object_coordinate(label)
    key = (kind, coordinate or label)
    if key in aliases:
        return aliases[key]
    prefix = "l" if kind == "line" else "s" if kind == "surface" else "p"
    counts[kind] = counts.get(kind, 0) + 1
    alias = f"{prefix}{counts[kind]}"
    aliases[key] = alias
    return alias


def _middle_path_text(
    kind: str,
    label: str,
    aliases: dict[tuple[str, str], str],
    counts: dict[str, int],
) -> str:
    alias = _path_object_alias(kind, label, aliases, counts)
    coordinate = _path_object_coordinate(label)
    return f"{alias}({coordinate or ''})"


def _failed_compatibility_text(
    certificate: dict[str, Any],
    aliases: dict[tuple[str, str], str],
    counts: dict[str, int],
) -> str:
    object_kind, object_label = _primary_line_surface_object(certificate)
    labels = certificate.get("path_labels")
    if isinstance(labels, list) and labels:
        label_text = f"{len(labels)} compatibility relation(s)"
    else:
        label_text = "compatibility relation"
    endpoints = _certificate_endpoint_list(certificate)
    endpoint_text = ", ".join(endpoints[:4])
    if object_kind in {"line", "surface"} and object_label:
        middle = _middle_path_text(object_kind, object_label, aliases, counts)
        if len(endpoints) >= 2:
            return f"{endpoints[0]}-{middle}-{endpoints[1]}"
        if endpoint_text:
            return f"{middle}: {endpoint_text}"
        return middle
    if endpoint_text:
        return f"{label_text}: {endpoint_text}"
    return label_text


def _readable_failed_compatibility_lines(failed_paths: list[Any], *, limit: int = 8) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    aliases: dict[tuple[str, str], str] = {}
    counts: dict[str, int] = {}
    for certificate in failed_paths:
        if not isinstance(certificate, dict):
            continue
        text = _failed_compatibility_text(certificate, aliases, counts)
        if text in seen:
            continue
        seen.add(text)
        lines.append(text)
        if len(lines) >= limit:
            break
    return lines


def _available_operation_kinds(args: argparse.Namespace, cwd: Path) -> list[str]:
    if args.operation_kind in OPERATION_KINDS:
        return [args.operation_kind]
    packed_kinds = []
    for kind in OPERATION_KINDS:
        defaults = _default_paths(kind, cwd)
        if defaults["representation_data"].exists():
            packed_kinds.append(kind)
    if packed_kinds and args.operation_kind != "both":
        return packed_kinds
    kinds = []
    for kind in OPERATION_KINDS:
        defaults = _default_paths(kind, cwd)
        if defaults["band_reps"].exists() or defaults["multiplicities"].exists():
            kinds.append(kind)
    if args.operation_kind == "both":
        return packed_kinds or list(OPERATION_KINDS)
    return kinds


def _select_single_path(
    explicit: Path | None,
    default: Path,
    *,
    role: str,
    operation_kinds: list[str],
) -> Path | None:
    if explicit is None:
        return None
    if len(operation_kinds) > 1:
        raise ValueError(f"--{role} can only be used when one operation kind is selected")
    return explicit.expanduser().resolve()


def _topology_values_for_group(
    band_payload: dict[str, Any] | None,
    group_type: str,
) -> dict[str, Any]:
    if not isinstance(band_payload, dict):
        return {}
    values = band_payload.get("indicator_values")
    if not isinstance(values, dict):
        return {}
    if group_type == "all":
        return values
    branch = values.get(group_type)
    if isinstance(branch, dict):
        return {group_type: branch}
    return {}


def _expression_text_from_variables(expression: dict[str, Any], variables: list[dict[str, Any]]) -> str | None:
    coefficients = expression.get("variable_expression", {}).get("coefficients", [])
    if not isinstance(coefficients, list):
        return None
    from fractions import Fraction

    terms: list[str] = []
    for coefficient, variable in zip(coefficients, variables):
        try:
            value = Fraction(int(coefficient["numerator"]), int(coefficient["denominator"]))
        except Exception:
            return None
        if value == 0:
            continue
        label = str(variable.get("display_label") or variable.get("label"))
        abs_value = abs(value)
        term = f"n[{label}]" if abs_value == 1 else f"{abs_value}*n[{label}]"
        if not terms:
            terms.append(term if value > 0 else f"-{term}")
        else:
            terms.append(("+ " if value > 0 else "- ") + term)
    body = " ".join(terms) if terms else "0"
    modulus = expression.get("modulus")
    return f"{body} mod {modulus}" if modulus else body


def _topology_values_from_material_requirements(
    required_payload: dict[str, Any] | None,
    multiplicities_payload: Any,
    group_type: str,
    *,
    allow_negative: bool,
) -> dict[str, Any]:
    if not isinstance(required_payload, dict):
        return {}
    branches = required_payload.get("k_representations")
    if not isinstance(branches, dict):
        return {}
    if group_type == "all":
        group_types = sorted(branches)
    else:
        group_types = [group_type] if group_type in branches else []
    from fractions import Fraction

    results: dict[str, Any] = {}
    for branch_name in group_types:
        branch = branches.get(branch_name)
        if not isinstance(branch, dict):
            continue
        variables = list(branch.get("variables", []))
        branch_payload = _group_payload(multiplicities_payload, branch_name)
        vector, _missing = _vector_from_payload(
            branch_payload,
            variables,
            missing_zero=False,
            allow_negative=allow_negative,
        )
        if _missing:
            raise ValueError(f"Missing SI multiplicities: {_missing}")
        expression_results = []
        for expression in branch.get("indicator_expressions", []):
            coefficients = expression.get("variable_expression", {}).get("coefficients", [])
            if len(coefficients) != len(vector):
                raise ValueError("Inconsistent SI coefficient count")
            value = Fraction(0, 1)
            for coefficient, multiplicity in zip(coefficients, vector):
                value += Fraction(
                    int(coefficient["numerator"]),
                    int(coefficient["denominator"]),
                ) * int(multiplicity)
            modulus = expression.get("modulus")
            if value.denominator != 1:
                raise ValueError("Nonintegral SI evaluated on compatible input")
            if modulus is not None and (type(modulus) is not int or modulus < 2):
                raise ValueError("Invalid cyclic SI modulus")
            display_value = int(value) if modulus is None else int(value) % modulus
            expression_results.append(
                {
                    "index": expression.get("index"),
                    "factor": expression.get("factor"),
                    "modulus": modulus,
                    "expression_text": (
                        _expression_text_from_variables(expression, variables)
                        or expression.get("expression_text")
                        or expression.get("expression_mod")
                    ),
                    "value": display_value,
                    "raw_value": str(value),
                }
            )
        results[str(branch_name)] = {
            "indicator_group": branch.get("indicator_group"),
            "expression_count": len(expression_results),
            "expressions": expression_results,
        }
    return results


def _atomic_decomposition_for_branch(
    branch: dict[str, Any],
    multiplicities: Any,
    compatibility: dict[str, Any],
    *,
    time_limit: float,
    max_states: int,
) -> dict[str, Any]:
    if compatibility.get("input_error"):
        return {"status": "undetermined", "reason": str(compatibility["input_error"]), "missing_labels": compatibility.get("missing_labels", [])}
    if not compatibility.get("compatible"):
        return {"status": "not_applicable", "reason": "occupied labels do not satisfy compatibility relations"}
    variables = list(branch.get("variables", []))
    try:
        vector, missing = _vector_from_payload(
            multiplicities, variables, missing_zero=False, allow_negative=False,
        )
    except ValueError as exc:
        return {"status": "undetermined", "reason": str(exc)}
    if missing:
        return {"status": "undetermined", "reason": "occupied multiplicities are missing", "missing_labels": missing}
    result = analyze_atomic_decomposition(
        branch.get("physical_atomic_generators"), vector,
        [str(variable.get("label")) for variable in variables],
        time_limit=time_limit, max_states=max_states,
    )
    result["scope"] = "symmetry labels of an isolated band set; CR alone does not establish a global energy gap"
    return result


def evaluate_results(
    *,
    operation_kind: str,
    group_type: str,
    representation_data: Path | None,
    material_topology_data: Path | None,
    band_reps: Path | None,
    multiplicities: Path | None,
    requirements: Path | None,
    output: Path,
    write_output: bool,
    missing_zero: bool,
    allow_negative: bool,
    check_fragile: bool = True,
    fragile_time_limit: float = 10.0,
    fragile_max_states: int = 100000,
) -> dict[str, Any]:
    defaults = _default_paths(operation_kind, Path.cwd())
    representation_data = representation_data or defaults["representation_data"]
    material_topology_data = material_topology_data or (Path.cwd() / MATERIAL_TOPOLOGY_DATA_NAME)
    band_reps = band_reps or defaults["band_reps"]
    multiplicities = multiplicities or defaults["multiplicities"]
    requirements = requirements or defaults["requirements"]

    representation_payload: dict[str, Any] | None = None
    if _path_exists(representation_data):
        loaded_representation = _load_tqc_representation_data(representation_data)
        if loaded_representation.get("operation_kind") not in (None, operation_kind):
            raise ValueError(
                f"{representation_data} contains operation_kind={loaded_representation.get('operation_kind')!r}, "
                f"expected {operation_kind!r}"
            )
        from irssg.electron_filling import verify_packed
        verify_packed(loaded_representation)
        from irssg.si_integrity import file_id, check
        if not _path_exists(material_topology_data):
            raise ValueError("Cannot evaluate bound representations without tqc.data")
        table_id = file_id(material_topology_data)
        material_payload = _load_material_topology_data(material_topology_data)
        operation_definition = _operation_definition_from_material_data(material_payload, operation_kind)
        if not operation_definition or file_id(material_topology_data) != table_id:
            raise ValueError("Missing or inconsistent operation branch in tqc.data")
        check(loaded_representation, table_id, operation_definition, operation_kind, group_type)
        missing_zero = False
        representation_payload = loaded_representation
        representation_status = str(representation_payload.get("status") or "ok")
        if representation_status == "symmetry_enforced_semimetal":
            semimetal_cutoffs = representation_payload.get("semimetal_cutoffs", [])
            payload = {
                "schema": "irssg_tqc_topology_results_v1",
                "status": "symmetry_enforced_semimetal",
                "operation_kind": operation_kind,
                "group_type": group_type,
                "output_json": str(output.resolve()) if write_output else None,
                "source_representation_data": str(representation_data.resolve()),
                "source_material_topology_data": (
                    str(material_topology_data.resolve())
                    if _path_exists(material_topology_data)
                    else None
                ),
                "semimetal_cutoffs": semimetal_cutoffs,
                "compatibility": {},
                "topology_indicator_values": {},
                "topology_skipped_reason": "symmetry-enforced semimetal: occupied representation is truncated",
                "atomic_decomposition": {},
                "atomic_decomposition_skipped_reason": "occupied representation is truncated",
                "notes": [
                    "The occupied-band cutoff crosses at least one irreducible representation block.",
                    "Compatibility and symmetry indicators are not evaluated for a truncated occupied representation.",
                ],
            }
            if write_output:
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("x", encoding="utf-8") as stream:
                    json.dump(payload, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
            return payload
        if representation_status != "ok":
            raise ValueError(f"{representation_data} has unsupported status {representation_status!r}")

    else:
        raise ValueError("Material SI requires a bound NELECT-validated representation file")

    band_payload: dict[str, Any] | None = None
    if representation_payload is not None:
        band_payload = None
    elif _path_exists(band_reps):
        loaded = _load_json(band_reps)
        if isinstance(loaded, dict):
            band_payload = loaded

    multiplicities_payload: Any | None = None
    if representation_payload is not None:
        multiplicities_payload = {"groups": representation_payload.get("groups", {})}
    elif _path_exists(multiplicities):
        multiplicities_payload = _load_json(multiplicities)
    elif band_payload is not None and "multiplicities" in band_payload:
        multiplicities_payload = band_payload["multiplicities"]
    else:
        raise FileNotFoundError(f"missing representation data file: {representation_data}")
    requirements_payload: Any | None = None
    required_payload: Any | None = None
    if isinstance(operation_definition.get("compatibility_requirements"), dict):
        requirements_payload = operation_definition["compatibility_requirements"]
    if isinstance(operation_definition.get("required_k_representations"), dict):
        required_payload = operation_definition["required_k_representations"]
    if not _path_exists(requirements):
        candidates = []
        if band_payload is not None:
            candidates.append(_path_from_json(band_payload.get("compatibility_requirements_json"), base=band_reps.parent))
        if isinstance(multiplicities_payload, dict):
            candidates.append(_path_from_json(multiplicities_payload.get("requirements"), base=multiplicities.parent))
        requirements = next((path for path in candidates if _path_exists(path)), requirements)
    if requirements_payload is None and _path_exists(requirements):
        requirements_payload = _load_json(requirements)
    elif band_payload is not None and isinstance(band_payload.get("compatibility_requirements"), dict):
        requirements_payload = band_payload["compatibility_requirements"]
    elif isinstance(multiplicities_payload, dict) and isinstance(
        multiplicities_payload.get("compatibility_requirements"),
        dict,
    ):
        requirements_payload = multiplicities_payload["compatibility_requirements"]
    if requirements_payload is None:
        raise FileNotFoundError(f"missing compatibility requirements in {material_topology_data}")
    if required_payload is None and isinstance(requirements_payload, dict):
        required_payload = requirements_payload
    branches = requirements_payload.get("k_representations", {})
    if group_type == "all":
        group_types = sorted(branches)
    else:
        if group_type not in branches:
            raise ValueError(f"{group_type} branch is not present in {requirements}")
        group_types = [group_type]

    compatibility: dict[str, Any] = {}
    for branch_name in group_types:
        payload = _group_payload(multiplicities_payload, branch_name)
        compatibility[branch_name] = _check_branch(
            branches[branch_name],
            payload,
            missing_zero=missing_zero,
            allow_negative=allow_negative,
        )

    for name, result in compatibility.items():
        if result.get("input_error"):
            raise ValueError(f"{name}: {result['input_error']}: {result.get('missing_labels')}")
    compatible = all(result.get("compatible") for result in compatibility.values())
    topology_skipped_reason = None
    if compatible:
        topology_values = _topology_values_from_material_requirements(
            required_payload,
            multiplicities_payload,
            group_type,
            allow_negative=allow_negative,
        ) or _topology_values_for_group(band_payload, group_type)
    else:
        topology_values = {}
        topology_skipped_reason = "topological semimetal: compatibility is not satisfied"
    atomic_decomposition = {}
    if check_fragile:
        for branch_name in group_types:
            atomic_decomposition[branch_name] = _atomic_decomposition_for_branch(
                branches[branch_name], _group_payload(multiplicities_payload, branch_name),
                compatibility[branch_name], time_limit=fragile_time_limit,
                max_states=fragile_max_states,
            )
    payload = {
        "schema": "irssg_tqc_topology_results_v1",
        "status": "compatible" if compatible else "topological_semimetal",
        "operation_kind": operation_kind,
        "group_type": group_type,
        "output_json": str(output.resolve()) if write_output else None,
        "source_representation_data": str(representation_data.resolve()) if _path_exists(representation_data) else None,
        "source_material_topology_data": str(material_topology_data.resolve()) if _path_exists(material_topology_data) else None,
        "source_band_representations": str(band_reps.resolve()) if _path_exists(band_reps) else None,
        "source_multiplicities": (
            str(multiplicities.resolve())
            if _path_exists(multiplicities)
            else (
                "embedded_in_representation_data"
                if _path_exists(representation_data)
                else "embedded_in_band_representations"
            )
        ),
        "compatibility_requirements_json": str(requirements.resolve()) if _path_exists(requirements) else None,
        "compatibility": compatibility,
        "topology_indicator_values": topology_values,
        "topology_skipped_reason": topology_skipped_reason,
        "atomic_decomposition": atomic_decomposition,
        "atomic_decomposition_skipped_reason": None if check_fragile else "disabled by --no-fragile",
        "notes": [
            "Compatibility is checked from the multiplicity vector generated by the IRSSG band-character step.",
            "Compatibility requirements and topology expressions are read from the first-step tqc.data material-operation output.",
        ],
    }
    if write_output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute final IRSSG/TQC compatibility and topology results from band-representation output."
    )
    parser.add_argument(
        "--operation-kind",
        choices=OPERATION_KIND_CHOICES,
        default=os.environ.get("IRSSG_TQC_OPERATION_KIND", "auto"),
        help="Which operation-table result to evaluate. auto checks available SSG/MSG outputs.",
    )
    parser.add_argument(
        "--group-type",
        choices=("double", "single", "all"),
        default=os.environ.get("IRSSG_TQC_GROUP_TYPE", "double"),
        help="Representation branch to check. The four-step IRSSG workflow uses double.",
    )
    parser.add_argument("--data", type=Path, help="Packed tqc_reps.data/msg_tqc_reps.data path.")
    parser.add_argument("--tqc-data", type=Path, help="First-step tqc.data path. Defaults to ./tqc.data.")
    parser.add_argument("--band-reps", type=Path, help="Detail tqc_band_representations.json path.")
    parser.add_argument("--multiplicities", type=Path, help="Detail tqc_compatibility_multiplicities.json path.")
    parser.add_argument("--requirements", type=Path, help="Compatibility requirements JSON path.")
    parser.add_argument("--output", type=Path, help="Output JSON path when one operation kind is selected.")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="Directory for default result JSON files.")
    parser.add_argument("--strict-missing", action="store_true", help="Report missing multiplicities instead of treating them as zero.")
    parser.add_argument("--allow-negative", action="store_true", help="Allow negative multiplicities in input data.")
    parser.add_argument("--no-fragile", action="store_true", help="Skip the physical-BR nonnegative integer decomposition check.")
    parser.add_argument("--fragile-time-limit", type=float, default=10.0, help="Search time budget per representation branch, in seconds (default: 10).")
    parser.add_argument("--fragile-max-states", type=int, default=100000, help="Maximum exact nonnegative-search states per branch (default: 100000).")
    parser.add_argument("--detail", action="store_true", help="Write detail JSON result files.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.fragile_time_limit) or args.fragile_time_limit <= 0 or args.fragile_max_states < 1:
        parser.error("--fragile-time-limit and --fragile-max-states must be positive")

    cwd = Path.cwd()
    operation_kinds = _available_operation_kinds(args, cwd)
    if not operation_kinds:
        sys.stderr.write(
            "ERROR: no TQC band/multiplicity outputs found. Run the band-representation step first.\n"
        )
        return 1

    try:
        explicit_data = _select_single_path(args.data, Path(), role="data", operation_kinds=operation_kinds)
        explicit_band = _select_single_path(args.band_reps, Path(), role="band-reps", operation_kinds=operation_kinds)
        explicit_mult = _select_single_path(args.multiplicities, Path(), role="multiplicities", operation_kinds=operation_kinds)
        explicit_req = _select_single_path(args.requirements, Path(), role="requirements", operation_kinds=operation_kinds)
    except ValueError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2

    results: dict[str, Any] = {}
    failed = False
    material_topology_data = args.tqc_data.expanduser().resolve() if args.tqc_data else (cwd / MATERIAL_TOPOLOGY_DATA_NAME)
    if args.output is not None and not args.detail:
        sys.stderr.write("ERROR: --output writes a detail JSON file; use --detail with --output.\n")
        return 2
    for kind in operation_kinds:
        defaults = _default_paths(kind, args.output_dir.expanduser().resolve())
        output = args.output.expanduser().resolve() if args.output and len(operation_kinds) == 1 else defaults["output"]
        try:
            results[kind] = evaluate_results(
                operation_kind=kind,
                group_type=args.group_type,
                representation_data=explicit_data,
                material_topology_data=material_topology_data,
                band_reps=explicit_band,
                multiplicities=explicit_mult,
                requirements=explicit_req,
                output=output,
                write_output=bool(args.detail),
                missing_zero=not args.strict_missing,
                allow_negative=bool(args.allow_negative),
                check_fragile=not args.no_fragile,
                fragile_time_limit=args.fragile_time_limit,
                fragile_max_states=args.fragile_max_states,
            )
        except Exception as exc:
            failed = True
            results[kind] = {
                "status": "error",
                "operation_kind": kind,
                "error": str(exc),
            }

    summary = {
        "schema": "irssg_tqc_topology_results_summary_v1",
        "operation_kinds": operation_kinds,
        "group_type": args.group_type,
        "results": results,
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        for kind in operation_kinds:
            result = results[kind]
            status = result.get("status")
            if status == "error":
                print(f"{kind} error: {result.get('error')}")
                continue
            if status == "symmetry_enforced_semimetal":
                print(f"{kind} symmetry-enforced semimetal")
                cutoff_lines = _semimetal_cutoff_lines(result.get("semimetal_cutoffs"))
                if cutoff_lines:
                    print("  truncated representations:")
                    for line in cutoff_lines:
                        print(f"    {line}")
                continue
            compatibility = result.get("compatibility", {})
            for group, check in compatibility.items():
                if check.get("compatible"):
                    continue
                prefix = _screen_group_prefix(str(group), len(compatibility))
                print(f"{kind} {prefix}topological semimetal")
                path_diag = check.get("path_diagnostics", {})
                if isinstance(path_diag, dict):
                    failed_paths = path_diag.get("failed_paths")
                    if isinstance(failed_paths, list) and failed_paths:
                        readable_lines = _readable_failed_compatibility_lines(failed_paths)
                        if readable_lines:
                            print("  unsatisfied compatibility relations:")
                            for line in readable_lines:
                                print(f"    {line}")
                    elif path_diag.get("status") == "rational_extension_exists":
                        print(
                            "  unsatisfied compatibility relations: no single line/surface relation is isolated"
                        )
                    elif path_diag.get("status") == "unavailable":
                        print("  unsatisfied compatibility relations: not stored in this tqc.data")
            if status == "topological_semimetal":
                continue
            topology = result.get("topology_indicator_values", {})
            for group, branch in topology.items():
                expressions = branch.get("expressions", []) if isinstance(branch, dict) else []
                prefix = _screen_group_prefix(str(group), len(topology))
                print(f"{kind} {prefix}indicators:")
                if expressions:
                    for item in expressions:
                        print(f"  {_indicator_result_text(item)}")
                else:
                    print("  no indicator expressions")
            atomic = result.get("atomic_decomposition", {})
            atomic_labels = {
                "atomic_compatible": "atomic-compatible symmetry labels (nonnegative integer BR sum)",
                "symmetry_indicated_fragile": "symmetry-indicated fragile topology (for an isolated band set)",
                "symmetry_indicated_stable_obstruction": "symmetry-indicated stable Wannier obstruction (for an isolated band set)",
                "undetermined": "undetermined",
                "not_applicable": "not applicable",
            }
            for group, check in atomic.items():
                prefix = _screen_group_prefix(str(group), len(atomic))
                label = atomic_labels.get(check.get("status"), "undetermined")
                print(f"{kind} {prefix}atomic decomposition: {label}")
                if check.get("status") == "atomic_compatible":
                    terms = check.get("decomposition", [])
                    text = " + ".join(f"{term['coefficient']}*{term.get('label', term['generator_index'])}" for term in terms[:8])
                    if len(terms) > 8:
                        text += f" + ... ({len(terms)} terms; use --detail for the full decomposition)"
                    print(f"  physical BR sum: {text or '0'}")
                elif check.get("status") == "symmetry_indicated_fragile":
                    print("  signed integer BR sum exists; no nonnegative integer BR sum exists (exact check)")
                else:
                    print(f"  {check.get('reason')}")
            if result.get("output_json"):
                print(f"{kind} wrote: {result.get('output_json')}")
    non_insulating = {"topological_semimetal", "symmetry_enforced_semimetal"}
    return 1 if failed or any(result.get("status") in non_insulating for result in results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
