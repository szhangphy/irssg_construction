#!/usr/bin/env python3
"""Check whether computed irrep multiplicities satisfy TQC compatibility."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def check_branch(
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
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check irrep multiplicities against an IRSSG/TQC compatibility_requirements JSON."
    )
    parser.add_argument("requirements", type=Path, help="compatibility_requirements.json path.")
    parser.add_argument("multiplicities", type=Path, help="Filled multiplicity JSON path.")
    parser.add_argument(
        "--group-type",
        choices=("single", "double"),
        help="Check only one representation branch.",
    )
    parser.add_argument(
        "--missing-zero",
        action="store_true",
        help="Treat omitted multiplicities as zero instead of reporting an input error.",
    )
    parser.add_argument(
        "--allow-negative",
        action="store_true",
        help="Allow negative entries in the input vector for lattice debugging.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    requirements = _load_json(args.requirements)
    multiplicities = _load_json(args.multiplicities)
    branches = requirements.get("k_representations", {})
    if args.group_type:
        if args.group_type not in branches:
            raise SystemExit(f"{args.group_type} branch is not present in {args.requirements}")
        group_types = [args.group_type]
    else:
        group_types = sorted(branches)

    results: dict[str, Any] = {}
    for group_type in group_types:
        payload = _group_payload(multiplicities, group_type)
        results[group_type] = check_branch(
            branches[group_type],
            payload,
            missing_zero=args.missing_zero,
            allow_negative=args.allow_negative,
        )

    output = {
        "requirements": str(args.requirements),
        "multiplicities": str(args.multiplicities),
        "results": results,
    }
    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        for group_type in group_types:
            result = results[group_type]
            status = "compatible" if result.get("compatible") else "incompatible"
            print(f"{group_type}: {status} ({result.get('reason') or result.get('input_error')})")
            if result.get("missing_labels"):
                print(f"  missing labels: {', '.join(result['missing_labels'])}")
            if result.get("basis_coordinates") is not None:
                print(f"  BS coordinates: {result['basis_coordinates']}")
    return 0 if all(result.get("compatible") for result in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
