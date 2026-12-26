#!/usr/bin/env python3
"""Compute the symmetry-indicator quotient BS / AI from BS and EBR data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form
from tqc._smith import smith_normal_decomp


if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


def _variable_key(variable: dict[str, Any], *, use_local_cells: bool) -> tuple[str, str, str]:
    if "irrep" not in variable:
        raise ValueError(f"BS variable is missing irrep field: {variable}")
    if use_local_cells:
        if "cell" not in variable:
            raise ValueError(f"BS variable is missing exact local cell field: {variable}")
        return "cell", str(variable["cell"]), str(variable["irrep"])
    if "k_label" not in variable:
        raise ValueError(f"BS variable is missing k_label field: {variable}")
    return "k_label", str(variable["k_label"]), str(variable["irrep"])


def _ebr_column_labels(ebr_data: dict[str, Any]) -> list[tuple[str, str]]:
    labels: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for k_label in ebr_data["k_labels"]:
        for entry in k_label["wyckoff_ebrs"]:
            key = (str(entry["wyckoff_letter"]), str(entry["site_irrep"]))
            if key in seen:
                continue
            seen.add(key)
            labels.append(key)
    return labels


def _ebr_lookup(ebr_data: dict[str, Any]) -> dict[tuple[str, str, str, str, str], int]:
    lookup: dict[tuple[str, str, str, str, str], int] = {}
    for k_label in ebr_data["k_labels"]:
        label = str(k_label["label"])
        irreps = [str(irrep) for irrep in k_label["irreps"]]
        for entry in k_label["wyckoff_ebrs"]:
            values = [int(value) for value in entry["multiplicities"]]
            if len(values) != len(irreps):
                raise ValueError(f"EBR multiplicity length mismatch at {label}: {entry}")
            for irrep, value in zip(irreps, values):
                key = ("k_label", label, irrep, str(entry["wyckoff_letter"]), str(entry["site_irrep"]))
                lookup[key] = value
    for cell in ebr_data.get("local_cells", []):
        label = str(cell["label"])
        irreps = [str(irrep) for irrep in cell["irreps"]]
        for entry in cell["wyckoff_ebrs"]:
            values = [int(value) for value in entry["multiplicities"]]
            if len(values) != len(irreps):
                raise ValueError(f"EBR multiplicity length mismatch at local cell {label}: {entry}")
            for irrep, value in zip(irreps, values):
                key = ("cell", label, irrep, str(entry["wyckoff_letter"]), str(entry["site_irrep"]))
                lookup[key] = value
    return lookup


def _build_atomic_columns(
    variables: list[dict[str, Any]],
    ebr_data: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    ebr_labels = _ebr_column_labels(ebr_data)
    ebr_lookup = _ebr_lookup(ebr_data)
    use_local_cells = "local_cells" in ebr_data
    generators: list[dict[str, Any]] = []
    columns: list[list[int]] = []
    for wyckoff_letter, site_irrep in ebr_labels:
        vector: list[int] = []
        for variable in variables:
            scope, label, irrep = _variable_key(variable, use_local_cells=use_local_cells)
            key = (scope, label, irrep, wyckoff_letter, site_irrep)
            if key not in ebr_lookup:
                raise ValueError(
                    "EBR data do not contain the BS coordinate "
                    f"{scope}={label}, irrep={irrep}, EBR={wyckoff_letter}:{site_irrep}"
                )
            vector.append(int(ebr_lookup[key]))
        generators.append(
            {
                "wyckoff_letter": wyckoff_letter,
                "site_irrep": site_irrep,
                "label": f"{wyckoff_letter}:{site_irrep}",
            }
        )
        columns.append(vector)
    return generators, columns


def _sparse_c_rows(bs_data: dict[str, Any], column_count: int) -> list[list[tuple[int, int]]]:
    if "full_c_sparse_rows" in bs_data:
        sparse_rows: list[list[tuple[int, int]]] = []
        for row in bs_data["full_c_sparse_rows"]:
            sparse_row = [(int(idx), int(coeff)) for idx, coeff in row]
            for idx, _coeff in sparse_row:
                if idx < 0 or idx >= column_count:
                    raise ValueError(f"sparse C-row index {idx} is outside vector length {column_count}")
            sparse_rows.append(sparse_row)
        return sparse_rows

    sparse_rows: list[list[tuple[int, int]]] = []
    for row in bs_data.get("full_c_matrix", []):
        if len(row) != column_count:
            raise ValueError(f"C-row width {len(row)} does not match vector length {column_count}")
        sparse_rows.append(
            [(idx, int(coeff)) for idx, coeff in enumerate(row) if int(coeff) != 0]
        )
    return sparse_rows


def _sparse_row_value(sparse_row: list[tuple[int, int]], column: list[int]) -> int:
    return sum(coeff * int(column[idx]) for idx, coeff in sparse_row)


def _summarize_row_meta(meta: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "constraint",
        "source_manifold",
        "target_manifold",
        "source_cell",
        "target_cell",
        "source_k_label",
        "target_k_label",
        "paper_path_label",
        "paper_path_uid",
        "irrep",
        "left_irrep",
        "right_irrep",
        "monodromy_source",
        "reciprocal_shift",
    ]
    return {key: meta[key] for key in keys if key in meta}


def _full_c_violations(bs_data: dict[str, Any], column: list[int]) -> list[dict[str, Any]]:
    rows = _sparse_c_rows(bs_data, len(column))
    row_meta = list(bs_data.get("row_meta", []))
    violations: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        value = _sparse_row_value(row, column)
        if value == 0:
            continue
        meta = row_meta[row_idx] if row_idx < len(row_meta) and isinstance(row_meta[row_idx], dict) else {}
        violations.append(
            {
                "row_index": row_idx,
                "value": value,
                "row_meta": _summarize_row_meta(meta),
            }
        )
    return violations


def _project_to_bs_variables(bs_data: dict[str, Any], full_column: list[int]) -> list[int]:
    projection = bs_data.get("paper_maximal_variable_indices")
    if projection is None:
        if len(full_column) != len(bs_data["variables"]):
            raise ValueError("BS output has no projection indices but full/projected variable counts differ")
        return list(full_column)
    projected = [int(full_column[int(idx)]) for idx in projection]
    if len(projected) != len(bs_data["variables"]):
        raise ValueError("projected atomic vector length does not match BS variable count")
    return projected


def _violations_from_matrix(
    bs_data: dict[str, Any],
    violation_matrix: sp.Matrix,
    column_idx: int,
) -> list[dict[str, Any]]:
    row_meta = list(bs_data.get("row_meta", []))
    violations: list[dict[str, Any]] = []
    for row_idx in range(violation_matrix.rows):
        value = int(violation_matrix[row_idx, column_idx])
        if value == 0:
            continue
        meta = row_meta[row_idx] if row_idx < len(row_meta) and isinstance(row_meta[row_idx], dict) else {}
        violations.append(
            {
                "row_index": row_idx,
                "value": value,
                "row_meta": _summarize_row_meta(meta),
            }
        )
    return violations


def _combination_violations_from_matrix(
    bs_data: dict[str, Any],
    violation_matrix: sp.Matrix,
    coeffs: list[int],
) -> list[dict[str, Any]]:
    row_meta = list(bs_data.get("row_meta", []))
    violations: list[dict[str, Any]] = []
    for row_idx in range(violation_matrix.rows):
        value = sum(
            int(violation_matrix[row_idx, col_idx]) * coeff
            for col_idx, coeff in enumerate(coeffs)
            if coeff != 0
        )
        if value == 0:
            continue
        meta = row_meta[row_idx] if row_idx < len(row_meta) and isinstance(row_meta[row_idx], dict) else {}
        violations.append(
            {
                "row_index": row_idx,
                "value": value,
                "row_meta": _summarize_row_meta(meta),
            }
        )
    return violations


def _build_valid_projected_atomic_columns_from_matrix(
    bs_data: dict[str, Any],
    raw_generators: list[dict[str, Any]],
    full_columns: list[list[int]],
    violation_matrix: sp.Matrix,
) -> tuple[list[list[int]], list[dict[str, Any]], list[dict[str, Any]]]:
    accepted_generators: list[dict[str, Any]] = []
    accepted_columns: list[list[int]] = []
    rejected_generators: list[dict[str, Any]] = []
    for col_idx, (generator, full_column) in enumerate(zip(raw_generators, full_columns)):
        violations = _violations_from_matrix(bs_data, violation_matrix, col_idx)
        if violations:
            rejected = dict(generator)
            rejected["nonzero_constraint_count"] = len(violations)
            rejected["nonzero_constraints"] = violations
            rejected_generators.append(rejected)
            continue
        accepted_generators.append(generator)
        accepted_columns.append(_project_to_bs_variables(bs_data, full_column))
    return accepted_columns, accepted_generators, rejected_generators


def _identity_kernel_basis(column_count: int) -> list[list[int]]:
    return [
        [1 if row_idx == col_idx else 0 for row_idx in range(column_count)]
        for col_idx in range(column_count)
    ]


def _without_zero_rows(matrix: sp.Matrix) -> sp.Matrix:
    if matrix.rows == 0:
        return matrix
    nonzero_rows = [
        row_idx
        for row_idx in range(matrix.rows)
        if any(matrix[row_idx, col_idx] != 0 for col_idx in range(matrix.cols))
    ]
    if len(nonzero_rows) == matrix.rows:
        return matrix
    if not nonzero_rows:
        return sp.zeros(0, matrix.cols)
    return matrix.extract(nonzero_rows, list(range(matrix.cols)))


def _integer_kernel_basis(matrix: sp.Matrix, column_count: int) -> list[list[int]]:
    if column_count == 0:
        return []
    matrix = _without_zero_rows(matrix)
    if matrix.rows == 0:
        return _identity_kernel_basis(column_count)
    diagonal, _left, right = smith_normal_decomp(matrix, domain=sp.ZZ)
    rank = 0
    for idx in range(min(diagonal.rows, diagonal.cols)):
        if int(diagonal[idx, idx]) != 0:
            rank += 1
    basis: list[list[int]] = []
    for col_idx in range(rank, right.cols):
        basis.append([int(right[row_idx, col_idx]) for row_idx in range(right.rows)])
    return basis


def _constraint_violation_matrix(
    bs_data: dict[str, Any],
    raw_columns: list[list[int]],
) -> sp.Matrix:
    column_count = len(raw_columns[0]) if raw_columns else len(bs_data.get("full_variables", bs_data["variables"]))
    sparse_rows = _sparse_c_rows(bs_data, column_count)
    if not raw_columns:
        return sp.zeros(len(sparse_rows), 0)
    if not sparse_rows:
        return sp.zeros(0, len(raw_columns))
    return sp.Matrix(
        [
            [_sparse_row_value(sparse_row, raw_column) for raw_column in raw_columns]
            for sparse_row in sparse_rows
        ]
    )


def _combination_terms(
    coeffs: list[int],
    raw_generators: list[dict[str, Any]],
) -> list[str]:
    return [
        f"{coeff}*{raw_generators[idx]['label']}"
        for idx, coeff in enumerate(coeffs)
        if coeff != 0
    ]


def _raw_atomic_constraint_kernel(
    bs_data: dict[str, Any],
    raw_columns: list[list[int]],
    raw_generators: list[dict[str, Any]],
    violation_matrix: sp.Matrix | None = None,
) -> list[dict[str, Any]]:
    if not raw_columns:
        return []
    if violation_matrix is None:
        violation_matrix = _constraint_violation_matrix(bs_data, raw_columns)
    basis: list[dict[str, Any]] = []
    for coeffs in _integer_kernel_basis(violation_matrix, len(raw_columns)):
        basis.append({"coefficients": coeffs, "terms": _combination_terms(coeffs, raw_generators)})
    return basis


def _closed_projected_atomic_columns(
    bs_data: dict[str, Any],
    raw_full_columns: list[list[int]],
    kernel_basis: list[dict[str, Any]],
    violation_matrix: sp.Matrix | None = None,
) -> list[list[int]]:
    columns: list[list[int]] = []
    for basis_vector in kernel_basis:
        coeffs = [int(value) for value in basis_vector["coefficients"]]
        full_column = [
            sum(coeff * int(raw_full_columns[col_idx][row_idx]) for col_idx, coeff in enumerate(coeffs))
            for row_idx in range(len(raw_full_columns[0]))
        ]
        violations = (
            _combination_violations_from_matrix(bs_data, violation_matrix, coeffs)
            if violation_matrix is not None
            else _full_c_violations(bs_data, full_column)
        )
        if violations:
            raise ValueError(
                "internal error: integer-kernel atomic combination still violates full BS constraints"
            )
        columns.append(_project_to_bs_variables(bs_data, full_column))
    return columns


def _raw_atomic_constraint_nullspace(
    bs_data: dict[str, Any],
    raw_columns: list[list[int]],
    raw_generators: list[dict[str, Any]],
    violation_matrix: sp.Matrix | None = None,
) -> list[dict[str, Any]]:
    if not raw_columns:
        return []
    if violation_matrix is None:
        violation_matrix = _constraint_violation_matrix(bs_data, raw_columns)
    violation_matrix = _without_zero_rows(violation_matrix)
    if violation_matrix.rows == 0:
        return [
            {"coefficients": coeffs, "terms": _combination_terms(coeffs, raw_generators)}
            for coeffs in _identity_kernel_basis(len(raw_columns))
        ]
    basis: list[dict[str, Any]] = []
    for vector in violation_matrix.nullspace():
        denominators = [value.q for value in vector]
        if not denominators:
            lcm = 1
        elif len(denominators) == 1:
            lcm = int(denominators[0])
        else:
            lcm = int(sp.ilcm(*denominators))
        coeffs = [int(value * lcm) for value in vector]
        gcd = 0
        for coeff in coeffs:
            gcd = int(sp.igcd(gcd, abs(coeff)))
        if gcd > 1:
            coeffs = [coeff // gcd for coeff in coeffs]
        first_nonzero = next((coeff for coeff in coeffs if coeff != 0), 1)
        if first_nonzero < 0:
            coeffs = [-coeff for coeff in coeffs]
        basis.append({"coefficients": coeffs, "terms": _combination_terms(coeffs, raw_generators)})
    return basis


def _column_lattice_basis(columns: list[list[int]], height: int) -> list[list[int]]:
    if height == 0 or not columns:
        return []
    matrix = sp.Matrix(height, len(columns), lambda i, j: int(columns[j][i]))
    hnf = hermite_normal_form(matrix)
    basis: list[list[int]] = []
    for col_idx in range(hnf.cols):
        col = [int(hnf[row_idx, col_idx]) for row_idx in range(hnf.rows)]
        if any(value != 0 for value in col):
            basis.append(col)
    return basis


def _coordinates_in_bs_basis(
    bs_basis_columns: list[list[int]],
    atomic_columns: list[list[int]],
) -> list[list[int]]:
    if not bs_basis_columns:
        if any(any(value != 0 for value in col) for col in atomic_columns):
            raise ValueError("nonzero AI column cannot lie in the zero BS lattice")
        return []
    height = len(bs_basis_columns[0])
    rank = len(bs_basis_columns)
    B = sp.Matrix(height, rank, lambda i, j: int(bs_basis_columns[j][i]))
    coords: list[list[int]] = []
    for col_idx, column in enumerate(atomic_columns):
        rhs = sp.Matrix([int(value) for value in column])
        solution, params = B.gauss_jordan_solve(rhs)
        if params.rows:
            raise ValueError(f"BS basis is not independent; free coordinates while solving AI column {col_idx}")
        coordinate = []
        for value in solution:
            if value.q != 1:
                raise ValueError(
                    f"AI generator {col_idx} is not an integer vector in the BS lattice: coordinate={solution}"
                )
            coordinate.append(int(value))
        coords.append(coordinate)
    return coords


def _smith_indicator_data(matrix_rows_by_columns: list[list[int]], row_count: int) -> dict[str, Any]:
    if row_count == 0:
        return {
            "diagonal": [],
            "torsion": [],
            "rank": 0,
            "free_rank": 0,
            "left_transform": [],
        }
    if not matrix_rows_by_columns:
        return {
            "diagonal": [],
            "torsion": [],
            "rank": 0,
            "free_rank": row_count,
            "left_transform": [
                [1 if row_idx == col_idx else 0 for col_idx in range(row_count)]
                for row_idx in range(row_count)
            ],
        }
    M = sp.Matrix(row_count, len(matrix_rows_by_columns), lambda i, j: int(matrix_rows_by_columns[j][i]))
    D, left, _right = smith_normal_decomp(M, domain=sp.ZZ)
    diagonal: list[int] = []
    left_rows: list[list[int]] = [
        [int(left[row_idx, col_idx]) for col_idx in range(left.cols)]
        for row_idx in range(left.rows)
    ]
    for idx in range(min(D.rows, D.cols)):
        value = int(D[idx, idx])
        if value == 0:
            continue
        if value < 0:
            value = -value
            left_rows[idx] = [-entry for entry in left_rows[idx]]
        diagonal.append(value)
    rank = len(diagonal)
    free_rank = row_count - rank
    torsion = [value for value in diagonal if value > 1]
    return {
        "diagonal": diagonal,
        "torsion": torsion,
        "rank": rank,
        "free_rank": free_rank,
        "left_transform": left_rows,
    }


def _json_integer_payload(value: int) -> int | str:
    text = str(value)
    if len(text.lstrip("-")) > 4000:
        return text
    return value


def _json_safe_exact_payload(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return _json_integer_payload(value)
    if isinstance(value, list):
        return [_json_safe_exact_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe_exact_payload(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_safe_exact_payload(item) for key, item in value.items()}
    return value


def _fraction_payload(value: sp.Rational) -> dict[str, int | str]:
    rational = sp.Rational(value)
    numerator = int(rational.p)
    denominator = int(rational.q)
    return {
        "numerator": _json_integer_payload(numerator),
        "denominator": _json_integer_payload(denominator),
        "text": str(numerator) if denominator == 1 else f"{numerator}/{denominator}",
    }


def _format_linear_expression(terms: list[dict[str, Any]]) -> str:
    if not terms:
        return "0"
    pieces: list[str] = []
    for term in terms:
        coeff = sp.Rational(int(term["numerator"]), int(term["denominator"]))
        label = str(term["variable_label"])
        sign = "-" if coeff < 0 else "+"
        abs_coeff = abs(coeff)
        if abs_coeff == 1:
            body = label
        else:
            body = f"{abs_coeff}*{label}"
        if not pieces:
            pieces.append(f"- {body}" if sign == "-" else body)
        else:
            pieces.append(f" {sign} {body}")
    return "".join(pieces)


def _balanced_remainder(value: int, modulus: int) -> int:
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}")
    remainder = int(value) % modulus
    if remainder > modulus // 2:
        remainder -= modulus
    return remainder


def _canonical_rational_modulus(value: sp.Rational, modulus: int) -> sp.Rational:
    rational = sp.Rational(value)
    numerator = int(rational.p)
    denominator = int(rational.q)
    numerator_modulus = modulus * denominator
    return sp.Rational(_balanced_remainder(numerator, numerator_modulus), denominator)


def _variable_expression_from_coefficients(
    coefficients: list[sp.Rational],
    variables: list[dict[str, Any]],
) -> dict[str, Any]:
    payload_coeffs = [_fraction_payload(coeff) for coeff in coefficients]
    terms: list[dict[str, Any]] = []
    for idx, coeff in enumerate(coefficients):
        if coeff == 0:
            continue
        frac = _fraction_payload(coeff)
        terms.append(
            {
                "variable_position": idx + 1,
                "variable_index": int(variables[idx].get("index", idx)),
                "variable_label": _variable_label(variables[idx], idx),
                **frac,
            }
        )
    return {
        "coefficients": payload_coeffs,
        "terms": terms,
        "expression": _format_linear_expression(terms),
    }


def _variable_label(variable: dict[str, Any], fallback_index: int) -> str:
    if "label" in variable:
        return str(variable["label"])
    manifold = variable.get("manifold") or variable.get("paper_manifold") or variable.get("k_label") or variable.get("cell")
    irrep = variable.get("irrep")
    if manifold is not None and irrep is not None:
        return f"{manifold}:{irrep}"
    return f"v{fallback_index + 1}"


def _variable_expression_for_bs_row(
    bs_basis_columns: list[list[int]],
    bs_row: list[int],
    variables: list[dict[str, Any]],
    modulus: int | None = None,
) -> dict[str, Any]:
    if not bs_basis_columns:
        return {"coefficients": [], "terms": [], "expression": "0"}
    variable_count = len(variables)
    rank = len(bs_basis_columns)
    if len(bs_row) != rank:
        raise ValueError("indicator BS-coordinate row has wrong width")
    height = len(bs_basis_columns[0])
    if height != variable_count:
        raise ValueError("BS basis height does not match variable count")
    B = sp.Matrix(height, rank, lambda i, j: int(bs_basis_columns[j][i]))
    rhs = sp.Matrix([int(value) for value in bs_row])
    solution, params = B.T.gauss_jordan_solve(rhs)
    for symbol in list(params):
        solution = solution.subs(symbol, 0)

    coefficients = [sp.Rational(value) for value in solution]
    if modulus is not None:
        coefficients = [_canonical_rational_modulus(coeff, modulus) for coeff in coefficients]
    return _variable_expression_from_coefficients(coefficients, variables)


def _torsion_variable_expression_for_bs_row(
    bs_basis_columns: list[list[int]],
    bs_row: list[int],
    variables: list[dict[str, Any]],
    modulus: int,
) -> tuple[dict[str, Any], str]:
    if not bs_basis_columns:
        return {"coefficients": [], "terms": [], "expression": "0"}, "integer_modular"
    variable_count = len(variables)
    rank = len(bs_basis_columns)
    if len(bs_row) != rank:
        raise ValueError("indicator BS-coordinate row has wrong width")
    height = len(bs_basis_columns[0])
    if height != variable_count:
        raise ValueError("BS basis height does not match variable count")

    A = sp.Matrix(rank, variable_count, lambda i, j: int(bs_basis_columns[i][j]))
    rhs = sp.Matrix([int(value) for value in bs_row])
    diagonal, left, right = smith_normal_decomp(A, domain=sp.ZZ)
    transformed_rhs = left * rhs
    y_values = [0 for _ in range(right.cols)]
    for row_idx in range(rank):
        diagonal_value = int(diagonal[row_idx, row_idx])
        rhs_value = int(transformed_rhs[row_idx]) % modulus
        divisor = int(sp.igcd(abs(diagonal_value), modulus))
        if rhs_value % divisor != 0:
            fallback = _variable_expression_for_bs_row(bs_basis_columns, bs_row, variables, modulus=modulus)
            return fallback, "rational_modular"
        reduced_modulus = modulus // divisor
        if reduced_modulus == 1:
            y_values[row_idx] = 0
            continue
        reduced_diagonal = (diagonal_value // divisor) % reduced_modulus
        reduced_rhs = (rhs_value // divisor) % reduced_modulus
        y_values[row_idx] = (reduced_rhs * pow(reduced_diagonal, -1, reduced_modulus)) % reduced_modulus

    x_values = right * sp.Matrix(y_values)
    coefficients = [
        sp.Rational(_balanced_remainder(int(x_values[idx]), modulus))
        for idx in range(variable_count)
    ]
    for row_idx in range(rank):
        lhs_value = sum(int(A[row_idx, col_idx]) * int(coefficients[col_idx]) for col_idx in range(variable_count))
        if (lhs_value - int(bs_row[row_idx])) % modulus != 0:
            raise ValueError("internal error: modular variable expression failed verification")
    return _variable_expression_from_coefficients(coefficients, variables), "integer_modular"


def _format_cyclic_factor(modulus: int) -> str:
    return f"Z_{int(modulus)}"


def _format_indicator_group(torsion: list[int] | tuple[int, ...], free_rank: int) -> str:
    factors = [_format_cyclic_factor(modulus) for modulus in torsion]
    factors.extend("Z" for _ in range(int(free_rank)))
    return "0" if not factors else " x ".join(factors)


def _indicator_expressions(
    variables: list[dict[str, Any]],
    bs_basis_columns: list[list[int]],
    smith_data: dict[str, Any],
) -> list[dict[str, Any]]:
    expressions: list[dict[str, Any]] = []
    left_rows = [[int(value) for value in row] for row in smith_data["left_transform"]]
    diagonal = [int(value) for value in smith_data["diagonal"]]
    rank = int(smith_data["rank"])
    expression_index = 1
    for row_idx, modulus in enumerate(diagonal):
        if modulus <= 1:
            continue
        bs_row = [_balanced_remainder(value, modulus) for value in left_rows[row_idx]]
        variable_expression, expression_kind = _torsion_variable_expression_for_bs_row(
            bs_basis_columns,
            bs_row,
            variables,
            modulus,
        )
        expressions.append(
            {
                "index": expression_index,
                "factor": _format_cyclic_factor(modulus),
                "modulus": modulus,
                "smith_row": row_idx,
                "bs_basis_coefficients": bs_row,
                "bs_basis_coefficients_are_modulus_reduced": True,
                "variable_expression_kind": expression_kind,
                "variable_expression": variable_expression,
                "expression_mod": f"{variable_expression['expression']} mod {modulus}",
                "meaning": "For a BS vector n=B*y, this indicator is (U*y)_row modulo modulus.",
            }
        )
        expression_index += 1
    for row_idx in range(rank, len(bs_basis_columns)):
        bs_row = left_rows[row_idx]
        variable_expression = _variable_expression_for_bs_row(bs_basis_columns, bs_row, variables)
        expressions.append(
            {
                "index": expression_index,
                "factor": "Z",
                "modulus": None,
                "smith_row": row_idx,
                "bs_basis_coefficients": bs_row,
                "variable_expression": variable_expression,
                "expression_mod": variable_expression["expression"],
                "meaning": "For a BS vector n=B*y, this free indicator is (U*y)_row.",
            }
        )
        expression_index += 1
    return expressions


def compute_indicator(bs_data: dict[str, Any], ebr_data: dict[str, Any]) -> dict[str, Any]:
    if int(bs_data["sgnum"]) != int(ebr_data["sgnum"]):
        raise ValueError(f"SG mismatch: BS {bs_data['sgnum']} vs EBR {ebr_data['sgnum']}")
    if str(ebr_data.get("group_type", "")) and str(bs_data.get("metadata", {}).get("representation_group_type", "")):
        if str(ebr_data["group_type"]) != str(bs_data["metadata"]["representation_group_type"]):
            raise ValueError(
                f"group type mismatch: BS {bs_data['metadata']['representation_group_type']} vs EBR {ebr_data['group_type']}"
            )

    variables = list(bs_data["variables"])
    bs_basis = [[int(value) for value in col] for col in bs_data["bs_integer_basis"]]
    raw_atomic_generators, raw_full_atomic_columns = _build_atomic_columns(
        list(bs_data.get("full_variables", bs_data["variables"])),
        ebr_data,
    )
    violation_matrix = _constraint_violation_matrix(bs_data, raw_full_atomic_columns)
    atomic_columns, atomic_generators, rejected_atomic_generators = (
        _build_valid_projected_atomic_columns_from_matrix(
            bs_data,
            raw_atomic_generators,
            raw_full_atomic_columns,
            violation_matrix,
        )
    )
    if rejected_atomic_generators:
        rejected_labels = [str(item["label"]) for item in rejected_atomic_generators]
        raise ValueError(
            "raw atomic generators must lie in BS; compatibility rejected "
            f"{len(rejected_atomic_generators)} generators: {rejected_labels}"
        )
    valid_raw_atomic_combinations = _raw_atomic_constraint_nullspace(
        bs_data,
        raw_full_atomic_columns,
        raw_atomic_generators,
        violation_matrix=violation_matrix,
    )
    closed_raw_atomic_combinations = _raw_atomic_constraint_kernel(
        bs_data,
        raw_full_atomic_columns,
        raw_atomic_generators,
        violation_matrix=violation_matrix,
    )
    closed_atomic_columns = _closed_projected_atomic_columns(
        bs_data,
        raw_full_atomic_columns,
        closed_raw_atomic_combinations,
        violation_matrix=violation_matrix,
    )
    atomic_basis = _column_lattice_basis(closed_atomic_columns, len(variables))
    atomic_coordinates = _coordinates_in_bs_basis(bs_basis, atomic_basis)
    smith_data = _smith_indicator_data(atomic_coordinates, len(bs_basis))
    torsion = list(smith_data["torsion"])
    atomic_rank_in_bs = int(smith_data["rank"])
    free_rank = int(smith_data["free_rank"])
    expressions = _indicator_expressions(variables, bs_basis, smith_data)
    indicator_group = _format_indicator_group(torsion, free_rank)
    status = "complete"

    return {
        "sgnum": int(bs_data["sgnum"]),
        "group_type": ebr_data.get("group_type"),
        "basis": "primitive",
        "variable_layer": bs_data.get("projected_variable_layer", bs_data.get("variable_layer")),
        "variable_count": len(variables),
        "bs_rank": len(bs_basis),
        "raw_atomic_generator_count": len(raw_atomic_generators),
        "accepted_atomic_generator_count": len(atomic_columns),
        "rejected_atomic_generator_count": len(rejected_atomic_generators),
        "closed_atomic_generator_count": len(closed_atomic_columns),
        "atomic_rank_in_variable_lattice": len(atomic_basis),
        "atomic_rank_in_bs_lattice": atomic_rank_in_bs,
        "indicator_free_rank": free_rank,
        "indicator_factors": torsion,
        "indicator_group": indicator_group,
        "indicator_expressions": expressions,
        "indicator_expression_basis": {
            "bs_basis_coordinates": "If n is a valid BS vector and n = B*y in bs_integer_basis columns, the Smith left-transform row gives U*y.",
            "variable_expression": "Each expression is the same integer/rational linear form written in the output variable multiplicities; it is evaluated on BS-valid vectors.",
        },
        "indicator_status": status,
        "variables": variables,
        "bs_integer_basis": bs_basis,
        "raw_atomic_generators": raw_atomic_generators,
        "atomic_generators": atomic_generators,
        "atomic_generator_columns_in_variables": atomic_columns,
        "rejected_atomic_generators": rejected_atomic_generators,
        "valid_raw_atomic_combinations": valid_raw_atomic_combinations,
        "closed_raw_atomic_combinations": closed_raw_atomic_combinations,
        "closed_atomic_generators": closed_raw_atomic_combinations,
        "closed_atomic_columns_in_variables": closed_atomic_columns,
        "atomic_basis_in_variables": atomic_basis,
        "atomic_basis_in_bs_coordinates": atomic_coordinates,
        "atomic_smith_diagonal": smith_data["diagonal"],
        "atomic_smith_left_transform": smith_data["left_transform"],
        "source": (
            "coker(AI -> BS) using Smith normal form in the BS integer basis; "
            "AI is generated by projected raw EBR integer combinations z satisfying C_full E_raw z = 0"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute the symmetry-indicator quotient BS / AI.")
    parser.add_argument("--bs-json", type=Path, required=True)
    parser.add_argument("--ebr-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    bs_data = json.loads(args.bs_json.read_text(encoding="utf-8"))
    ebr_data = json.loads(args.ebr_json.read_text(encoding="utf-8"))
    indicator = compute_indicator(bs_data, ebr_data)
    indicator_payload = _json_safe_exact_payload(indicator)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(indicator_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(indicator_payload, ensure_ascii=False, indent=2))
    else:
        status = indicator.get("indicator_status", "complete")
        qualifier = "" if status == "complete" else f" ({status}; tentative)"
        print(f"SG {indicator['sgnum']} {indicator.get('group_type')}: indicator {indicator['indicator_group']}{qualifier}")
        print(
            f"rank BS={indicator['bs_rank']}, rank AI in BS={indicator['atomic_rank_in_bs_lattice']}, "
            f"free={indicator['indicator_free_rank']}, torsion={indicator['indicator_factors']}"
        )
        print(
            f"atomic generators accepted={indicator['accepted_atomic_generator_count']}, "
            f"rejected={indicator['rejected_atomic_generator_count']}"
        )


if __name__ == "__main__":
    main()
