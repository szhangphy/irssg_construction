#!/usr/bin/env python3
"""
Strict BS solver for the paper-aligned Python mainline.

This module solves the integer kernel of the compatibility matrix after the
exact-layer variables have been projected onto the paper-maximal manifold layer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form
from exact_affine_core import integer_kernel_basis, primitive_row


def sparse_vector_text(vector: list[int], variables: list[dict[str, Any]]) -> str:
    pieces = []
    for value, variable in zip(vector, variables):
        if value == 0:
            continue
        pieces.append(f"{value:+d}*{variable_label(variable)}")
    return " ".join(pieces) if pieces else "0"


def normalize_variables(raw_variables: list[Any]) -> list[dict[str, Any]]:
    variables: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_variables):
        if not isinstance(raw, dict):
            raise TypeError("Each variable must be an object.")
        variable = dict(raw)
        if "label" not in variable:
            raise ValueError(f"Variable is missing required label field: {variable}")
        variable["index"] = int(variable["index"]) if "index" in variable else idx
        variables.append(variable)
    return variables


def variable_label(variable: dict[str, Any]) -> str:
    if "label" not in variable:
        raise ValueError(f"Variable is missing required label field: {variable}")
    return str(variable["label"])


def column_lattice_basis(columns: list[list[int]], height: int) -> list[list[int]]:
    if height == 0 or not columns:
        return []
    matrix = sp.Matrix(height, len(columns), lambda i, j: int(columns[j][i]))
    if matrix.cols == 0:
        return []
    hnf = hermite_normal_form(matrix)
    basis: list[list[int]] = []
    for col_idx in range(hnf.cols):
        column = [int(hnf[row_idx, col_idx]) for row_idx in range(hnf.rows)]
        if all(value == 0 for value in column):
            continue
        basis.append(column)
    return basis


def build_paper_maximal_projection(
    data: dict[str, Any],
    variables: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[int]]:
    if "paper_maximal_variable_indices" not in data:
        raise ValueError("Missing paper_maximal_variable_indices for paper-maximal output projection.")
    maximal_indices_raw = data["paper_maximal_variable_indices"]
    if any(type(idx) is not int for idx in maximal_indices_raw):
        raise ValueError("paper_maximal_variable_indices must contain integer indices.")
    maximal_indices = [int(idx) for idx in maximal_indices_raw]
    if len(set(maximal_indices)) != len(maximal_indices):
        raise ValueError("Duplicate exact variable in paper-maximal projection.")
    if any(idx < 0 or idx >= len(variables) for idx in maximal_indices):
        raise ValueError("Paper-maximal projection index is outside exact variables.")
    if "paper_projected_variables" not in data:
        raise ValueError("Missing paper_projected_variables for paper-maximal output projection.")
    projected_variables_raw = data["paper_projected_variables"]
    if len(projected_variables_raw) != len(maximal_indices):
        raise ValueError("paper_projected_variables must match paper_maximal_variable_indices in length.")
    maximal_variables = normalize_variables(list(projected_variables_raw))
    for out_idx, variable in enumerate(maximal_variables):
        source = variables[maximal_indices[out_idx]]
        if variable.get("is_maximal") is not True:
            raise ValueError("Paper-maximal projection contains a nonmaximal variable.")
        if variable.get("exact_manifold", variable.get("manifold")) != source.get("manifold"):
            raise ValueError("Paper-maximal projection refers to the wrong exact manifold.")
        if variable.get("irrep") != source.get("irrep"):
            raise ValueError("Paper-maximal projection refers to the wrong irrep.")
        variable["index"] = out_idx
    if "paper_maximal_manifolds" in data:
        projected_labels = {str(v["manifold"]) for v in maximal_variables}
        if projected_labels != set(data["paper_maximal_manifolds"]):
            raise ValueError("Projected variables do not cover exactly the selected maximal manifolds.")
    return maximal_variables, maximal_indices


def canonical_constraint_rows(
    rows: list[list[int]],
    row_meta: list[Any],
) -> tuple[list[list[int]], list[Any], int]:
    """Drop zero rows and duplicate primitive equations without changing ker_Z(C)."""

    reduced_rows: list[list[int]] = []
    reduced_meta: list[Any] = []
    seen: set[tuple[int, ...]] = set()
    for idx, row in enumerate(rows):
        if all(value == 0 for value in row):
            continue
        canonical = primitive_row(row)
        key = tuple(canonical)
        if key in seen:
            continue
        seen.add(key)
        reduced_rows.append(canonical)
        reduced_meta.append(row_meta[idx] if idx < len(row_meta) else {})
    return reduced_rows, reduced_meta, len(rows)


def sparse_constraint_rows(rows: list[list[int]]) -> list[list[list[int]]]:
    return [
        [[idx, int(value)] for idx, value in enumerate(row) if int(value) != 0]
        for row in rows
    ]


class SignedUnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.sign = [1 for _ in range(size)]
        self.zero_roots: set[int] = set()

    def find(self, item: int) -> tuple[int, int]:
        parent = self.parent[item]
        if parent == item:
            return item, 1
        root, parent_sign = self.find(parent)
        self.parent[item] = root
        self.sign[item] *= parent_sign
        return self.parent[item], self.sign[item]

    def mark_zero(self, item: int) -> None:
        root, _sign = self.find(item)
        self.zero_roots.add(root)

    def union(self, left: int, right: int, relation_sign: int) -> None:
        left_root, left_sign = self.find(left)
        right_root, right_sign = self.find(right)
        if left_root == right_root:
            if left_sign != relation_sign * right_sign:
                self.zero_roots.add(left_root)
            return
        self.parent[left_root] = right_root
        self.sign[left_root] = relation_sign * right_sign * left_sign
        if left_root in self.zero_roots or right_root in self.zero_roots:
            self.zero_roots.add(right_root)


def _nonzero_entries(row: list[int]) -> list[tuple[int, int]]:
    return [(idx, int(value)) for idx, value in enumerate(row) if int(value) != 0]


def equality_reduced_kernel_basis(
    rows: list[list[int]],
    width: int,
) -> tuple[list[list[int]], dict[str, int]]:
    uf = SignedUnionFind(width)
    binomial_relations = 0
    zero_relations = 0
    for row in rows:
        entries = _nonzero_entries(row)
        if len(entries) == 1:
            uf.mark_zero(entries[0][0])
            zero_relations += 1
        elif len(entries) == 2 and abs(entries[0][1]) == 1 and abs(entries[1][1]) == 1:
            left_idx, left_coeff = entries[0]
            right_idx, right_coeff = entries[1]
            uf.union(left_idx, right_idx, -left_coeff * right_coeff)
            binomial_relations += 1

    roots: list[int] = []
    signs: list[int] = []
    for idx in range(width):
        root, sign = uf.find(idx)
        roots.append(root)
        signs.append(sign)
    zero_roots = {uf.find(root)[0] for root in uf.zero_roots}
    component_index: dict[int, int] = {}
    for root in roots:
        root = uf.find(root)[0]
        if root in zero_roots or root in component_index:
            continue
        component_index[root] = len(component_index)

    reduced_width = len(component_index)
    reduced_rows: list[list[int]] = []
    seen_rows: set[tuple[int, ...]] = set()
    for row in rows:
        reduced = [0 for _ in range(reduced_width)]
        for idx, coeff in _nonzero_entries(row):
            root = uf.find(roots[idx])[0]
            if root in zero_roots:
                continue
            reduced[component_index[root]] += coeff * signs[idx]
        if all(value == 0 for value in reduced):
            continue
        canonical = primitive_row(reduced)
        key = tuple(canonical)
        if key in seen_rows:
            continue
        seen_rows.add(key)
        reduced_rows.append(canonical)

    if reduced_width == 0:
        reduced_kernel: list[list[int]] = []
    else:
        reduced_kernel = integer_kernel_basis(reduced_rows, reduced_width)

    expanded_kernel: list[list[int]] = []
    for vector in reduced_kernel:
        expanded = [0 for _ in range(width)]
        for idx in range(width):
            root = uf.find(roots[idx])[0]
            if root in zero_roots:
                continue
            expanded[idx] = signs[idx] * vector[component_index[root]]
        expanded_kernel.append(primitive_row(expanded))

    return expanded_kernel, {
        "binomial_relations_preprocessed": binomial_relations,
        "zero_relations_preprocessed": zero_relations,
        "equality_reduced_variable_count": reduced_width,
        "equality_reduced_row_count": len(reduced_rows),
        "zero_component_count": len(zero_roots),
    }


def solve_from_c(data: dict[str, Any]) -> dict[str, Any]:
    variables = normalize_variables(list(data["variables"]))
    raw_c_matrix = [[int(value) for value in row] for row in data["c_matrix"]]
    width = len(variables)
    for row in raw_c_matrix:
        if len(row) != width:
            raise ValueError("Every row of c_matrix must match the number of variables.")

    if "variable_layer" not in data:
        raise ValueError("Missing variable_layer in C JSON.")
    if data["variable_layer"] != "exact_top_manifold":
        raise ValueError(
            f"Unsupported variable_layer {data['variable_layer']!r}. "
            "The current paper-aligned mainline expects variable_layer='exact_top_manifold'."
        )
    if "projected_variable_layer" in data and data["projected_variable_layer"] != "paper_maximal":
        raise ValueError(
            f"Unsupported projected_variable_layer {data['projected_variable_layer']!r}. "
            "The current paper-aligned mainline expects projected_variable_layer='paper_maximal'."
        )
    maximal_variables, maximal_indices = build_paper_maximal_projection(data, variables)
    c_matrix, row_meta, original_row_count = canonical_constraint_rows(
        raw_c_matrix,
        list(data.get("row_meta", [])),
    )
    kernel_basis, reduction_summary = equality_reduced_kernel_basis(c_matrix, width)
    rank = width - len(kernel_basis)
    projected_columns = [[vector[idx] for idx in maximal_indices] for vector in kernel_basis]
    basis = column_lattice_basis(projected_columns, len(maximal_variables))
    sparse_rows = sparse_constraint_rows(c_matrix)
    from lattice_audit import certify
    proof = certify(variables, sparse_rows, kernel_basis, basis, data.get("deck_certificates", []))
    return {
        **data,
        "c_matrix": [],
        "c_matrix_storage": "omitted_in_bs_output",
        "row_meta": [],
        "row_meta_storage": "omitted_in_bs_output",
        "projected_from_full_system": True,
        "projection_type": "paper maximal-manifold elimination",
        "full_variables": variables,
        "full_integer_kernel": kernel_basis,
        "lattice_certificate": proof,
        "full_c_matrix": [],
        "full_c_sparse_rows": sparse_rows,
        "full_c_matrix_shape": [len(c_matrix), width],
        "full_c_matrix_storage": "sparse_rows",
        "rank_full_c": rank,
        "nullity_full_c": width - rank,
        "variables": maximal_variables,
        "rank_c": len(maximal_variables) - len(basis),
        "nullity_c": len(basis),
        "bs_integer_basis": basis,
        "solver_debug_summary": {
            "full_variable_count": len(variables),
            "full_row_count": len(c_matrix),
            "original_full_row_count": original_row_count,
            "canonical_full_row_count": len(c_matrix),
            **reduction_summary,
            "paper_projected_variable_count": len(maximal_variables),
            "integer_kernel_generator_count": len(kernel_basis),
            "projected_basis_count": len(basis),
        },
    }


def print_summary(data: dict[str, Any]) -> None:
    header = "Maximal Stars"
    if data["variable_layer"] == "exact_top_manifold":
        header = "Exact Top Manifolds"
    if "projected_variable_layer" in data and data["projected_variable_layer"] == "paper_maximal":
        header = "Paper Maximal Manifolds"
    if "paper_maximal_manifolds" not in data:
        raise ValueError("Missing paper_maximal_manifolds in BS JSON.")
    labels = data["paper_maximal_manifolds"]
    print(header)
    for label in labels:
        print(f"  {label}")

    print("\nVariables")
    for variable in data["variables"]:
        print(f"  v{variable['index']:02d} = {variable_label(variable)}")

    if "projected_from_full_system" not in data or not data["projected_from_full_system"]:
        raise ValueError("Strict BS output is missing projected_from_full_system metadata.")
    if "full_c_matrix_shape" in data:
        rows, cols = data["full_c_matrix_shape"]
    else:
        rows, cols = len(data["full_c_matrix"]), len(data["full_variables"])
    print(f"\nFull CR shape: {rows} x {cols}")
    print(f"rank(C): {data['rank_c']}")
    print(f"nullity(C): {data['nullity_c']}")

    print("\nBS_Z basis (columns)")
    if not data["bs_integer_basis"]:
        print("  (only the zero solution)")
        return
    for idx, vector in enumerate(data["bs_integer_basis"], start=1):
        print(f"  b{idx}: {sparse_vector_text(vector, data['variables'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Solve BS_Z = ker_Z(C) from a C-only JSON.")
    parser.add_argument("input", type=Path, help="Input JSON path.")
    parser.add_argument("--output", type=Path, help="Optional output JSON path.")
    parser.add_argument("--json", action="store_true", help="Print full JSON result.")
    args = parser.parse_args()

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    data = solve_from_c(raw)

    if args.output is not None:
        args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print_summary(data)


if __name__ == "__main__":
    main()
