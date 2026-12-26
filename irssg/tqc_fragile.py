"""Exact lattice and nonnegative physical-BR tests for occupied symmetry labels.

An obstruction here is a statement about representation data. A positive BR
decomposition does not prove Wannierizability, and a signed-only decomposition
does not exclude stable topology invisible to symmetry eigenvalues.
"""
from __future__ import annotations

import math
import time
from typing import Any

import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form


SCHEMA = "irssg_atomic_decomposition_v1"


def _result(status: str, reason: str, **values: Any) -> dict[str, Any]:
    return {"schema": SCHEMA, "status": status, "reason": reason, **values}


def _signed_membership(columns: list[list[int]], vector: list[int]) -> bool:
    matrix = sp.Matrix(len(vector), len(columns), lambda i, j: columns[j][i])
    basis = hermite_normal_form(matrix)
    try:
        coordinates, params = basis.gauss_jordan_solve(sp.Matrix(vector))
    except ValueError:
        return False
    if params.rows:
        raise ValueError("atomic HNF basis is not independent")
    return all(sp.Rational(value).q == 1 for value in coordinates)


def _verified_coefficients(
    columns: list[list[int]], vector: list[int], coefficients: Any,
) -> list[int] | None:
    if coefficients is None or len(coefficients) != len(columns):
        return None
    rounded = []
    for value in coefficients:
        if type(value) is int:
            if value < 0:
                return None
            rounded.append(value)
            continue
        if not math.isfinite(float(value)) or abs(float(value) - round(value)) > 1e-6:
            return None
        integer = int(round(value))
        if integer < 0:
            return None
        rounded.append(integer)
    if any(
        sum(column[i] * coefficient for column, coefficient in zip(columns, rounded)) != value
        for i, value in enumerate(vector)
    ):
        return None
    return rounded


def _milp_witness(
    columns: list[list[int]], vector: list[int], time_limit: float,
) -> tuple[list[int] | None, dict[str, Any]]:
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp

        # Never use floating-point infeasibility alone as a proof of obstruction.
        if max([*vector, *(value for column in columns for value in column)], default=0) > 2**52:
            return None, {"status": "skipped", "reason": "integers exceed safe floating-point range"}
        upper = [min(vector[i] // v for i, v in enumerate(column) if v) for column in columns]
        matrix = np.asarray(columns, dtype=float).T
        solution = milp(
            c=np.ones(len(columns)), integrality=np.ones(len(columns)),
            bounds=Bounds(np.zeros(len(columns)), np.asarray(upper, dtype=float)),
            constraints=LinearConstraint(matrix, vector, vector),
            options={"time_limit": time_limit},
        )
        verified = _verified_coefficients(columns, vector, solution.x)
        return verified, {"status": int(solution.status), "message": str(solution.message), "exactly_verified": verified is not None}
    except Exception as exc:
        return None, {"status": "unavailable", "reason": str(exc)}


class _SearchLimit(Exception):
    pass


def _exact_nonnegative_search(
    columns: list[list[int]], vector: list[int], deadline: float, max_states: int,
) -> tuple[str, list[int] | None, int]:
    """Enumerate bounded integer coefficients; only an exhausted search proves no."""
    # Duplicate physical columns can be merged without changing their monoid.
    indices = []
    seen = set()
    for j, column in enumerate(columns):
        key = tuple(column)
        if key not in seen and all(v <= n for v, n in zip(column, vector)):
            seen.add(key)
            indices.append(j)
    indices.sort(key=lambda j: sum(columns[j]), reverse=True)
    candidates = [columns[j] for j in indices]
    height = len(vector)
    count = len(candidates)
    suffix_gcd = [[0] * height for _ in range(count + 1)]
    for j in range(count - 1, -1, -1):
        suffix_gcd[j] = [math.gcd(v, g) for v, g in zip(candidates[j], suffix_gcd[j + 1])]
    failed = set()
    states = 0

    def visit(j: int, residual: tuple[int, ...]) -> list[int] | None:
        nonlocal states
        states += 1
        if states > max_states or time.monotonic() >= deadline:
            raise _SearchLimit
        if not any(residual):
            return [0] * (count - j)
        if j == count or (j, residual) in failed:
            return None
        if any(n and (g == 0 or n % g) for n, g in zip(residual, suffix_gcd[j])):
            return None
        column = candidates[j]
        upper = min(residual[i] // v for i, v in enumerate(column) if v)
        for coefficient in range(upper, -1, -1):
            remaining = tuple(n - coefficient * v for n, v in zip(residual, column))
            tail = visit(j + 1, remaining)
            if tail is not None:
                return [coefficient, *tail]
        failed.add((j, residual))
        return None

    try:
        solution = visit(0, tuple(vector))
    except (_SearchLimit, RecursionError):
        return "undetermined", None, states
    if solution is None:
        return "infeasible", None, states
    coefficients = [0] * len(columns)
    for j, value in zip(indices, solution):
        coefficients[j] = value
    return "feasible", coefficients, states


def analyze_atomic_decomposition(
    source: dict[str, Any] | None,
    vector: list[int],
    variable_order: list[str],
    *,
    time_limit: float = 10.0,
    max_states: int = 100000,
) -> dict[str, Any]:
    if not math.isfinite(time_limit) or time_limit <= 0 or max_states < 1:
        raise ValueError("time_limit and max_states must be positive")
    if not isinstance(source, dict) or source.get("schema") != "irssg_physical_atomic_generators_v1":
        return _result("undetermined", "physical BR columns are not stored; regenerate first-step tqc.data")
    if source.get("status") != "complete":
        return _result("undetermined", source.get("reason") or "physical BR generator set is incomplete")
    if (
        not vector or len(vector) != len(variable_order) or len(set(variable_order)) != len(variable_order)
        or source.get("variable_order") != variable_order
        or any(type(value) is not int or value < 0 for value in vector)
    ):
        return _result("undetermined", "occupied vector or physical BR variable order is invalid")
    columns = source.get("columns")
    generators = source.get("generators")
    if (
        not isinstance(columns, list) or not columns or not isinstance(generators, list)
        or len(columns) != len(generators) or not all(isinstance(g, dict) for g in generators)
        or any(
            not isinstance(column, list) or len(column) != len(vector)
            or any(type(v) is not int or v < 0 for v in column) or not any(column)
            for column in columns
        )
    ):
        return _result("undetermined", "physical BR columns are invalid or missing")

    started = time.monotonic()
    common: dict[str, Any] = {"generator_count": len(columns), "variable_order": variable_order}
    try:
        signed = _signed_membership(columns, vector)
    except Exception as exc:
        return _result("undetermined", f"exact atomic-lattice check failed: {exc}", **common)
    common["signed_integer_decomposition_exists"] = signed
    if not signed:
        return _result(
            "symmetry_indicated_stable_obstruction", "occupied labels are outside the signed integer atomic lattice",
            nonnegative_integer_decomposition_exists=False, **common,
        )

    coefficients = [0] * len(columns) if not any(vector) else None
    search_status = "feasible" if coefficients is not None else "undetermined"
    remaining = time_limit - (time.monotonic() - started)
    if coefficients is None and remaining > 0:
        coefficients, common["milp"] = _milp_witness(columns, vector, max(0.001, remaining / 2))
        if coefficients is not None:
            search_status = "feasible"
        else:
            search_status, coefficients, common["exact_search_states"] = _exact_nonnegative_search(
                columns, vector, started + time_limit, max_states,
            )
    common["elapsed_seconds"] = time.monotonic() - started
    if coefficients is not None:
        if _verified_coefficients(columns, vector, coefficients) is None:
            return _result("undetermined", "integer BR reconstruction failed exact verification", **common)
        return _result(
            "atomic_compatible", "occupied symmetry labels admit a nonnegative integer BR decomposition; this does not prove Wannierizability",
            nonnegative_integer_decomposition_exists=True,
            coefficients=coefficients,
            decomposition=[{**g, "generator_index": j, "coefficient": value} for j, (g, value) in enumerate(zip(generators, coefficients)) if value],
            **common,
        )
    if search_status == "infeasible":
        return _result(
            "symmetry_indicated_fragile", "signed integer atomic decomposition exists, but exact nonnegative integer search is infeasible",
            nonnegative_integer_decomposition_exists=False,
            caveat="Representation-enforced Wannier obstruction for an isolated band set. Stable topology invisible to these symmetry labels is not excluded.",
            **common,
        )
    return _result("undetermined", "nonnegative integer search reached a time, state, or recursion limit", **common)
