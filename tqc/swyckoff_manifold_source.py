#!/usr/bin/env python3
"""
Coarse swyckoff-manifold adapter.

This module is an implementation-layer geometry source: it loads external
`swyckoff_k.py` geometry and rewrites it into the strict local manifold schema.
It does not decide the paper-layer maximal/direct/independent path families.
"""
from __future__ import annotations

from tqc import _compat
import importlib.util
import io
import itertools
import math
import os
import sys
from contextlib import redirect_stderr
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp
from exact_affine_core import (
    integer_annihilator_rows,
    integer_kernel_basis,
    kvec_from_components,
    solve_integer_shift_from_annihilator,
    solve_rational_linear_or_none,
)
from tqc._smith import smith_normal_decomp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from msg_ops_source import fraction_to_json, parse_fraction, spin_time_reversal_sign

HERE = Path(__file__).resolve().parent
ROOT_DIR = HERE.parent

_MODULE_CACHE: dict[Path, Any] = {}
_ORBIT_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_ORBIT_SYMBOLS = {
    "u": sp.Symbol("u"),
    "v": sp.Symbol("v"),
    "w": sp.Symbol("w"),
}
STRICT_GEOMETRY_REQUIRED_KEYS = (
    "sgnum",
    "k_labels",
    "primitive_spacegroup_ops",
    "point_group_data",
    "metadata",
)


def _mod_one(value: Fraction) -> Fraction:
    reduced = value - (value.numerator // value.denominator)
    while reduced < 0:
        reduced += 1
    if reduced == 1:
        return Fraction(0, 1)
    return reduced


def require_strict_geometry_payload(payload: dict[str, Any], *, context: str) -> None:
    missing = [key for key in STRICT_GEOMETRY_REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"{context} is missing required keys {missing}")


def resolve_swyckoff_k_path(path: Path | None = None) -> Path:
    candidates: list[Path] = []
    env_value = os.environ.get("SWYCKOFF_K_PATH")
    if path is not None:
        candidates.append(path.expanduser())
    if env_value:
        candidates.append(Path(env_value).expanduser())
    candidates.extend(
        [
            HERE / "swyckoff_k.py",
            HERE / "test" / "swyckoff_k.py",
            ROOT_DIR / "swyckoff_k.py",
            ROOT_DIR / "test" / "swyckoff_k.py",
        ]
    )
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            # Search-path dedup only; this does not filter any geometric object.
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        "Could not find swyckoff_k.py for swyckoff-based manifold generation. "
        f"Searched: {searched}"
    )


def load_swyckoff_k_module(path: Path | None = None):
    resolved = resolve_swyckoff_k_path(path).resolve()
    cached = _MODULE_CACHE.get(resolved)
    if cached is not None:
        return cached
    module_name = f"_bs_python_port_swyckoff_{abs(hash(str(resolved)))}"
    spec = importlib.util.spec_from_file_location(module_name, str(resolved))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import swyckoff_k module from {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[resolved] = module
    return module

def _swk_affine_matrix(basis_vecs: list[list[Any]]) -> list[list[str]]:
    if not basis_vecs:
        return [[], [], []]
    dim = len(basis_vecs)
    matrix = [[parse_fraction(basis_vecs[col][row]) for col in range(dim)] for row in range(3)]
    return [[fraction_to_json(value) for value in row] for row in matrix]


def _swk_uid(entry: dict[str, Any]) -> str:
    x0 = ",".join(fraction_to_json(parse_fraction(value)) for value in entry["x0"])
    basis_part = ";".join(
        ",".join(fraction_to_json(parse_fraction(value)) for value in vec)
        for vec in entry["basis_vecs"]
    )
    return f"swk:{entry['dim']}:{x0}:{basis_part}"


def _fraction_from_sympy(value: sp.Expr) -> Fraction:
    value = sp.simplify(value)
    if isinstance(value, sp.Integer):
        return Fraction(int(value), 1)
    if isinstance(value, sp.Rational):
        return Fraction(int(value.p), int(value.q))
    raise ValueError(f"expected an exact rational orbit coefficient, got {value!r}")


def _fraction_to_sympy(value: Fraction) -> sp.Rational:
    return sp.Rational(value.numerator, value.denominator)


def _orbit_expression_affine(expression_text: str) -> tuple[Fraction, dict[str, Fraction]]:
    expr = sp.expand(
        parse_expr(
            expression_text.strip(),
            local_dict=_ORBIT_SYMBOLS,
            transformations=_ORBIT_TRANSFORMS,
            evaluate=True,
        )
    )
    if any(symbol not in _ORBIT_SYMBOLS.values() for symbol in expr.free_symbols):
        raise ValueError(f"unexpected orbit symbols in {expression_text!r}")
    constant = _fraction_from_sympy(expr.subs({symbol: 0 for symbol in _ORBIT_SYMBOLS.values()}))
    coeffs: dict[str, Fraction] = {}
    for name, symbol in _ORBIT_SYMBOLS.items():
        coeff = sp.expand(expr.coeff(symbol))
        residual = sp.expand(expr - coeff * symbol)
        if symbol in residual.free_symbols:
            raise ValueError(f"nonlinear orbit expression {expression_text!r}")
        coeff_value = _fraction_from_sympy(coeff)
        if coeff_value != 0:
            coeffs[name] = coeff_value
    reconstructed = sp.Rational(constant.numerator, constant.denominator)
    for name, coeff in coeffs.items():
        reconstructed += sp.Rational(coeff.numerator, coeff.denominator) * _ORBIT_SYMBOLS[name]
    if sp.expand(expr - reconstructed) != 0:
        raise ValueError(f"failed to reconstruct orbit expression {expression_text!r}")
    return constant, coeffs


def _orbit_affine_payload(orbit_text: str) -> tuple[list[str], list[str], tuple[str, ...]]:
    coords = [piece.strip() for piece in orbit_text.split(",")]
    if len(coords) != 3:
        raise ValueError(f"expected three coordinates in orbit expression {orbit_text!r}")
    constants: list[Fraction] = []
    coeffs_by_coord: list[dict[str, Fraction]] = []
    used_symbols: list[str] = []
    for coord in coords:
        constant, coeffs = _orbit_expression_affine(coord)
        constants.append(constant)
        coeffs_by_coord.append(coeffs)
        for symbol_name in ("u", "v", "w"):
            if symbol_name in coeffs and symbol_name not in used_symbols:
                used_symbols.append(symbol_name)
    matrix = [
        [
            fraction_to_json(
                coeffs_by_coord[row_idx][symbol_name]
                if symbol_name in coeffs_by_coord[row_idx]
                else Fraction(0, 1)
            )
            for symbol_name in used_symbols
        ]
        for row_idx in range(3)
    ]
    offset = [fraction_to_json(value) for value in constants]
    return matrix, offset, tuple(used_symbols)


def _raw_kv_payload(matrix: list[list[str]], offset: list[str]) -> dict[str, Any]:
    nfree = len(matrix[0]) if matrix and len(matrix[0]) > 0 else 0
    return {
        "constant_vector": list(offset),
        "free_matrix": [list(row) for row in matrix],
        "free_parameter_indices": [index + 1 for index in range(nfree)],
        "nfree": nfree,
    }


def _orbit_affine_uid(matrix: list[list[str]], offset: list[str]) -> str:
    matrix_part = ";".join(",".join(row) for row in matrix)
    offset_part = ",".join(offset)
    return f"{offset_part}|{matrix_part}"


def _point_uid(point: tuple[Fraction, Fraction, Fraction]) -> str:
    return ",".join(fraction_to_json(value) for value in point)


def _point_raw(point: tuple[Fraction, Fraction, Fraction]) -> dict[str, Any]:
    return _raw_kv_payload([[], [], []], [fraction_to_json(value) for value in point])


def _raw_constant(raw_kv: dict[str, Any]) -> list[Fraction]:
    return [parse_fraction(value) for value in raw_kv["constant_vector"]]


def _raw_free(raw_kv: dict[str, Any]) -> list[list[Fraction]]:
    free_matrix = [[parse_fraction(value) for value in row] for row in raw_kv["free_matrix"]]
    free_indices = [int(index) - 1 for index in raw_kv["free_parameter_indices"]]
    return [[free_matrix[row][col] for col in free_indices] for row in range(3)]


def _raw_affine_uid(raw_kv: dict[str, Any]) -> str:
    raw_free = _raw_free(raw_kv)
    raw_constant = _raw_constant(raw_kv)
    rows = sorted(integer_annihilator_rows(raw_free))
    rhs = [
        _mod_one(sum(Fraction(row[idx], 1) * raw_constant[idx] for idx in range(3)))
        for row in rows
    ]
    if rows:
        solution = solve_rational_linear_or_none(
            [[Fraction(value, 1) for value in row] for row in rows],
            rhs,
        )
        if solution is None:
            raise ValueError(f"failed to reconstruct affine set from constraints {rows} = {rhs}")
        offset = [_mod_one(value) for value in solution]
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
    matrix_part = ";".join(",".join(fraction_to_json(value) for value in row) for row in matrix)
    offset_part = ",".join(fraction_to_json(value) for value in offset)
    return f"{offset_part}|{matrix_part}"


def _raw_same_affine_mod_integer(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if int(left["nfree"]) != int(right["nfree"]):
        return False
    left_rows = sorted(integer_annihilator_rows(_raw_free(left)))
    right_rows = sorted(integer_annihilator_rows(_raw_free(right)))
    if left_rows != right_rows:
        return False
    displacement = [
        _raw_constant(left)[idx] - _raw_constant(right)[idx]
        for idx in range(3)
    ]
    return solve_integer_shift_from_annihilator(left_rows, displacement) is not None


def _raw_transform(raw_kv: dict[str, Any], rotation: list[list[int]]) -> dict[str, Any]:
    constant = _raw_constant(raw_kv)
    free = _raw_free(raw_kv)
    nfree = len(free[0]) if free and free[0] else 0
    transformed_constant = [
        _mod_one(sum(Fraction(rotation[row][col], 1) * constant[col] for col in range(3)))
        for row in range(3)
    ]
    transformed_free = [
        [
            sum(Fraction(rotation[row][mid], 1) * free[mid][col] for mid in range(3))
            for col in range(nfree)
        ]
        for row in range(3)
    ]
    return _raw_kv_payload(
        [[fraction_to_json(value) for value in row] for row in transformed_free],
        [fraction_to_json(value) for value in transformed_constant],
    )


def _raw_orbit(
    raw_kv: dict[str, Any],
    point_ops: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    orbit: list[dict[str, Any]] = []
    for op in point_ops:
        image = _raw_transform(raw_kv, op["R"])
        if not any(_raw_same_affine_mod_integer(image, existing) for existing in orbit):
            orbit.append(image)
    return orbit


def _torus_congruence_raw_components(
    matrix: list[list[int]],
    rhs: list[Fraction],
) -> list[dict[str, Any]]:
    if len(matrix) != len(rhs):
        raise ValueError("torus congruence matrix/rhs length mismatch")
    if not matrix:
        return [
            _raw_kv_payload(
                [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]],
                ["0", "0", "0"],
            )
        ]

    smith, left, right = smith_normal_decomp(sp.Matrix(matrix), domain=sp.ZZ)
    transformed_rhs = [
        _mod_one(sum(Fraction(int(left[row, col]), 1) * rhs[col] for col in range(len(rhs))))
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
    components: list[dict[str, Any]] = []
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
        kv = kvec_from_components(
            [_mod_one(value) for value in constant],
            full_free,
        )
        raw = _raw_kv_payload(
            [
                [fraction_to_json(kv.free_matrix[row][col]) for col in kv.free_parameter_indices]
                for row in range(3)
            ],
            [fraction_to_json(value) for value in kv.constant_vector],
        )
        if not any(_raw_same_affine_mod_integer(raw, existing) for existing in components):
            components.append(raw)
    return components


def _raw_affine_constraints(raw_kv: dict[str, Any]) -> tuple[list[list[int]], list[Fraction]]:
    constant = _raw_constant(raw_kv)
    rows = sorted(integer_annihilator_rows(_raw_free(raw_kv)))
    rhs = [
        _mod_one(sum(Fraction(row[idx], 1) * constant[idx] for idx in range(3)))
        for row in rows
    ]
    return rows, rhs


def _raw_intersection_components_mod_integer(
    left: dict[str, Any],
    right: dict[str, Any],
) -> list[dict[str, Any]]:
    left_rows, left_rhs = _raw_affine_constraints(left)
    right_rows, right_rhs = _raw_affine_constraints(right)
    return _torus_congruence_raw_components(
        left_rows + right_rows,
        left_rhs + right_rhs,
    )


def _raw_rotation_fixed_components_in_container(
    container_raw: dict[str, Any],
    rotation: list[list[int]],
) -> list[dict[str, Any]]:
    container_rows, container_rhs = _raw_affine_constraints(container_raw)
    fixed_rows = [
        [
            int(rotation[row][col]) - (1 if row == col else 0)
            for col in range(3)
        ]
        for row in range(3)
    ]
    return _torus_congruence_raw_components(
        container_rows + fixed_rows,
        container_rhs + [Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)],
    )


def _same_point_mod_integer(left: tuple[Fraction, Fraction, Fraction], right: tuple[Fraction, Fraction, Fraction]) -> bool:
    return all((left[idx] - right[idx]).denominator == 1 for idx in range(3))


def _rotation_fixes_raw_generic(raw_kv: dict[str, Any], rotation: list[list[int]]) -> bool:
    constant = _raw_constant(raw_kv)
    free = _raw_free(raw_kv)
    nfree = len(free[0]) if free and free[0] else 0
    for row in range(3):
        for col in range(nfree):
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


def _little_cogroup_indices_for_raw(raw_kv: dict[str, Any], point_ops: list[dict[str, Any]]) -> tuple[int, ...]:
    keep: list[int] = []
    for index, op in enumerate(point_ops, start=1):
        if _rotation_fixes_raw_generic(raw_kv, op["R"]):
            keep.append(index)
    return tuple(keep)


def _primitive_parameter_period(
    direction: tuple[Fraction, Fraction, Fraction],
) -> Fraction:
    denominator_lcm = 1
    for value in direction:
        denominator_lcm = _compat.lcm(denominator_lcm, value.denominator)
    integer_direction = [int(value * denominator_lcm) for value in direction]
    common = 0
    for value in integer_direction:
        common = math.gcd(common, abs(value))
    if common == 0:
        raise ValueError("line direction has zero reciprocal-lattice period")
    return Fraction(denominator_lcm, common)


def _constant_linear_form_ratio(
    numerator: sp.Expr,
    denominator: sp.Expr,
    symbols: tuple[sp.Symbol, ...],
) -> Fraction | None:
    substitutions = {symbol: 0 for symbol in symbols}
    numerator_coeffs = [sp.expand(numerator).coeff(symbol) for symbol in symbols]
    denominator_coeffs = [sp.expand(denominator).coeff(symbol) for symbol in symbols]
    numerator_coeffs.append(sp.expand(numerator).subs(substitutions))
    denominator_coeffs.append(sp.expand(denominator).subs(substitutions))
    ratio: sp.Expr | None = None
    for num_coeff, den_coeff in zip(numerator_coeffs, denominator_coeffs):
        num_coeff = sp.simplify(num_coeff)
        den_coeff = sp.simplify(den_coeff)
        if den_coeff == 0:
            if num_coeff != 0:
                return None
            continue
        candidate = sp.simplify(num_coeff / den_coeff)
        if ratio is None:
            ratio = candidate
        elif sp.simplify(candidate - ratio) != 0:
            return None
    if ratio is None or ratio.free_symbols or not ratio.is_Rational:
        return None
    return Fraction(int(ratio.p), int(ratio.q))


def _metric_dot_fraction(
    metric: list[list[Fraction]],
    left: tuple[Fraction | int, Fraction | int, Fraction | int],
    right: tuple[Fraction | int, Fraction | int, Fraction | int],
) -> Fraction:
    return sum(
        Fraction(left[row]) * metric[row][col] * Fraction(right[col])
        for row in range(3)
        for col in range(3)
    )


def _ldlt_decomposition_fraction(metric: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[Fraction]]:
    size = len(metric)
    lower = [[Fraction(0, 1) for _ in range(size)] for __ in range(size)]
    diagonal = [Fraction(0, 1) for _ in range(size)]
    for i in range(size):
        lower[i][i] = Fraction(1, 1)
        value = metric[i][i]
        for k in range(i):
            value -= lower[i][k] * lower[i][k] * diagonal[k]
        if value <= 0:
            raise ValueError("metric is not positive definite")
        diagonal[i] = value
        for j in range(i + 1, size):
            value = metric[j][i]
            for k in range(i):
                value -= lower[j][k] * lower[i][k] * diagonal[k]
            lower[j][i] = value / diagonal[i]
    return lower, diagonal


def _quadratic_integer_interval(
    center: Fraction,
    scale: Fraction,
    bound: Fraction,
) -> tuple[int, int] | None:
    if bound < 0:
        return None

    def inside(value: int) -> bool:
        diff = Fraction(value, 1) - center
        return scale * diff * diff <= bound

    candidates = [math.floor(center), math.ceil(center)]
    chosen: int | None = None
    for candidate in candidates:
        if inside(candidate):
            chosen = candidate
            break
    if chosen is None:
        return None

    low_inside = chosen
    step = 1
    while inside(low_inside - step):
        low_inside -= step
        step *= 2
    low_outside = low_inside - step
    while low_inside - low_outside > 1:
        mid = (low_inside + low_outside) // 2
        if inside(mid):
            low_inside = mid
        else:
            low_outside = mid

    high_inside = chosen
    step = 1
    while inside(high_inside + step):
        high_inside += step
        step *= 2
    high_outside = high_inside + step
    while high_outside - high_inside > 1:
        mid = (high_inside + high_outside) // 2
        if inside(mid):
            high_inside = mid
        else:
            high_outside = mid

    return low_inside, high_inside


def _shortest_reciprocal_vectors_for_metric(
    metric: list[list[Fraction]],
) -> list[tuple[int, int, int]]:
    lower, diagonal = _ldlt_decomposition_fraction(metric)
    best = min(metric[i][i] for i in range(3))
    shortest: set[tuple[int, int, int]] = set()
    vector = [0, 0, 0]

    def recurse(index: int, tail_value: Fraction) -> None:
        nonlocal best
        if tail_value > best:
            return
        if index < 0:
            current = tuple(vector)
            if current == (0, 0, 0):
                return
            if tail_value < best:
                best = tail_value
                shortest.clear()
            if tail_value == best:
                shortest.add(current)
            return

        center = -sum(lower[row][index] * vector[row] for row in range(index + 1, 3))
        interval = _quadratic_integer_interval(center, diagonal[index], best - tail_value)
        if interval is None:
            return
        low, high = interval
        for value in range(low, high + 1):
            vector[index] = value
            shifted = Fraction(value, 1) - center
            recurse(index - 1, tail_value + diagonal[index] * shifted * shifted)
        vector[index] = 0

    recurse(2, Fraction(0, 1))
    if not shortest:
        raise ValueError("failed to enumerate any nonzero reciprocal vectors")
    return sorted(shortest, key=lambda item: tuple(item))


def _bz_boundary_points_on_line(
    raw_kv: dict[str, Any],
    metric: list[list[Fraction]],
) -> list[tuple[Fraction, Fraction, Fraction]]:
    if int(raw_kv["nfree"]) != 1:
        return []
    constant_fraction = tuple(_raw_constant(raw_kv))
    free = _raw_free(raw_kv)
    direction_fraction = tuple(free[row][0] for row in range(3))
    reciprocal_vectors = _shortest_reciprocal_vectors_for_metric(metric)
    candidates: list[tuple[Fraction, Fraction, Fraction]] = []
    for lattice_vector in reciprocal_vectors:
        denominator = 2 * _metric_dot_fraction(metric, direction_fraction, lattice_vector)
        if denominator == 0:
            continue
        numerator = _metric_dot_fraction(metric, lattice_vector, lattice_vector) - 2 * _metric_dot_fraction(
            metric,
            constant_fraction,
            lattice_vector,
        )
        parameter = numerator / denominator
        point_unwrapped = tuple(
            constant_fraction[row] + parameter * direction_fraction[row]
            for row in range(3)
        )
        if any(
            2 * _metric_dot_fraction(metric, candidate_vector, point_unwrapped)
            > _metric_dot_fraction(metric, candidate_vector, candidate_vector)
            for candidate_vector in reciprocal_vectors
        ):
            continue
        point = tuple(_mod_one(value) for value in point_unwrapped)
        if not any(_same_point_mod_integer(point, existing) for existing in candidates):
            candidates.append(point)
    return candidates


def _invariant_metric_solution_vector(
    point_ops: list[dict[str, Any]],
) -> tuple[tuple[sp.Expr, ...], tuple[sp.Symbol, ...]] | None:
    q00, q01, q02, q11, q12, q22 = sp.symbols("q00 q01 q02 q11 q12 q22")
    variables = (q00, q01, q02, q11, q12, q22)
    metric = sp.Matrix([[q00, q01, q02], [q01, q11, q12], [q02, q12, q22]])
    equations: list[sp.Expr] = []
    for op in point_ops:
        rotation = sp.Matrix(op["R"])
        delta = rotation.T * metric * rotation - metric
        for row in range(3):
            for col in range(row, 3):
                equations.append(sp.expand(delta[row, col]))
    solution = sp.linsolve(equations, variables)
    if not solution:
        return None
    vector = tuple(sp.simplify(expr) for expr in next(iter(solution)))
    free_symbols = tuple(sorted({symbol for expr in vector for symbol in expr.free_symbols}, key=str))
    return vector, free_symbols


def _metric_matrix_from_solution_vector(vector: tuple[sp.Expr, ...]) -> sp.Matrix:
    return sp.Matrix(
        [
            [vector[0], vector[1], vector[2]],
            [vector[1], vector[3], vector[4]],
            [vector[2], vector[4], vector[5]],
        ]
    )


def _period_boundary_points_on_line(
    raw_kv: dict[str, Any],
    point_ops: list[dict[str, Any]],
) -> list[tuple[Fraction, Fraction, Fraction]]:
    if int(raw_kv["nfree"]) != 1:
        return []
    solution = _invariant_metric_solution_vector(point_ops)
    if solution is None:
        return []
    vector, free_symbols = solution
    metric = _metric_matrix_from_solution_vector(vector)
    constant_fraction = tuple(_raw_constant(raw_kv))
    free = _raw_free(raw_kv)
    direction_fraction = tuple(free[row][0] for row in range(3))
    period = _primitive_parameter_period(direction_fraction)
    constant = sp.Matrix([_fraction_to_sympy(value) for value in constant_fraction])
    direction = sp.Matrix([_fraction_to_sympy(value) for value in direction_fraction])
    numerator = sp.expand((constant.T * metric * direction)[0])
    denominator = sp.expand((direction.T * metric * direction)[0])
    alpha = _constant_linear_form_ratio(numerator, denominator, free_symbols)
    if alpha is None:
        return []
    parameter = period / 2 - alpha
    point = tuple(
        _mod_one(constant_fraction[row] + parameter * direction_fraction[row])
        for row in range(3)
    )
    return [point]


def _mod_period(value: Fraction, period: Fraction) -> Fraction:
    if period <= 0:
        raise ValueError(f"expected a positive line period, got {period}")
    quotient = value // period
    reduced = value - quotient * period
    while reduced < 0:
        reduced += period
    if reduced == period:
        return Fraction(0, 1)
    return reduced


def _parameter_action_for_point_op(
    raw_kv: dict[str, Any],
    point_op: dict[str, Any],
) -> tuple[list[list[Fraction]], list[Fraction]] | None:
    nfree = int(raw_kv["nfree"])
    if nfree == 0:
        return None
    constant = _raw_constant(raw_kv)
    free = _raw_free(raw_kv)
    rotation = point_op["R"]
    rotated_free = [
        [
            sum(Fraction(rotation[row][mid], 1) * free[mid][col] for mid in range(3))
            for col in range(nfree)
        ]
        for row in range(3)
    ]
    action_columns: list[list[Fraction]] = []
    for col in range(nfree):
        coordinates = solve_rational_linear_or_none(
            free,
            [rotated_free[row][col] for row in range(3)],
        )
        if coordinates is None:
            return None
        action_columns.append(coordinates)
    action_matrix = [
        [action_columns[col][row] for col in range(nfree)]
        for row in range(nfree)
    ]
    displacement = [
        sum(Fraction(rotation[row][col], 1) * constant[col] for col in range(3)) - constant[row]
        for row in range(3)
    ]
    reciprocal_shift = solve_integer_shift_from_annihilator(
        integer_annihilator_rows(free),
        displacement,
    )
    if reciprocal_shift is None:
        return None
    offset = solve_rational_linear_or_none(
        free,
        [
            displacement[row] - Fraction(reciprocal_shift[row], 1)
            for row in range(3)
        ],
    )
    if offset is None:
        raise ValueError(
            f"parameter action for {_raw_affine_uid(raw_kv)} under {point_op['name']} "
            "does not admit a unique reciprocal-normalized offset"
        )
    return action_matrix, offset


def _line_parameter_action_for_point_op(
    raw_kv: dict[str, Any],
    point_op: dict[str, Any],
) -> tuple[Fraction, Fraction] | None:
    action = _parameter_action_for_point_op(raw_kv, point_op)
    if action is None:
        return None
    action_matrix, offset = action
    if len(action_matrix) != 1 or len(action_matrix[0]) != 1 or len(offset) != 1:
        raise ValueError(f"expected a line parameter action for {_raw_affine_uid(raw_kv)}")
    slope = action_matrix[0][0]
    if slope not in (Fraction(1, 1), Fraction(-1, 1)):
        raise ValueError(
            f"line symmetry action for {_raw_affine_uid(raw_kv)} under {point_op['name']} "
            f"has non-involutive slope {slope}"
        )
    return slope, offset[0]


def _quotient_stabilizer_boundary_points_on_line(
    raw_kv: dict[str, Any],
    point_ops: list[dict[str, Any]],
) -> list[tuple[Fraction, Fraction, Fraction]]:
    if int(raw_kv["nfree"]) != 1:
        return []
    constant_fraction = tuple(_raw_constant(raw_kv))
    free = _raw_free(raw_kv)
    direction_fraction = tuple(free[row][0] for row in range(3))
    period = _primitive_parameter_period(direction_fraction)
    candidates: list[tuple[Fraction, Fraction, Fraction]] = []
    for point_op in point_ops:
        parameter_action = _line_parameter_action_for_point_op(raw_kv, point_op)
        if parameter_action is None:
            continue
        slope, offset = parameter_action
        if slope != Fraction(-1, 1):
            continue
        fixed_parameters = [
            _mod_period(offset / 2, period),
            _mod_period(offset / 2 + period / 2, period),
        ]
        for parameter in fixed_parameters:
            point = tuple(
                _mod_one(constant_fraction[row] + parameter * direction_fraction[row])
                for row in range(3)
            )
            if not any(_same_point_mod_integer(point, existing) for existing in candidates):
                candidates.append(point)
    return candidates


def _clear_rational_parameter_system(
    matrix: list[list[Fraction]],
    rhs: list[Fraction],
) -> tuple[list[list[int]], list[Fraction]]:
    scale = 1
    for row in matrix:
        for value in row:
            scale = _compat.lcm(scale, value.denominator)
    for value in rhs:
        scale = _compat.lcm(scale, value.denominator)
    integer_matrix = [
        [int(value * scale) for value in row]
        for row in matrix
    ]
    integer_rhs = [value * scale for value in rhs]
    return integer_matrix, integer_rhs


def _torus_congruence_parameter_components(
    matrix: list[list[int]],
    rhs: list[Fraction],
    dimension: int,
) -> list[tuple[list[Fraction], list[list[Fraction]]]]:
    if len(matrix) != len(rhs):
        raise ValueError("parameter torus congruence matrix/rhs length mismatch")
    if not matrix:
        return [
            (
                [Fraction(0, 1) for _ in range(dimension)],
                [
                    [Fraction(1, 1) if row == col else Fraction(0, 1) for col in range(dimension)]
                    for row in range(dimension)
                ],
            )
        ]
    smith, left, right = smith_normal_decomp(sp.Matrix(matrix), domain=sp.ZZ)
    transformed_rhs = [
        _mod_one(sum(Fraction(int(left[row, col]), 1) * rhs[col] for col in range(len(rhs))))
        for row in range(left.rows)
    ]
    diagonal = [
        int(smith[idx, idx]) if idx < smith.rows and idx < smith.cols else 0
        for idx in range(dimension)
    ]
    for row in range(len(transformed_rhs)):
        diagonal_value = int(smith[row, row]) if row < smith.rows and row < smith.cols else 0
        if diagonal_value == 0 and transformed_rhs[row] != 0:
            return []
    nonzero_indices = [idx for idx, value in enumerate(diagonal) if value != 0]
    free_indices = [idx for idx, value in enumerate(diagonal) if value == 0]
    right_matrix = [[int(right[row, col]) for col in range(dimension)] for row in range(dimension)]
    components: list[tuple[list[Fraction], list[list[Fraction]]]] = []
    residue_ranges = [range(abs(diagonal[idx])) for idx in nonzero_indices]
    for residues in itertools.product(*residue_ranges):
        y_constant = [Fraction(0, 1) for _ in range(dimension)]
        for idx, residue in zip(nonzero_indices, residues):
            y_constant[idx] = (transformed_rhs[idx] + Fraction(residue, 1)) / Fraction(diagonal[idx], 1)
        constant = [
            _mod_one(sum(Fraction(right_matrix[row][col], 1) * y_constant[col] for col in range(dimension)))
            for row in range(dimension)
        ]
        full_free = [[Fraction(0, 1) for _ in range(dimension)] for __ in range(dimension)]
        for free_col, smith_col in enumerate(free_indices):
            for row in range(dimension):
                full_free[row][free_col] = Fraction(right_matrix[row][smith_col], 1)
        free_matrix = [
            [full_free[row][col] for col in range(len(free_indices))]
            for row in range(dimension)
        ]
        components.append((constant, free_matrix))
    return components


def _raw_from_parameter_component(
    raw_kv: dict[str, Any],
    parameter_constant: list[Fraction],
    parameter_free: list[list[Fraction]],
) -> dict[str, Any]:
    free = _raw_free(raw_kv)
    constant = _raw_constant(raw_kv)
    nfree = int(raw_kv["nfree"])
    if len(parameter_constant) != nfree:
        raise ValueError(
            f"parameter component for {_raw_affine_uid(raw_kv)} expected {nfree} coordinates, "
            f"got {len(parameter_constant)}"
        )
    if len(parameter_free) != nfree:
        raise ValueError(
            f"parameter component for {_raw_affine_uid(raw_kv)} expected {nfree} free-matrix rows, "
            f"got {len(parameter_free)}"
        )
    new_nfree = len(parameter_free[0]) if parameter_free and parameter_free[0] else 0
    new_constant = [
        _mod_one(
            constant[row]
            + sum(free[row][col] * parameter_constant[col] for col in range(nfree))
        )
        for row in range(3)
    ]
    new_free = [
        [
            sum(free[row][mid] * parameter_free[mid][col] for mid in range(nfree))
            for col in range(new_nfree)
        ]
        for row in range(3)
    ]
    return _raw_kv_payload(
        [[fraction_to_json(value) for value in row] for row in new_free],
        [fraction_to_json(value) for value in new_constant],
    )


def _raw_parameter_congruence_components(
    raw_kv: dict[str, Any],
    matrix: list[list[Fraction]],
    rhs: list[Fraction],
) -> list[dict[str, Any]]:
    nfree = int(raw_kv["nfree"])
    if nfree == 0:
        return []
    if any(len(row) != nfree for row in matrix):
        raise ValueError(
            f"parameter congruence for {_raw_affine_uid(raw_kv)} expected {nfree}-wide rows"
        )
    integer_matrix, integer_rhs = _clear_rational_parameter_system(matrix, rhs)
    components: list[dict[str, Any]] = []
    for parameter_constant, parameter_free in _torus_congruence_parameter_components(
        integer_matrix,
        integer_rhs,
        nfree,
    ):
        component = _raw_from_parameter_component(raw_kv, parameter_constant, parameter_free)
        if not any(_raw_same_affine_mod_integer(component, existing) for existing in components):
            components.append(component)
    return components


def _parameter_coordinate_orbits(
    action_matrices: list[list[list[Fraction]]],
    dimension: int,
) -> list[tuple[int, ...]]:
    pending = set(range(dimension))
    orbits: list[tuple[int, ...]] = []
    while pending:
        start = min(pending)
        orbit = {start}
        queue = [start]
        while queue:
            idx = queue.pop()
            for action_matrix in action_matrices:
                for row in range(dimension):
                    if action_matrix[row][idx] == 0:
                        continue
                    if row not in orbit:
                        orbit.add(row)
                        queue.append(row)
                for col in range(dimension):
                    if action_matrix[idx][col] == 0:
                        continue
                    if col not in orbit:
                        orbit.add(col)
                        queue.append(col)
        pending.difference_update(orbit)
        orbits.append(tuple(sorted(orbit)))
    return sorted(orbits)


def _half_period_coordinate_indices(
    action_matrices: list[list[list[Fraction]]],
    dimension: int,
) -> list[int]:
    indices: list[int] = []
    for orbit in _parameter_coordinate_orbits(action_matrices, dimension):
        if len(orbit) > 1:
            indices.append(min(orbit))
            continue
        idx = orbit[0]
        if all(
            action_matrix[idx][idx] == 1
            and all(action_matrix[row][idx] == 0 for row in range(dimension) if row != idx)
            and all(action_matrix[idx][col] == 0 for col in range(dimension) if col != idx)
            for action_matrix in action_matrices
        ):
            indices.append(idx)
    return sorted(set(indices))


def _raw_representation_domain_boundary_components(
    raw_kv: dict[str, Any],
    point_ops: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    nfree = int(raw_kv["nfree"])
    if nfree <= 1:
        return []
    actions = [
        action
        for point_op in point_ops
        if (action := _parameter_action_for_point_op(raw_kv, point_op)) is not None
    ]
    components: list[dict[str, Any]] = []

    for idx in _half_period_coordinate_indices([matrix for matrix, _offset in actions], nfree):
        row = [Fraction(0, 1) for _ in range(nfree)]
        row[idx] = Fraction(1, 1)
        for component in _raw_parameter_congruence_components(raw_kv, [row], [Fraction(1, 2)]):
            if int(component["nfree"]) != nfree - 1:
                continue
            if not any(_raw_same_affine_mod_integer(component, existing) for existing in components):
                components.append(component)

    identity = [
        [Fraction(1, 1) if row == col else Fraction(0, 1) for col in range(nfree)]
        for row in range(nfree)
    ]
    for action_matrix, offset in actions:
        negated_fixed_matrix = [
            [identity[row][col] + action_matrix[row][col] for col in range(nfree)]
            for row in range(nfree)
        ]
        for component in _raw_parameter_congruence_components(raw_kv, negated_fixed_matrix, offset):
            if int(component["nfree"]) != nfree - 1:
                continue
            if not any(_raw_same_affine_mod_integer(component, existing) for existing in components):
                components.append(component)
    return components


def _point_orbit(
    point: tuple[Fraction, Fraction, Fraction],
    point_ops: list[dict[str, Any]],
) -> list[tuple[Fraction, Fraction, Fraction]]:
    orbit: list[tuple[Fraction, Fraction, Fraction]] = []
    for op in point_ops:
        rotation = op["R"]
        image = tuple(
            _mod_one(sum(Fraction(rotation[row][col], 1) * point[col] for col in range(3)))
            for row in range(3)
        )
        if not any(_same_point_mod_integer(image, existing) for existing in orbit):
            orbit.append(image)
    return orbit


def _add_boundary_component_manifolds(
    manifolds: list[dict[str, Any]],
    orbit_manifolds: list[dict[str, Any]],
    point_ops: list[dict[str, Any]],
) -> None:
    existing_star_keys = {
        min(_raw_affine_uid(image) for image in _raw_orbit(dict(orbit["metadata"]["raw_kv"]), point_ops))
        for orbit in orbit_manifolds
    }
    next_index = 1
    for source in list(manifolds):
        raw = source["metadata"]["raw_kv"]
        if int(raw["nfree"]) <= 1:
            continue
        boundary_candidates = list(_raw_representation_domain_boundary_components(raw, point_ops))
        for boundary_raw in boundary_candidates:
            if len(_little_cogroup_indices_for_raw(boundary_raw, point_ops)) <= 1:
                continue
            orbit = _raw_orbit(boundary_raw, point_ops)
            star_key = min(_raw_affine_uid(image) for image in orbit)
            if star_key in existing_star_keys:
                continue
            existing_star_keys.add(star_key)
            matrix, offset = _raw_to_group_affine_payload(boundary_raw)
            label = f"{source['label']}_RDFACE{next_index}"
            next_index += 1
            metadata = {
                "uid": f"rd-boundary-face:{source['metadata']['uid']}:{star_key}",
                "source": "representation-domain boundary component of exact k-manifold",
                "boundary_source_label": source["label"],
                "boundary_source_uid": source["metadata"]["uid"],
                "raw_kv": boundary_raw,
            }
            manifolds.append(
                {
                    "label": label,
                    "A": matrix,
                    "b": offset,
                    "C": [],
                    "d": [],
                    "little_cogroup_ops": [],
                    "little_group_ops": [],
                    "eligible_as_maximal": False,
                    "metadata": dict(metadata),
                }
            )
            for orbit_index, orbit_raw in enumerate(sorted(orbit, key=_raw_affine_uid), start=1):
                orbit_matrix, orbit_offset = _raw_to_group_affine_payload(orbit_raw)
                orbit_manifolds.append(
                    {
                        "label": f"{label}__o{orbit_index}",
                        "base_label": label,
                        "A": orbit_matrix,
                        "b": orbit_offset,
                        "C": [],
                        "d": [],
                        "little_cogroup_ops": [],
                        "little_group_ops": [],
                        "eligible_as_maximal": False,
                        "metadata": {
                            **dict(metadata),
                            "orbit_index": orbit_index,
                            "orbit_expression": _raw_affine_uid(orbit_raw),
                            "orbit_symbols": [f"t{idx + 1}" for idx in range(int(orbit_raw["nfree"]))],
                            "orbit_affine_uid": _raw_affine_uid(orbit_raw),
                            "raw_kv": orbit_raw,
                        },
                    }
                )


def _add_boundary_point_manifolds(
    manifolds: list[dict[str, Any]],
    orbit_manifolds: list[dict[str, Any]],
    point_ops: list[dict[str, Any]],
) -> None:
    existing_point_orbits: list[tuple[Fraction, Fraction, Fraction]] = []
    for orbit_manifold in orbit_manifolds:
        raw = orbit_manifold["metadata"]["raw_kv"]
        if int(raw["nfree"]) == 0:
            point = tuple(_raw_constant(raw))
            existing_point_orbits.append(point)
    next_index = 1
    orbit_raws_by_base_label: dict[str, list[dict[str, Any]]] = {}
    for orbit_manifold in orbit_manifolds:
        orbit_raws_by_base_label.setdefault(str(orbit_manifold.get("base_label", "")), []).append(
            orbit_manifold["metadata"]["raw_kv"]
        )
    seen_candidate_points = list(existing_point_orbits)
    for source in list(manifolds):
        source_metadata = dict(source.get("metadata", {}))
        if (
            not bool(source.get("eligible_as_maximal", True))
            and source_metadata.get("source") != "representation-domain boundary component of exact k-manifold"
        ):
            continue
        source_raws = orbit_raws_by_base_label.get(str(source["label"]), [source["metadata"]["raw_kv"]])
        if not source_raws or int(source_raws[0]["nfree"]) != 1:
            continue
        boundary_candidates: list[tuple[tuple[Fraction, Fraction, Fraction], tuple[int, ...], str]] = []
        for raw in source_raws:
            source_little = _little_cogroup_indices_for_raw(raw, point_ops)
            boundary_points = []
            for point in _period_boundary_points_on_line(raw, point_ops):
                if not any(_same_point_mod_integer(point, existing) for existing in boundary_points):
                    boundary_points.append(point)
                    boundary_candidates.append((point, source_little, "reciprocal_period"))
            for point in _quotient_stabilizer_boundary_points_on_line(raw, point_ops):
                if not any(_same_point_mod_integer(point, existing) for existing in boundary_points):
                    boundary_points.append(point)
                    boundary_candidates.append((point, source_little, "quotient_stabilizer"))
        for point, source_little, boundary_point_kind in boundary_candidates:
            if any(_same_point_mod_integer(point, existing) for existing in seen_candidate_points):
                continue
            point_raw = _point_raw(point)
            if _little_cogroup_indices_for_raw(point_raw, point_ops) != source_little:
                # Higher-symmetry boundary points are already represented by the
                # ordinary zero-dimensional k-vector table; here we only add
                # representation-domain cuts that little-co-group stratification
                # cannot distinguish from the line itself.
                continue
            orbit = _point_orbit(point, point_ops)
            seen_candidate_points.append(point)
            label = f"{source['label']}_RD{next_index}"
            next_index += 1
            point_offset = [fraction_to_json(value) for value in point]
            metadata = {
                "uid": f"rd-boundary:{source['metadata']['uid']}:{_point_uid(point)}",
                "source": "representation-domain boundary point of a maximal k-vector line",
                "boundary_source_label": source["label"],
                "boundary_source_uid": source["metadata"]["uid"],
                "representative_coordinate": _point_uid(point),
                "boundary_point_kind": boundary_point_kind,
                "orbit_size": len(orbit),
                "raw_kv": point_raw,
            }
            manifolds.append(
                {
                    "label": label,
                    "A": [[], [], []],
                    "b": point_offset,
                    "C": [],
                    "d": [],
                    "little_cogroup_ops": [],
                    "little_group_ops": [],
                    "eligible_as_maximal": True,
                    "metadata": dict(metadata),
                }
            )
            for orbit_index, orbit_point in enumerate(orbit, start=1):
                orbit_offset = [fraction_to_json(value) for value in orbit_point]
                orbit_manifolds.append(
                    {
                        "label": f"{label}__o{orbit_index}",
                        "base_label": label,
                        "A": [[], [], []],
                        "b": orbit_offset,
                        "C": [],
                        "d": [],
                        "little_cogroup_ops": [],
                        "little_group_ops": [],
                        "eligible_as_maximal": True,
                        "metadata": {
                            **dict(metadata),
                            "orbit_index": orbit_index,
                            "orbit_expression": _point_uid(orbit_point),
                            "orbit_symbols": [],
                            "orbit_affine_uid": _orbit_affine_uid([[], [], []], orbit_offset),
                            "raw_kv": _point_raw(orbit_point),
                        },
                }
            )


def _add_bz_boundary_point_manifolds(
    manifolds: list[dict[str, Any]],
    orbit_manifolds: list[dict[str, Any]],
    point_ops: list[dict[str, Any]],
    metric: list[list[Fraction]],
) -> None:
    existing_point_orbits: list[tuple[Fraction, Fraction, Fraction]] = []
    for orbit_manifold in orbit_manifolds:
        raw = orbit_manifold["metadata"]["raw_kv"]
        if int(raw["nfree"]) == 0:
            point = tuple(_raw_constant(raw))
            existing_point_orbits.append(point)
    seen_candidate_orbits = list(existing_point_orbits)
    next_index = 1
    orbit_raws_by_base_label: dict[str, list[dict[str, Any]]] = {}
    for orbit_manifold in orbit_manifolds:
        orbit_raws_by_base_label.setdefault(str(orbit_manifold.get("base_label", "")), []).append(
            orbit_manifold["metadata"]["raw_kv"]
        )
    for source in list(manifolds):
        source_metadata = dict(source.get("metadata", {}))
        if (
            not bool(source.get("eligible_as_maximal", True))
            and source_metadata.get("source") != "representation-domain boundary component of exact k-manifold"
        ):
            continue
        source_raws = orbit_raws_by_base_label.get(str(source["label"]), [source["metadata"]["raw_kv"]])
        if not source_raws or int(source_raws[0]["nfree"]) != 1:
            continue
        boundary_candidates: list[tuple[tuple[Fraction, Fraction, Fraction], tuple[int, ...], str]] = []
        for raw in source_raws:
            source_little = _little_cogroup_indices_for_raw(raw, point_ops)
            boundary_points = []
            for point in _bz_boundary_points_on_line(raw, metric):
                if not any(_same_point_mod_integer(point, existing) for existing in boundary_points):
                    boundary_points.append(point)
                    boundary_candidates.append((point, source_little, "wigner_seitz_face"))
        for point, source_little, boundary_point_kind in boundary_candidates:
            if any(_same_point_mod_integer(point, existing) for existing in seen_candidate_orbits):
                continue
            point_raw = _point_raw(point)
            if _little_cogroup_indices_for_raw(point_raw, point_ops) != source_little:
                continue
            orbit = _point_orbit(point, point_ops)
            seen_candidate_orbits.extend(orbit)
            label = f"{source['label']}_BZ{next_index}"
            next_index += 1
            point_offset = [fraction_to_json(value) for value in point]
            metadata = {
                "uid": f"bz-boundary:{source['metadata']['uid']}:{_point_uid(point)}",
                "source": "representation-domain boundary point of a maximal k-vector line",
                "boundary_source_label": source["label"],
                "boundary_source_uid": source["metadata"]["uid"],
                "representative_coordinate": _point_uid(point),
                "boundary_point_kind": boundary_point_kind,
                "orbit_size": len(orbit),
                "raw_kv": point_raw,
            }
            manifolds.append(
                {
                    "label": label,
                    "A": [[], [], []],
                    "b": point_offset,
                    "C": [],
                    "d": [],
                    "little_cogroup_ops": [],
                    "little_group_ops": [],
                    "eligible_as_maximal": True,
                    "metadata": dict(metadata),
                }
            )
            for orbit_index, orbit_point in enumerate(orbit, start=1):
                orbit_offset = [fraction_to_json(value) for value in orbit_point]
                orbit_manifolds.append(
                    {
                        "label": f"{label}__o{orbit_index}",
                        "base_label": label,
                        "A": [[], [], []],
                        "b": orbit_offset,
                        "C": [],
                        "d": [],
                        "little_cogroup_ops": [],
                        "little_group_ops": [],
                        "eligible_as_maximal": True,
                        "metadata": {
                            **dict(metadata),
                            "orbit_index": orbit_index,
                            "orbit_expression": _point_uid(orbit_point),
                            "orbit_symbols": [],
                            "orbit_affine_uid": _orbit_affine_uid([[], [], []], orbit_offset),
                            "raw_kv": _point_raw(orbit_point),
                        },
                    }
                )


def _build_swyckoff_input_from_payload(data: dict[str, Any], swk_module: Any) -> dict[str, Any]:
    primitive_ops = data["primitive_spacegroup_ops"]
    return {
        # The operations below are already rewritten to a primitive basis.  The
        # swyckoff backend still requires this schema field, so keep it fixed to
        # P and do not use it as a centering-dependent rule in the strict layer.
        "centering_symbol": "P",
        "number": str(data["sgnum"]),
        "display_name": f"SG {data['sgnum']}",
        "crystal_system": str(swk_module.crystal_system_from_sgnum(int(data["sgnum"]))),
        "operations": [
            {
                "matrix": op["rotation"],
                "translation": op["translation"],
            }
            for op in primitive_ops
        ],
        "time_revs": [spin_time_reversal_sign(op["spin_o3"]) < 0 for op in primitive_ops],
        "spin_matrices": [op["spin_o3"] for op in primitive_ops],
    }


def _reciprocal_rotation(rotation: list[list[Any]]) -> list[list[int]]:
    matrix = sp.Matrix(rotation)
    reciprocal = matrix.inv().T
    return [
        [int(sp.nsimplify(value)) for value in row]
        for row in reciprocal.tolist()
    ]


def _magnetic_reciprocal_rotation(rotation: list[list[Any]], spin_o3: list[list[Any]]) -> list[list[int]]:
    reciprocal = _reciprocal_rotation(rotation)
    if spin_time_reversal_sign(spin_o3) > 0:
        return reciprocal
    return [[-value for value in row] for row in reciprocal]


def _magnetic_point_rotations_from_payload(payload: dict[str, Any]) -> list[list[list[int]]]:
    point_group_data = payload["point_group_data"]
    magnetic_point_rotations = point_group_data.get("magnetic_point_rotations")
    if magnetic_point_rotations is not None:
        return magnetic_point_rotations
    reciprocal_rotations = point_group_data["reciprocal_rotations"]
    point_spin_o3 = point_group_data.get("point_spin_o3")
    if point_spin_o3 is None:
        return reciprocal_rotations
    out: list[list[list[int]]] = []
    for reciprocal_rotation, spin_o3 in zip(reciprocal_rotations, point_spin_o3):
        if spin_time_reversal_sign(spin_o3) > 0:
            out.append(reciprocal_rotation)
        else:
            out.append([[-int(value) for value in row] for row in reciprocal_rotation])
    return out


def _point_ops_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"name": f"R{idx}", "R": rotation}
        for idx, rotation in enumerate(_magnetic_point_rotations_from_payload(payload), start=1)
    ]


def build_swyckoff_seed_group_dict(
    data: dict[str, Any],
    *,
    swyckoff_k_path: Path | None = None,
) -> dict[str, Any]:
    require_strict_geometry_payload(data, context="strict geometry payload")
    # Strict geometry payloads already carry the unique primitive operation set.  The
    # paper-layer swyckoff adapter must consume that payload directly, rather than
    # re-entering the old msg-op rewrite path that expects representation-enriched
    # k_labels with little-group operation data.
    payload = data
    sgnum = int(payload["sgnum"])
    swk_module = load_swyckoff_k_module(swyckoff_k_path)
    swyckoff_input = _build_swyckoff_input_from_payload(payload, swk_module)
    with redirect_stderr(io.StringIO()):
        geometry_payload = swk_module.build_geometry_json_payload(swyckoff_input, kspace=True, fast=True)

    manifolds = []
    orbit_manifolds = []
    for entry in geometry_payload["wyckoff"]:
        label = f"SWK_{entry['letter']}"
        eligible_as_maximal = True
        coarse_matrix = _swk_affine_matrix(entry["basis_vecs"])
        coarse_offset = [fraction_to_json(parse_fraction(value)) for value in entry["x0"]]
        coarse_metadata = {
            "uid": _swk_uid(entry),
            "source": "swyckoff_k.py geometry",
            "swyckoff_letter": str(entry["letter"]),
            "representative_coordinate": str(entry["representative_coordinate"]),
            "orbit_size": len(entry["orbit"]),
            "raw_kv": _raw_kv_payload(coarse_matrix, coarse_offset),
        }

        manifolds.append(
            {
                "label": label,
                "A": coarse_matrix,
                "b": coarse_offset,
                "C": [],
                "d": [],
                "little_cogroup_ops": [],
                "little_group_ops": [],
                "eligible_as_maximal": eligible_as_maximal,
                "metadata": dict(coarse_metadata),
            }
        )
        orbit_entries = list(entry["orbit"])
        seen_orbit_affines: set[str] = set()
        for orbit_index, orbit_text in enumerate(orbit_entries, start=1):
            matrix, offset, symbols = _orbit_affine_payload(orbit_text)
            affine_uid = _orbit_affine_uid(matrix, offset)
            if affine_uid in seen_orbit_affines:
                # swyckoff_k can list the same orbit affine set more than once; keep one copy
                # because paper-layer orbit identities are affine-set objects, not text duplicates.
                continue
            seen_orbit_affines.add(affine_uid)
            orbit_manifolds.append(
                {
                    "label": f"{label}__o{orbit_index}",
                    "base_label": label,
                    "A": matrix,
                    "b": offset,
                    "C": [],
                    "d": [],
                    "little_cogroup_ops": [],
                    "little_group_ops": [],
                    "eligible_as_maximal": eligible_as_maximal,
                    "metadata": {
                        **dict(coarse_metadata),
                        "orbit_index": orbit_index,
                        "orbit_expression": orbit_text,
                        "orbit_symbols": list(symbols),
                        "orbit_affine_uid": affine_uid,
                        "raw_kv": _raw_kv_payload(matrix, offset),
                    },
                }
            )

    point_ops = _point_ops_from_payload(payload)
    metadata_metric = payload.get("metadata", {}).get("paper_bz_metric")
    if metadata_metric is None:
        raise ValueError(
            "strict geometry payload is missing metadata.paper_bz_metric; "
            "first-BZ boundary generation requires an explicit paper BZ metric"
        )
    explicit_bz_metric = [
        [parse_fraction(value) for value in row]
        for row in metadata_metric
    ]
    _add_bz_boundary_point_manifolds(manifolds, orbit_manifolds, point_ops, explicit_bz_metric)
    _add_boundary_component_manifolds(manifolds, orbit_manifolds, point_ops)
    _add_boundary_point_manifolds(manifolds, orbit_manifolds, point_ops)
    space_ops = [
        {
            "name": f"g{idx}",
            "R": _magnetic_reciprocal_rotation(op["rotation"], op["spin_o3"]),
            "t": op["translation"],
            "time_reversal": spin_time_reversal_sign(op["spin_o3"]),
        }
        for idx, op in enumerate(payload["primitive_spacegroup_ops"], start=1)
    ]

    return {
        "number": sgnum,
        "has_time_reversal": any(spin_time_reversal_sign(op["spin_o3"]) < 0 for op in payload["primitive_spacegroup_ops"]),
        "point_ops": point_ops,
        "space_ops": space_ops,
        "manifolds": manifolds,
        "orbit_manifolds": orbit_manifolds,
        "metadata": {
            "source": "swyckoff_k.py geometry from msg primitive ops",
            "basis": "primitive reciprocal basis",
            "operation_source": "primitive_spacegroup_ops from strict geometry payload",
            "swyckoff_k_path": str(resolve_swyckoff_k_path(swyckoff_k_path)),
        },
    }


def _exact_raw_from_k_label(entry: dict[str, Any]) -> dict[str, Any]:
    kv_json = dict(entry["basis"]["kv"])
    return {
        "constant_vector": list(kv_json["constant_vector"]),
        "free_matrix": [list(row) for row in kv_json["free_matrix"]],
        "free_parameter_indices": list(kv_json["free_parameter_indices"]),
        "nfree": int(kv_json["nfree"]),
    }


def _raw_to_group_affine_payload(raw_kv: dict[str, Any]) -> tuple[list[list[str]], list[str]]:
    free = _raw_free(raw_kv)
    constant = _raw_constant(raw_kv)
    return (
        [[fraction_to_json(value) for value in row] for row in free],
        [fraction_to_json(value) for value in constant],
    )


def build_swyckoff_group_dict(data: dict[str, Any]) -> dict[str, Any]:
    require_strict_geometry_payload(data, context="strict exact k-manifold payload")
    payload = data
    sgnum = int(payload["sgnum"])
    point_ops = _point_ops_from_payload(payload)

    star_groups: dict[str, dict[str, Any]] = {}
    for entry in payload["k_labels"]:
        raw = _exact_raw_from_k_label(entry)
        orbit = _raw_orbit(raw, point_ops)
        star_key = min(_raw_affine_uid(image) for image in orbit)
        group = star_groups.setdefault(
            star_key,
            {
                "members": [],
                "orbit": orbit,
            },
        )
        group["members"].append(entry)

    seed_base_label_to_star_keys: dict[str, set[str]] = {}
    for star_key, group in star_groups.items():
        for member in group["members"]:
            member_metadata = dict(member.get("geometry_metadata", {}))
            seed_labels = {
                str(label)
                for label in member_metadata.get("seed_base_labels", [])
            }
            seed_labels.update(str(label) for label in member_metadata.get("boundary_source_labels", []))
            seed_labels.update(str(label) for label in member_metadata.get("maximal_line_boundary_seed_labels", []))
            if "boundary_source_label" in member_metadata:
                seed_labels.add(str(member_metadata["boundary_source_label"]))
            for label_text in seed_labels:
                seed_base_label_to_star_keys.setdefault(label_text, set()).add(star_key)

    for star_key, group in star_groups.items():
        member_metadata = [
            dict(member.get("geometry_metadata", {}))
            for member in group["members"]
        ]
        seed_base_labels = sorted(
            {
                str(label)
                for metadata in member_metadata
                for label in metadata.get("seed_base_labels", [])
            }
        )
        boundary_point_kinds = sorted(
            {
                str(kind)
                for metadata in member_metadata
                for kind in metadata.get("boundary_point_kinds", [])
            }
        )
        boundary_source_labels = sorted(
            {
                str(label)
                for metadata in member_metadata
                for label in metadata.get("boundary_source_labels", [])
            }
            | {
                str(metadata["boundary_source_label"])
                for metadata in member_metadata
                if "boundary_source_label" in metadata
            }
        )
        maximal_line_boundary_seed_labels = sorted(
            {
                str(label)
                for metadata in member_metadata
                for label in metadata.get("maximal_line_boundary_seed_labels", [])
            }
        )
        if boundary_point_kinds:
            group["representation_domain_boundary"] = True
            group["source"] = "representation-domain boundary point of a maximal k-vector line"
            group["boundary_sources"] = [
                {"seed_base_label": label}
                for label in seed_base_labels
            ]
            boundary_little = _little_cogroup_indices_for_raw(group["orbit"][0], point_ops)
            source_labels = boundary_source_labels or maximal_line_boundary_seed_labels
            source_star_keys = {
                candidate_star_key
                for source_label in source_labels
                for candidate_star_key in seed_base_label_to_star_keys.get(source_label, set())
                if int(star_groups[candidate_star_key]["orbit"][0]["nfree"]) == 1
                and _little_cogroup_indices_for_raw(
                    star_groups[candidate_star_key]["orbit"][0],
                    point_ops,
                )
                == boundary_little
            }
            if source_star_keys:
                group["boundary_source_star_keys"] = sorted(source_star_keys)
            if len(source_star_keys) == 1:
                group["boundary_source_star_key"] = next(iter(source_star_keys))
            if int(group["orbit"][0]["nfree"]) == 0:
                group["maximal_boundary_candidate"] = True
        elif maximal_line_boundary_seed_labels or boundary_source_labels:
            group["representation_domain_boundary"] = True
            group["source"] = "representation-domain boundary component of exact k-manifold"
            group["boundary_sources"] = [
                {"seed_base_label": label}
                for label in seed_base_labels
            ]
            boundary_little = _little_cogroup_indices_for_raw(group["orbit"][0], point_ops)
            boundary_dim = int(group["orbit"][0]["nfree"])
            source_labels = maximal_line_boundary_seed_labels or boundary_source_labels
            source_star_keys = {
                candidate_star_key
                for source_label in source_labels
                for candidate_star_key in seed_base_label_to_star_keys.get(source_label, set())
                if int(star_groups[candidate_star_key]["orbit"][0]["nfree"]) > boundary_dim
                and _little_cogroup_indices_for_raw(
                    star_groups[candidate_star_key]["orbit"][0],
                    point_ops,
                )
                == boundary_little
            }
            if source_star_keys:
                group["boundary_source_star_keys"] = sorted(source_star_keys)
            if len(source_star_keys) == 1:
                group["boundary_source_star_key"] = next(iter(source_star_keys))

    exact_star_keys = set(star_groups)
    boundary_star_groups: dict[str, dict[str, Any]] = {}
    next_boundary_index = 1
    for source_star_key, source_group in sorted(star_groups.items()):
        source_orbit = list(source_group["orbit"])
        if not source_orbit:
            raise ValueError(f"exact star {source_star_key} has no orbit copies")
        parent_dim = int(source_orbit[0]["nfree"])
        if parent_dim <= 1:
            continue
        for left_idx, left_raw in enumerate(source_orbit):
            for right_idx in range(left_idx + 1, len(source_orbit)):
                right_raw = source_orbit[right_idx]
                for intersection_raw in _raw_intersection_components_mod_integer(left_raw, right_raw):
                    intersection_dim = int(intersection_raw["nfree"])
                    if intersection_dim <= 0 or intersection_dim >= parent_dim:
                        continue
                    intersection_orbit = _raw_orbit(intersection_raw, point_ops)
                    boundary_star_key = min(_raw_affine_uid(image) for image in intersection_orbit)
                    if boundary_star_key in exact_star_keys:
                        continue
                    if boundary_star_key in boundary_star_groups:
                        boundary_star_groups[boundary_star_key]["boundary_sources"].append(
                            {
                                "source_star_key": source_star_key,
                                "left_orbit_index": left_idx + 1,
                                "right_orbit_index": right_idx + 1,
                            }
                        )
                        continue
                    boundary_star_groups[boundary_star_key] = {
                        "members": [],
                        "orbit": intersection_orbit,
                        "label": f"KBOUNDARY_{next_boundary_index}",
                        "representation_domain_boundary": True,
                        "boundary_sources": [
                            {
                                "source_star_key": source_star_key,
                                "left_orbit_index": left_idx + 1,
                                "right_orbit_index": right_idx + 1,
                            }
                        ],
                    }
                    next_boundary_index += 1

    for source_star_key, source_group in sorted(star_groups.items()):
        source_orbit = list(source_group["orbit"])
        if not source_orbit:
            continue
        parent_dim = int(source_orbit[0]["nfree"])
        if parent_dim <= 1:
            continue
        for container_idx, container_raw in enumerate(source_orbit, start=1):
            for op in point_ops:
                for fixed_raw in _raw_rotation_fixed_components_in_container(container_raw, op["R"]):
                    fixed_dim = int(fixed_raw["nfree"])
                    if fixed_dim <= 0 or fixed_dim >= parent_dim:
                        continue
                    fixed_orbit = _raw_orbit(fixed_raw, point_ops)
                    fixed_star_key = min(_raw_affine_uid(image) for image in fixed_orbit)
                    if fixed_star_key in exact_star_keys:
                        continue
                    if fixed_star_key in boundary_star_groups:
                        boundary_star_groups[fixed_star_key]["boundary_sources"].append(
                            {
                                "source_star_key": source_star_key,
                                "source_orbit_index": container_idx,
                                "fixed_by_point_operation": op["name"],
                            }
                        )
                        continue
                    boundary_star_groups[fixed_star_key] = {
                        "members": [],
                        "orbit": fixed_orbit,
                        "label": f"KBOUNDARY_{next_boundary_index}",
                        "representation_domain_boundary": True,
                        "boundary_sources": [
                            {
                                "source_star_key": source_star_key,
                                "source_orbit_index": container_idx,
                                "fixed_by_point_operation": op["name"],
                            }
                        ],
                    }
                    next_boundary_index += 1
    star_groups.update(boundary_star_groups)

    label_by_star_key: dict[str, str] = {}
    for star_key, group in sorted(star_groups.items()):
        members = sorted(group["members"], key=lambda item: str(item["label"]))
        label_by_star_key[star_key] = str(members[0]["label"]) if members else str(group["label"])

    manifolds: list[dict[str, Any]] = []
    orbit_manifolds: list[dict[str, Any]] = []
    for star_index, (star_key, group) in enumerate(sorted(star_groups.items()), start=1):
        members = sorted(group["members"], key=lambda item: str(item["label"]))
        representative_raw = min(group["orbit"], key=_raw_affine_uid)
        label = str(members[0]["label"]) if members else str(group["label"])
        matrix, offset = _raw_to_group_affine_payload(representative_raw)
        geometry_metadata = {
            "source_k_labels": [str(member["label"]) for member in members],
            "member_geometry_metadata": {
                str(member["label"]): dict(member.get("geometry_metadata", {}))
                for member in members
            },
        }
        if group.get("representation_domain_boundary", False):
            geometry_metadata["boundary_sources"] = list(group["boundary_sources"])
        metadata = {
            "uid": f"exact-star:{star_key}",
            "source": str(group.get(
                "source",
                (
                    "representation-domain boundary between exact k-manifold star copies"
                    if group.get("representation_domain_boundary", False)
                    else "exact k-manifold closure from swyckoff seed"
                ),
            )),
            "exact_star_index": star_index,
            "raw_kv": representative_raw,
            "geometry_metadata": geometry_metadata,
        }
        if "boundary_source_star_keys" in group:
            metadata["boundary_source_labels"] = [
                label_by_star_key[str(source_star_key)]
                for source_star_key in group["boundary_source_star_keys"]
            ]
        if "boundary_source_star_key" in group:
            metadata["boundary_source_label"] = label_by_star_key[str(group["boundary_source_star_key"])]
        representative_dim = int(representative_raw["nfree"])
        eligible_as_maximal = (
            not bool(group.get("representation_domain_boundary", False))
            or bool(group.get("maximal_boundary_candidate", False))
            or representative_dim == 0
        )
        manifolds.append(
            {
                "label": label,
                "A": matrix,
                "b": offset,
                "C": [],
                "d": [],
                "little_cogroup_ops": [],
                "little_group_ops": [],
                "eligible_as_maximal": eligible_as_maximal,
                "metadata": dict(metadata),
            }
        )
        seen_orbit: list[dict[str, Any]] = []
        for orbit_index, orbit_raw in enumerate(sorted(group["orbit"], key=_raw_affine_uid), start=1):
            if any(_raw_same_affine_mod_integer(orbit_raw, existing) for existing in seen_orbit):
                continue
            seen_orbit.append(orbit_raw)
            orbit_matrix, orbit_offset = _raw_to_group_affine_payload(orbit_raw)
            orbit_affine_uid = _raw_affine_uid(orbit_raw)
            orbit_manifolds.append(
                {
                    "label": f"{label}__o{orbit_index}",
                    "base_label": label,
                    "A": orbit_matrix,
                    "b": orbit_offset,
                    "C": [],
                    "d": [],
                    "little_cogroup_ops": [],
                    "little_group_ops": [],
                    "eligible_as_maximal": eligible_as_maximal,
                    "metadata": {
                        **dict(metadata),
                        "orbit_index": orbit_index,
                        "orbit_expression": orbit_affine_uid,
                        "orbit_symbols": [f"t{idx + 1}" for idx in range(int(orbit_raw["nfree"]))],
                        "orbit_affine_uid": orbit_affine_uid,
                        "raw_kv": orbit_raw,
                    },
                }
            )

    space_ops = []
    for idx, op in enumerate(payload["primitive_spacegroup_ops"], start=1):
        space_ops.append(
            {
                "name": f"g{idx}",
                "R": _magnetic_reciprocal_rotation(op["rotation"], op["spin_o3"]),
                "t": list(op["translation"]),
                "time_reversal": spin_time_reversal_sign(op["spin_o3"]),
            }
        )

    return {
        "number": sgnum,
        "has_time_reversal": any(spin_time_reversal_sign(op["spin_o3"]) < 0 for op in payload["primitive_spacegroup_ops"]),
        "point_ops": point_ops,
        "space_ops": space_ops,
        "manifolds": manifolds,
        "orbit_manifolds": orbit_manifolds,
        "metadata": {
            "source": "exact k-manifold closure from swyckoff seed",
            "basis": "primitive reciprocal basis",
            "operation_source": "primitive_spacegroup_ops from strict geometry payload",
        },
    }
