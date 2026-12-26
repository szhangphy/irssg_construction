#!/usr/bin/env python3
"""
Core affine/manifold algebra shared by the strict paper-layer modules.

This file only provides the exact linear-affine data structures and operations
used by the paper-layer path selection code. Its low-level rational/integer
linear algebra is delegated to `exact_affine_core.py`, so this module only keeps
the paper-layer manifold objects and raw-k-vector helpers that are specific to
path selection. It does not contain compatibility, backend, or BS-specific
logic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, Optional, Sequence

import numpy as np
from exact_affine_core import (
    integer_annihilator_rows as _integer_annihilator_rows,
    solve_integer_shift_from_annihilator as _solve_integer_shift_from_annihilator,
    solve_rational_linear_or_none as _solve_rational_linear_or_none,
)

def _frac(x: Any) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x), 1)
    if isinstance(x, (float, np.floating)):
        return Fraction(str(float(x)))
    text = str(x).strip()
    if "//" in text:
        text = text.replace("//", "/")
    return Fraction(text)


def _raw_kv(manifold: "Manifold") -> Dict[str, Any]:
    if "raw_kv" not in manifold.metadata:
        raise ValueError(f"missing raw_kv metadata for exact manifold {manifold.label}")
    raw_kv = manifold.metadata["raw_kv"]
    if not isinstance(raw_kv, dict):
        raise ValueError(f"raw_kv metadata for exact manifold {manifold.label} is not a dict")
    return dict(raw_kv)


def _raw_kv_free_indices(raw_kv: Dict[str, Any]) -> list[int]:
    return [int(index) - 1 for index in raw_kv["free_parameter_indices"]]


def _raw_kv_constant(raw_kv: Dict[str, Any]) -> list[Fraction]:
    return [_frac(value) for value in raw_kv["constant_vector"]]


def _raw_kv_free(raw_kv: Dict[str, Any]) -> list[list[Fraction]]:
    free_matrix = [[_frac(value) for value in row] for row in raw_kv["free_matrix"]]
    free_indices = _raw_kv_free_indices(raw_kv)
    return [[free_matrix[row][col] for col in free_indices] for row in range(3)]


def _mod_one_fraction(value: Fraction) -> Fraction:
    reduced = value - (value.numerator // value.denominator)
    while reduced < 0:
        reduced += 1
    if reduced == 1:
        return Fraction(0, 1)
    return reduced


def _transform_raw_kv(raw_kv: Dict[str, Any], op: "PointOp") -> Dict[str, Any]:
    constant = _raw_kv_constant(raw_kv)
    free = _raw_kv_free(raw_kv)
    rotation = [[int(round(op.R[row, col])) for col in range(3)] for row in range(3)]
    mapped_constant = [
        _mod_one_fraction(sum(Fraction(rotation[row][col], 1) * constant[col] for col in range(3)))
        for row in range(3)
    ]
    full_free = [[Fraction(0, 1) for _ in range(3)] for __ in range(3)]
    free_indices = _raw_kv_free_indices(raw_kv)
    for col_idx, free_idx in enumerate(free_indices):
        for row_idx in range(3):
            full_free[row_idx][free_idx] = sum(
                Fraction(rotation[row_idx][mid], 1) * free[mid][col_idx]
                for mid in range(3)
            )
    return {
        "constant_vector": [str(value) for value in mapped_constant],
        "free_matrix": [[str(value) for value in row] for row in full_free],
        "free_parameter_indices": list(raw_kv["free_parameter_indices"]),
        "nfree": int(raw_kv["nfree"]),
    }


def _raw_kv_annihilator_rows(raw_kv: Dict[str, Any]) -> list[list[int]]:
    return _integer_annihilator_rows(_raw_kv_free(raw_kv))


def _raw_kv_intersect(raw_left: Dict[str, Any], raw_right: Dict[str, Any]) -> bool:
    free_left = _raw_kv_free(raw_left)
    free_right = _raw_kv_free(raw_right)
    matrix = [free_left[row] + [-value for value in free_right[row]] for row in range(3)]
    displacement = [
        _raw_kv_constant(raw_left)[idx] - _raw_kv_constant(raw_right)[idx]
        for idx in range(3)
    ]
    shift = _solve_integer_shift_from_annihilator(_integer_annihilator_rows(matrix), displacement)
    if shift is None:
        return False
    rhs = [displacement[idx] - Fraction(shift[idx], 1) for idx in range(3)]
    return _solve_rational_linear_or_none(matrix, rhs) is not None


def _same_affine_raw_kv_mod_integer(raw_left: Dict[str, Any], raw_right: Dict[str, Any]) -> bool:
    if int(raw_left["nfree"]) != int(raw_right["nfree"]):
        return False
    left_rows = _raw_kv_annihilator_rows(raw_left)
    right_rows = _raw_kv_annihilator_rows(raw_right)
    if left_rows != right_rows:
        return False
    displacement = [
        _raw_kv_constant(raw_left)[idx] - _raw_kv_constant(raw_right)[idx]
        for idx in range(3)
    ]
    return _solve_integer_shift_from_annihilator(left_rows, displacement) is not None


def _num(x: Any) -> float:
    return float(_frac(x))


def _vec(x: Sequence[Any], *, length: int = 3) -> np.ndarray:
    arr = np.array([_num(v) for v in x], dtype=float)
    if arr.shape != (length,):
        raise ValueError(f"Expected vector of length {length}, got shape {arr.shape}")
    return arr


def _mat(x: Sequence[Sequence[Any]], *, rows: Optional[int] = None, cols: Optional[int] = None) -> np.ndarray:
    arr = np.array([[_num(v) for v in row] for row in x], dtype=float)
    if rows is not None and arr.shape[0] != rows:
        raise ValueError(f"Expected {rows} rows, got {arr.shape[0]}")
    if cols is not None and arr.shape[1] != cols:
        raise ValueError(f"Expected {cols} cols, got {arr.shape[1]}")
    return arr


def _empty_mat(rows: int, cols: int) -> np.ndarray:
    return np.zeros((rows, cols), dtype=float)


@dataclass
class PointOp:
    name: str
    R: np.ndarray

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PointOp":
        return cls(name=d["name"], R=_mat(d["R"], rows=3, cols=3))


@dataclass
class SpaceOp:
    name: str
    R: np.ndarray
    t: np.ndarray
    t_fraction: tuple[Fraction, ...]
    time_reversal: int = 1

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SpaceOp":
        translation_fraction = tuple(_frac(value) for value in d["t"])
        return cls(
            name=d["name"],
            R=_mat(d["R"], rows=3, cols=3),
            t=np.array([float(value) for value in translation_fraction], dtype=float),
            t_fraction=translation_fraction,
            time_reversal=int(d.get("time_reversal", 1)),
        )

    @property
    def is_nonsymmorphic(self) -> bool:
        rotation_is_identity = all(
            _frac(self.R[row, col]) == (1 if row == col else 0)
            for row in range(3)
            for col in range(3)
        )
        translation_has_fractional_part = any(
            value.denominator != 1
            for value in self.t_fraction
        )
        return (not rotation_is_identity) and translation_has_fractional_part


@dataclass
class Manifold:
    label: str
    A: np.ndarray
    b: np.ndarray
    C: np.ndarray
    d: np.ndarray
    little_cogroup_ops: tuple[str, ...]
    little_group_ops: tuple[str, ...]
    eligible_as_maximal: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        if "uid" not in self.metadata:
            raise ValueError(f"manifold {self.label} is missing uid metadata")
        return str(self.metadata["uid"])

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Manifold":
        A = _mat(d["A"], rows=3)
        b = _vec(d["b"])
        dim = A.shape[1]
        C_raw = d["C"]
        d_raw = d["d"]
        if len(C_raw) == 0:
            C = _empty_mat(0, dim)
            rhs = np.zeros((0,), dtype=float)
        else:
            C = _mat(C_raw, cols=dim)
            rhs = np.array([_num(v) for v in d_raw], dtype=float)
        return cls(
            label=d["label"],
            A=A,
            b=b,
            C=C,
            d=rhs,
            little_cogroup_ops=tuple(d["little_cogroup_ops"]),
            little_group_ops=tuple(d["little_group_ops"]),
            eligible_as_maximal=bool(d["eligible_as_maximal"]),
            metadata=dict(d["metadata"]),
        )

    @property
    def dim(self) -> int:
        return int(self.A.shape[1])

    @property
    def kind(self) -> str:
        if self.dim == 0:
            return "point"
        if self.dim == 1:
            return "line"
        if self.dim == 2:
            return "plane"
        if self.dim == 3:
            return "volume"
        return f"dim{self.dim}"


@dataclass
class SpaceGroupData:
    number: int
    point_ops: Dict[str, PointOp]
    space_ops: Dict[str, SpaceOp]
    manifolds: list[Manifold]
    has_time_reversal: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SpaceGroupData":
        point_ops = {x["name"]: PointOp.from_dict(x) for x in d["point_ops"]}
        space_ops = {x["name"]: SpaceOp.from_dict(x) for x in d["space_ops"]}
        manifolds = [Manifold.from_dict(x) for x in d["manifolds"]]
        return cls(
            number=int(d["number"]),
            point_ops=point_ops,
            space_ops=space_ops,
            manifolds=manifolds,
            has_time_reversal=bool(d["has_time_reversal"]),
            metadata=dict(d["metadata"]),
        )
