#!/usr/bin/env python3
"""Export exact maximal Wyckoff positions from compact web-layer data."""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp
from sympy.polys.domains import ZZ
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.normalforms import smith_normal_decomp

import swyckoff_r as SWR
from msg_ops_source import (
    build_msg_primitive_ops_from_entry,
    build_point_group_data_from_ops,
    entry_ssgnum,
    fraction_to_json,
    load_all_msg_entries,
    rotation_key,
    spin_o3_key,
    translation_key,
)


sys.dont_write_bytecode = True


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def rational_vector(values: list[Any] | tuple[Any, ...]) -> sp.Matrix:
    return sp.Matrix([sp.Rational(str(value)) for value in values])


def rational_matrix(values: list[Any] | tuple[Any, ...]) -> sp.Matrix:
    return sp.Matrix([[sp.Rational(str(value)) for value in row] for row in values])


def integer_annihilator_basis(direction_vectors: list[list[Any]]) -> list[sp.Matrix]:
    """Return a saturated integer basis annihilating a rational direction space."""
    if not direction_vectors:
        return [sp.eye(3)[:, index] for index in range(3)]
    directions = rational_matrix(direction_vectors)
    require(directions.cols == 3, "Wyckoff direction vectors are not three-dimensional")
    require(directions.rank() == directions.rows, "Wyckoff direction vectors are linearly dependent")
    denominator = sp.ilcm(*[sp.denom(value) for value in directions])
    integer_directions = (directions * denominator).applyfunc(int)
    domain_matrix = DomainMatrix.from_Matrix(integer_directions).convert_to(ZZ)
    diagonal, left, right = smith_normal_decomp(domain_matrix)
    require(left * domain_matrix * right == diagonal, "integer annihilator Smith decomposition failed")
    right_matrix = right.to_Matrix()
    require(abs(int(right_matrix.det())) == 1, "integer annihilator transform is not unimodular")
    rank = int(integer_directions.rank())
    normals = [right_matrix[:, index] for index in range(rank, 3)]
    require(
        all(integer_directions * normal == sp.zeros(integer_directions.rows, 1) for normal in normals),
        "integer annihilator vector does not annihilate the Wyckoff directions",
    )
    return normals


def affine_specialization_holds(
    source_position: dict[str, Any],
    target_position: dict[str, Any],
    operation: dict[str, Any],
) -> bool:
    """Test whether the target stratum lies in the transformed source stratum."""
    rotation = rational_matrix(operation["rotation"])
    translation = rational_vector(operation["translation"])
    source_origin = rotation * rational_vector(source_position["x0"]) + translation
    source_directions = [
        list(rotation * rational_vector(direction))
        for direction in source_position["basis_vecs"]
    ]
    target_origin = rational_vector(target_position["x0"])
    target_directions = [rational_vector(direction) for direction in target_position["basis_vecs"]]
    for normal in integer_annihilator_basis(source_directions):
        if any(normal.dot(direction) != 0 for direction in target_directions):
            return False
        if sp.denom(normal.dot(target_origin - source_origin)) != 1:
            return False
    return True


def operation_fixes_affine_stratum_pointwise(
    position: dict[str, Any],
    operation: dict[str, Any],
) -> bool:
    rotation = rational_matrix(operation["rotation"])
    translation = rational_vector(operation["translation"])
    identity = sp.eye(3)
    for direction in position["basis_vecs"]:
        if (rotation - identity) * rational_vector(direction) != sp.zeros(3, 1):
            return False
    displacement = (
        rotation * rational_vector(position["x0"])
        + translation
        - rational_vector(position["x0"])
    )
    return all(sp.denom(value) == 1 for value in displacement)


def shifted_full_operations(entry: dict[str, Any], origin_shift: tuple[Fraction, ...]) -> list[dict[str, Any]]:
    """Rebuild the operation ordering removed by the compact web export."""
    sgnum = int(entry_ssgnum(entry).split(".", 1)[0])
    primitive_ops = build_msg_primitive_ops_from_entry(entry, sgnum=sgnum)
    grouped: dict[
        tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]],
        list[dict[str, Any]],
    ] = {}
    for operation in primitive_ops:
        shifted = SWR.shift_op(
            SWR.Op(
                W=rotation_key(operation["rotation"]),
                t=translation_key(operation["translation"]),
            ),
            origin_shift,
        )
        record = {
            "rotation": [list(row) for row in rotation_key(operation["rotation"])],
            "translation": [fraction_to_json(value) for value in shifted.t],
            "spin_o3": [list(row) for row in spin_o3_key(operation["spin_o3"])],
        }
        signature = (rotation_key(record["rotation"]), translation_key(record["translation"]))
        grouped.setdefault(signature, []).append(record)

    spatial_signatures = sorted(
        grouped,
        key=lambda signature: SWR.op_key(SWR.Op(W=signature[0], t=signature[1])),
    )
    operations: list[dict[str, Any]] = []
    for signature in spatial_signatures:
        operations.extend(sorted(grouped[signature], key=lambda operation: spin_o3_key(operation["spin_o3"])))
    require(len(operations) == len(primitive_ops), "operation reconstruction changed the operation count")
    return operations


def normalized_position(position: dict[str, Any]) -> dict[str, Any]:
    return {
        "letter": str(position["letter"]),
        "multiplicity": int(position["multiplicity"]),
        "dimension": int(position["dimension"]),
        "representative_coordinate": str(position["representative_coordinate"]),
        "x0": [str(Fraction(str(value))) for value in position["x0"]],
        "basis_vecs": [
            [str(Fraction(str(value))) for value in row]
            for row in position["basis_vecs"]
        ],
        "site_symmetry": str(position.get("site_symmetry", "")),
        "site_symmetry_custom": str(position.get("site_symmetry_custom", "")),
        "stabilizer_order": int(position["stabilizer_order"]),
        "stabilizer_operation_indices": sorted(
            int(value) for value in position["stabilizer_operation_indices"]
        ),
    }
