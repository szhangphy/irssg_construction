#!/usr/bin/env python3
"""Primitive-basis real-space Wyckoff data for EBR induction."""
from __future__ import annotations

import argparse
import copy
import contextlib
import io
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import swyckoff_r as SWR
from msg_ops_source import build_msg_primitive_ops_from_entry, entry_ssgnum, fraction_to_json, load_msg_entry_for_label, rotation_key, sgnum_from_msg_entry, spin_o3_key, spin_time_reversal_sign, translation_key


HERE = Path(__file__).resolve().parent
DEFAULT_MSG_PKL = HERE / "msg.pkl"


def _load_msg_entry_by_label(ssg_label: str, msg_pkl: Path) -> dict[str, Any]:
    return load_msg_entry_for_label(ssg_label, msg_pkl=msg_pkl)


def _fraction_list(values: list[Fraction]) -> list[str]:
    return [fraction_to_json(Fraction(value)) for value in values]


def _fraction_matrix(rows: list[list[Fraction]]) -> list[list[str]]:
    return [_fraction_list(row) for row in rows]


def _integer_difference(
    left: list[Fraction],
    right: list[Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    diff = tuple(Fraction(left[idx]) - Fraction(right[idx]) for idx in range(3))
    if not all(value.denominator == 1 for value in diff):
        raise ValueError(f"expected an integral stabilizer shift, got {diff}")
    return diff


def _exact_stabilizer_op_for_subspace(
    op: SWR.Op,
    x0: list[Fraction],
) -> SWR.Op:
    shift = _integer_difference(op.apply(x0), x0)
    return SWR.Op(
        W=op.W,
        t=tuple(Fraction(op.t[idx]) - shift[idx] for idx in range(3)),
    )


def _build_real_space_ops(data: dict[str, Any], centering_vectors, used_shift):
    base_ops = [SWR.op_from_json(op) for op in data["operations"]]
    ops = SWR.expand_with_centering(base_ops, centering_vectors)
    if used_shift != (Fraction(0), Fraction(0), Fraction(0)):
        ops = [SWR.shift_op(op, used_shift) for op in ops]
    return sorted(SWR.dedup_ops(ops), key=SWR.op_key)


def _shift_full_op(
    full_op: dict[str, Any],
    shift: tuple[Fraction, Fraction, Fraction],
) -> dict[str, Any]:
    shifted = SWR.shift_op(
        SWR.Op(
            W=rotation_key(full_op["rotation"]),
            t=translation_key(full_op["translation"]),
        ),
        shift,
    )
    out = copy.deepcopy(full_op)
    out["translation"] = [fraction_to_json(value) for value in shifted.t]
    return out


def _spatial_signature(op: SWR.Op) -> tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]]:
    return (
        rotation_key([[int(value) for value in row] for row in op.W]),
        translation_key(list(op.t)),
    )


def _swyckoff_spatial_label(msg_entry: dict[str, Any]) -> str:
    bns = str(msg_entry.get("BNS", "")).strip()
    if bns:
        return f"{bns}.1000"
    return entry_ssgnum(msg_entry)


def _real_space_data_from_primitive_full_ops(
    primitive_full_ops: list[dict[str, Any]],
    *,
    number_label: str,
) -> dict[str, Any]:
    sgnum = int(str(number_label).split(".", 1)[0])
    return {
        "centering_symbol": "P",
        "number": number_label,
        "display_name": f"SSG {number_label}",
        "crystal_system": SWR.crystal_system_from_sgnum(sgnum),
        "operations": [
            {
                "matrix": copy.deepcopy(op["rotation"]),
                "translation": [fraction_to_json(value) for value in translation_key(op["translation"])],
            }
            for op in primitive_full_ops
        ],
        "time_revs": [spin_time_reversal_sign(op["spin_o3"]) < 0 for op in primitive_full_ops],
        "spin_matrices": [copy.deepcopy(op["spin_o3"]) for op in primitive_full_ops],
        "source_centering_symbol": "P",
    }


def _spatially_unique_full_ops(primitive_full_ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique_ops: list[dict[str, Any]] = []
    seen: set[tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]]] = set()
    for op in primitive_full_ops:
        signature = (rotation_key(op["rotation"]), translation_key(op["translation"]))
        if signature in seen:
            continue
        seen.add(signature)
        unique_ops.append(op)
    return unique_ops


def build_real_space_wyckoff_payload(
    *,
    msg_pkl: Path = DEFAULT_MSG_PKL,
    msg_label: str | int | None = None,
) -> dict[str, Any]:
    if msg_label is None:
        raise ValueError("build_real_space_wyckoff_payload requires an explicit complete ssgNum msg_label")
    msg_entry = load_msg_entry_for_label(msg_label, msg_pkl=msg_pkl)
    sgnum = sgnum_from_msg_entry(msg_entry)
    msg_ssg_label = entry_ssgnum(msg_entry)
    ssg_label = _swyckoff_spatial_label(msg_entry)
    primitive_full_ops = build_msg_primitive_ops_from_entry(msg_entry, sgnum=int(sgnum))
    spatial_unique_ops = _spatially_unique_full_ops(primitive_full_ops)
    data = _real_space_data_from_primitive_full_ops(spatial_unique_ops, number_label=ssg_label)
    with contextlib.redirect_stderr(io.StringIO()):
        wyckoff, centering_vectors, used_shift = SWR.select_best_origin(
            data,
            origin_candidates=[(Fraction(0), Fraction(0), Fraction(0))],
            reciprocal=False,
            fast=True,
        )
    shifted_full_ops = [_shift_full_op(op, used_shift) for op in primitive_full_ops]
    shifted_data = _real_space_data_from_primitive_full_ops(shifted_full_ops, number_label=ssg_label)
    ops = _build_real_space_ops(shifted_data, centering_vectors, (Fraction(0), Fraction(0), Fraction(0)))
    primitive_full_ops_by_spatial: dict[
        tuple[tuple[tuple[int, ...], ...], tuple[Fraction, ...]],
        list[dict[str, Any]],
    ] = {}
    for op in shifted_full_ops:
        signature = (rotation_key(op["rotation"]), translation_key(op["translation"]))
        primitive_full_ops_by_spatial.setdefault(signature, []).append(copy.deepcopy(op))
    for full_ops in primitive_full_ops_by_spatial.values():
        full_ops.sort(key=lambda op: spin_o3_key(op["spin_o3"]))
    full_real_space_ops: list[dict[str, Any]] = []
    full_real_space_op_index: dict[tuple[Any, ...], int] = {}
    for op in ops:
        signature = _spatial_signature(op)
        if signature not in primitive_full_ops_by_spatial:
            raise ValueError(f"missing primitive full-operation branches for real-space op {signature}")
        for full_op in primitive_full_ops_by_spatial[signature]:
            full_signature = (
                rotation_key(full_op["rotation"]),
                translation_key(full_op["translation"]),
                spin_o3_key(full_op["spin_o3"]),
            )
            full_real_space_op_index[full_signature] = len(full_real_space_ops)
            full_real_space_ops.append(copy.deepcopy(full_op))
    positions: list[dict[str, Any]] = []
    for entry in wyckoff:
        x0 = [Fraction(value) for value in entry["x0"]]
        basis = [[Fraction(value) for value in row] for row in entry["basis_vecs"]]
        stabilizer_indices = SWR.stabilizer_indices_for_subspace(x0, basis, ops)
        stabilizer_ops = [
            _exact_stabilizer_op_for_subspace(ops[idx], x0)
            for idx in stabilizer_indices
        ]
        stabilizer_full_ops: list[dict[str, Any]] = []
        for op in stabilizer_ops:
            signature = _spatial_signature(op)
            if signature not in primitive_full_ops_by_spatial:
                raise ValueError(f"missing primitive full-operation branches for stabilizer op {signature}")
            stabilizer_full_ops.extend(copy.deepcopy(full_op) for full_op in primitive_full_ops_by_spatial[signature])
        positions.append(
            {
                "letter": str(entry["letter"]),
                "multiplicity": int(entry["mult"]),
                "dimension": int(entry["dim"]),
                "representative_coordinate": str(entry["representative_coordinate"]),
                "x0": _fraction_list(x0),
                "basis_vecs": _fraction_matrix(basis),
                "site_symmetry": str(entry.get("site_symmetry", "")),
                "site_symmetry_custom": str(entry.get("site_symmetry_custom", "")),
                "site_symmetry_ops": list(entry.get("site_symmetry_ops", [])),
                "stabilizer_order": len(stabilizer_full_ops),
                "stabilizer_operation_indices": [
                    full_real_space_op_index[
                        (
                            rotation_key(op["rotation"]),
                            translation_key(op["translation"]),
                            spin_o3_key(op["spin_o3"]),
                        )
                    ]
                    + 1
                    for op in stabilizer_full_ops
                ],
                "stabilizer_ops": stabilizer_full_ops,
                "orbit": list(entry.get("orbit", [])),
            }
        )
    return {
        "sgnum": int(sgnum),
        "ssg_label": msg_ssg_label,
        "msg_label": msg_ssg_label,
        "spatial_label": ssg_label,
        "basis": "primitive",
        "source": "swyckoff_r.py real-space Wyckoff enumeration from msg.pkl primitive operations",
        "selected_origin_shift": _fraction_list(list(used_shift)),
        "real_space_ops": full_real_space_ops,
        "wyckoff_positions": positions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate primitive-basis real-space Wyckoff JSON for EBR induction.")
    parser.add_argument("ssgnum", help="Complete spin-group ssgNum, e.g. 46.1.338.1000.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--msg-pkl", type=Path, default=DEFAULT_MSG_PKL)
    args = parser.parse_args()
    payload = build_real_space_wyckoff_payload(
        msg_pkl=args.msg_pkl,
        msg_label=args.ssgnum,
    )
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote real-space Wyckoff JSON for SG {payload['sgnum']} ({payload['ssg_label']}) with "
        f"{len(payload['wyckoff_positions'])} Wyckoff positions to {args.output}"
    )


if __name__ == "__main__":
    main()
