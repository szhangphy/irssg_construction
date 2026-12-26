#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from fractions import Fraction
from pathlib import Path

import numpy as np

try:
    import spglib
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    raise SystemExit(
        "This generator requires spglib. Install it first, for example with:\n"
        "  python3 -m pip install spglib"
    ) from exc

from generate_msg_type1_type2_from_spglib import (
    HERE,
    IDENTITY_INT,
    _antiunitary_coset_from_seed,
    _build_type_i_unitary_data,
    _clean_float_matrix,
    _entry_from_spglib_type,
    _rotation_key,
    _spin_rotations_from_qrot,
    _standard_basis_from_sgnum,
    _translation_to_fraction_vector,
    _translation_vector_to_float,
    _validate_entry,
)


DEFAULT_OUTPUT = HERE / "msg_type1_type2_type3_spglib.pkl"


def _collect_type_info() -> list[dict]:
    infos: list[dict] = []
    for uni_number in range(1, 1652):
        info = spglib.get_magnetic_spacegroup_type(uni_number)
        if info is None:
            continue
        if int(info["type"]) not in (1, 2, 3):
            continue
        infos.append(dict(info))
    infos.sort(key=lambda info: (int(info["number"]), int(info["type"]), int(info["uni_number"])))
    if len(infos) != 1134:
        raise ValueError(f"expected 1134 type-I/type-II/type-III entries from spglib, got {len(infos)}")
    return infos


def _payload_arrays(type_info: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    payload = spglib.get_magnetic_symmetry_from_database(int(type_info["uni_number"]))
    if payload is None:
        raise ValueError(f"spglib returned no symmetry payload for UNI {type_info['uni_number']}")
    rotations = np.asarray(payload["rotations"], dtype=int)
    translations = np.mod(np.asarray(payload["translations"], dtype=float), 1.0)
    time_reversals = np.asarray(payload["time_reversals"], dtype=int)
    return rotations, translations, time_reversals


def _unitary_representatives_first_occurrence(
    rotations: np.ndarray,
    translations: np.ndarray,
    time_reversals: np.ndarray,
) -> tuple[list[np.ndarray], list[tuple[Fraction, Fraction, Fraction]]]:
    seen: set[tuple[tuple[int, int, int], ...]] = set()
    q_rot: list[np.ndarray] = []
    q_tau: list[tuple[Fraction, Fraction, Fraction]] = []
    for rotation, translation, tr_flag in zip(rotations, translations, time_reversals):
        if int(tr_flag) != 0:
            continue
        rot = np.asarray(rotation, dtype=int)
        key = _rotation_key(rot)
        if key in seen:
            continue
        seen.add(key)
        q_rot.append(rot.astype(float))
        q_tau.append(_translation_to_fraction_vector(np.asarray(translation, dtype=float)))
    if not q_rot:
        raise ValueError("type-III payload has no unitary representatives")
    return q_rot, q_tau


def _first_antiunitary_representative(
    rotations: np.ndarray,
    translations: np.ndarray,
    time_reversals: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, tuple[Fraction, Fraction, Fraction], np.ndarray]:
    for rotation, translation, tr_flag in zip(rotations, translations, time_reversals):
        if int(tr_flag) != 1:
            continue
        anti_rot = np.asarray(rotation, dtype=float)
        anti_tau = _translation_to_fraction_vector(np.asarray(translation, dtype=float))
        cart = basis @ anti_rot @ np.linalg.inv(basis)
        proper = _clean_float_matrix(int(round(np.linalg.det(cart))) * cart)
        anti_spin = _clean_float_matrix(-proper)
        return anti_rot, anti_tau, anti_spin
    raise ValueError("type-III payload has no antiunitary representative")


def _entry_from_spglib_type_iii(type_info: dict) -> dict:
    rotations, translations, time_reversals = _payload_arrays(type_info)
    basis = _standard_basis_from_sgnum(int(type_info["number"]))
    q_rot, q_tau = _unitary_representatives_first_occurrence(rotations, translations, time_reversals)
    unitary_spins = _spin_rotations_from_qrot(q_rot, basis)
    anti_rot, anti_tau, anti_spin = _first_antiunitary_representative(
        rotations,
        translations,
        time_reversals,
        basis,
    )
    anti_q_rot, anti_q_tau, anti_spins = _antiunitary_coset_from_seed(
        q_rot,
        q_tau,
        unitary_spins,
        anti_rot,
        anti_tau,
        anti_spin,
    )

    entry = {
        "BNS": str(type_info["bns_number"]),
        "Gid": int(type_info["number"]),
        "HRotC": np.asarray([IDENTITY_INT], dtype=float),
        "HTauC": np.zeros((1, 3), dtype=float),
        "OG": str(type_info["og_number"]),
        "QRotC": np.asarray(q_rot + anti_q_rot, dtype=float),
        "QTauC": [_translation_vector_to_float(translation) for translation in (q_tau + anti_q_tau)],
        "URot": np.asarray([unitary_spins + anti_spins], dtype=float),
        "basis": np.asarray(basis, dtype=float),
        "ssgNum": f"{type_info['og_number']}.1000",
        "superCell": np.asarray(IDENTITY_INT, dtype=float),
        "uni_number": int(type_info["uni_number"]),
    }
    _validate_entry(entry, expected_type=3)
    return entry


def generate_entries() -> list[dict]:
    type_infos = _collect_type_info()
    type1_data_by_sg: dict[int, tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[np.ndarray]]] = {}
    entries: list[dict] = []
    for info in type_infos:
        sgnum = int(info["number"])
        msg_type = int(info["type"])
        if msg_type in (1, 2):
            if sgnum not in type1_data_by_sg:
                if msg_type != 1:
                    raise ValueError(f"encountered type-{msg_type} before type-I data for SG {sgnum}")
                type1_data_by_sg[sgnum] = _build_type_i_unitary_data(info)
            entries.append(_entry_from_spglib_type(info, type1_data_by_sg[sgnum]))
            continue
        entries.append(_entry_from_spglib_type_iii(info))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a new msg.pkl-style database from spglib with type-I, type-II, "
            "and type-III magnetic space groups. Existing files are left untouched."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    entries = generate_entries()
    args.output.write_bytes(pickle.dumps(entries, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"wrote {len(entries)} entries to {args.output}")


if __name__ == "__main__":
    main()
