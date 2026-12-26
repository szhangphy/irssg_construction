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

from msg_ops_source import fraction_from_legacy_float, mod_one_fraction

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "msg_type1_type2_spglib.pkl"
IDENTITY_INT = np.eye(3, dtype=int)
HEXAGONAL_BASIS = np.array(
    [
        [1.0, -0.5, 0.0],
        [0.0, np.sqrt(3.0) / 2.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=float,
)
NEG_IDENTITY_FLOAT = -np.eye(3, dtype=float)


def _rotation_key(rotation: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    arr = np.asarray(rotation, dtype=int)
    return tuple(tuple(int(value) for value in row) for row in arr.tolist())


def _clean_float_matrix(matrix: np.ndarray, *, tol: float = 1e-12) -> np.ndarray:
    out = np.asarray(matrix, dtype=float).copy()
    out[np.abs(out) < tol] = 0.0
    return out


def _translation_to_fraction_vector(translation: np.ndarray) -> tuple[Fraction, Fraction, Fraction]:
    array = np.asarray(translation, dtype=float).reshape(3)
    return tuple(mod_one_fraction(fraction_from_legacy_float(float(value))) for value in array.tolist())


def _translation_vector_to_float(translation: tuple[Fraction, Fraction, Fraction]) -> list[float]:
    return [float(value) for value in translation]


def _apply_rotation_to_translation(
    rotation: np.ndarray,
    translation: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    rot = np.asarray(rotation, dtype=int)
    return tuple(
        sum(Fraction(int(rot[row, col]), 1) * translation[col] for col in range(3))
        for row in range(3)
    )


def _standard_basis_from_sgnum(sgnum: int) -> np.ndarray:
    if 143 <= int(sgnum) <= 194:
        return HEXAGONAL_BASIS.copy()
    return np.eye(3, dtype=float)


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
    return q_rot, q_tau


def _spin_rotations_from_qrot(q_rot: list[np.ndarray], basis: np.ndarray) -> list[np.ndarray]:
    basis_inv = np.linalg.inv(basis)
    spins: list[np.ndarray] = []
    for rotation in q_rot:
        cart = basis @ np.asarray(rotation, dtype=float) @ basis_inv
        cart = _clean_float_matrix(cart)
        det_sign = int(round(np.linalg.det(cart)))
        if det_sign not in (-1, 1):
            raise ValueError(f"unexpected spatial determinant {np.linalg.det(cart)} for rotation\n{rotation}")
        spin = det_sign * cart
        spins.append(_clean_float_matrix(spin))
    return spins


def _antiunitary_coset_from_seed(
    unitary_q_rot: list[np.ndarray],
    unitary_q_tau: list[tuple[Fraction, Fraction, Fraction]],
    unitary_spins: list[np.ndarray],
    anti_rot_seed: np.ndarray,
    anti_tau_seed: tuple[Fraction, Fraction, Fraction],
    anti_spin_seed: np.ndarray,
) -> tuple[list[np.ndarray], list[tuple[Fraction, Fraction, Fraction]], list[np.ndarray]]:
    anti_q_rot: list[np.ndarray] = []
    anti_q_tau: list[tuple[Fraction, Fraction, Fraction]] = []
    anti_spins: list[np.ndarray] = []
    anti_rot_seed = np.asarray(anti_rot_seed, dtype=float)
    anti_spin_seed = np.asarray(anti_spin_seed, dtype=float)
    for unitary_rot, unitary_tau, unitary_spin in zip(unitary_q_rot, unitary_q_tau, unitary_spins):
        anti_q_rot.append(_clean_float_matrix(anti_rot_seed @ np.asarray(unitary_rot, dtype=float)))
        anti_q_tau.append(
            tuple(
                mod_one_fraction(value + anti_tau_seed[idx])
                for idx, value in enumerate(
                    _apply_rotation_to_translation(anti_rot_seed, unitary_tau)
                )
            )
        )
        anti_spins.append(_clean_float_matrix(anti_spin_seed @ np.asarray(unitary_spin, dtype=float)))
    return anti_q_rot, anti_q_tau, anti_spins


def _build_type_i_unitary_data(
    type1_info: dict,
) -> tuple[list[np.ndarray], list[tuple[Fraction, Fraction, Fraction]], np.ndarray, list[np.ndarray]]:
    payload = spglib.get_magnetic_symmetry_from_database(int(type1_info["uni_number"]))
    if payload is None:
        raise ValueError(f"spglib returned no symmetry payload for UNI {type1_info['uni_number']}")
    q_rot, q_tau = _unitary_representatives_first_occurrence(
        np.asarray(payload["rotations"], dtype=int),
        np.asarray(payload["translations"], dtype=float),
        np.asarray(payload["time_reversals"], dtype=int),
    )
    if not q_rot:
        raise ValueError(f"no unitary representatives for UNI {type1_info['uni_number']}")
    basis = _standard_basis_from_sgnum(int(type1_info["number"]))
    unitary_spins = _spin_rotations_from_qrot(q_rot, basis)
    return q_rot, q_tau, basis, unitary_spins


def _entry_from_spglib_type(type_info: dict, type1_unitary_data: tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[np.ndarray]]) -> dict:
    q_rot, q_tau, basis, unitary_spins = type1_unitary_data
    q_rot_arrays = [np.asarray(rotation, dtype=float) for rotation in q_rot]
    q_tau_arrays = [_translation_vector_to_float(translation) for translation in q_tau]
    ur_layers = [np.asarray(unitary_spins, dtype=float)]

    if int(type_info["type"]) == 2:
        anti_q_rot, anti_q_tau, anti_spins = _antiunitary_coset_from_seed(
            q_rot,
            q_tau,
            unitary_spins,
            np.eye(3, dtype=float),
            (Fraction(0, 1), Fraction(0, 1), Fraction(0, 1)),
            NEG_IDENTITY_FLOAT,
        )
        q_rot_arrays.extend(anti_q_rot)
        q_tau_arrays.extend(_translation_vector_to_float(translation) for translation in anti_q_tau)
        ur_layers = [np.concatenate([layer, np.asarray(anti_spins, dtype=float)], axis=0) for layer in ur_layers]

    entry = {
        "BNS": str(type_info["bns_number"]),
        "Gid": int(type_info["number"]),
        "HRotC": np.array([IDENTITY_INT], dtype=float),
        "HTauC": np.zeros((1, 3), dtype=float),
        "OG": str(type_info["og_number"]),
        "QRotC": np.asarray(q_rot_arrays, dtype=float),
        "QTauC": q_tau_arrays,
        "URot": np.asarray(ur_layers, dtype=float),
        "basis": np.asarray(basis, dtype=float),
        "ssgNum": f"{type_info['og_number']}.1000",
        "superCell": np.asarray(IDENTITY_INT, dtype=float),
        "uni_number": int(type_info["uni_number"]),
    }
    _validate_entry(entry, expected_type=int(type_info["type"]))
    return entry


def _validate_entry(entry: dict, *, expected_type: int) -> None:
    q_rot = np.asarray(entry["QRotC"], dtype=float)
    q_tau = np.asarray(entry["QTauC"], dtype=float)
    u_rot = np.asarray(entry["URot"], dtype=float)
    basis = np.asarray(entry["basis"], dtype=float)
    if q_rot.ndim != 3 or q_rot.shape[1:] != (3, 3):
        raise ValueError(f"invalid QRotC shape for {entry['ssgNum']}: {q_rot.shape}")
    if q_tau.shape != (len(q_rot), 3):
        raise ValueError(f"invalid QTauC shape for {entry['ssgNum']}: {q_tau.shape}")
    if u_rot.ndim != 4 or u_rot.shape[0] < 1 or u_rot.shape[2:] != (3, 3):
        raise ValueError(f"invalid URot shape for {entry['ssgNum']}: {u_rot.shape}")
    if u_rot.shape[1] != len(q_rot):
        raise ValueError(f"URot/QRotC length mismatch for {entry['ssgNum']}")
    if basis.shape != (3, 3):
        raise ValueError(f"invalid basis shape for {entry['ssgNum']}: {basis.shape}")

    det_signs = [int(round(np.linalg.det(spin))) for spin in u_rot[-1]]
    if expected_type == 1:
        for det_sign in det_signs:
            if det_sign != 1:
                raise ValueError(f"unitary spin O(3) determinant is not +1 in {entry['ssgNum']}")
        return

    if len(q_rot) % 2 != 0:
        raise ValueError(f"expected even QRotC length for magnetic group {entry['ssgNum']}")
    unitary_count = len(q_rot) // 2
    anti_count = len(q_rot) - unitary_count
    if anti_count != unitary_count:
        raise ValueError(f"unitary/antiunitary count mismatch in {entry['ssgNum']}")
    for det_sign in det_signs[:unitary_count]:
        if det_sign != 1:
            raise ValueError(f"unitary spin O(3) determinant is not +1 in {entry['ssgNum']}")
    for det_sign in det_signs[unitary_count:]:
        if det_sign != -1:
            raise ValueError(f"antiunitary spin O(3) determinant is not -1 in {entry['ssgNum']}")

    if expected_type == 2:
        if not np.allclose(q_rot[:unitary_count], q_rot[unitary_count:]):
            raise ValueError(f"type-II antiunitary rotations do not match unitary rotations in {entry['ssgNum']}")
        if not np.allclose(np.mod(q_tau[:unitary_count], 1.0), np.mod(q_tau[unitary_count:], 1.0)):
            raise ValueError(f"type-II antiunitary translations do not match unitary translations in {entry['ssgNum']}")
        if not np.allclose(u_rot[-1][unitary_count:], -u_rot[-1][:unitary_count]):
            raise ValueError(f"type-II antiunitary spin rows are not -unitary spin rows in {entry['ssgNum']}")


def _collect_type_info() -> list[dict]:
    infos: list[dict] = []
    for uni_number in range(1, 1652):
        info = spglib.get_magnetic_spacegroup_type(uni_number)
        if info is None:
            continue
        if int(info["type"]) not in (1, 2):
            continue
        infos.append(dict(info))
    infos.sort(key=lambda info: (int(info["number"]), int(info["type"]), int(info["uni_number"])))
    if len(infos) != 460:
        raise ValueError(f"expected 460 type-I/type-II entries from spglib, got {len(infos)}")
    return infos


def generate_entries() -> list[dict]:
    type_infos = _collect_type_info()
    type1_data_by_sg: dict[int, tuple[list[np.ndarray], list[np.ndarray], np.ndarray, list[np.ndarray]]] = {}
    entries: list[dict] = []
    for info in type_infos:
        sgnum = int(info["number"])
        if sgnum not in type1_data_by_sg:
            if int(info["type"]) != 1:
                raise ValueError(f"encountered type-{info['type']} before type-I data for SG {sgnum}")
            type1_data_by_sg[sgnum] = _build_type_i_unitary_data(info)
        entries.append(_entry_from_spglib_type(info, type1_data_by_sg[sgnum]))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a new msg.pkl-style database from spglib with both type-I and type-II "
            "magnetic space groups. The original msg.pkl is left untouched."
        )
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    entries = generate_entries()
    args.output.write_bytes(pickle.dumps(entries, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"wrote {len(entries)} entries to {args.output}")


if __name__ == "__main__":
    main()
