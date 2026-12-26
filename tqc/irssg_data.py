"""IRSSG operation-table readers shared by TQC steps."""
from __future__ import annotations

import struct
from functools import lru_cache
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def _crystallographic_fraction_from_float(
    value: float,
    *,
    max_denominator: int = 72,
    tolerance: float = 1e-5,
) -> Fraction:
    if abs(value) < tolerance:
        return Fraction(0, 1)
    candidate = Fraction(float(value)).limit_denominator(max_denominator)
    if abs(float(candidate) - float(value)) <= tolerance:
        return candidate
    return Fraction(float(value)).limit_denominator(1_000_000)


def clean_translation_array(translations: np.ndarray) -> np.ndarray:
    rows: list[list[float]] = []
    for row in np.asarray(translations, dtype=float):
        rows.append([float(_crystallographic_fraction_from_float(float(value))) for value in row])
    return np.asarray(rows, dtype=float)


def _fortran_record(handle) -> bytes:
    marker = handle.read(4)
    if len(marker) != 4:
        raise EOFError("unexpected end of Fortran unformatted file")
    (size,) = struct.unpack("<i", marker)
    if size < 0:
        raise ValueError(f"invalid Fortran record size {size}")
    payload = handle.read(size)
    trailer = handle.read(4)
    if len(payload) != size or len(trailer) != 4:
        raise EOFError("truncated Fortran unformatted record")
    (end_size,) = struct.unpack("<i", trailer)
    if end_size != size:
        raise ValueError(f"Fortran record marker mismatch: {size} != {end_size}")
    return payload


def _fortran_matrix(values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape((3, 3), order="F")


def _bilbao_centering_matrix(symbol: str, sgnum: int) -> np.ndarray:
    inv3 = 1.0 / 3.0
    dinv3 = 2.0 / 3.0
    matrices = {
        "P": _fortran_matrix([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        "C": _fortran_matrix([0.5, -0.5, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 1.0]),
        "B": _fortran_matrix([0.5, 0.5, 0.0, -0.5, 0.5, 0.0, 0.0, 0.0, 1.0]),
        "A": _fortran_matrix([1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5]),
        "R": _fortran_matrix([dinv3, inv3, inv3, -inv3, inv3, inv3, -inv3, -dinv3, inv3]),
        "F": _fortran_matrix([0.0, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0]),
        "I": _fortran_matrix([-0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, -0.5]),
    }
    if symbol.startswith("C") and int(sgnum) == 68:
        return _fortran_matrix([0.5, 0.5, 0.0, -0.5, 0.5, 0.0, 0.0, 0.0, 1.0])
    key = symbol[:1]
    if key not in matrices:
        raise ValueError(f"unsupported Bilbao space-group symbol {symbol!r}")
    return matrices[key]


def _default_klg_dirs() -> list[Path]:
    here = Path(__file__).resolve()
    return [
        here.parent.parent / "lib" / "kLittleGroups",
        here.parent.parent / "irssg" / "data" / "kLittleGroups",
        here.parent.parent / "data" / "kLittleGroups",
        Path.cwd() / "lib" / "kLittleGroups",
    ]


def _resolve_klg_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        path = Path(data_dir).expanduser().resolve()
        if path.exists():
            return path
    for path in _default_klg_dirs():
        try:
            if path.exists():
                return path.resolve()
        except OSError:
            continue
    raise FileNotFoundError("could not locate IRSSG kLittleGroups data directory")


def _skip_bilbao_character_payload(handle, num_doub_sym: int) -> None:
    for _ in range(int(num_doub_sym)):
        membership_record = _fortran_record(handle)
        values = np.frombuffer(membership_record, dtype="<i4")
        belongs_to_little_group = int(values[-1]) if values.size else 0
        if belongs_to_little_group == 1:
            kind_record = _fortran_record(handle)
            kind_values = np.frombuffer(kind_record, dtype="<i4")
            trace_kind = int(kind_values[-1]) if kind_values.size else 0
            if trace_kind in {1, 2}:
                _fortran_record(handle)
            else:
                raise ValueError(f"unsupported Bilbao trace kind {trace_kind}")
        elif belongs_to_little_group != 0:
            raise ValueError(f"invalid Bilbao little-group membership flag {belongs_to_little_group}")


@lru_cache(maxsize=256)
def _read_bilbao_k_table_cached(sgnum: int, data_dir_string: str) -> dict[str, Any]:
    path = Path(data_dir_string) / f"kLG_{int(sgnum)}.data"
    with path.open("rb") as handle:
        header = _fortran_record(handle)
        if len(header) < 14:
            raise ValueError(f"invalid Bilbao kLittleGroups header in {path}")
        num_doub_sym = int(np.frombuffer(header[:4], dtype="<i4")[0])
        symbol = header[4:14].decode("ascii", errors="replace").strip()
        kc2p = _bilbao_centering_matrix(symbol, int(sgnum))
        p2c = np.linalg.inv(kc2p)

        invrotations: list[np.ndarray] = []
        for _ in range(num_doub_sym):
            record = _fortran_record(handle)
            raw_rot = np.frombuffer(record[:36], dtype="<i4").reshape((3, 3), order="F")
            primitive_rot = np.rint(p2c @ raw_rot.T @ kc2p).astype(int)
            invrotations.append(np.rint(np.linalg.inv(primitive_rot)).astype(int))

        counts = np.frombuffer(_fortran_record(handle), dtype="<i4")
        if counts.size < 2:
            raise ValueError(f"invalid Bilbao k-type count record in {path}")
        total_irrep_records = int(counts[1])

        samples: list[dict[str, Any]] = []
        previous_name: str | None = None
        for _ in range(total_irrep_records):
            line = _fortran_record(handle).decode("ascii", errors="replace")
            parts = line.split()
            if len(parts) >= 8:
                name = parts[7]
                if name != previous_name:
                    samples.append(
                        {
                            "coordinate": np.asarray([float(parts[0]), float(parts[1]), float(parts[2])], dtype=float),
                            "name": name,
                        }
                    )
                    previous_name = name
            _skip_bilbao_character_payload(handle, num_doub_sym)

    return {
        "sgnum": int(sgnum),
        "symbol": symbol,
        "num_doub_sym": int(num_doub_sym),
        "kc2p": kc2p,
        "p2c": p2c,
        "invrotations": np.asarray(invrotations, dtype=int),
        "samples": samples,
    }


def read_bilbao_k_table(sgnum: int, data_dir: Path | None = None) -> dict[str, Any]:
    root = _resolve_klg_dir(data_dir)
    return _read_bilbao_k_table_cached(int(sgnum), str(root))


def _fortran_k_component(value: float) -> str:
    specials = (
        (0.123, "  u  "),
        (0.313, "  v  "),
        (0.427, "  w  "),
        (0.877, " 1-u "),
        (-0.246, "-2u  "),
        (-0.123, " -u  "),
        (1.123, " 1+u "),
        (0.687, " 1-v "),
    )
    for target, text in specials:
        if abs(float(value) - target) < 1.0e-7:
            return text
    return f"{float(value):5.2f}"[-5:]


def _fortran_k_string(coordinate: np.ndarray) -> str:
    return "".join(_fortran_k_component(float(value)) for value in coordinate)


def _float_from_k_component(text: str) -> float:
    value = float(text.strip())
    if abs(value - 0.33) < 1.0e-5:
        return 1.0 / 3.0
    return value


def _candidate_reference_point(ckpoint: str, k_input_conv: np.ndarray) -> tuple[np.ndarray, int]:
    parts = [ckpoint[0:5], ckpoint[5:10], ckpoint[10:15]]
    ref = np.full(3, 9999.0, dtype=float)
    uvw_tmp = np.zeros(3, dtype=float)
    is_variable = [False, False, False]

    if parts[0] == "  u  ":
        is_variable[0] = True
        uvw_tmp[0] = k_input_conv[0]
        ref[0] = k_input_conv[0]
        if parts[1] == "  u  ":
            ref[1] = ref[0]
        if parts[1] == " 1-u ":
            ref[1] = 1.0 - ref[0]
        if parts[1] == "-2u  ":
            ref[1] = -2.0 * ref[0]
        if parts[1] == " -u  ":
            ref[1] = -ref[0]
        if parts[1] == " 1+u ":
            ref[1] = 1.0 + ref[0]
        if parts[2] == "  u  ":
            ref[2] = ref[0]
        if parts[2] == " 1-u ":
            ref[2] = 1.0 - ref[0]
        if parts[2] == "-2u  ":
            ref[2] = -2.0 * ref[0]
        if parts[2] == " -u  ":
            ref[2] = -ref[0]
        if parts[2] == " 1+u ":
            ref[2] = 1.0 + ref[0]
    if parts[1] == "  v  ":
        is_variable[1] = True
        uvw_tmp[1] = k_input_conv[1]
        ref[1] = k_input_conv[1]
        if parts[0] == " 1-v ":
            ref[0] = 1.0 - ref[1]
        if parts[2] == " 1-v ":
            ref[2] = 1.0 - ref[1]
        if parts[2] == "  v  ":
            ref[2] = ref[1]
    if parts[2] == "  w  ":
        is_variable[2] = True
        uvw_tmp[2] = k_input_conv[2]
        ref[2] = k_input_conv[2]

    if parts[0] != "  u  " and parts[1] == "  u  ":
        is_variable[0] = True
        uvw_tmp[0] = k_input_conv[1]
        ref[1] = k_input_conv[1]
    if parts[0] == " 1+u " and parts[1] == " 1-u ":
        is_variable[0] = True
        uvw_tmp[0] = k_input_conv[0] - 1.0
        ref[0] = k_input_conv[0]
        ref[1] = 2.0 - ref[0]

    for idx, part in enumerate(parts):
        if abs(ref[idx] - 9999.0) < 1.0e-5:
            ref[idx] = _float_from_k_component(part)
    variable_count = sum(1 for token in ("  u  ", "  v  ", "  w  ") if token in ckpoint)
    return ref, variable_count


def _fractional_distance_mod_one(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sum(np.abs((left - np.floor(left)) - (right - np.floor(right)))))


def _bilbao_getkid2(table: dict[str, Any], k_input: np.ndarray) -> tuple[int | None, int]:
    k_input = np.asarray(k_input, dtype=float)
    k_input_conv = k_input @ np.asarray(table["p2c"], dtype=float)
    best_index: int | None = None
    best_variable_count = 9999
    for idx, sample in enumerate(table["samples"]):
        ckpoint = _fortran_k_string(np.asarray(sample["coordinate"], dtype=float))
        ref_conv, variable_count = _candidate_reference_point(ckpoint, k_input_conv)
        ref_primitive = ref_conv @ np.asarray(table["kc2p"], dtype=float)
        if _fractional_distance_mod_one(ref_primitive, k_input) < 1.0e-5 and variable_count < best_variable_count:
            best_index = idx
            best_variable_count = variable_count
    return best_index, best_variable_count


def fortran_k_name(sgnum: int, kpoint: Any, data_dir: Path | None = None) -> str | None:
    """Return the same Bilbao k-name that IRSSG's Fortran get_k_name uses."""
    try:
        table = read_bilbao_k_table(int(sgnum), data_dir=data_dir)
    except Exception:
        return None

    k_input = np.asarray(kpoint, dtype=float)
    half_sym = int(table["num_doub_sym"]) // 2
    matches: list[tuple[int, int | None, int]] = []
    for rot_idx in range(half_sym + 1):
        if rot_idx < half_sym:
            trial = k_input @ np.asarray(table["invrotations"][rot_idx], dtype=float)
        else:
            trial = -k_input
        sample_idx, variable_count = _bilbao_getkid2(table, trial)
        matches.append((variable_count, sample_idx, rot_idx))
        if sample_idx is not None and variable_count == 0:
            return str(table["samples"][sample_idx]["name"]).strip()

    finite = [item for item in matches[:half_sym] if item[1] is not None and item[0] < 9999]
    if not finite:
        finite = [item for item in matches if item[1] is not None and item[0] < 9999]
    if not finite:
        return None
    variable_count, sample_idx, _rot_idx = min(finite, key=lambda item: (item[0], item[2]))
    if sample_idx is None:
        return None
    return str(table["samples"][sample_idx]["name"]).strip()


def _wrap_irssg_tau(translations: np.ndarray) -> np.ndarray:
    wrapped = np.mod(np.asarray(translations, dtype=float) + 0.5, 1.0) - 0.5
    wrapped[np.abs(wrapped) < 1e-12] = 0.0
    return wrapped


def _clean_spin_array(spins: np.ndarray) -> np.ndarray:
    array = np.asarray(spins, dtype=float).copy()
    array[np.abs(array) < 1e-12] = 0.0
    return array


def _read_int32(handle) -> int:
    data = np.fromfile(handle, dtype=np.int32, count=1)
    if data.size != 1:
        raise EOFError("unexpected end of IRSSG data file while reading int32")
    return int(data[0])


def _read_array(handle, dtype: Any, count: int, shape: tuple[int, ...]) -> np.ndarray:
    data = np.fromfile(handle, dtype=dtype, count=count)
    if data.size != count:
        raise EOFError(f"unexpected end of IRSSG data file while reading {count} values")
    return data.reshape(shape)


def read_irssg_data_operations(data_path: Path) -> dict[str, Any]:
    """Read ssg.data/msg.data exactly as IRSSG expands spin-only operations."""
    with data_path.open("rb") as handle:
        tag = handle.read(4)
        if len(tag) != 4:
            raise EOFError(f"{data_path} is too short")
        file_tag = tag.decode("ascii", errors="replace")
        if file_tag not in {"SSG ", "MSG "}:
            raise ValueError(f"unsupported IRSSG data tag {file_tag!r} in {data_path}")
        spg = _read_int32(handle)
        label_len = _read_int32(handle)
        label = handle.read(label_len).decode("utf-8", errors="replace")

        num_spin_only = _read_int32(handle)
        spin_only_rot = _read_array(handle, np.float64, num_spin_only * 9, (num_spin_only, 3, 3))
        spin_only_su2 = _read_array(handle, np.complex128, num_spin_only * 4, (num_spin_only, 2, 2))
        spin_only_time = _read_array(handle, np.int32, num_spin_only, (num_spin_only,))

        nsym_raw = _read_int32(handle)
        spin_rot_raw = _read_array(handle, np.float64, nsym_raw * 9, (nsym_raw, 3, 3))
        spin_su2_raw = _read_array(handle, np.complex128, nsym_raw * 4, (nsym_raw, 2, 2))
        time_raw = _read_array(handle, np.int32, nsym_raw, (nsym_raw,))
        rot_raw = _read_array(handle, np.int32, nsym_raw * 9, (nsym_raw, 3, 3))
        tau_raw = _read_array(handle, np.float64, nsym_raw * 3, (nsym_raw, 3))

    rotations: list[np.ndarray] = []
    translations: list[np.ndarray] = []
    spin_o3: list[np.ndarray] = []
    su2: list[np.ndarray] = []
    time_reversal: list[int] = []
    source_raw_indices: list[int] = []
    spin_only_indices: list[int] = []
    for raw_idx in range(nsym_raw):
        for spin_idx in range(num_spin_only):
            rotations.append(np.rint(rot_raw[raw_idx]).astype(int))
            translations.append(np.asarray(tau_raw[raw_idx], dtype=float))
            spin_o3.append(np.asarray(spin_only_rot[spin_idx] @ spin_rot_raw[raw_idx], dtype=float))
            su2.append(np.asarray(spin_only_su2[spin_idx] @ spin_su2_raw[raw_idx], dtype=complex))
            time_reversal.append(int(spin_only_time[spin_idx]) * int(time_raw[raw_idx]))
            source_raw_indices.append(raw_idx + 1)
            spin_only_indices.append(spin_idx + 1)

    translation_array = clean_translation_array(_wrap_irssg_tau(np.asarray(translations, dtype=float)))
    source = str(data_path.resolve())
    return {
        "source": source,
        "data_file": source,
        "file_tag": file_tag.strip(),
        "spg": int(spg),
        "label": label,
        "num_spin_only_operator": int(num_spin_only),
        "raw_operation_count": int(nsym_raw),
        "operation_count": len(rotations),
        "operation_indices": list(range(1, len(rotations) + 1)),
        "source_raw_indices": source_raw_indices,
        "spin_only_indices": spin_only_indices,
        "rotations": np.asarray(rotations, dtype=int),
        "translations": translation_array,
        "spin_o3": _clean_spin_array(np.asarray(spin_o3, dtype=float)),
        "su2": np.asarray(su2, dtype=complex),
        "time_reversal": np.asarray(time_reversal, dtype=int),
    }


def _operation_records(table: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx in range(int(table["operation_count"])):
        records.append(
            {
                "index": int(table["operation_indices"][idx]),
                "source_raw_index": int(table["source_raw_indices"][idx]),
                "spin_only_index": int(table["spin_only_indices"][idx]),
                "rotation": np.rint(table["rotations"][idx]).astype(int),
                "translation": np.asarray(table["translations"][idx], dtype=float),
                "spin_o3": np.asarray(table["spin_o3"][idx], dtype=float),
                "su2": np.asarray(table["su2"][idx], dtype=complex),
                "time_reversal": int(table["time_reversal"][idx]),
            }
        )
    return records


def read_expanded_irssg_operations(data_path: Path) -> dict[str, Any]:
    table = read_irssg_data_operations(data_path)
    return {
        "data_file": table["data_file"],
        "file_tag": table["file_tag"],
        "spg": table["spg"],
        "label": table["label"],
        "num_spin_only_operator": table["num_spin_only_operator"],
        "raw_operation_count": table["raw_operation_count"],
        "operation_count": table["operation_count"],
        "operations": _operation_records(table),
    }
