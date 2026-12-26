#!/usr/bin/env python3
"""Classify spin-group topology directly from a magnetic POSCAR or mcif file."""
from __future__ import annotations

from tqc import _compat
import argparse
import contextlib
import html
import importlib
import importlib.util
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import zlib
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
SSG_OUTPUT_FILES = (
    "ssg.out",
    "ssg.err",
    "ssg.data",
    "msg.data",
    "ssgop.npy",
    "ssgop_wansym.npy",
    "POSCAR.symm",
    "POSCAR.ssg_primitive",
    "swyckoff.out",
)
REQUIRED_SSG_OUTPUT_FILES = ("ssg.out", "ssg.err", "ssg.data", "msg.data")
SPIN_OPERATION_KIND = "ssg"
MAGNETIC_OPERATION_KIND = "msg"
MATERIAL_TOPOLOGY_DATA_NAME = "tqc.data"
MATERIAL_TOPOLOGY_DATA_MAGIC = b"IRSSG_MATERIAL_TOPOLOGY_DATA_V1\0"
BAND_KPOINTS_POINTS = 20
EXACT_BAND_TRAIL_ORDER_LIMIT = 18
OPERATION_TOPOLOGY_CONFIG = {
    SPIN_OPERATION_KIND: {
        "data_file_name": "ssg.data",
        "material_label_suffix": "mat",
        "source_label": "spin",
        "operations_json_name": "irssg_operations.json",
        "material_operation_table_name": "spin_material_operation_table.pkl",
        "tqc_operations_name": "spin_material_operations.json",
        "tqc_out_dir": "tqc_spin",
        "representation_table_prefix": "spin_group",
        "required_k_name": "required_k_representations.json",
        "kpoints_prefix": "required",
        "compatibility_name": "compatibility_requirements.json",
        "compatibility_kpoints_prefix": "compatibility",
        "analysis_kpoints_prefix": "KPOINTS.ssg",
        "band_kpoints_name": "KPOINTS.ssg.band",
        "web_compatibility_name": "web_compatibility_requirements.json",
        "web_analysis_kpoints_prefix": "web_analysis",
    },
    MAGNETIC_OPERATION_KIND: {
        "data_file_name": "msg.data",
        "material_label_suffix": "msg",
        "source_label": "magnetic",
        "operations_json_name": "msg_operations.json",
        "material_operation_table_name": "magnetic_material_operation_table.pkl",
        "tqc_operations_name": "magnetic_material_operations.json",
        "tqc_out_dir": "tqc_magnetic",
        "representation_table_prefix": "magnetic_group",
        "required_k_name": "msg_required_k_representations.json",
        "kpoints_prefix": "msg_required",
        "compatibility_name": "msg_compatibility_requirements.json",
        "compatibility_kpoints_prefix": "msg_compatibility",
        "analysis_kpoints_prefix": "KPOINTS.msg",
        "band_kpoints_name": "KPOINTS.msg.band",
        "web_compatibility_name": "msg_web_compatibility_requirements.json",
        "web_analysis_kpoints_prefix": "msg_web_analysis",
    },
}


@dataclass(frozen=True)
class IrssgRun:
    input_file: str
    work_dir: str
    stdout: str
    stderr: str
    returncode: int
    ssg_number: str | None
    ssg_symbol: str | None
    atomic_space_group: str | None
    msg_number: str | None
    msg_symbol: str | None
    spin_operation_count: int | None


def _prepend_pythonpath(env: dict[str, str], path: Path) -> None:
    current = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(path) if not current else f"{path}{os.pathsep}{current}"


def _default_irssg_source(tqc_source: Path) -> Path | None:
    env_value = os.environ.get("IRSSG_SOURCE")
    if env_value:
        return Path(env_value).expanduser().resolve()
    candidate = tqc_source / "irssg_publish"
    if (candidate / "src_mom2ssg" / "MOM2SSG.py").exists():
        return candidate.resolve()
    return None


def _material_operation_label_from_irssg_label(label: str, *, suffix: str = "mat") -> str:
    base = str(label)
    if base.endswith(".P") or base.endswith(".L"):
        base = base[:-2]
    return f"{base}.{suffix}"


def _operation_config(operation_kind: str) -> dict[str, Any]:
    try:
        return OPERATION_TOPOLOGY_CONFIG[operation_kind]
    except KeyError as exc:
        raise ValueError(f"unsupported operation kind {operation_kind!r}") from exc


def _operation_source_label(operation_kind: str) -> str:
    return str(_operation_config(operation_kind)["source_label"])


def _operation_topology_paths(output_dir: Path, operation_kind: str) -> dict[str, Any]:
    config = _operation_config(operation_kind)
    return {
        "operation_kind": operation_kind,
        "data_path": Path.cwd() / str(config["data_file_name"]),
        "operations_json_path": output_dir / str(config["operations_json_name"]),
        "material_operation_table_path": output_dir / str(config["material_operation_table_name"]),
        "tqc_operations_path": output_dir / str(config["tqc_operations_name"]),
        "tqc_out_root": output_dir / str(config["tqc_out_dir"]),
        "representation_table_dir": output_dir,
        "representation_table_prefix": str(config["representation_table_prefix"]),
        "required_k_path": output_dir / str(config["required_k_name"]),
        "kpoints_prefix": str(config["kpoints_prefix"]),
        "compatibility_path": output_dir / str(config["compatibility_name"]),
        "compatibility_kpoints_prefix": str(config["compatibility_kpoints_prefix"]),
        "analysis_kpoints_prefix": str(config["analysis_kpoints_prefix"]),
        "band_kpoints_name": str(config["band_kpoints_name"]),
        "web_compatibility_path": output_dir / str(config["web_compatibility_name"]),
        "web_analysis_kpoints_prefix": str(config["web_analysis_kpoints_prefix"]),
    }


def _material_operation_label_from_irssg_table(table: dict[str, Any], operation_kind: str, irssg_run: IrssgRun) -> str:
    config = _operation_config(operation_kind)
    if operation_kind == SPIN_OPERATION_KIND:
        if irssg_run.ssg_number:
            return _material_operation_label_from_irssg_label(
                str(irssg_run.ssg_number),
                suffix=str(config["material_label_suffix"]),
            )
        return f"{int(table['spg'])}.{config['material_label_suffix']}"
    return f"{int(table['spg'])}.{config['material_label_suffix']}"


def _fraction_json(value: Fraction) -> str:
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _load_local_irssg_data_module() -> Any:
    path = HERE / "irssg_data.py"
    if path.exists():
        module_name = f"_irssg_tqc_irssg_data_{abs(hash(str(path.resolve())))}"
        spec = importlib.util.spec_from_file_location(module_name, str(path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module
    return importlib.import_module("tqc.irssg_data")


_IRSSG_DATA = _load_local_irssg_data_module()
_clean_translation_array = _IRSSG_DATA.clean_translation_array
read_irssg_data_operations = _IRSSG_DATA.read_irssg_data_operations


def _clean_spin_array(spins: np.ndarray) -> np.ndarray:
    array = np.asarray(spins, dtype=float).copy()
    array[np.abs(array) < 1e-12] = 0.0
    return array


def _matrix_inverse_fraction(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("expected a 3x3 matrix")
    a = matrix
    det = (
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    )
    if det == 0:
        raise ValueError("cannot invert a singular 3x3 matrix")
    cofactors: list[list[Fraction]] = []
    for row in range(3):
        cofactor_row: list[Fraction] = []
        minor_rows = [idx for idx in range(3) if idx != row]
        for col in range(3):
            minor_cols = [idx for idx in range(3) if idx != col]
            minor_det = (
                a[minor_rows[0]][minor_cols[0]] * a[minor_rows[1]][minor_cols[1]]
                - a[minor_rows[0]][minor_cols[1]] * a[minor_rows[1]][minor_cols[0]]
            )
            cofactor_row.append((Fraction(-1, 1) if (row + col) % 2 else Fraction(1, 1)) * minor_det)
        cofactors.append(cofactor_row)
    return [[cofactors[col][row] / det for col in range(3)] for row in range(3)]


def _irssg_command(
    python: str,
    irssg_source: Path | None,
    env: dict[str, str],
) -> list[str]:
    if irssg_source is not None and (irssg_source / "src_mom2ssg" / "MOM2SSG.py").exists():
        _prepend_pythonpath(env, irssg_source)
        return [python, "-u", "-m", "src_mom2ssg.MOM2SSG"]
    return [python, "-u", "-m", "irssg.ssg.MOM2SSG"]


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _first_match(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def _parse_spin_operation_count(text: str) -> int | None:
    section_match = re.search(
        r"Spin space group operations:.*?(?:^# Number:\s*([0-9]+))",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    return int(section_match.group(1)) if section_match else None


def parse_irssg_stdout(text: str) -> dict[str, Any]:
    return {
        "ssg_number": _first_match(r"^The SSG number:\s*(.+)$", text),
        "ssg_symbol": _first_match(r"^The SSG international symbol:\s*(.+)$", text),
        "atomic_space_group": _first_match(r"^Atomic space group:\s*(.+)$", text),
        "msg_number": _first_match(r"^The MSG number:\s*(.+)$", text),
        "msg_symbol": _first_match(r"^The MSG international symbol:\s*(.+)$", text),
        "spin_operation_count": _parse_spin_operation_count(text),
    }


def run_irssg_ssg(
    input_file: Path,
    *,
    work_dir: Path,
    tolerance: float,
    magtolerance: float,
    standardize: bool,
    python: str,
    irssg_source: Path | None,
    incar: Path | None = None,
) -> IrssgRun:
    work_dir.mkdir(parents=True, exist_ok=True)
    local_input = work_dir / input_file.name
    if input_file.resolve() != local_input.resolve():
        shutil.copy2(input_file, local_input)

    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = _irssg_command(python, irssg_source, env)
    cmd += [
        "-c",
        local_input.name,
        "--tolerance",
        str(tolerance),
        "--magtolerance",
        str(magtolerance),
    ]
    if standardize:
        cmd.append("--standardize")
        if incar is not None:
            cmd += ["--incar", str(incar.resolve(strict=True))]

    stdout_path = work_dir / "ssg.out"
    stderr_path = work_dir / "ssg.err"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            stdout=stdout,
            stderr=stderr,
            text=True,
            env=env,
        )

    parsed = parse_irssg_stdout(_read_text(stdout_path))
    result = IrssgRun(
        input_file=str(input_file.resolve()),
        work_dir=str(work_dir.resolve()),
        stdout=str(stdout_path.resolve()),
        stderr=str(stderr_path.resolve()),
        returncode=proc.returncode,
        **parsed,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"IRSSG SSG identification failed; see {stdout_path} and {stderr_path}")
    if standardize:
        if not (work_dir / "standardization.json").is_file():
            raise RuntimeError("No verified standardized structure")
        return result
    if (
        (not result.ssg_number or result.ssg_number == "need more loop")
        and not ((work_dir / "ssg.data").exists() and (work_dir / "msg.data").exists())
    ):
        raise RuntimeError(
            f"IRSSG did not identify a complete SSG number and did not write operation tables; see {stdout_path}"
        )
    return result


def _paired_frames(spin, directory):
    from irssg.si_integrity import file_id
    meta = _load_json(directory / "standardization.json")
    companion = directory / "SPOSCAR.spinnorot"
    for path in (spin, companion):
        if file_id(path) != meta["sha256"].get(path.name):
            raise ValueError(f"Inconsistent standardization provenance: {path}")
    return spin, companion, meta


def mirror_ssg_outputs(work_dir: Path, target_dir: Path, msg_dir: Path) -> dict[str, Any]:
    copied: list[str] = []
    present: list[str] = []
    missing_optional: list[str] = []
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in SSG_OUTPUT_FILES:
        src = (msg_dir if name == "msg.data" else work_dir) / name
        if not src.exists():
            if name not in REQUIRED_SSG_OUTPUT_FILES:
                missing_optional.append(name)
            continue
        dst = target_dir / name
        if src.resolve() != dst.resolve():
            if name == "ssg.out" and msg_dir != work_dir:
                marker = "Magnetic space group (MSG) information is output below:"
                spin, _, _ = src.read_text().partition(marker)
                _, found, mag = (msg_dir / name).read_text().partition(marker)
                if not found or spin == src.read_text():
                    raise ValueError("Cannot separate the SSG and MSG frame reports")
                mag = mag.partition("Indices of MSG operations within")[0]
                with dst.open("x") as report:
                    report.write(spin + "\nSOC frame: SPOSCAR.spinnorot\n" + marker + mag)
            else:
                with src.open("rb") as origin, dst.open("xb") as out:
                    shutil.copyfileobj(origin, out)
            copied.append(str(dst.resolve()))
        present.append(str(dst.resolve()))
    missing_required = [
        name
        for name in REQUIRED_SSG_OUTPUT_FILES
        if not (target_dir / name).exists()
    ]
    if missing_required:
        raise RuntimeError(
            "IRSSG SSG step did not produce required output files: "
            + ", ".join(missing_required)
        )
    return {
        "source_dir": str(work_dir.resolve()),
        "target_dir": str(target_dir.resolve()),
        "present_files": present,
        "copied_files": copied,
        "missing_optional_files": missing_optional,
        "required_files": list(REQUIRED_SSG_OUTPUT_FILES),
    }


def replay_ssg_screen_output(irssg_run: IrssgRun, *, json_stdout: bool) -> None:
    stdout_text = _read_text(Path(irssg_run.stdout))
    stderr_text = _read_text(Path(irssg_run.stderr))
    stdout_stream = sys.stderr if json_stdout else sys.stdout
    if stdout_text:
        stdout_stream.write(stdout_text)
        if not stdout_text.endswith("\n"):
            stdout_stream.write("\n")
        stdout_stream.flush()
    if stderr_text:
        sys.stderr.write(stderr_text)
        if not stderr_text.endswith("\n"):
            sys.stderr.write("\n")
        sys.stderr.flush()


def _clean_float(value: float, *, digits: int = 12) -> float:
    rounded = round(float(value), digits)
    return 0.0 if abs(rounded) < 10 ** (-digits) else rounded


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, complex):
        return [_clean_float(float(value.real)), _clean_float(float(value.imag))]
    if isinstance(value, float):
        return _clean_float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _clean_float(float(value))
    if isinstance(value, np.complexfloating):
        return [_clean_float(float(value.real)), _clean_float(float(value.imag))]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def write_irssg_operations_json(
    data_path: Path,
    output_path: Path,
    irssg_run: IrssgRun,
) -> dict[str, Any]:
    if not data_path.exists():
        raise FileNotFoundError(f"IRSSG did not write {data_path}")
    table = read_irssg_data_operations(data_path)
    operations: list[dict[str, Any]] = []
    for idx in range(table["operation_count"]):
        operations.append(
            {
                "index": int(table["operation_indices"][idx]),
                "source_raw_index": int(table["source_raw_indices"][idx]),
                "spin_only_index": int(table["spin_only_indices"][idx]),
                "rotation": _jsonable(table["rotations"][idx]),
                "translation": _jsonable(table["translations"][idx]),
                "spin_o3": _jsonable(table["spin_o3"][idx]),
                "su2": _jsonable(table["su2"][idx]),
                "time_reversal": int(table["time_reversal"][idx]),
            }
        )
    payload = {
        "source": f"IRSSG get_ssg_op expansion of {data_path.name}",
        "data_file": str(data_path.resolve()),
        "irssg": asdict(irssg_run),
        "metadata": {
            "file_tag": table["file_tag"],
            "spg": table["spg"],
            "label": table["label"],
            "num_spin_only_operator": table["num_spin_only_operator"],
            "raw_operation_count": table["raw_operation_count"],
        },
        "operation_count": len(operations),
        "operations": operations,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


@contextlib.contextmanager
def _sys_path(path: Path):
    text = str(path.resolve())
    old_path = list(sys.path)
    sys.path.insert(0, text)
    try:
        yield
    finally:
        sys.path[:] = old_path


def _material_operation_bz_metric() -> list[list[str]]:
    # The paper k-vector layer is a group-theoretic representative-domain
    # construction.  Do not feed raw POSCAR floating-point lattice metrics here:
    # tiny metric asymmetries split standard k-vector strata into spurious
    # Wigner-Seitz boundary representatives.
    return [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]


def _material_operation_supercell_for_identity_transform(tqc_source: Path, sgnum: int) -> list[list[str]]:
    with _sys_path(tqc_source):
        msg_ops_source = importlib.import_module("msg_ops_source")
        primitive_basis = [
            [Fraction(value) for value in row]
            for row in msg_ops_source.primitive_basis_matrix(int(sgnum))
        ]
    inverse = _matrix_inverse_fraction(primitive_basis)
    return [[_fraction_json(value) for value in row] for row in inverse]


def _fraction_string_matrix_to_float(matrix: list[list[str]]) -> list[list[float]]:
    return [[float(Fraction(value)) for value in row] for row in matrix]


def _material_operation_entry_from_irssg_operations(
    data_path: Path,
    *,
    irssg_run: IrssgRun,
    tqc_source: Path,
    operation_kind: str,
) -> dict[str, Any]:
    table = read_irssg_data_operations(data_path)
    rotations = np.rint(np.asarray(table["rotations"], dtype=float)).astype(int)
    translations = _clean_translation_array(np.asarray(table["translations"], dtype=float))
    spins = _clean_spin_array(np.asarray(table["spin_o3"], dtype=float))
    su2 = np.asarray(table["su2"], dtype=complex)
    time_reversal = np.asarray(table["time_reversal"], dtype=int)
    sgnum = int(table["spg"])
    material_operation_label = _material_operation_label_from_irssg_table(table, operation_kind, irssg_run)
    source_label = _operation_source_label(operation_kind)
    return {
        "ssgNum": material_operation_label,
        "irssg_ssgNum": str(irssg_run.ssg_number),
        "irssg_operation_kind": operation_kind,
        "irssg_data_label": str(table["label"]),
        "Gid": int(sgnum),
        "BNS": str(irssg_run.msg_number or ""),
        "OG": "",
        "basis": "material_operation_basis",
        "superCell": np.asarray(
            _fraction_string_matrix_to_float(_material_operation_supercell_for_identity_transform(tqc_source, sgnum)),
            dtype=float,
        ),
        "HRotC": np.asarray([np.eye(3, dtype=int)], dtype=int),
        "HTauC": np.asarray([[0.0, 0.0, 0.0]], dtype=float),
        "QRotC": rotations,
        "QTauC": translations,
        "URot": np.asarray([spins], dtype=float),
        "operation_source": (
            f"IRSSG get_ssg_op({data_path.name}) expanded material {source_label}-group operation table"
        ),
        "paper_bz_metric": _material_operation_bz_metric(),
        "irssg_direct_operations": True,
        "irssg_operation_table": {
            "data_file": str(data_path.resolve()),
            "file_tag": str(table["file_tag"]),
            "data_label": str(table["label"]),
            "operation_indices": np.asarray(table["operation_indices"], dtype=int),
            "source_raw_indices": np.asarray(table["source_raw_indices"], dtype=int),
            "spin_only_indices": np.asarray(table["spin_only_indices"], dtype=int),
            "rotations": rotations,
            "translations": translations,
            "spin_o3": spins,
            "su2": su2,
            "time_reversal": time_reversal,
        },
    }


def write_material_operation_table_from_irssg(
    *,
    output_path: Path,
    data_path: Path,
    irssg_run: IrssgRun,
    tqc_source: Path,
    operation_kind: str,
) -> tuple[Path, str]:
    entry = _material_operation_entry_from_irssg_operations(
        data_path,
        irssg_run=irssg_run,
        tqc_source=tqc_source,
        operation_kind=operation_kind,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump([entry], handle)
    return output_path.resolve(), str(entry["ssgNum"])


def write_material_operations_json(
    label: str,
    *,
    tqc_source: Path,
    material_operation_table_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    with _sys_path(tqc_source):
        msg_ops_source = importlib.import_module("msg_ops_source")
        entry = msg_ops_source.load_msg_entry_for_label(label, msg_pkl=material_operation_table_path)
        ops = msg_ops_source.build_msg_primitive_ops_from_entry(entry)
    payload = {
        "source": str(material_operation_table_path.resolve()),
        "ssg_number": str(entry["ssgNum"]),
        "gid": int(entry.get("Gid", str(label).split(".", 1)[0])),
        "bns": str(entry.get("BNS", "")),
        "og": str(entry.get("OG", "")),
        "operation_count": len(ops),
        "operations": ops,
    }
    if entry.get("irssg_direct_operations"):
        payload["irssg_operation_source"] = entry.get("operation_source")
        payload["irssg_operation_indices"] = _jsonable(
            entry.get("irssg_operation_table", {}).get("operation_indices", [])
        )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def run_tqc_classification(
    label: str,
    *,
    tqc_source: Path,
    material_operation_table_path: Path,
    out_root: Path,
    python: str,
    save_c_json: bool,
    write_web_json: bool,
    keep_intermediate: bool,
    html_out: Path | None,
    workers: int,
    group_types: tuple[str, ...],
) -> dict[str, Any]:
    with _sys_path(tqc_source):
        batch = importlib.import_module("run_identify_label_batch")
        result = batch.run_label(
            label,
            tqc_source,
            material_operation_table_path,
            out_root,
            python,
            save_c_json,
            write_web_json,
            keep_intermediate,
            None,
            html_out,
            workers,
            group_types,
        )
    groups = [
        {
            "group_type": group.group_type,
            "status": group.status,
            "dBS": group.d_bs,
            "dAI": group.d_ai,
            "free_rank": group.free_rank,
            "topology": group.topology,
        }
        for group in result.groups
    ]
    failed = any(group["status"] != "ok" for group in groups)
    return {
        "label": result.label,
        "status": "ok" if not failed else "error",
        "output_dir": str((out_root / f"ssg_{batch.safe_label(label)}").resolve()),
        "groups": groups,
    }


def _unlink_if_present(path: Path) -> bool:
    if path.exists():
        path.unlink()
        return True
    return False


def prune_successful_topology_details(
    *,
    tqc_result: dict[str, Any],
    active_group_types: tuple[str, ...],
    save_c_json: bool,
) -> list[str]:
    if tqc_result.get("status") != "ok":
        return []
    group_dir = Path(tqc_result["output_dir"])
    removed: list[str] = []
    root_detail_names = [
        "geometry.json",
        "real_space_wyckoff.json",
        "geometry.log",
        "bs_web.json",
        "ebr_web.json",
        "indicator_summary.json",
        "audit.json",
        "html_indicator_verify.log",
    ]
    branch_detail_suffixes = [
        "_bs.log",
        "_ebr.log",
        "_indicator.log",
        "_bs.json",
        "_ebr.json",
        "_indicator.json",
        "_web.json",
        "_audit.json",
    ]
    if not save_c_json:
        branch_detail_suffixes.append("_c.json")

    for name in root_detail_names:
        path = group_dir / name
        if _unlink_if_present(path):
            removed.append(str(path))

    for group_type in ("single", "double"):
        suffixes = list(branch_detail_suffixes)
        suffixes.append("_data.json")
        suffixes.append("_c.json")
        for suffix in suffixes:
            path = group_dir / f"{group_type}{suffix}"
            if _unlink_if_present(path):
                removed.append(str(path))
    try:
        group_dir.rmdir()
        removed.append(str(group_dir))
    except OSError:
        pass
    try:
        group_dir.parent.rmdir()
        removed.append(str(group_dir.parent))
    except OSError:
        pass
    return removed


def write_representation_tables(
    *,
    tqc_result: dict[str, Any],
    output_dir: Path,
    table_prefix: str,
    active_group_types: tuple[str, ...],
) -> dict[str, str]:
    group_dir = Path(tqc_result["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    tables: dict[str, str] = {}
    for group_type in active_group_types:
        src = group_dir / f"{group_type}_data.json"
        if not src.exists():
            continue
        dst = output_dir / f"{table_prefix}_{group_type}_representation_table.json"
        shutil.copy2(src, dst)
        tables[group_type] = str(dst.resolve())
    return tables


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_material_topology_data(output_path: Path, payload: dict[str, Any]) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with output_path.open("xb") as f:
        f.write(MATERIAL_TOPOLOGY_DATA_MAGIC + zlib.compress(raw, level=9))
    return output_path.resolve()


def _json_payloads_from_paths(paths_by_group_type: dict[str, str]) -> dict[str, Any]:
    payloads: dict[str, Any] = {}
    for group_type, path in paths_by_group_type.items():
        p = Path(path)
        if p.exists():
            payloads[str(group_type)] = _load_json(p)
    return payloads


def _selected_group_types(group_type: str) -> tuple[str, ...]:
    if group_type == "all":
        return ("single", "double")
    if group_type in {"single", "double"}:
        return (group_type,)
    raise ValueError(f"unsupported group type {group_type!r}")


def _tqc_result_group_types(tqc_result: dict[str, Any]) -> tuple[str, ...]:
    group_types = tuple(
        str(group.get("group_type"))
        for group in tqc_result.get("groups", [])
        if group.get("group_type")
    )
    return group_types or ("double",)


def _label_sort_key(label: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part for part in str(label).split("_")[-1].split("."))


def _compact_kv(kv: dict[str, Any]) -> dict[str, Any]:
    constant_vector = list(kv.get("constant_vector", []))
    free_matrix = [list(row) for row in kv.get("free_matrix", [])]
    return {
        "constant_vector": constant_vector,
        "constant_vector_float": [float(Fraction(value)) for value in constant_vector],
        "free_matrix": free_matrix,
        "free_matrix_float": [
            [float(Fraction(value)) for value in row]
            for row in free_matrix
        ],
        "free_parameter_indices": list(kv.get("free_parameter_indices", [])),
        "nfree": int(kv.get("nfree", 0)),
        "coordinate_basis": "fractional coordinates in the reciprocal basis dual to the IRSSG operation-table lattice",
    }


def _fixed_k_coordinate_key(source: dict[str, Any] | None) -> tuple[Fraction, Fraction, Fraction] | None:
    if not isinstance(source, dict):
        return None
    kv_obj = source.get("kv")
    if not isinstance(kv_obj, dict):
        kv_obj = source.get("basis", {}).get("kv", {})
    kv = dict(kv_obj if isinstance(kv_obj, dict) else {})
    try:
        if int(kv.get("nfree", source.get("nfree", 0))) != 0:
            return None
    except Exception:
        return None
    constant_vector = kv.get("constant_vector", [])
    if len(constant_vector) != 3:
        return None
    try:
        return tuple(Fraction(value) for value in constant_vector)  # type: ignore[return-value]
    except Exception:
        return None


def _letter_k_symbol(index: int) -> str:
    if index <= 0:
        raise ValueError("k-symbol index must be positive")
    letters = []
    value = int(index)
    while value:
        value -= 1
        letters.append(chr(ord("A") + value % 26))
        value //= 26
    return "".join(reversed(letters))


def _variable_k_label(variable: dict[str, Any]) -> str:
    return str(variable.get("k_label") or variable.get("paper_manifold") or variable.get("manifold") or "")


def _collect_variable_k_labels(variables: Any) -> set[str]:
    labels: set[str] = set()
    if not isinstance(variables, list):
        return labels
    for variable in variables:
        if not isinstance(variable, dict):
            continue
        label = _variable_k_label(variable)
        if label and label != "None":
            labels.add(label)
    return labels


def _operation_letter_k_symbols(tqc_result: dict[str, Any]) -> dict[str, str]:
    group_dir = Path(tqc_result["output_dir"])
    geometry = _load_json(group_dir / "geometry.json")
    geometry_k = {str(entry["label"]): entry for entry in geometry.get("k_labels", [])}
    records: dict[str, dict[str, Any]] = {}

    def add_label(label: str, source: dict[str, Any] | None) -> None:
        if not label or label == "None":
            return
        record = records.setdefault(label, {})
        if "coordinate" not in record:
            coordinate = _fixed_k_coordinate_key(source)
            if coordinate is not None:
                record["coordinate"] = coordinate

    for group_type in _tqc_result_group_types(tqc_result):
        rep_k: dict[str, dict[str, Any]] = {}
        data_path = group_dir / f"{group_type}_data.json"
        if data_path.exists():
            rep_data = _load_json(data_path)
            rep_k = {str(entry["label"]): entry for entry in rep_data.get("k_labels", [])}
        for payload_name in (f"{group_type}_bs.json", f"{group_type}_indicator.json"):
            payload_path = group_dir / payload_name
            if not payload_path.exists():
                continue
            payload = _load_json(payload_path)
            for label in _collect_variable_k_labels(payload.get("variables", [])):
                add_label(label, rep_k.get(label) or geometry_k.get(label))

    def sort_key(item: tuple[str, dict[str, Any]]) -> tuple[object, ...]:
        label, record = item
        coordinate = record.get("coordinate")
        if coordinate is not None:
            return (0, tuple(float(value) for value in coordinate), _label_sort_key(label))
        return (1, _label_sort_key(label))

    coordinate_symbols: dict[tuple[Fraction, Fraction, Fraction], str] = {}
    symbols: dict[str, str] = {}
    next_index = 1
    for label, record in sorted(records.items(), key=sort_key):
        coordinate = record.get("coordinate")
        if coordinate is not None:
            key = tuple(coordinate)
            symbol = coordinate_symbols.get(key)
            if symbol is None:
                symbol = _letter_k_symbol(next_index)
                coordinate_symbols[key] = symbol
                next_index += 1
        else:
            symbol = _letter_k_symbol(next_index)
            next_index += 1
        symbols[label] = symbol
    return symbols


def _fortran_display_irrep_label(k_symbol: str | None, irrep: str, operation_kind: str) -> str:
    if not k_symbol:
        return str(irrep)
    match = re.fullmatch(r"IR([0-9]+)", str(irrep))
    irrep_index = match.group(1) if match else str(irrep)
    prefix = "m" if operation_kind == MAGNETIC_OPERATION_KIND else ""
    return f"{prefix}{k_symbol}{irrep_index}"[:15]


def _annotate_variables_with_fortran_labels(
    variables: list[dict[str, Any]],
    *,
    rep_k: dict[str, dict[str, Any]],
    geometry_k: dict[str, dict[str, Any]],
    sgnum: int | None,
    operation_kind: str,
    k_symbol_by_label: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    annotated: list[dict[str, Any]] = []
    symbol_map = k_symbol_by_label or {}
    for variable in variables:
        row = dict(variable)
        k_label = _variable_k_label(row)
        irrep = str(row.get("irrep"))
        k_symbol = symbol_map.get(k_label)
        if not k_symbol:
            raise ValueError(f"missing material letter k-symbol for {k_label}")
        display_label = _fortran_display_irrep_label(k_symbol, irrep, operation_kind)
        row.setdefault("internal_label", str(row.get("label")))
        row["display_label"] = display_label
        if k_symbol:
            row["fortran_k_label"] = k_symbol
        annotated.append(row)
    return annotated


def _required_variables_by_k(variables: list[dict[str, Any]]) -> dict[str, list[str]]:
    by_k: dict[str, set[str]] = {}
    for variable in variables:
        k_label = str(variable.get("k_label") or variable.get("paper_manifold") or variable.get("manifold"))
        irrep = str(variable.get("irrep"))
        by_k.setdefault(k_label, set()).add(irrep)
    return {label: sorted(irreps, key=_label_sort_key) for label, irreps in by_k.items()}


def _required_variables_by_k_from_expressions(
    variables: list[dict[str, Any]],
    expressions: list[dict[str, Any]],
) -> dict[str, list[str]]:
    required_indices: set[int] = set()
    for expression in expressions:
        coefficients = expression.get("variable_expression", {}).get("coefficients", [])
        for idx, coefficient in enumerate(coefficients):
            if idx >= len(variables):
                continue
            if _coefficient_fraction(coefficient) != 0:
                required_indices.add(idx)
    return _required_variables_by_k([variables[idx] for idx in sorted(required_indices)])


def _coefficient_fraction(coefficient: dict[str, Any]) -> Fraction:
    return Fraction(int(coefficient["numerator"]), int(coefficient["denominator"]))


def _expression_text(expression: dict[str, Any], variables: list[dict[str, Any]]) -> str:
    coefficients = expression.get("variable_expression", {}).get("coefficients", [])
    terms: list[str] = []
    for coefficient, variable in zip(coefficients, variables):
        value = _coefficient_fraction(coefficient)
        if value == 0:
            continue
        label = str(variable.get("display_label") or variable.get("label"))
        abs_value = abs(value)
        if abs_value == 1:
            term = f"n[{label}]"
        else:
            term = f"{_fraction_json(abs_value)}*n[{label}]"
        if not terms:
            terms.append(term if value > 0 else f"-{term}")
        else:
            terms.append(("+ " if value > 0 else "- ") + term)
    body = " ".join(terms) if terms else "0"
    modulus = expression.get("modulus")
    if modulus:
        return f"{body} mod {modulus}"
    return body


def _indicator_formula_label(expression: dict[str, Any]) -> str:
    factor = str(expression.get("factor") or "").strip()
    if factor:
        return factor
    modulus = expression.get("modulus")
    if modulus:
        return f"Z_{int(modulus)}"
    index = expression.get("index")
    return f"I{index}" if index is not None else "I"


def _indicator_formula_text(expression: dict[str, Any]) -> str:
    label = _indicator_formula_label(expression)
    text = str(expression.get("expression_text") or expression.get("expression_mod") or "0")
    return f"{label} = {text}"


def _annotated_indicator_expressions(
    expressions: list[dict[str, Any]],
    variables: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for expression in expressions:
        row = dict(expression)
        row["expression_text"] = _expression_text(expression, variables)
        rows.append(row)
    return rows


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _generic_little_cogroup_key(source: dict[str, Any]) -> tuple[int, ...]:
    metadata = source.get("geometry_metadata", {})
    if not isinstance(metadata, dict):
        return ()
    try:
        return tuple(int(value) for value in metadata.get("generic_little_cogroup_indices", []))
    except Exception:
        return ()


def _source_generic_little_cogroups(*source_maps: dict[str, dict[str, Any]]) -> dict[str, set[tuple[int, ...]]]:
    lookup: dict[str, set[tuple[int, ...]]] = {}
    seen: set[int] = set()
    for source_map in source_maps:
        for source in source_map.values():
            obj_id = id(source)
            if obj_id in seen:
                continue
            seen.add(obj_id)
            try:
                nfree = int(source.get("nfree", source.get("basis", {}).get("kv", {}).get("nfree", -1)))
            except Exception:
                continue
            if nfree <= 0:
                continue
            little_cogroup = _generic_little_cogroup_key(source)
            if not little_cogroup:
                continue
            metadata = source.get("geometry_metadata", {})
            if not isinstance(metadata, dict):
                continue
            labels = {
                *_string_list(metadata.get("seed_base_labels")),
                *_string_list(metadata.get("source_seed_base_labels")),
            }
            for label in labels:
                lookup.setdefault(label, set()).add(little_cogroup)
    return lookup


def _representative_info(
    source: dict[str, Any],
    *,
    source_generic_little_cogroups: dict[str, set[tuple[int, ...]]],
) -> dict[str, Any]:
    metadata = source.get("geometry_metadata", {})
    if not isinstance(metadata, dict):
        return {}

    boundary_source_labels = sorted(
        {
            *(_string_list(metadata.get("boundary_source_labels"))),
            *(_string_list(metadata.get("maximal_line_boundary_seed_labels"))),
        },
        key=_label_sort_key,
    )
    boundary_kinds = sorted(set(_string_list(metadata.get("boundary_point_kinds"))))
    if not boundary_source_labels and not boundary_kinds:
        return {}

    little_cogroup = _generic_little_cogroup_key(source)
    represented_labels = [
        label
        for label in boundary_source_labels
        if little_cogroup and little_cogroup in source_generic_little_cogroups.get(label, set())
    ]
    info: dict[str, Any] = {
        "representative_kind": (
            "maximal_k_vector_generic_equivalent_boundary_representative"
            if represented_labels
            else "representation_domain_boundary_representative"
        ),
        "note": (
            "Labels in represents_maximal_k_vectors have been checked against "
            "nonzero-dimensional source manifolds and have the same generic "
            "little co-group. Labels only in boundary_source_labels are boundary "
            "or endpoint sources, not generic representatives."
        ),
    }
    if boundary_source_labels:
        info["boundary_source_labels"] = boundary_source_labels
    if represented_labels:
        info["represents_maximal_k_vectors"] = represented_labels
        info["representative_little_cogroup_match"] = "generic_little_cogroup_indices"
    if boundary_kinds:
        info["boundary_point_kinds"] = boundary_kinds
    if little_cogroup:
        info["generic_little_cogroup_indices"] = list(little_cogroup)
    return info


def _k_representation_requirement_rows(
    *,
    required_by_k: dict[str, list[str]],
    rep_k: dict[str, dict[str, Any]],
    geometry_k: dict[str, dict[str, Any]],
    sgnum: int | None,
    operation_kind: str,
    k_symbol_by_label: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    symbol_map = k_symbol_by_label or {}
    source_generic_little_cogroups = _source_generic_little_cogroups(rep_k, geometry_k)
    for k_label in sorted(required_by_k, key=_label_sort_key):
        source = rep_k.get(k_label) or geometry_k.get(k_label)
        if source is None:
            rows.append({"k_label": k_label, "irreps_to_compute": required_by_k[k_label]})
            continue
        basis = source.get("basis", {})
        kv = _compact_kv(dict(basis.get("kv", {})))
        required_irreps = set(required_by_k[k_label])
        k_symbol = symbol_map.get(k_label)
        if not k_symbol:
            raise ValueError(f"missing material letter k-symbol for {k_label}")
        required_irrep_tables = [
            {
                "label": str(irrep.get("label")),
                "display_label": _fortran_display_irrep_label(
                    k_symbol,
                    str(irrep.get("label")),
                    operation_kind,
                ),
                "rep_degree": irrep.get("rep_degree"),
                "torsion": irrep.get("torsion"),
                "projective_character": irrep.get("characters_zero", []),
                "character_times_irssg_phase": irrep.get("characters_with_phase", []),
            }
            for irrep in basis.get("irreps", [])
            if str(irrep.get("label")) in required_irreps
        ]
        row = {
            "k_label": k_label,
            "fortran_k_label": k_symbol,
            "k_label_source": "material_letter_order",
            "nfree": int(source.get("nfree", kv["nfree"])),
            "k": kv,
            "irreps_to_compute": required_by_k[k_label],
            "display_irreps_to_compute": [
                _fortran_display_irrep_label(k_symbol, irrep, operation_kind)
                for irrep in required_by_k[k_label]
            ],
            "irssg_unitary_little_group_operation_indices": list(
                basis.get("irssg_unitary_little_group_operation_indices", [])
            ),
            "irssg_magnetic_little_group_operation_indices": list(
                basis.get("irssg_magnetic_little_group_operation_indices", [])
            ),
            "little_group_operation_indices": list(basis.get("little_group_operation_indices", [])),
            "magnetic_little_group_operation_indices": list(
                basis.get("magnetic_little_group_operation_indices", [])
            ),
            "magnetic_little_group_time_reversal": list(
                basis.get("magnetic_little_group_time_reversal", [])
            ),
            "irssg_phase": list(basis.get("irssg_phase", [])),
            "character_convention": {
                "projective_character": "IRSSG get_ch_from_op character table before multiplying the Bloch translation phase.",
                "character_times_irssg_phase": "Projective character multiplied by IRSSG phase exp(-2*pi*i*k.tau); this is the character convention matched to wave-function characters in IRSSG irrep_ssg.",
            },
            "required_irrep_character_tables": required_irrep_tables,
            "available_irreps": [
                {
                    "label": str(irrep.get("label")),
                    "display_label": _fortran_display_irrep_label(
                        k_symbol,
                        str(irrep.get("label")),
                        operation_kind,
                    ),
                    "rep_degree": irrep.get("rep_degree"),
                    "torsion": irrep.get("torsion"),
                }
                for irrep in basis.get("irreps", [])
            ],
        }
        representative = _representative_info(
            source,
            source_generic_little_cogroups=source_generic_little_cogroups,
        )
        if representative:
            row["representative_info"] = representative
        rows.append(row)
    return rows


def write_required_k_representations(
    *,
    tqc_result: dict[str, Any],
    output_path: Path,
    k_symbol_by_label: dict[str, str],
) -> dict[str, Any]:
    group_dir = Path(tqc_result["output_dir"])
    geometry = _load_json(group_dir / "geometry.json")
    geometry_k = {str(entry["label"]): entry for entry in geometry.get("k_labels", [])}
    payload: dict[str, Any] = {
        "coordinate_basis": "All k coordinates are in the reciprocal basis dual to the IRSSG material operation table, not in standard-group coordinates.",
        "operation_source": geometry.get("metadata", {}).get("operation_source"),
        "material_operation_label": tqc_result["label"],
        "k_representations": {},
    }

    for group_type in _tqc_result_group_types(tqc_result):
        bs_path = group_dir / f"{group_type}_bs.json"
        indicator_path = group_dir / f"{group_type}_indicator.json"
        data_path = group_dir / f"{group_type}_data.json"
        if not (bs_path.exists() and indicator_path.exists() and data_path.exists()):
            continue
        bs_data = _load_json(bs_path)
        indicator = _load_json(indicator_path)
        rep_data = _load_json(data_path)
        rep_k = {str(entry["label"]): entry for entry in rep_data.get("k_labels", [])}
        sgnum = int(rep_data.get("sgnum") or geometry.get("sgnum") or 0)
        variables = _annotate_variables_with_fortran_labels(
            list(indicator.get("variables") or bs_data.get("variables") or []),
            rep_k=rep_k,
            geometry_k=geometry_k,
            sgnum=sgnum,
            operation_kind=str(tqc_result.get("operation_kind") or SPIN_OPERATION_KIND),
            k_symbol_by_label=k_symbol_by_label,
        )
        expressions = _annotated_indicator_expressions(
            list(indicator.get("indicator_expressions", [])),
            variables,
        )
        required_by_k = _required_variables_by_k_from_expressions(variables, expressions)
        rows = _k_representation_requirement_rows(
            required_by_k=required_by_k,
            rep_k=rep_k,
            geometry_k=geometry_k,
            sgnum=sgnum,
            operation_kind=str(tqc_result.get("operation_kind") or SPIN_OPERATION_KIND),
            k_symbol_by_label=k_symbol_by_label,
        )
        payload["k_representations"][group_type] = {
            "status": next(
                (group["status"] for group in tqc_result["groups"] if group["group_type"] == group_type),
                None,
            ),
            "indicator_group": indicator.get("indicator_group"),
            "indicator_status": indicator.get("indicator_status"),
            "indicator_expressions": expressions,
            "indicator_expression_basis": indicator.get("indicator_expression_basis", {}),
            "representation_requirement_note": (
                "No k-point representations are required for the final topology indicator because "
                "the indicator group is trivial or all final indicator expressions are empty."
                if not rows
                else "Only k-point irreps with nonzero coefficients in final indicator expressions are listed."
            ),
            "variables": variables,
            "display_variable_order": [str(variable.get("display_label") or variable.get("label")) for variable in variables],
            "required_k_count": len(rows),
            "required_k": rows,
        }

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _compatibility_multiplicity_template(variables: list[dict[str, Any]]) -> dict[str, Any]:
    by_label = {str(variable.get("label")): 0 for variable in variables}
    by_display_label = {
        str(variable["display_label"]): 0
        for variable in variables
        if variable.get("display_label")
    }
    nested_by_k: dict[str, dict[str, int]] = {}
    for variable in variables:
        k_label = str(variable.get("k_label") or variable.get("paper_manifold") or variable.get("manifold"))
        irrep = str(variable.get("irrep"))
        nested_by_k.setdefault(k_label, {})[irrep] = 0
    return {
        "by_label": by_label,
        "by_display_label": by_display_label,
        "nested_by_k": nested_by_k,
    }


def _compatibility_path_diagnostics(
    *,
    group_dir: Path,
    group_type: str,
    bs_data: dict[str, Any],
) -> dict[str, Any] | None:
    audit_path = group_dir / f"{group_type}_audit.json"
    audit_data: dict[str, Any] = {}
    if audit_path.exists():
        loaded = _load_json(audit_path)
        if isinstance(loaded, dict):
            audit_data = loaded
    matrix_payload = audit_data.get("compatibility_matrix", {})
    if not isinstance(matrix_payload, dict):
        matrix_payload = {}
    rows = matrix_payload.get("rows") or bs_data.get("full_c_sparse_rows") or []
    full_variables = audit_data.get("exact_variables") or bs_data.get("full_variables") or []
    projection_indices = bs_data.get("paper_maximal_variable_indices") or []
    row_meta = matrix_payload.get("row_meta") or bs_data.get("full_row_meta") or []
    shape = matrix_payload.get("shape") or bs_data.get("full_c_matrix_shape")
    if not (isinstance(rows, list) and isinstance(full_variables, list) and isinstance(projection_indices, list)):
        return None
    if not rows or not full_variables or not projection_indices:
        return None
    return {
        "method": "exact_layer_extension_constraints",
        "meaning": (
            "Given paper-maximal multiplicities, solve the eliminated exact-layer variables in C*x=0. "
            "If no solution exists, left-nullspace certificates identify the violated compatibility paths."
        ),
        "source_audit_json": str(audit_path.resolve()) if audit_path.exists() else None,
        "full_variable_layer": bs_data.get("variable_layer"),
        "projected_variable_layer": bs_data.get("projected_variable_layer"),
        "full_variables": full_variables,
        "projection_indices": [int(value) for value in projection_indices],
        "full_c_sparse_rows": rows,
        "full_c_matrix_shape": shape,
        "row_meta": row_meta if isinstance(row_meta, list) else [],
    }


def write_compatibility_requirements(
    *,
    tqc_result: dict[str, Any],
    output_path: Path,
    k_symbol_by_label: dict[str, str],
) -> dict[str, Any]:
    group_dir = Path(tqc_result["output_dir"])
    geometry = _load_json(group_dir / "geometry.json")
    geometry_k = {str(entry["label"]): entry for entry in geometry.get("k_labels", [])}
    payload: dict[str, Any] = {
        "schema": "irssg_tqc_compatibility_requirements_v1",
        "coordinate_basis": "All k coordinates are in the reciprocal basis dual to the IRSSG material operation table, not in standard-group coordinates.",
        "operation_source": geometry.get("metadata", {}).get("operation_source"),
        "material_operation_label": tqc_result["label"],
        "k_representations": {},
    }

    for group_type in _tqc_result_group_types(tqc_result):
        bs_path = group_dir / f"{group_type}_bs.json"
        data_path = group_dir / f"{group_type}_data.json"
        if not (bs_path.exists() and data_path.exists()):
            continue
        bs_data = _load_json(bs_path)
        rep_data = _load_json(data_path)
        rep_k = {str(entry["label"]): entry for entry in rep_data.get("k_labels", [])}
        sgnum = int(rep_data.get("sgnum") or geometry.get("sgnum") or 0)
        operation_kind = str(tqc_result.get("operation_kind") or SPIN_OPERATION_KIND)
        variables = _annotate_variables_with_fortran_labels(
            list(bs_data.get("variables", [])),
            rep_k=rep_k,
            geometry_k=geometry_k,
            sgnum=sgnum,
            operation_kind=operation_kind,
            k_symbol_by_label=k_symbol_by_label,
        )
        required_by_k = _required_variables_by_k(variables)
        rows = _k_representation_requirement_rows(
            required_by_k=required_by_k,
            rep_k=rep_k,
            geometry_k=geometry_k,
            sgnum=sgnum,
            operation_kind=operation_kind,
            k_symbol_by_label=k_symbol_by_label,
        )
        basis_columns = [
            [int(value) for value in column]
            for column in bs_data.get("bs_integer_basis", [])
        ]
        path_diagnostics = _compatibility_path_diagnostics(
            group_dir=group_dir,
            group_type=group_type,
            bs_data=bs_data,
        )
        variable_order = [str(variable.get("label")) for variable in variables]
        display_variable_order = [str(variable.get("display_label") or variable.get("label")) for variable in variables]
        compatibility_check = {
            "method": "integer_lattice_membership",
            "input_vector_order": variable_order,
            "input_vector_meaning": "n[i] is the multiplicity of variables[i].",
            "integer_lattice_basis_columns": basis_columns,
            "basis_column_count": len(basis_columns),
            "check_rule": "compatible iff there exists an integer vector y such that B*y = n, where B has the listed basis columns.",
            "rank_c": bs_data.get("rank_c"),
            "nullity_c": bs_data.get("nullity_c"),
            "projected_from_full_system": bs_data.get("projected_from_full_system"),
            "projection_type": bs_data.get("projection_type"),
            "full_system_reference": {
                "variable_layer": bs_data.get("variable_layer"),
                "projected_variable_layer": bs_data.get("projected_variable_layer"),
                "full_variable_count": len(bs_data.get("full_variables", [])),
                "full_c_matrix_shape": bs_data.get("full_c_matrix_shape"),
                "full_c_matrix_storage": bs_data.get("full_c_matrix_storage"),
                "rank_full_c": bs_data.get("rank_full_c"),
                "nullity_full_c": bs_data.get("nullity_full_c"),
            },
        }
        if path_diagnostics is not None:
            compatibility_check["path_diagnostics"] = path_diagnostics
        payload["k_representations"][group_type] = {
            "status": next(
                (group["status"] for group in tqc_result["groups"] if group["group_type"] == group_type),
                None,
            ),
            "compatibility_status": "checkable_from_projected_bs_lattice",
            "compatibility_note": (
                "Form the integer multiplicity vector n in the listed variable order. "
                "The representations are compatible iff n is in the integer column span "
                "of compatibility_check.integer_lattice_basis_columns. This projected BS "
                "lattice is obtained by eliminating the exact nonmaximal line/plane variables "
                "from the full compatibility matrix, so no standard-group k-point convention is used."
            ),
            "source_bs_json": str(bs_path.resolve()),
            "variables": variables,
            "variable_order": variable_order,
            "display_variable_order": display_variable_order,
            "multiplicity_template": _compatibility_multiplicity_template(variables),
            "compatibility_check": compatibility_check,
            "required_k_count": len(rows),
            "required_k": rows,
        }
        from irssg.si_integrity import physical_columns
        branch = payload["k_representations"][group_type]
        indicator = _load_json(group_dir / f"{group_type}_indicator.json")
        branch["physical_atomic_generators"] = physical_columns(indicator, branch)

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def write_compatibility_multiplicity_template(
    *,
    compatibility: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    payload = {
        "schema": "irssg_tqc_compatibility_multiplicities_template_v1",
        "source_requirements": str(output_path.with_name(output_path.name.replace("_multiplicities_template", "_requirements"))),
        "note": "Fill the integer irrep multiplicities, then run check_compatibility.py with this file.",
        "groups": {
            group_type: branch.get("multiplicity_template", {})
            for group_type, branch in compatibility.get("k_representations", {}).items()
        },
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _web_endpoint_labels(web_data: dict[str, Any]) -> list[str]:
    labels: set[str] = set()
    for row_key in ("dbandrep_compatibility_rows", "dbandrep_display_rows"):
        rows = web_data.get(row_key, [])
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("left_maximal", "right_maximal"):
                value = row.get(key)
                if value is not None:
                    labels.add(str(value))
    if not labels:
        labels.update(str(label) for label in web_data.get("paper_maximal_manifolds", []) or [])
    return sorted(labels, key=_label_sort_key)


_LOCAL_TQC_MODULES: dict[tuple[Path, str], Any] = {}
_DISPLAY_LABEL_RE = re.compile(
    r'(?:<span\s+class="bar">)?(?P<symbol>[pls])(?:</span>)?<sub>(?P<sub>[^<]+)</sub>',
    re.IGNORECASE,
)


def _load_local_tqc_module(module_name: str) -> Any:
    key = (HERE.resolve(), module_name)
    loaded_module = _LOCAL_TQC_MODULES.get(key)
    if loaded_module is not None:
        return loaded_module
    module_path = HERE / f"{module_name}.py"
    if not module_path.exists():
        raise FileNotFoundError(module_path)
    unique_name = f"_irssg_tqc_{module_name}_{abs(hash(str(HERE.resolve())))}"
    spec = importlib.util.spec_from_file_location(unique_name, str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {module_path}")
    module = importlib.util.module_from_spec(spec)
    with _sys_path(HERE):
        sys.modules[unique_name] = module
        spec.loader.exec_module(module)
    _LOCAL_TQC_MODULES[key] = module
    return module


def _html_text(fragment: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", fragment, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return " ".join(html.unescape(text).split())


def _html_table_rows(page: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for table_html in re.findall(r"<table[^>]*>(.*?)</table>", page, flags=re.IGNORECASE | re.DOTALL):
        for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.IGNORECASE | re.DOTALL):
            cells = [
                cell_html.strip()
                for _tag, cell_html in re.findall(
                    r"<(td|th)[^>]*>(.*?)</\1>",
                    row_html,
                    flags=re.IGNORECASE | re.DOTALL,
                )
            ]
            if cells:
                rows.append(cells)
    return rows


def _rendered_k_label(cell_html: str) -> str | None:
    match = _DISPLAY_LABEL_RE.search(cell_html)
    if not match:
        return None
    prefix = {
        "p": "KPT_",
        "l": "KLINE_",
        "s": "KPLANE_",
    }.get(match.group("symbol").lower())
    if prefix is None:
        return None
    return prefix + html.unescape(match.group("sub"))


def _branch_bundle(bundle: dict[str, Any], group_type: str) -> dict[str, Any]:
    branch = bundle.get("branches", {}).get(group_type, {})
    out = {
        key: value
        for key, value in bundle.items()
        if key != "branches"
    }
    out["branches"] = {group_type: branch} if isinstance(branch, dict) else {}
    return out


def _final_web_endpoint_labels(
    *,
    group_dir: Path,
    group_type: str,
) -> tuple[list[str], dict[str, Any]]:
    bs_web_path = group_dir / "bs_web.json"
    ebr_web_path = group_dir / "ebr_web.json"
    audit_path = group_dir / "audit.json"
    if bs_web_path.exists() and ebr_web_path.exists() and audit_path.exists():
        bs_web = _branch_bundle(_load_json(bs_web_path), group_type)
        ebr_web = _branch_bundle(_load_json(ebr_web_path), group_type)
        audit = _branch_bundle(_load_json(audit_path), group_type)
        bundle_source = "compact_bundle"
    else:
        branch_web_path = group_dir / f"{group_type}_web.json"
        branch_ebr_path = group_dir / f"{group_type}_ebr.json"
        branch_audit_path = group_dir / f"{group_type}_audit.json"
        if not (branch_web_path.exists() and branch_ebr_path.exists() and branch_audit_path.exists()):
            return [], {"source": "missing_web_bundle"}
        branch_web = _load_json(branch_web_path)
        branch_ebr = _load_json(branch_ebr_path)
        branch_audit = _load_json(branch_audit_path)
        bs_web = {
            "schema": "ssg_bs_web_bundle_v1",
            "ssgnum": branch_web.get("ssgnum"),
            "branches": {group_type: branch_web},
        }
        ebr_web = {
            "schema": "ssg_ebr_web_bundle_v1",
            "ssgnum": branch_web.get("ssgnum"),
            "branches": {group_type: branch_ebr},
        }
        audit = {
            "schema": "ssg_audit_bundle_v1",
            "ssgnum": branch_web.get("ssgnum"),
            "branches": {group_type: {"bs": branch_audit}},
        }
        bundle_source = "branch_files"
    web_pages = _load_local_tqc_module("generate_self_web_pages")
    rendered = web_pages.render_dbandrep_legacy(
        str(bs_web.get("ssgnum") or ""),
        bs_web,
        ebr_web,
        audit,
    )

    labels: set[str] = set()
    main_rows = 0
    monodromy_rows = 0
    active_table: str | None = None
    for row in _html_table_rows(rendered):
        header = [_html_text(cell) for cell in row]
        if header[:5] == [
            "Maximal k-vector",
            "Compatibility relations",
            "Intermediate path",
            "Compatibility relations",
            "Maximal k-vector",
        ]:
            active_table = "main"
            continue
        if header[:4] == [
            "Maximal k-vector",
            "Intermediate path",
            "Maximal k-vector",
            "Connections",
        ]:
            active_table = "monodromy_path"
            continue
        if header[:3] == [
            "Maximal k-vector",
            "Maximal k-vector",
            "Connections",
        ]:
            active_table = "monodromy_point"
            continue
        if active_table is None:
            continue
        if active_table == "main" and len(row) >= 5:
            for cell in (row[0], row[4]):
                label = _rendered_k_label(cell)
                if label:
                    labels.add(label)
            main_rows += 1
        elif active_table == "monodromy_path" and len(row) >= 3:
            for cell in (row[0], row[2]):
                label = _rendered_k_label(cell)
                if label:
                    labels.add(label)
            monodromy_rows += 1
        elif active_table == "monodromy_point" and len(row) >= 2:
            for cell in (row[0], row[1]):
                label = _rendered_k_label(cell)
                if label:
                    labels.add(label)
            monodromy_rows += 1

    return sorted(labels, key=_label_sort_key), {
        "source": "render_dbandrep_legacy_final_table",
        "bundle_source": bundle_source,
        "main_row_count": main_rows,
        "monodromy_row_count": monodromy_rows,
    }


def write_web_compatibility_requirements(
    *,
    tqc_result: dict[str, Any],
    output_path: Path,
    k_symbol_by_label: dict[str, str],
) -> dict[str, Any]:
    group_dir = Path(tqc_result["output_dir"])
    geometry = _load_json(group_dir / "geometry.json")
    geometry_k = {str(entry["label"]): entry for entry in geometry.get("k_labels", [])}
    payload: dict[str, Any] = {
        "schema": "irssg_tqc_web_compatibility_requirements_v1",
        "coordinate_basis": "All k coordinates are in the reciprocal basis dual to the IRSSG material operation table, not in standard-group coordinates.",
        "operation_source": geometry.get("metadata", {}).get("operation_source"),
        "material_operation_label": tqc_result["label"],
        "layer": "web_final_dbandrep_display",
        "layer_note": (
            "This file keeps only the maximal k-vector endpoint representations "
            "that appear in the final coarsened DBANDREP web display. Raw web JSON "
            "compatibility rows are retained below only as provenance."
        ),
        "k_representations": {},
    }

    for group_type in _tqc_result_group_types(tqc_result):
        web_path = group_dir / f"{group_type}_web.json"
        data_path = group_dir / f"{group_type}_data.json"
        if not (web_path.exists() and data_path.exists()):
            continue
        web_data = _load_json(web_path)
        rep_data = _load_json(data_path)
        rep_k = {str(entry["label"]): entry for entry in rep_data.get("k_labels", [])}
        sgnum = int(rep_data.get("sgnum") or geometry.get("sgnum") or 0)
        operation_kind = str(tqc_result.get("operation_kind") or SPIN_OPERATION_KIND)
        raw_endpoint_labels = _web_endpoint_labels(web_data)
        final_endpoint_labels, endpoint_source = _final_web_endpoint_labels(
            group_dir=group_dir,
            group_type=group_type,
        )
        endpoint_labels = set(final_endpoint_labels or raw_endpoint_labels)

        required_by_k: dict[str, set[str]] = {}
        paper_by_calc: dict[str, set[str]] = {}
        variables_by_calc: dict[str, list[dict[str, Any]]] = {}
        for variable in web_data.get("paper_projected_variables", []) or []:
            if not isinstance(variable, dict):
                continue
            paper_label = str(variable.get("paper_manifold") or variable.get("manifold") or "")
            if endpoint_labels and paper_label not in endpoint_labels:
                continue
            calc_label = str(variable.get("k_label") or variable.get("exact_manifold") or paper_label)
            if not calc_label or calc_label == "None":
                continue
            irrep = str(variable.get("irrep"))
            required_by_k.setdefault(calc_label, set()).add(irrep)
            paper_by_calc.setdefault(calc_label, set()).add(paper_label)
            variables_by_calc.setdefault(calc_label, []).append(dict(variable))

        rows = _k_representation_requirement_rows(
            required_by_k={
                label: sorted(irreps, key=_label_sort_key)
                for label, irreps in required_by_k.items()
            },
            rep_k=rep_k,
            geometry_k=geometry_k,
            sgnum=sgnum,
            operation_kind=operation_kind,
            k_symbol_by_label=k_symbol_by_label,
        )
        for row in rows:
            calc_label = str(row.get("k_label"))
            row["web_layer"] = "final_dbandrep_display"
            row["paper_k_labels"] = sorted(paper_by_calc.get(calc_label, set()), key=_label_sort_key)
            row["paper_projected_variables"] = variables_by_calc.get(calc_label, [])

        payload["k_representations"][group_type] = {
            "status": next(
                (group["status"] for group in tqc_result["groups"] if group["group_type"] == group_type),
                None,
            ),
            "source_web_json": str(web_path.resolve()),
            "projected_variable_layer": web_data.get("projected_variable_layer"),
            "paper_maximal_manifolds": list(web_data.get("paper_maximal_manifolds", []) or []),
            "web_endpoint_source": endpoint_source,
            "raw_web_endpoint_k_labels": raw_endpoint_labels,
            "web_endpoint_k_labels": sorted(endpoint_labels, key=_label_sort_key),
            "paper_projected_variables": list(web_data.get("paper_projected_variables", []) or []),
            "dbandrep_compatibility_row_source": web_data.get("dbandrep_compatibility_row_source"),
            "dbandrep_compatibility_rows": list(web_data.get("dbandrep_compatibility_rows", []) or []),
            "dbandrep_display_row_source": web_data.get("dbandrep_display_row_source"),
            "dbandrep_display_rows": list(web_data.get("dbandrep_display_rows", []) or []),
            "required_k_count": len(rows),
            "required_k": rows,
        }

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _merge_irrep_labels(*label_lists: list[Any]) -> list[str]:
    labels: set[str] = set()
    for label_list in label_lists:
        labels.update(str(label) for label in label_list)
    return sorted(labels, key=_label_sort_key)


def merge_representation_k_requirements(
    *,
    topology_required: dict[str, Any],
    compatibility_required: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "irssg_tqc_combined_representation_kpoints_v1",
        "coordinate_basis": (
            topology_required.get("coordinate_basis")
            or compatibility_required.get("coordinate_basis")
        ),
        "operation_source": (
            topology_required.get("operation_source")
            or compatibility_required.get("operation_source")
        ),
        "material_operation_label": (
            topology_required.get("material_operation_label")
            or compatibility_required.get("material_operation_label")
        ),
        "merge_note": (
            "This is the union of isolated k-point representation requirements for "
            "final topology indicators and compatibility checking."
        ),
        "k_representations": {},
    }
    sources = [
        ("topology_indicator", topology_required),
        ("compatibility_check", compatibility_required),
    ]
    group_types = sorted(
        {
            str(group_type)
            for _source_name, source_payload in sources
            for group_type in source_payload.get("k_representations", {})
        }
    )
    for group_type in group_types:
        rows_by_label: dict[str, dict[str, Any]] = {}
        source_counts: dict[str, int] = {}
        branch_status = None
        for source_name, source_payload in sources:
            branch = source_payload.get("k_representations", {}).get(group_type, {})
            if not isinstance(branch, dict):
                continue
            branch_status = branch_status or branch.get("status")
            source_counts[source_name] = int(branch.get("required_k_count", 0))
            for row in branch.get("required_k", []):
                k_label = str(row.get("k_label"))
                merged = rows_by_label.get(k_label)
                if merged is None:
                    merged = dict(row)
                    merged["irreps_to_compute"] = _merge_irrep_labels(
                        list(row.get("irreps_to_compute", []))
                    )
                    merged["requirement_sources"] = [source_name]
                    rows_by_label[k_label] = merged
                    continue
                merged["irreps_to_compute"] = _merge_irrep_labels(
                    list(merged.get("irreps_to_compute", [])),
                    list(row.get("irreps_to_compute", [])),
                )
                requirement_sources = set(str(item) for item in merged.get("requirement_sources", []))
                requirement_sources.add(source_name)
                merged["requirement_sources"] = sorted(requirement_sources)
        rows = [
            rows_by_label[k_label]
            for k_label in sorted(rows_by_label, key=_label_sort_key)
        ]
        payload["k_representations"][group_type] = {
            "status": branch_status,
            "representation_requirement_note": (
                "Merged k-point list for both final topology indicators and "
                "compatibility checking."
            ),
            "source_required_k_counts": source_counts,
            "required_k_count": len(rows),
            "required_k": rows,
        }
    return payload


def _format_kpoint_coord(value: Fraction) -> str:
    return f"{float(value):.12g}"


def kpoints_output_paths(output_dir: Path, name_prefix: str) -> tuple[Path, Path, Path]:
    if name_prefix == "KPOINTS" or name_prefix.startswith("KPOINTS."):
        return (
            output_dir / name_prefix,
            output_dir / f"{name_prefix}.none",
            output_dir / f"{name_prefix}.json",
        )
    return (
        output_dir / f"{name_prefix}_KPOINTS",
        output_dir / f"{name_prefix}_KPOINTS.none",
        output_dir / f"{name_prefix}_kpoints.json",
    )


def write_required_kpoints(
    *,
    required_k: dict[str, Any],
    output_dir: Path,
    name_prefix: str = "required",
    purpose: str = "final topology indicator",
) -> dict[str, Any]:
    kpoints_path, none_path, index_path = kpoints_output_paths(output_dir, name_prefix)
    point_by_coords: dict[tuple[Fraction, Fraction, Fraction], dict[str, Any]] = {}
    skipped: list[dict[str, Any]] = []

    for group_type, branch in required_k.get("k_representations", {}).items():
        for row in branch.get("required_k", []):
            source = {
                "group_type": str(group_type),
                "k_label": str(row.get("k_label")),
                "k_symbol": str(row.get("fortran_k_label") or row.get("k_label")),
                "paper_k_labels": list(row.get("paper_k_labels", [])),
                "web_layer": row.get("web_layer"),
                "irreps_to_compute": list(row.get("irreps_to_compute", [])),
                "requirement_sources": list(row.get("requirement_sources", [])),
                "nfree": int(row.get("nfree", row.get("k", {}).get("nfree", -1))),
            }
            representative = row.get("representative_info")
            if isinstance(representative, dict) and representative:
                source["representative_info"] = dict(representative)
            k_data = row.get("k")
            if not isinstance(k_data, dict):
                skipped.append({**source, "reason": "missing k coordinate data"})
                continue
            if int(k_data.get("nfree", source["nfree"])) != 0:
                skipped.append({**source, "reason": "not an isolated k point"})
                continue
            constant_vector = k_data.get("constant_vector", [])
            if len(constant_vector) != 3:
                skipped.append({**source, "reason": "k coordinate is not three-dimensional"})
                continue
            coords = tuple(Fraction(str(value)) for value in constant_vector)
            entry = point_by_coords.setdefault(
                coords,
                {
                    "coordinate_fraction": [_fraction_json(value) for value in coords],
                    "coordinate_float": [float(value) for value in coords],
                    "weight": 1,
                    "sources": [],
                },
            )
            entry["sources"].append(source)

    points = []
    for idx, (coords, entry) in enumerate(sorted(point_by_coords.items()), start=1):
        point = dict(entry)
        point["index"] = idx
        point["vasp_line"] = (
            f"{_format_kpoint_coord(coords[0]):>16} "
            f"{_format_kpoint_coord(coords[1]):>16} "
            f"{_format_kpoint_coord(coords[2]):>16} 1"
        )
        points.append(point)

    payload = {
        "coordinate_basis": required_k.get("coordinate_basis"),
        "vasp_coordinate_mode": "Reciprocal",
        "kpoints_path": str(kpoints_path) if points else None,
        "empty_note_path": str(none_path) if not points else None,
        "point_count": len(points),
        "points": points,
        "skipped_nonpoint_or_incomplete_requirements": skipped,
    }

    if points:
        if none_path.exists():
            none_path.unlink()
        lines = [
            f"Required k-points for IRSSG/TQC {purpose} representation matching",
            str(len(points)),
            "Reciprocal",
        ]
        for point in points:
            labels = []
            for source in point["sources"]:
                prefix = (
                    f"{'+'.join(source['requirement_sources'])}:"
                    if source.get("requirement_sources")
                    else ""
                )
                if source.get("paper_k_labels"):
                    label = (
                        f"{source['k_symbol']} {prefix}{source['group_type']}:"
                        f"max={'+'.join(source['paper_k_labels'])};calc={source['k_label']}"
                    )
                else:
                    label = f"{source['k_symbol']} {prefix}{source['group_type']}:{source['k_label']}"
                    label += (
                        f"(rep={'+'.join(source['representative_info']['represents_maximal_k_vectors'])})"
                        if source.get("representative_info", {}).get("represents_maximal_k_vectors")
                        else ""
                    )
                    label += (
                        f"(boundary={'+'.join(source['representative_info']['boundary_source_labels'])})"
                        if source.get("representative_info", {}).get("boundary_source_labels")
                        and not source.get("representative_info", {}).get("represents_maximal_k_vectors")
                        else ""
                    )
                labels.append(label)
            labels = sorted(set(labels))
            lines.append(f"{point['vasp_line']} ! {'; '.join(labels)}")
        kpoints_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        if kpoints_path.exists():
            kpoints_path.unlink()
        none_path.write_text(
            f"No isolated k-points are required for the {purpose}.\n"
            "No VASP KPOINTS file was written because a zero-point KPOINTS file is unsafe.\n",
            encoding="utf-8",
        )

    index_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def _fraction_mod_one(value: Fraction) -> Fraction:
    value = Fraction(value)
    return value - (value.numerator // value.denominator)


def _normalize_k_coords(coords: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    return tuple(_fraction_mod_one(value) for value in coords)  # type: ignore[return-value]


def _geometry_kv(entry: dict[str, Any]) -> dict[str, Any]:
    kv = entry.get("basis", {}).get("kv")
    if not isinstance(kv, dict):
        raise ValueError(f"k-vector entry {entry.get('label')!r} is missing basis.kv")
    return kv


def _point_coords_from_geometry(entry: dict[str, Any]) -> tuple[Fraction, Fraction, Fraction]:
    kv = _geometry_kv(entry)
    if int(kv.get("nfree", entry.get("nfree", -1))) != 0:
        raise ValueError(f"k-vector entry {entry.get('label')!r} is not a point")
    values = kv.get("constant_vector", [])
    if len(values) != 3:
        raise ValueError(f"k-vector point {entry.get('label')!r} does not have three coordinates")
    return _normalize_k_coords(tuple(Fraction(str(value)) for value in values))  # type: ignore[arg-type,return-value]


def _line_direction_from_kv(kv: dict[str, Any]) -> tuple[Fraction, Fraction, Fraction]:
    matrix = kv.get("free_matrix", [])
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("line k-vector free_matrix must be 3x3")
    columns = [
        tuple(Fraction(str(matrix[row][col])) for row in range(3))
        for col in range(3)
    ]
    nonzero_columns = [
        column for column in columns if any(value != 0 for value in column)
    ]
    if len(nonzero_columns) != 1:
        raise ValueError(f"line k-vector must have exactly one free direction, found {len(nonzero_columns)}")
    return nonzero_columns[0]  # type: ignore[return-value]


def _line_point_at_parameter(entry: dict[str, Any], parameter: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    kv = _geometry_kv(entry)
    if int(kv.get("nfree", entry.get("nfree", -1))) != 1:
        raise ValueError(f"k-vector entry {entry.get('label')!r} is not a line")
    constants = kv.get("constant_vector", [])
    if len(constants) != 3:
        raise ValueError(f"k-vector line {entry.get('label')!r} does not have three constants")
    origin = tuple(Fraction(str(value)) for value in constants)
    direction = _line_direction_from_kv(kv)
    return _normalize_k_coords(
        tuple(origin[idx] + Fraction(parameter) * direction[idx] for idx in range(3))  # type: ignore[arg-type]
    )


def _variable_fraction_text(coefficient: Fraction, variable: str = "u") -> str:
    coefficient = Fraction(coefficient)
    if coefficient == 1:
        return variable
    if coefficient == -1:
        return f"-{variable}"
    sign = "-" if coefficient < 0 else ""
    magnitude = abs(coefficient)
    if magnitude.denominator == 1:
        return f"{sign}{magnitude.numerator}{variable}"
    return f"{sign}({_fraction_json(magnitude)}){variable}"


def _line_coordinate_component_text(constant: Fraction, coefficient: Fraction) -> str:
    constant = _fraction_mod_one(Fraction(constant))
    coefficient = Fraction(coefficient)
    if coefficient == 0:
        return _fraction_json(constant)
    term = _variable_fraction_text(coefficient)
    if constant == 0:
        return term
    if term.startswith("-"):
        return f"{_fraction_json(constant)}{term}"
    return f"{_fraction_json(constant)}+{term}"


def _line_coordinate_text(entry: dict[str, Any]) -> str:
    kv = _geometry_kv(entry)
    if int(kv.get("nfree", entry.get("nfree", -1))) != 1:
        raise ValueError(f"k-vector entry {entry.get('label')!r} is not a line")
    constants = kv.get("constant_vector", [])
    if len(constants) != 3:
        raise ValueError(f"k-vector line {entry.get('label')!r} does not have three constants")
    origin = tuple(Fraction(str(value)) for value in constants)
    direction = _line_direction_from_kv(kv)
    for value in direction:
        if value:
            if value < 0:
                direction = tuple(-component for component in direction)
            break
    return "(" + ",".join(
        _line_coordinate_component_text(origin[idx], direction[idx]) for idx in range(3)
    ) + ")"


def _fraction_coordinate_text(coords: tuple[Fraction, Fraction, Fraction]) -> str:
    return "(" + ", ".join(_fraction_json(value) for value in coords) + ")"


def _compact_fraction_coordinate_text(coords: tuple[Fraction, Fraction, Fraction]) -> str:
    return "(" + ",".join(_fraction_json(value) for value in coords) + ")"


def _bandpath_group_type(tqc_result: dict[str, Any]) -> str:
    group_dir = Path(tqc_result["output_dir"])
    if (group_dir / "double_bs.json").exists():
        return "double"
    for group_type in _tqc_result_group_types(tqc_result):
        if (group_dir / f"{group_type}_bs.json").exists():
            return str(group_type)
    raise FileNotFoundError(f"No *_bs.json file found under {group_dir}")


def _extend_k_symbols_for_points(
    *,
    k_symbol_by_label: dict[str, str],
    point_entries: dict[str, dict[str, Any]],
    needed_labels: set[str],
) -> dict[str, str]:
    symbols = dict(k_symbol_by_label)
    coordinate_symbols: dict[tuple[Fraction, Fraction, Fraction], str] = {}
    for label, symbol in symbols.items():
        entry = point_entries.get(label)
        if entry is not None:
            coordinate_symbols.setdefault(_point_coords_from_geometry(entry), symbol)

    def next_symbol() -> str:
        used = set(symbols.values())
        index = 1
        while _letter_k_symbol(index) in used:
            index += 1
        return _letter_k_symbol(index)

    def sort_key(label: str) -> tuple[object, ...]:
        coords = _point_coords_from_geometry(point_entries[label])
        return (tuple(float(value) for value in coords), _label_sort_key(label))

    for label in sorted(needed_labels, key=sort_key):
        if label in symbols:
            continue
        coords = _point_coords_from_geometry(point_entries[label])
        symbol = coordinate_symbols.get(coords)
        if symbol is None:
            symbol = next_symbol()
            coordinate_symbols[coords] = symbol
        symbols[label] = symbol
    return symbols


def _band_node_sort_key(coords: tuple[Fraction, Fraction, Fraction]) -> tuple[Fraction, Fraction, Fraction]:
    return coords


def _band_segment_sort_key(segment: dict[str, Any]) -> tuple[object, ...]:
    start = segment["start_coords"]
    end = segment["end_coords"]
    ordered_nodes = sorted((start, end), key=_band_node_sort_key)
    return (ordered_nodes[0], ordered_nodes[1], _label_sort_key(str(segment["line_label"])))


def _flip_band_segment(segment: dict[str, Any]) -> dict[str, Any]:
    flipped = dict(segment)
    flipped["start_label"], flipped["end_label"] = segment["end_label"], segment["start_label"]
    flipped["start_coords"], flipped["end_coords"] = segment["end_coords"], segment["start_coords"]
    return flipped


def _orient_band_segment(
    segment: dict[str, Any],
    start_coords: tuple[Fraction, Fraction, Fraction],
    end_coords: tuple[Fraction, Fraction, Fraction],
) -> dict[str, Any]:
    if segment["start_coords"] == start_coords and segment["end_coords"] == end_coords:
        return dict(segment)
    if segment["start_coords"] == end_coords and segment["end_coords"] == start_coords:
        return _flip_band_segment(segment)
    raise ValueError(f"cannot orient line segment {segment['line_label']!r} between requested endpoints")


def _band_segment_components(segments: list[dict[str, Any]]) -> list[list[int]]:
    return _band_components_for_edge_ids(list(range(len(segments))), segments)


def _band_components_for_edge_ids(
    edge_ids: list[int],
    segments: list[dict[str, Any]],
) -> list[list[int]]:
    node_to_edges: dict[tuple[Fraction, Fraction, Fraction], set[int]] = {}
    for edge_id in edge_ids:
        segment = segments[edge_id]
        node_to_edges.setdefault(segment["start_coords"], set()).add(edge_id)
        node_to_edges.setdefault(segment["end_coords"], set()).add(edge_id)

    remaining = set(edge_ids)
    components: list[list[int]] = []
    while remaining:
        seed = min(remaining, key=lambda edge_id: _band_segment_sort_key(segments[edge_id]))
        component: set[int] = set()
        seen_nodes: set[tuple[Fraction, Fraction, Fraction]] = set()
        stack = [segments[seed]["start_coords"], segments[seed]["end_coords"]]
        while stack:
            node = stack.pop()
            if node in seen_nodes:
                continue
            seen_nodes.add(node)
            for edge_id in node_to_edges.get(node, set()):
                if edge_id not in component:
                    component.add(edge_id)
                    stack.append(segments[edge_id]["start_coords"])
                    stack.append(segments[edge_id]["end_coords"])
        remaining.difference_update(component)
        components.append(sorted(component, key=lambda edge_id: _band_segment_sort_key(segments[edge_id])))
    return sorted(
        components,
        key=lambda component: min(_band_segment_sort_key(segments[edge_id]) for edge_id in component),
    )


def _band_min_trail_count_for_edge_ids(
    edge_ids: list[int] | set[int],
    segments: list[dict[str, Any]],
) -> int:
    if not edge_ids:
        return 0
    count = 0
    for component in _band_components_for_edge_ids(list(edge_ids), segments):
        degree: dict[tuple[Fraction, Fraction, Fraction], int] = {}
        for edge_id in component:
            start = segments[edge_id]["start_coords"]
            end = segments[edge_id]["end_coords"]
            degree[start] = degree.get(start, 0) + 1
            degree[end] = degree.get(end, 0) + 1
        odd_count = sum(1 for value in degree.values() if value % 2)
        count += max(1, odd_count // 2)
    return count


def _component_band_trails(
    edge_ids: list[int],
    segments: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    edge_endpoints: dict[int, tuple[tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]] = {}
    degree: dict[tuple[Fraction, Fraction, Fraction], int] = {}
    nodes: set[tuple[Fraction, Fraction, Fraction]] = set()
    for edge_id in edge_ids:
        start = segments[edge_id]["start_coords"]
        end = segments[edge_id]["end_coords"]
        edge_endpoints[edge_id] = (start, end)
        nodes.update((start, end))
        degree[start] = degree.get(start, 0) + 1
        degree[end] = degree.get(end, 0) + 1

    odd_nodes = sorted((node for node, value in degree.items() if value % 2), key=_band_node_sort_key)
    fake_edges: set[int] = set()
    fake_edge_id = -1
    for left, right in _compat.strict_zip(odd_nodes[0::2], odd_nodes[1::2]):
        edge_endpoints[fake_edge_id] = (left, right)
        fake_edges.add(fake_edge_id)
        fake_edge_id -= 1

    adjacency: dict[tuple[Fraction, Fraction, Fraction], list[tuple[tuple[Fraction, Fraction, Fraction], int]]] = {}
    for edge_id, (start, end) in edge_endpoints.items():
        adjacency.setdefault(start, []).append((end, edge_id))
        adjacency.setdefault(end, []).append((start, edge_id))
    for items in adjacency.values():
        items.sort(key=lambda item: (_band_node_sort_key(item[0]), item[1]), reverse=True)

    start_node = odd_nodes[0] if odd_nodes else min(nodes, key=_band_node_sort_key)
    used_edges: set[int] = set()
    stack: list[
        tuple[
            tuple[Fraction, Fraction, Fraction],
            tuple[int, tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]] | None,
        ]
    ] = [(start_node, None)]
    circuit: list[tuple[int, tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]] = []
    while stack:
        node, incoming = stack[-1]
        while adjacency.get(node) and adjacency[node][-1][1] in used_edges:
            adjacency[node].pop()
        if adjacency.get(node):
            next_node, edge_id = adjacency[node].pop()
            if edge_id in used_edges:
                continue
            used_edges.add(edge_id)
            stack.append((next_node, (edge_id, node, next_node)))
        else:
            _node, incoming = stack.pop()
            if incoming is not None:
                circuit.append(incoming)

    if len(used_edges) != len(edge_endpoints):
        raise ValueError("failed to order band path segments into continuous trails")
    circuit.reverse()

    if fake_edges:
        first_fake = next(index for index, item in enumerate(circuit) if item[0] in fake_edges)
        circuit = circuit[first_fake + 1 :] + circuit[: first_fake + 1]

    trails: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for edge_id, start, end in circuit:
        if edge_id in fake_edges:
            if current:
                trails.append(current)
                current = []
            continue
        current.append(_orient_band_segment(segments[edge_id], start, end))
    if current:
        trails.append(current)
    return trails


def _band_path_preference_key(
    path: list[tuple[int, tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]],
    segments: list[dict[str, Any]],
) -> tuple[object, ...]:
    if not path:
        return ()
    return (
        path[0][1],
        tuple(_label_sort_key(str(segments[edge_id]["line_label"])) for edge_id, _start, _end in path),
        tuple(step[2] for step in path),
    )


def _find_longest_left_band_trail(
    edge_ids: list[int],
    segments: list[dict[str, Any]],
    remaining_trail_slots: int,
) -> list[dict[str, Any]] | None:
    edge_set = set(edge_ids)
    adjacency: dict[tuple[Fraction, Fraction, Fraction], list[tuple[tuple[Fraction, Fraction, Fraction], int]]] = {}
    for edge_id in edge_ids:
        start = segments[edge_id]["start_coords"]
        end = segments[edge_id]["end_coords"]
        adjacency.setdefault(start, []).append((end, edge_id))
        adjacency.setdefault(end, []).append((start, edge_id))
    for node, items in adjacency.items():
        items.sort(
            key=lambda item: (
                _label_sort_key(str(segments[item[1]]["line_label"])),
                _band_node_sort_key(item[0]),
            )
        )

    best_path: list[
        tuple[int, tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]
    ] = []
    visit_count = 0
    visit_limit = 250000

    def better(
        path: list[tuple[int, tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]],
    ) -> bool:
        if len(path) > len(best_path):
            return True
        if len(path) < len(best_path):
            return False
        return _band_path_preference_key(path, segments) < _band_path_preference_key(best_path, segments)

    def dfs(
        node: tuple[Fraction, Fraction, Fraction],
        used_edges: set[int],
        path: list[tuple[int, tuple[Fraction, Fraction, Fraction], tuple[Fraction, Fraction, Fraction]]],
    ) -> None:
        nonlocal best_path, visit_count
        visit_count += 1
        if visit_count > visit_limit:
            raise RuntimeError("band trail search limit reached")
        if len(path) + len(edge_set) - len(used_edges) < len(best_path):
            return
        if path:
            remaining_edges = edge_set.difference(used_edges)
            if _band_min_trail_count_for_edge_ids(remaining_edges, segments) <= remaining_trail_slots:
                if better(path):
                    best_path = list(path)
        for next_node, edge_id in adjacency.get(node, []):
            if edge_id in used_edges:
                continue
            used_edges.add(edge_id)
            path.append((edge_id, node, next_node))
            dfs(next_node, used_edges, path)
            path.pop()
            used_edges.remove(edge_id)

    try:
        for start_node in sorted(adjacency, key=_band_node_sort_key):
            dfs(start_node, set(), [])
    except RuntimeError:
        return None

    if not best_path:
        return None
    return [
        _orient_band_segment(segments[edge_id], start, end)
        for edge_id, start, end in best_path
    ]


def _longest_first_band_trails(
    edge_ids: list[int],
    segments: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    if not edge_ids:
        return []
    if len(edge_ids) > EXACT_BAND_TRAIL_ORDER_LIMIT:
        trails: list[list[dict[str, Any]]] = []
        for component in _band_components_for_edge_ids(edge_ids, segments):
            trails.extend(_component_band_trails(component, segments))
        return sorted(trails, key=lambda trail: (-len(trail), _trail_sort_options(trail)[0]))

    trail_count = _band_min_trail_count_for_edge_ids(edge_ids, segments)
    if trail_count <= 1:
        trails: list[list[dict[str, Any]]] = []
        for component in _band_components_for_edge_ids(edge_ids, segments):
            trails.extend(_component_band_trails(component, segments))
        return trails

    first_trail = _find_longest_left_band_trail(
        edge_ids,
        segments,
        remaining_trail_slots=trail_count - 1,
    )
    if not first_trail:
        trails = []
        for component in _band_components_for_edge_ids(edge_ids, segments):
            trails.extend(_component_band_trails(component, segments))
        return sorted(trails, key=lambda trail: (-len(trail), _trail_sort_options(trail)[0]))

    used_edge_labels = {str(segment["line_label"]) for segment in first_trail}
    remaining_edges = [
        edge_id
        for edge_id in edge_ids
        if str(segments[edge_id]["line_label"]) not in used_edge_labels
    ]
    return [first_trail] + _longest_first_band_trails(remaining_edges, segments)


def _trail_sort_options(
    trail: list[dict[str, Any]],
) -> tuple[
    tuple[object, ...],
    tuple[object, ...],
]:
    first = trail[0]
    last = trail[-1]
    forward_key = (
        first["start_coords"],
        last["end_coords"],
        _label_sort_key(str(first["line_label"])),
    )
    backward_key = (
        last["end_coords"],
        first["start_coords"],
        _label_sort_key(str(last["line_label"])),
    )
    return forward_key, backward_key


def _flip_band_trail(trail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_flip_band_segment(segment) for segment in reversed(trail)]


def _order_band_trails_for_continuity(trails: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    remaining = [trail for trail in trails if trail]
    ordered: list[list[dict[str, Any]]] = []
    while remaining:
        if not ordered:
            best_index = 0
            best_reverse = False
            best_key: tuple[object, ...] | None = None
            for index, trail in enumerate(remaining):
                forward_key, backward_key = _trail_sort_options(trail)
                for reverse, key in ((False, forward_key), (True, backward_key)):
                    if best_key is None or key < best_key:
                        best_index = index
                        best_reverse = reverse
                        best_key = key
        else:
            end_coords = ordered[-1][-1]["end_coords"]
            best_index = 0
            best_reverse = False
            best_key: tuple[object, ...] | None = None
            for index, trail in enumerate(remaining):
                candidates: list[tuple[bool, tuple[object, ...]]] = []
                if trail[0]["start_coords"] == end_coords:
                    candidates.append((False, _trail_sort_options(trail)[0]))
                if trail[-1]["end_coords"] == end_coords:
                    candidates.append((True, _trail_sort_options(trail)[1]))
                for reverse, key in candidates:
                    if best_key is None or key < best_key:
                        best_index = index
                        best_reverse = reverse
                        best_key = key
            if best_key is None:
                for index, trail in enumerate(remaining):
                    forward_key, backward_key = _trail_sort_options(trail)
                    for reverse, key in ((False, forward_key), (True, backward_key)):
                        if best_key is None or key < best_key:
                            best_index = index
                            best_reverse = reverse
                            best_key = key
        trail = remaining.pop(best_index)
        ordered.append(_flip_band_trail(trail) if best_reverse else trail)
    return ordered


def _order_band_segments_for_continuity(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered_trails = _longest_first_band_trails(list(range(len(segments))), segments)
    ordered_segments: list[dict[str, Any]] = []
    for trail in ordered_trails:
        ordered_segments.extend(trail)
    return ordered_segments


def write_line_band_kpoints(
    *,
    tqc_result: dict[str, Any],
    output_dir: Path,
    kpoints_name: str,
    k_symbol_by_label: dict[str, str],
    points_per_segment: int = BAND_KPOINTS_POINTS,
) -> dict[str, Any]:
    group_dir = Path(tqc_result["output_dir"])
    group_type = _bandpath_group_type(tqc_result)
    geometry = _load_json(group_dir / "geometry.json")
    bs_data = _load_json(group_dir / f"{group_type}_bs.json")
    kpoints_path = output_dir / kpoints_name
    none_path = output_dir / f"{kpoints_name}.none"

    geometry_entries = {str(entry["label"]): entry for entry in geometry.get("k_labels", [])}
    point_entries = {
        label: entry for label, entry in geometry_entries.items() if int(entry.get("nfree", -1)) == 0
    }
    line_entries = {
        label: entry for label, entry in geometry_entries.items() if int(entry.get("nfree", -1)) == 1
    }
    point_by_coord = {_point_coords_from_geometry(entry): label for label, entry in point_entries.items()}
    cells = bs_data.get("cells", [])
    if not isinstance(cells, list):
        raise ValueError(f"{group_type}_bs.json does not contain a cells list")

    selected_cells: dict[str, dict[str, Any]] = {}
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        if int(cell.get("nfree", -1)) != 1:
            continue
        if not bool(cell.get("is_canonical_arm", False)):
            continue
        if int(cell.get("segment_index", -1)) != 1:
            continue
        label = str(cell.get("k_label") or "")
        if not label:
            raise ValueError("line cell is missing k_label")
        if label in selected_cells:
            raise ValueError(f"multiple canonical first segments found for {label}")
        selected_cells[label] = cell

    endpoint_labels: set[str] = set()
    segments: list[dict[str, Any]] = []
    for line_label in sorted(line_entries, key=_label_sort_key):
        cell = selected_cells.get(line_label)
        if cell is None:
            raise ValueError(f"missing canonical first line segment for {line_label}")
        start = Fraction(str(cell.get("interval_start")))
        end = Fraction(str(cell.get("interval_end")))
        if start == end:
            continue
        line = line_entries[line_label]
        start_coords = _line_point_at_parameter(line, start)
        end_coords = _line_point_at_parameter(line, end)
        try:
            start_label = point_by_coord[start_coords]
            end_label = point_by_coord[end_coords]
        except KeyError as exc:
            raise ValueError(
                f"line {line_label} endpoint {exc.args[0]} does not match any point k-vector"
            ) from exc
        endpoint_labels.update((start_label, end_label))
        segments.append(
            {
                "line_label": line_label,
                "start_label": start_label,
                "end_label": end_label,
                "start_coords": start_coords,
                "end_coords": end_coords,
            }
        )

    segments = _order_band_segments_for_continuity(segments)

    if not segments:
        if kpoints_path.exists():
            kpoints_path.unlink()
        none_path.write_text(
            "No canonical one-dimensional high-symmetry k-vector segment was found.\n",
            encoding="utf-8",
        )
        return {"kpoints_path": None, "empty_note_path": str(none_path), "segment_count": 0}

    symbols = _extend_k_symbols_for_points(
        k_symbol_by_label=k_symbol_by_label,
        point_entries=point_entries,
        needed_labels=endpoint_labels,
    )
    if none_path.exists():
        none_path.unlink()

    lines = [
        "IRSSG material-operation high-symmetry line path",
        str(int(points_per_segment)),
        "Line-mode",
        "Reciprocal",
    ]
    for idx, segment in enumerate(segments, start=1):
        start_coords = segment["start_coords"]
        end_coords = segment["end_coords"]
        start_symbol = symbols[segment["start_label"]]
        end_symbol = symbols[segment["end_label"]]
        relation = (
            f"{start_symbol}{_compact_fraction_coordinate_text(start_coords)}-"
            f"l{idx}{_line_coordinate_text(line_entries[segment['line_label']])}-"
            f"{end_symbol}{_compact_fraction_coordinate_text(end_coords)}"
        )
        lines.append(
            f"{_format_kpoint_coord(start_coords[0]):>16} "
            f"{_format_kpoint_coord(start_coords[1]):>16} "
            f"{_format_kpoint_coord(start_coords[2]):>16} ! {relation}"
        )
        lines.append(
            f"{_format_kpoint_coord(end_coords[0]):>16} "
            f"{_format_kpoint_coord(end_coords[1]):>16} "
            f"{_format_kpoint_coord(end_coords[2]):>16} ! {relation}"
        )
        lines.append("")
    kpoints_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"kpoints_path": str(kpoints_path), "empty_note_path": None, "segment_count": len(segments)}


def remove_kpoints_outputs(output_dir: Path, prefixes: list[str]) -> None:
    for prefix in prefixes:
        for path in kpoints_output_paths(output_dir, prefix):
            if path.exists():
                path.unlink()


def remove_file_if_present(path: Path) -> None:
    if path.exists():
        path.unlink()


def remove_stale_default_outputs(_output_dir: Path) -> None:
    return None


def remove_internal_irssg_work_dir(work_dir: Path, target_dir: Path) -> bool:
    try:
        resolved_work_dir = work_dir.resolve()
        resolved_target_dir = target_dir.resolve()
    except OSError:
        return False
    if resolved_work_dir == resolved_target_dir:
        return False
    if work_dir.name == "irssg" and work_dir.exists():
        shutil.rmtree(work_dir)
        return True
    return False


def resolve_unified_worker_count(
    workers: int,
    *deprecated_worker_counts: int | None,
) -> int:
    provided_worker_counts = [int(value) for value in deprecated_worker_counts if value is not None]
    if provided_worker_counts:
        if len(set(provided_worker_counts)) != 1:
            raise SystemExit("Use one unified --workers value; separate worker counts are no longer supported.")
        requested_worker_count = provided_worker_counts[0]
        if int(workers) != 1 and int(workers) != requested_worker_count:
            raise SystemExit("Use one unified --workers value; separate worker counts are no longer supported.")
        return max(1, requested_worker_count if int(workers) == 1 else int(workers))
    return max(1, int(workers))


def _magnetic_flat_summary_fields(magnetic_topology: dict[str, Any]) -> dict[str, Any]:
    return {
        "msg_operations_json": magnetic_topology["operations_json"],
        "msg_material_operation_table": magnetic_topology["material_operation_table"],
        "msg_material_operations_json": magnetic_topology["material_operations_json"],
        "msg_material_operation_label": magnetic_topology["material_operation_label"],
        "msg_required_k_representations_json": magnetic_topology["required_k_representations_json"],
        "msg_representation_table_json": magnetic_topology["representation_table_json"],
        "msg_compatibility_requirements_json": magnetic_topology["compatibility_requirements_json"],
        "msg_compatibility_multiplicities_template_json": magnetic_topology[
            "compatibility_multiplicities_template_json"
        ],
        "msg_compatibility_summary": magnetic_topology["compatibility_summary"],
        "msg_web_compatibility_requirements_json": magnetic_topology["web_compatibility_requirements_json"],
        "msg_web_compatibility_summary": magnetic_topology["web_compatibility_summary"],
        "msg_web_analysis_kpoints_json": magnetic_topology["web_analysis_kpoints_json"],
        "msg_web_analysis_kpoints_path": magnetic_topology["web_analysis_kpoints_path"],
        "msg_web_analysis_kpoints_empty_note": magnetic_topology["web_analysis_kpoints_empty_note"],
        "msg_web_analysis_kpoints_summary": magnetic_topology["web_analysis_kpoints_summary"],
        "msg_analysis_kpoints_json": magnetic_topology["analysis_kpoints_json"],
        "msg_analysis_kpoints_path": magnetic_topology["analysis_kpoints_path"],
        "msg_analysis_kpoints_empty_note": magnetic_topology["analysis_kpoints_empty_note"],
        "msg_analysis_kpoints_summary": magnetic_topology["analysis_kpoints_summary"],
        "msg_classification": magnetic_topology["classification"],
    }


def remove_default_material_topology_files(
    *,
    output_dir: Path,
    spin_topology: dict[str, Any],
    magnetic_topology: dict[str, Any],
) -> None:
    remove_file_if_present(output_dir / "summary.json")
    for topology in (spin_topology, magnetic_topology):
        for key in (
            "operations_json",
            "material_operation_table",
            "material_operations_json",
            "required_k_representations_json",
            "compatibility_requirements_json",
            "compatibility_multiplicities_template_json",
            "web_compatibility_requirements_json",
            "web_analysis_kpoints_json",
            "web_analysis_kpoints_empty_note",
            "analysis_kpoints_json",
            "analysis_kpoints_empty_note",
        ):
            value = topology.get(key)
            if value:
                remove_file_if_present(Path(str(value)))
        representation_tables = topology.get("representation_table_json") or {}
        if isinstance(representation_tables, dict):
            for value in representation_tables.values():
                if value:
                    remove_file_if_present(Path(str(value)))


def run_irssg_operation_topology(
    *,
    operation_kind: str,
    data_path: Path,
    operations_json_path: Path,
    material_operation_table_path: Path,
    tqc_operations_path: Path,
    tqc_out_root: Path,
    representation_table_dir: Path,
    representation_table_prefix: str,
    required_k_path: Path,
    kpoints_prefix: str,
    compatibility_path: Path,
    compatibility_kpoints_prefix: str,
    analysis_kpoints_prefix: str,
    band_kpoints_name: str,
    web_compatibility_path: Path,
    web_analysis_kpoints_prefix: str,
    irssg_run: IrssgRun,
    tqc_source: Path,
    python: str,
    save_c_json: bool,
    write_web_json: bool,
    html_out: Path | None,
    workers: int,
    group_types: tuple[str, ...],
    detail: bool,
) -> dict[str, Any]:
    write_detail_web_outputs = bool(detail and write_web_json)
    operations_payload = write_irssg_operations_json(data_path, operations_json_path, irssg_run)
    material_operation_table, material_operation_label = write_material_operation_table_from_irssg(
        output_path=material_operation_table_path,
        data_path=data_path,
        irssg_run=irssg_run,
        tqc_source=tqc_source,
        operation_kind=operation_kind,
    )
    tqc_ops = write_material_operations_json(
        material_operation_label,
        tqc_source=tqc_source,
        material_operation_table_path=material_operation_table,
        output_path=tqc_operations_path,
    )
    tqc_result = run_tqc_classification(
        material_operation_label,
        tqc_source=tqc_source,
        material_operation_table_path=material_operation_table,
        out_root=tqc_out_root,
        python=python,
        save_c_json=save_c_json,
        write_web_json=write_detail_web_outputs,
        keep_intermediate=True,
        html_out=html_out,
        workers=workers,
        group_types=group_types,
    )
    tqc_result["operation_kind"] = operation_kind
    k_symbol_by_label = _operation_letter_k_symbols(tqc_result)
    required_k = write_required_k_representations(
        tqc_result=tqc_result,
        output_path=required_k_path,
        k_symbol_by_label=k_symbol_by_label,
    )
    compatibility = write_compatibility_requirements(
        tqc_result=tqc_result,
        output_path=compatibility_path,
        k_symbol_by_label=k_symbol_by_label,
    )
    web_compatibility: dict[str, Any] | None = None
    web_kpoints: dict[str, Any] | None = None
    if write_detail_web_outputs:
        web_compatibility = write_web_compatibility_requirements(
            tqc_result=tqc_result,
            output_path=web_compatibility_path,
            k_symbol_by_label=k_symbol_by_label,
        )
        web_kpoints = write_required_kpoints(
            required_k=web_compatibility,
            output_dir=web_compatibility_path.parent,
            name_prefix=web_analysis_kpoints_prefix,
            purpose="web-layer compatibility check",
        )
    else:
        remove_file_if_present(web_compatibility_path)
        remove_kpoints_outputs(web_compatibility_path.parent, [web_analysis_kpoints_prefix])
    combined_k = merge_representation_k_requirements(
        topology_required=required_k,
        compatibility_required=compatibility,
    )
    combined_kpoints = write_required_kpoints(
        required_k=combined_k,
        output_dir=required_k_path.parent,
        name_prefix=analysis_kpoints_prefix,
        purpose="topology indicator and compatibility check",
    )
    write_line_band_kpoints(
        tqc_result=tqc_result,
        output_dir=required_k_path.parent,
        kpoints_name=band_kpoints_name,
        k_symbol_by_label=k_symbol_by_label,
    )
    remove_kpoints_outputs(required_k_path.parent, [kpoints_prefix, compatibility_kpoints_prefix])
    compatibility_template_path = (
        compatibility_path.parent / f"{compatibility_kpoints_prefix}_multiplicities_template.json"
    )
    compatibility_template_json: str | None = None
    if detail:
        write_compatibility_multiplicity_template(
            compatibility=compatibility,
            output_path=compatibility_template_path,
        )
        compatibility_template_json = str(compatibility_template_path)
    else:
        remove_file_if_present(compatibility_template_path)
    representation_table_json = write_representation_tables(
        tqc_result=tqc_result,
        output_dir=representation_table_dir,
        table_prefix=representation_table_prefix,
        active_group_types=group_types,
    )
    representation_payloads = _json_payloads_from_paths(representation_table_json)
    removed_detail_files: list[str] = []
    material_operation_table_retained = True
    tqc_operations_retained = True
    if not detail and tqc_result.get("status") == "ok":
        removed_detail_files.extend(
            prune_successful_topology_details(
                tqc_result=tqc_result,
                active_group_types=group_types,
                save_c_json=save_c_json,
            )
        )
        if _unlink_if_present(material_operation_table):
            removed_detail_files.append(str(material_operation_table))
            material_operation_table_retained = False
        if _unlink_if_present(tqc_operations_path):
            removed_detail_files.append(str(tqc_operations_path))
            tqc_operations_retained = False
    classification_summary = dict(tqc_result)
    if not detail and tqc_result.get("status") == "ok":
        classification_summary["output_dir"] = None
        classification_summary["internal_output_dir_retained"] = False
    else:
        classification_summary["internal_output_dir_retained"] = True
    return {
        "operation_kind": operation_kind,
        "data_file": str(data_path.resolve()),
        "operations_json": str(operations_json_path),
        "irssg_operation_count": operations_payload["operation_count"],
        "material_operation_table": str(material_operation_table) if material_operation_table_retained else None,
        "material_operation_table_retained": material_operation_table_retained,
        "material_operation_label": material_operation_label,
        "material_operations_json": str(tqc_operations_path) if tqc_operations_retained else None,
        "material_operations_json_retained": tqc_operations_retained,
        "material_operation_count": tqc_ops["operation_count"],
        "detail_outputs_retained": bool(detail),
        "removed_detail_file_count": len(removed_detail_files),
        "representation_table_json": representation_table_json,
        "required_k_representations_json": str(required_k_path),
        "compatibility_requirements_json": str(compatibility_path),
        "compatibility_multiplicities_template_json": compatibility_template_json,
        "web_compatibility_requirements_json": str(web_compatibility_path) if web_compatibility is not None else None,
        "web_analysis_kpoints_json": (
            str(kpoints_output_paths(web_compatibility_path.parent, web_analysis_kpoints_prefix)[2])
            if web_kpoints is not None
            else None
        ),
        "web_analysis_kpoints_path": web_kpoints.get("kpoints_path") if web_kpoints is not None else None,
        "web_analysis_kpoints_empty_note": web_kpoints.get("empty_note_path") if web_kpoints is not None else None,
        "analysis_kpoints_json": str(kpoints_output_paths(required_k_path.parent, analysis_kpoints_prefix)[2]),
        "analysis_kpoints_path": combined_kpoints.get("kpoints_path"),
        "analysis_kpoints_empty_note": combined_kpoints.get("empty_note_path"),
        "web_analysis_kpoints_summary": {
            "point_count": web_kpoints.get("point_count") if web_kpoints is not None else None,
        },
        "web_compatibility_summary": {
            group_type: {
                "required_k_count": data.get("required_k_count"),
                "web_endpoint_k_count": len(data.get("web_endpoint_k_labels", []) or []),
                "dbandrep_compatibility_row_count": len(data.get("dbandrep_compatibility_rows", []) or []),
                "dbandrep_display_row_count": len(data.get("dbandrep_display_rows", []) or []),
            }
            for group_type, data in (web_compatibility or {}).get("k_representations", {}).items()
        },
        "analysis_kpoints_summary": {
            "point_count": combined_kpoints.get("point_count"),
            "source_required_k_counts": {
                group_type: data.get("source_required_k_counts")
                for group_type, data in combined_k.get("k_representations", {}).items()
            },
        },
        "compatibility_summary": {
            group_type: {
                "required_k_count": data.get("required_k_count"),
                "basis_column_count": data.get("compatibility_check", {}).get("basis_column_count"),
            }
            for group_type, data in compatibility.get("k_representations", {}).items()
        },
        "required_k_summary": {
            group_type: {
                "indicator_group": data.get("indicator_group"),
                "indicator_expressions": list(data.get("indicator_expressions", []) or []),
                "required_k_count": data.get("required_k_count"),
            }
            for group_type, data in required_k.get("k_representations", {}).items()
        },
        "classification": classification_summary,
        "_material_topology_data": {
            "operation_kind": operation_kind,
            "classification": classification_summary,
            "operations": operations_payload,
            "material_operations": tqc_ops,
            "representation_tables": representation_payloads,
            "required_k_representations": required_k,
            "compatibility_requirements": compatibility,
            "analysis_kpoints": combined_kpoints,
            "k_symbol_by_label": k_symbol_by_label,
        },
    }


def classify_material(args: argparse.Namespace) -> dict[str, Any]:
    tqc_source = args.tqc_source.expanduser().resolve()
    if not (tqc_source / "run_identify_label_batch.py").exists():
        raise FileNotFoundError(f"Not a TQC operation-table directory: {tqc_source}")
    input_file = (args.structure or args.input).expanduser().resolve()
    if not input_file.exists():
        raise FileNotFoundError(f"Input structure not found: {input_file}")

    irssg_source = args.irssg_source.expanduser().resolve() if args.irssg_source else _default_irssg_source(tqc_source)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.incar is not None and not args.standardize:
        raise ValueError("--incar requires --standardize")
    allowed = {input_file}
    if args.incar is not None:
        allowed.add(args.incar.resolve(strict=True))
    for child in output_dir.iterdir():
        if child.resolve() not in allowed:
            raise FileExistsError(f"Choose a new output directory: {child}")
    for name in SSG_OUTPUT_FILES:
        if os.path.lexists(Path.cwd() / name):
            raise FileExistsError(f"Use a fresh working directory: {name}")
    worker_count = resolve_unified_worker_count(
        args.workers,
        args.rep_workers,
        args.ebr_workers,
        args.cell_workers,
    )
    group_types = _selected_group_types(args.group_type)

    def identify(path, folder, standardize=False):
        return run_irssg_ssg(path, work_dir=output_dir / folder, tolerance=args.tolerance,
                            magtolerance=args.magtolerance, standardize=standardize,
                            python=args.python, irssg_source=irssg_source, incar=args.incar)
    spin_file = soc_file = input_file
    frames = None
    if args.standardize:
        q = identify(input_file, "standard", True)
        directory = Path(q.work_dir)
        spin_file, soc_file, frames = _paired_frames(directory / "SPOSCAR", directory)
    elif input_file.name in ("SPOSCAR", "SPOSCAR.symm"):
        spin_file, soc_file, frames = _paired_frames(input_file, input_file.parent)
    irssg_run = identify(spin_file, "irssg")
    soc_run = irssg_run if frames is None else identify(soc_file, "soc_operations")
    if frames is not None:
        if irssg_run.ssg_number != frames["ssg"] or soc_run.ssg_number != frames["ssg"]:
            raise ValueError("Reidentified SSG differs between the two standardized frames")
    ssg_outputs = mirror_ssg_outputs(Path(irssg_run.work_dir), Path.cwd(), Path(soc_run.work_dir))
    material_irssg_run = replace(
        irssg_run, msg_number=soc_run.msg_number, msg_symbol=soc_run.msg_symbol,
        work_dir=str(Path.cwd().resolve()),
        stdout=str((Path.cwd() / "ssg.out").resolve()),
        stderr=str((Path.cwd() / "ssg.err").resolve()),
    )
    replay_ssg_screen_output(material_irssg_run, json_stdout=bool(args.json))

    html_out = args.html_out.expanduser().resolve() if args.html_out else None

    spin_topology = run_irssg_operation_topology(
        **_operation_topology_paths(output_dir, SPIN_OPERATION_KIND),
        irssg_run=material_irssg_run,
        tqc_source=tqc_source,
        python=args.python,
        save_c_json=args.save_c_json,
        write_web_json=args.write_web_json,
        html_out=html_out,
        workers=worker_count,
        group_types=group_types,
        detail=args.detail,
    )
    magnetic_topology = run_irssg_operation_topology(
        **_operation_topology_paths(output_dir, MAGNETIC_OPERATION_KIND),
        irssg_run=material_irssg_run if frames is None else soc_run,
        tqc_source=tqc_source,
        python=args.python,
        save_c_json=args.save_c_json,
        write_web_json=args.write_web_json,
        html_out=html_out,
        workers=worker_count,
        group_types=group_types,
        detail=args.detail,
    )
    spin_material_data = spin_topology.pop("_material_topology_data")
    magnetic_material_data = magnetic_topology.pop("_material_topology_data")
    internal_irssg_removed = False
    if not args.detail:
        internal_irssg_removed = remove_internal_irssg_work_dir(Path(irssg_run.work_dir), Path.cwd())
    ssg_outputs["internal_work_dir"] = str(Path(irssg_run.work_dir).resolve())
    ssg_outputs["internal_work_dir_retained"] = not internal_irssg_removed

    summary = {
        "input_file": str(input_file),
        "output_dir": str(output_dir),
        "material_topology_data": str((output_dir / MATERIAL_TOPOLOGY_DATA_NAME).resolve()),
        "tqc_source": str(tqc_source),
        "irssg_source": str(irssg_source) if irssg_source else None,
        "material_operation_table": spin_topology["material_operation_table"],
        "irssg": asdict(material_irssg_run),
        "soc_irssg": asdict(soc_run),
        "frame_sources": {"ssg": str(spin_file), "msg": str(soc_file)},
        "standardization": frames,
        "ssg_outputs": ssg_outputs,
        "irssg_operations_json": spin_topology["operations_json"],
        "material_operations_json": spin_topology["material_operations_json"],
        "material_operation_count": spin_topology["material_operation_count"],
        "material_operation_label": spin_topology["material_operation_label"],
        "workers": worker_count,
        "group_type": args.group_type,
        "computed_group_types": list(group_types),
        "detail_outputs_retained": bool(args.detail),
        "required_k_representations_json": spin_topology["required_k_representations_json"],
        "representation_table_json": spin_topology["representation_table_json"],
        "required_k_summary": spin_topology["required_k_summary"],
        "compatibility_requirements_json": spin_topology["compatibility_requirements_json"],
        "compatibility_multiplicities_template_json": spin_topology[
            "compatibility_multiplicities_template_json"
        ],
        "compatibility_summary": spin_topology["compatibility_summary"],
        "web_compatibility_requirements_json": spin_topology["web_compatibility_requirements_json"],
        "web_compatibility_summary": spin_topology["web_compatibility_summary"],
        "web_analysis_kpoints_json": spin_topology["web_analysis_kpoints_json"],
        "web_analysis_kpoints_path": spin_topology["web_analysis_kpoints_path"],
        "web_analysis_kpoints_empty_note": spin_topology["web_analysis_kpoints_empty_note"],
        "web_analysis_kpoints_summary": spin_topology["web_analysis_kpoints_summary"],
        "analysis_kpoints_json": spin_topology["analysis_kpoints_json"],
        "analysis_kpoints_path": spin_topology["analysis_kpoints_path"],
        "analysis_kpoints_empty_note": spin_topology["analysis_kpoints_empty_note"],
        "analysis_kpoints_summary": spin_topology["analysis_kpoints_summary"],
        "classification": spin_topology["classification"],
        "spin_group_topology": spin_topology,
        "magnetic_group_topology": magnetic_topology,
        **_magnetic_flat_summary_fields(magnetic_topology),
    }
    material_topology_data_path = write_material_topology_data(
        output_dir / MATERIAL_TOPOLOGY_DATA_NAME,
        {
            "schema": "irssg_material_topology_data_v1",
            "summary": summary,
            "operations": {
                SPIN_OPERATION_KIND: spin_material_data,
                MAGNETIC_OPERATION_KIND: magnetic_material_data,
            },
        },
    )
    summary["material_topology_data"] = str(material_topology_data_path)
    if args.detail:
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        remove_default_material_topology_files(
            output_dir=output_dir,
            spin_topology=spin_topology,
            magnetic_topology=magnetic_topology,
        )
    return summary


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Identify a material SSG from POSCAR/mcif with IRSSG and run operation-table TQC classification."
    )
    parser.add_argument("input", nargs="?", type=Path, help="Input POSCAR/mcif file. Defaults to ./POSCAR when omitted.")
    parser.add_argument("-c", "--structure", type=Path, help="Input POSCAR/mcif file. Defaults to ./POSCAR when omitted.")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="Output directory. Defaults to the current directory.")
    parser.add_argument("--tqc-source", dest="tqc_source", type=Path, default=HERE)
    parser.add_argument("--irssg-source", type=Path, help="Path to the copied IRSSG source tree.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--magtolerance", type=float, default=1e-4)
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--incar", type=Path, help="Pre-SCF magnetic input for --standardize")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Unified worker count for independent representation, EBR, local-cell, and solver tasks. "
        "If --group-type all is selected, single-valued and double-valued branches still run sequentially.",
    )
    parser.add_argument(
        "--group-type",
        choices=("single", "double", "all"),
        default="double",
        help="TQC branch to compute. Default is double; use all to compute single and double sequentially.",
    )
    parser.add_argument(
        "--rep-workers",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--ebr-workers",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--cell-workers",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--save-c-json", action="store_true")
    parser.add_argument(
        "--no-web-json",
        dest="write_web_json",
        action="store_false",
        help="With --detail, skip web-layer display JSON/KPOINTS outputs.",
    )
    parser.set_defaults(write_web_json=True)
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Keep detailed TQC intermediate files, logs, material operation tables, and web/debug JSON outputs.",
    )
    parser.add_argument("--compact", dest="detail", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--html-out", type=Path, help="Optional output directory for generated self HTML pages.")
    parser.add_argument("--json", action="store_true", help="Print the full summary JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)
    if args.input is None and args.structure is None:
        default_poscar = Path("POSCAR")
        if default_poscar.exists():
            args.structure = default_poscar
        else:
            parser.error("provide an input POSCAR/mcif path, use -c/--structure, or put POSCAR in the current directory")
    summary = classify_material(args)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print("========================================")
        for title, topology in (
            ("spin-group", summary["spin_group_topology"]),
            ("magnetic-group", summary["magnetic_group_topology"]),
        ):
            for group in topology["classification"]["groups"]:
                fields = [
                    f"dBS={group['dBS']}",
                    f"dAI={group['dAI']}",
                ]
                if int(group.get("free_rank") or 0) != 0:
                    fields.append(f"free={group['free_rank']}")
                fields.append(f"symmetry indicator group={group['topology']}")
                print(
                    f"{title} {group['group_type']}: "
                    + " ".join(fields)
                )
                indicators = (
                    topology.get("required_k_summary", {})
                    .get(group["group_type"], {})
                    .get("indicator_expressions", [])
                )
                indicator_lines = [
                    _indicator_formula_text(expression)
                    for expression in indicators
                    if isinstance(expression, dict)
                ]
                print(f"{title} {group['group_type']} indicators:")
                if indicator_lines:
                    for line in indicator_lines:
                        print(f"  {line}")
                else:
                    print("  no indicator expressions")
    statuses = [
        summary["spin_group_topology"]["classification"]["status"],
        summary["magnetic_group_topology"]["classification"]["status"],
    ]
    return 0 if all(status == "ok" for status in statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
