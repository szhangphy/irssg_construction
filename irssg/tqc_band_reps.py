#!/usr/bin/env python3
"""Match IRSSG band characters to material-operation TQC representations."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import zlib
from fractions import Fraction
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from irssg import electron_filling as filling

from tqc.irssg_data import fortran_k_name, read_expanded_irssg_operations


COMPLEX_TOKEN_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?[+-](?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?i$")
SPIN_OPERATION_KIND = "ssg"
MAGNETIC_OPERATION_KIND = "msg"
OPERATION_KINDS = (SPIN_OPERATION_KIND, MAGNETIC_OPERATION_KIND)
MATERIAL_TOPOLOGY_DATA_NAME = "tqc.data"
MATERIAL_TOPOLOGY_DATA_MAGIC = b"IRSSG_MATERIAL_TOPOLOGY_DATA_V1\0"
TQC_REPRESENTATION_DATA_MAGIC = b"IRSSG_TQC_REPRESENTATION_DATA_V1\0"
OPERATION_BRANCH_CONFIG = {
    SPIN_OPERATION_KIND: {
        "topology_key": "spin_group_topology",
        "classification_summary_keys": ("classification",),
        "representation_summary_keys": ("representation_table_json", "representation_data_json"),
        "analysis_summary_keys": ("analysis_kpoints_json",),
        "required_summary_keys": ("required_k_representations_json",),
        "compatibility_summary_keys": ("compatibility_requirements_json",),
        "operations_summary_keys": ("irssg_operations_json",),
        "data_file_name": "ssg.data",
        "representation_data_name": "tqc_reps.data",
        "band_reps_name": "tqc_band_representations.json",
        "multiplicities_name": "tqc_compatibility_multiplicities.json",
    },
    MAGNETIC_OPERATION_KIND: {
        "topology_key": "magnetic_group_topology",
        "classification_summary_keys": ("msg_classification",),
        "representation_summary_keys": ("msg_representation_table_json", "msg_representation_data_json"),
        "analysis_summary_keys": ("msg_analysis_kpoints_json",),
        "required_summary_keys": ("msg_required_k_representations_json",),
        "compatibility_summary_keys": ("msg_compatibility_requirements_json",),
        "operations_summary_keys": ("msg_operations_json",),
        "data_file_name": "msg.data",
        "representation_data_name": "msg_tqc_reps.data",
        "band_reps_name": "msg_tqc_band_representations.json",
        "multiplicities_name": "msg_tqc_compatibility_multiplicities.json",
    },
}


def _operation_config(operation_kind: str) -> dict[str, Any]:
    try:
        return OPERATION_BRANCH_CONFIG[operation_kind]
    except KeyError as exc:
        raise ValueError(f"unsupported operation kind {operation_kind!r}") from exc


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value:
            return value
    return None


def _operation_data_file_name(operation_kind: str) -> str:
    return str(_operation_config(operation_kind)["data_file_name"])


def _operation_default_output_name(operation_kind: str) -> str:
    return str(_operation_config(operation_kind)["band_reps_name"])


def _operation_default_multiplicities_name(operation_kind: str) -> str:
    return str(_operation_config(operation_kind)["multiplicities_name"])


def _operation_default_representation_data_name(operation_kind: str) -> str:
    return str(_operation_config(operation_kind)["representation_data_name"])


def _debug(message: str) -> None:
    if os.environ.get("IRSSG_DEBUG"):
        sys.stderr.write(f"[irssg-tqc-reps] {message}\n")


def _error_suggestion(message: str) -> str | None:
    if "band-character decomposition failed" not in message:
        return None
    if "nelect_cutoff_completion_blocked_by_energy_gap" in message:
        return "\n".join(
            [
                "Suggested fix:",
                "  The occupied block does not decompose by itself, and the next unoccupied block is separated by an energy gap larger than -tolE.",
                "  This is not a symmetry-enforced semimetal cutoff. Check the band characters, operation table, and VASP wavefunction symmetry for the reported occupied block.",
            ]
        )
    if "nelect_cutoff_completion_missing_unoccupied_bands" in message:
        return "\n".join(
            [
                "Suggested fix:",
                "  The occupied cutoff may split a representation block, but the band run did not include enough unoccupied bands to verify the complete block.",
                "  Rerun the third step with bands above the occupied cutoff, for example use a larger -nb upper bound instead of stopping exactly at NELECT.",
            ]
        )
    if "nelect_cutoff_completion_failed" in message:
        return "\n".join(
            [
                "Suggested fix:",
                "  The occupied cutoff was tested with the available unoccupied bands, but the combined characters still do not decompose.",
                "  Check whether the VASP wavefunctions respect the symmetry, then rerun the third step with a suitable -tolE if near-degenerate occupied blocks were split.",
            ]
        )
    lines = [
        "Suggested fix:",
        "  This is an occupied-band character decomposition failure. It usually means the PW/WAVECAR characters are numerically split inside a near-degenerate band group.",
        "  Inspect the reported k point and band range, then rerun the third step with a larger -tolE only if those occupied bands should form one representation block.",
    ]
    lines.append(
        "  If the failed bands are above the Fermi level, make sure OUTCAR and EIGENVAL are in the current directory so the occupied-band cutoff can be read."
    )
    return "\n".join(lines)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_outcar_electron_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "source": str(path),
            "status": "missing_outcar",
            "nelect": None,
        }
    nelect: float | None = None
    ispin: int | None = None
    is_noncollinear: bool | None = None
    has_soc: bool | None = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = re.search(r"\bNELECT\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)", line)
        if match:
            nelect = float(match.group(1).replace("D", "E"))
        match = re.search(r"\bISPIN\s*=\s*(\d+)", line)
        if match:
            ispin = int(match.group(1))
        match = re.search(r"\bLNONCOLLINEAR\s*=\s*\.?\s*([TtFf]|TRUE|True|FALSE|False)\s*\.?", line)
        if match:
            is_noncollinear = match.group(1).upper().startswith("T")
        match = re.search(r"\bLSORBIT\s*=\s*\.?\s*([TtFf]|TRUE|True|FALSE|False)\s*\.?", line)
        if match:
            has_soc = match.group(1).upper().startswith("T")
    return {
        "source": str(path.resolve()),
        "status": "ok" if nelect is not None else "missing_nelect",
        "nelect": nelect,
        "ispin": ispin,
        "is_noncollinear": is_noncollinear,
        "has_soc": has_soc,
        "filling_policy": filling.POLICY,
    }


def _integer_from_float(value: float, *, label: str) -> int:
    rounded = int(round(float(value)))
    if abs(float(value) - rounded) > 1e-5:
        raise ValueError(f"{label} is not an integer: {value}")
    return rounded


def _occupied_band_max_for_block(electron_info, block, eigenval):
    return filling.nominal_cutoff(electron_info, block, eigenval, int(electron_info["nelect"]))


def _band_end(band: dict[str, Any]) -> int:
    return int(band["band"]) + max(1, int(band.get("ndg", 1))) - 1


def _band_topology_usage(band: dict[str, Any], occupied_band_max: int | None) -> str:
    if occupied_band_max is None:
        return "used_for_topology"
    start = int(band["band"])
    end = _band_end(band)
    if end <= occupied_band_max:
        return "used_for_topology"
    if start > occupied_band_max:
        return "above_nelect_cutoff"
    return "crosses_nelect_cutoff"


def _load_material_topology_data(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if not raw.startswith(MATERIAL_TOPOLOGY_DATA_MAGIC):
        raise ValueError(f"{path} is not an IRSSG material topology data file")
    payload = zlib.decompress(raw[len(MATERIAL_TOPOLOGY_DATA_MAGIC):])
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a topology data object")
    return data


def _write_tqc_representation_data(path: Path, payload: dict[str, Any]) -> Path:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(TQC_REPRESENTATION_DATA_MAGIC + zlib.compress(encoded, level=9))
    return path.resolve()


def _load_topology_input(path: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if path.name == MATERIAL_TOPOLOGY_DATA_NAME:
        data = _load_material_topology_data(path)
        summary = data.get("summary")
        if not isinstance(summary, dict):
            raise ValueError(f"{path} is missing summary data")
        return summary, data
    return _load_json(path), None


def _resolve_path(value: Any, base: Path) -> Path | None:
    if not value:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _path_exists(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.exists()
    except OSError:
        return False


def _complex_matrix_from_json(value: Any) -> np.ndarray:
    return np.asarray(
        [
            [_json_complex(cell) for cell in row]
            for row in value
        ],
        dtype=np.complex128,
    )


def _translation_diff(a: Any, b: Any) -> np.ndarray:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return diff - np.rint(diff)


def _operation_mismatch(
    current: dict[str, Any],
    material_operation_from_table: dict[str, Any],
    *,
    tolerance: float,
) -> str | None:
    scalar_keys = ("index", "source_raw_index", "spin_only_index", "time_reversal")
    for key in scalar_keys:
        if int(current.get(key)) != int(material_operation_from_table.get(key)):
            return f"{key}: current={current.get(key)!r} material_operation_table={material_operation_from_table.get(key)!r}"
    if not np.array_equal(np.rint(current["rotation"]).astype(int), np.rint(material_operation_from_table["rotation"]).astype(int)):
        return "rotation differs"
    if float(np.max(np.abs(_translation_diff(current["translation"], material_operation_from_table["translation"])))) > tolerance:
        return "translation differs"
    if float(np.max(np.abs(np.asarray(current["spin_o3"], dtype=float) - np.asarray(material_operation_from_table["spin_o3"], dtype=float)))) > tolerance:
        return "spin_o3 differs"
    current_su2 = np.asarray(current["su2"], dtype=np.complex128)
    reference_su2 = _complex_matrix_from_json(material_operation_from_table["su2"])
    if float(np.max(np.abs(current_su2 - reference_su2))) > tolerance:
        return "su2 differs"
    return None


def _material_operation_table_audit(
    *,
    operation_kind: str,
    data_file: Path | None,
    material_operations_json: Path | None,
    material_operations_payload: dict[str, Any] | None = None,
    tolerance: float,
) -> dict[str, Any]:
    audit: dict[str, Any] = {
        "status": "not_checked",
        "operation_kind": operation_kind,
        "tolerance": tolerance,
        "current_data_file": str(data_file.resolve()) if data_file is not None else None,
        "material_operations_json": str(material_operations_json.resolve()) if material_operations_json is not None else None,
    }
    if data_file is None or not data_file.exists():
        audit["status"] = "missing_current_data_file"
        return audit
    if material_operations_payload is None and (material_operations_json is None or not material_operations_json.exists()):
        audit["status"] = "missing_material_operations_json"
        return audit

    current_table = read_expanded_irssg_operations(data_file)
    reference_payload = material_operations_payload if material_operations_payload is not None else _load_json(material_operations_json)
    reference_ops = list(reference_payload.get("operations", []))
    current_ops = list(current_table["operations"])
    audit.update(
        {
            "current_file_tag": current_table.get("file_tag"),
            "current_label": current_table.get("label"),
            "current_operation_count": len(current_ops),
            "material_operation_table_count": len(reference_ops),
        }
    )
    mismatches: list[dict[str, Any]] = []
    if len(current_ops) != len(reference_ops):
        mismatches.append(
            {
                "index": None,
                "reason": f"operation count differs: current={len(current_ops)} material_operation_table={len(reference_ops)}",
            }
        )
    for idx, (current, material_operation_from_table) in enumerate(zip(current_ops, reference_ops), start=1):
        reason = _operation_mismatch(current, material_operation_from_table, tolerance=tolerance)
        if reason is not None:
            mismatches.append({"index": idx, "reason": reason})
            if len(mismatches) >= 10:
                break
    if mismatches:
        audit["status"] = "mismatch"
        audit["mismatches"] = mismatches
        return audit
    audit["status"] = "matched"
    audit["matched_operation_count"] = len(current_ops)
    audit["conventions"] = {
        "spin_only_completion": "raw operation outer loop, spin-only operation inner loop",
        "spin_su2_completion": "expanded_su2 = spin_only_su2 @ raw_su2",
        "time_reversal_sign": "+1 unitary, -1 antiunitary",
        "antiunitary_character_su2": "SU2 @ [[0,-1],[1,0]] is applied in the character-table convention",
        "wannier_symmetrization_t_list": "ssgop_wansym.npy uses a separate boolean convention and is not used here",
    }
    return audit


def _find_topology_input(explicit: Path | None, cwd: Path) -> Path | None:
    env_summary = os.environ.get("IRSSG_TQC_SUMMARY")
    if explicit is None and env_summary:
        explicit = Path(env_summary)
    if explicit is not None:
        path = explicit.expanduser().resolve()
        return path if _path_exists(path) else None

    rels = (
        MATERIAL_TOPOLOGY_DATA_NAME,
        f"tqc_topology/{MATERIAL_TOPOLOGY_DATA_NAME}",
        f"tqc-output/{MATERIAL_TOPOLOGY_DATA_NAME}",
        f"tqc_output/{MATERIAL_TOPOLOGY_DATA_NAME}",
        f"../scf/tqc_topology/{MATERIAL_TOPOLOGY_DATA_NAME}",
        f"../irssg/tqc_topology/{MATERIAL_TOPOLOGY_DATA_NAME}",
        f"../tqc_topology/{MATERIAL_TOPOLOGY_DATA_NAME}",
        "tqc_topology/summary.json",
        "tqc-output/summary.json",
        "tqc_output/summary.json",
        "summary.json",
        "../scf/tqc_topology/summary.json",
        "../irssg/tqc_topology/summary.json",
        "../tqc_topology/summary.json",
    )
    roots = [cwd, *list(cwd.parents)[:6]]
    candidates: list[Path] = []
    for root in roots:
        for rel in rels:
            candidates.append((root / rel).resolve())
        try:
            for child in root.iterdir():
                if child.is_dir() and "tqc" in child.name.lower():
                    candidates.append((child / MATERIAL_TOPOLOGY_DATA_NAME).resolve())
                    candidates.append((child / "summary.json").resolve())
        except OSError:
            pass

    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if _path_exists(path):
            return path
    return None


def _operation_data_from_bundle(topology_data: dict[str, Any] | None, operation_kind: str) -> dict[str, Any]:
    if not isinstance(topology_data, dict):
        return {}
    operations = topology_data.get("operations") or {}
    data = operations.get(operation_kind) or {}
    return data if isinstance(data, dict) else {}


def _branch_paths(
    summary: dict[str, Any],
    summary_path: Path,
    operation_kind: str,
    topology_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base = summary_path.parent
    config = _operation_config(operation_kind)
    bundled = _operation_data_from_bundle(topology_data, operation_kind)
    topology = summary.get(str(config["topology_key"])) or {}
    classification = (
        topology.get("classification")
        or _first_present(summary, tuple(config["classification_summary_keys"]))
        or {}
    )
    representation_data = (
        topology.get("representation_table_json")
        or topology.get("representation_data_json")
        or _first_present(summary, tuple(config["representation_summary_keys"]))
        or {}
    )
    analysis = topology.get("analysis_kpoints_json") or _first_present(summary, tuple(config["analysis_summary_keys"]))
    required = topology.get("required_k_representations_json") or _first_present(summary, tuple(config["required_summary_keys"]))
    compatibility = topology.get("compatibility_requirements_json") or _first_present(summary, tuple(config["compatibility_summary_keys"]))
    operations_json = topology.get("operations_json") or _first_present(summary, tuple(config["operations_summary_keys"]))
    material_data_file = topology.get("data_file")

    output_dir = _resolve_path(classification.get("output_dir"), base)
    if not isinstance(representation_data, dict):
        representation_data = {}
    single_data_json = _resolve_path(representation_data.get("single"), base)
    double_data_json = _resolve_path(representation_data.get("double"), base)
    bundled_tables = bundled.get("representation_tables") or {}
    if not isinstance(bundled_tables, dict):
        bundled_tables = {}
    return {
        "operation_kind": operation_kind,
        "topology": topology,
        "classification_output_dir": output_dir,
        "analysis_kpoints_json": _resolve_path(analysis, base),
        "required_k_representations_json": _resolve_path(required, base),
        "compatibility_requirements_json": _resolve_path(compatibility, base),
        "material_operations_json": _resolve_path(operations_json, base),
        "material_data_file": _resolve_path(material_data_file, base),
        "single_data_json": single_data_json or ((output_dir / "single_data.json") if output_dir else None),
        "double_data_json": double_data_json or ((output_dir / "double_data.json") if output_dir else None),
        "single_data_payload": bundled_tables.get("single"),
        "double_data_payload": bundled_tables.get("double"),
        "analysis_kpoints_payload": bundled.get("analysis_kpoints"),
        "required_k_representations_payload": bundled.get("required_k_representations"),
        "compatibility_requirements_payload": bundled.get("compatibility_requirements"),
        "material_operations_payload": bundled.get("operations"),
        "output_name": _operation_default_output_name(operation_kind),
        "multiplicity_name": _operation_default_multiplicities_name(operation_kind),
    }


def _parse_complex_token(token: str) -> complex:
    token = token.strip().replace("D", "E").replace("d", "e")
    if token.endswith("i"):
        body = token[:-1]
        for idx in range(len(body) - 1, 0, -1):
            if body[idx] in "+-":
                return complex(float(body[:idx]), float(body[idx:]))
    return complex(float(token), 0.0)


def _json_complex(value: Any) -> complex:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return complex(float(value[0]), float(value[1]))
    if isinstance(value, dict):
        return complex(float(value.get("real", 0.0)), float(value.get("imag", 0.0)))
    return complex(float(value), 0.0)


def _coord_distance(a: list[float], b: list[float]) -> float:
    if len(a) != 3 or len(b) != 3:
        return math.inf
    deltas = []
    for x, y in zip(a, b):
        raw = abs(float(x) - float(y))
        wrapped = abs(raw - round(raw))
        deltas.append(min(raw, wrapped))
    return max(deltas)


def _float_coord_from_k(k_label: dict[str, Any]) -> list[float] | None:
    kv = k_label.get("basis", {}).get("kv", {})
    values = kv.get("constant_vector", [])
    if len(values) != 3 or int(kv.get("nfree", k_label.get("nfree", 0))) != 0:
        return None
    try:
        from fractions import Fraction

        return [float(Fraction(str(value))) for value in values]
    except Exception:
        return None


def _parse_fort180(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    starts = [idx for idx, line in enumerate(lines) if re.search(r"\bknum\s*=", line)]
    blocks: list[dict[str, Any]] = []
    for block_index, start in enumerate(starts, start=1):
        end = starts[block_index] if block_index < len(starts) else len(lines)
        block_lines = lines[start:end]
        first = block_lines[0]
        km = re.search(r"knum\s*=\s*(\d+)(?:\s*spin\s*=\s*(.*))?", first)
        if not km:
            continue
        knum = int(km.group(1))
        spin = (km.group(2) or "").strip() or None
        coordinate: list[float] | None = None
        kname = None
        operation_indices: list[int] = []
        bands: list[dict[str, Any]] = []
        for line in block_lines:
            if coordinate is None:
                match = re.search(
                    r"^\s*K\s*=\s*([+-]?\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)\s*"
                    r"([+-]?\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)\s*"
                    r"([+-]?\d+(?:\.\d*)?(?:[eEdD][+-]?\d+)?)",
                    line,
                )
                if match:
                    coordinate = [float(match.group(i).replace("D", "E")) for i in range(1, 4)]
            if kname is None:
                match = re.search(r"kname\s*=\s*(\S+)", line)
                if match:
                    kname = match.group(1)
            if not operation_indices:
                match = re.match(r"\s*bnd\s+ndg\s+eigval\s+(.+)$", line)
                if match:
                    operation_indices = [int(token) for token in match.group(1).split()]
                    continue
            if "=" not in line or not operation_indices:
                continue
            left, right = line.split("=", 1)
            tokens = left.split()
            if len(tokens) < 3 + len(operation_indices):
                continue
            complex_tokens = tokens[3 : 3 + len(operation_indices)]
            if not all(COMPLEX_TOKEN_RE.match(token) for token in complex_tokens):
                continue
            try:
                band = {
                    "band": int(tokens[0]),
                    "ndg": int(tokens[1]),
                    "energy": float(tokens[2].replace("D", "E")),
                    # Historical Fortran formats use only four significant digits.
                    "printed_half_unit": 0.5 * 10.0**Decimal(tokens[2].replace("D", "E")).as_tuple().exponent,
                    "characters": [_parse_complex_token(token) for token in complex_tokens],
                    "irssg_label": right.strip(),
                    "irssg_labels": [
                        part.strip()
                        for part in re.split(r"\s*\+\s*", right.strip())
                        if part.strip()
                    ],
                }
            except ValueError:
                continue
            bands.append(band)
        blocks.append(
            {
                "block_index": block_index,
                "knum": knum,
                "spin": spin,
                "kname": kname,
                "coordinate": coordinate,
                "operation_indices": operation_indices,
                "bands": bands,
                "line_count": len(block_lines),
            }
        )
    return blocks


def _load_analysis_index(path: Path | None, payload: dict[str, Any] | None = None) -> dict[int, dict[str, Any]]:
    if payload is None and not _path_exists(path):
        return {}
    if payload is None:
        payload = _load_json(path)
    by_index: dict[int, dict[str, Any]] = {}
    for point in payload.get("points", []):
        try:
            idx = int(point.get("index"))
        except Exception:
            continue
        labels_by_group: dict[str, str] = {}
        for source in point.get("sources", []):
            group_type = str(source.get("group_type"))
            labels_by_group.setdefault(group_type, str(source.get("k_label")))
        by_index[idx] = {
            "coordinate": [float(value) for value in point.get("coordinate_float", [])],
            "labels_by_group": labels_by_group,
            "point": point,
        }
    return by_index


def _load_rep_branch(path: Path | None, group_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    if payload is None:
        if path is None:
            raise FileNotFoundError(f"missing {group_type} representation table")
        payload = _load_json(path)
    k_by_label = {str(item.get("label")): item for item in payload.get("k_labels", [])}
    coords = []
    for label, item in k_by_label.items():
        coord = _float_coord_from_k(item)
        if coord is None:
            continue
        basis = item.get("basis", {})
        ops = [int(value) for value in basis.get("irssg_unitary_little_group_operation_indices", [])]
        coords.append({"label": label, "coordinate": coord, "operation_indices": ops})
    return {
        "group_type": group_type,
        "path": path,
        "from_embedded_payload": payload is not None,
        "payload": payload,
        "k_by_label": k_by_label,
        "coordinate_index": coords,
    }


def _format_fortran_float(value: float) -> str:
    return f"{float(value):.17g}"


def _format_fortran_complex_pair(value: Any) -> str:
    z = _json_complex(value)
    return f"{_format_fortran_float(z.real)} {_format_fortran_float(z.imag)}"


def _representative_k_coordinate(k_payload: dict[str, Any]) -> list[float] | None:
    kv_obj = k_payload.get("kv")
    if not isinstance(kv_obj, dict):
        kv_obj = k_payload.get("basis", {}).get("kv", {})
    kv = dict(kv_obj if isinstance(kv_obj, dict) else {})
    constant_vector = [Fraction(value) for value in kv.get("constant_vector", [])]
    free_matrix = [
        [Fraction(value) for value in row]
        for row in kv.get("free_matrix", [])
    ]
    if len(constant_vector) != 3:
        return None
    if not free_matrix:
        free_matrix = [[Fraction(0, 1) for _ in range(3)] for _ in range(3)]
    generic_values = [Fraction(123, 1000), Fraction(313, 1000), Fraction(427, 1000)]
    alpha = [Fraction(0, 1) for _ in range(3)]
    for free_idx in [int(value) - 1 for value in kv.get("free_parameter_indices", [])]:
        if 0 <= free_idx < 3:
            alpha[free_idx] = generic_values[free_idx]
    coordinate: list[float] = []
    for row_idx, constant in enumerate(constant_vector):
        total = constant
        if row_idx < len(free_matrix):
            for col_idx, coeff in enumerate(free_matrix[row_idx][:3]):
                total += coeff * alpha[col_idx]
        coordinate.append(float(total))
    return coordinate


def _fortran_k_symbol_for_payload(k_payload: dict[str, Any], sgnum: int | None) -> str | None:
    if sgnum is None:
        return None
    coordinate = _representative_k_coordinate(k_payload)
    if coordinate is None:
        return None
    return fortran_k_name(int(sgnum), coordinate)


def _fortran_display_irrep_label(k_symbol: str | None, irrep_label: str, operation_kind: str) -> str:
    if not k_symbol:
        return str(irrep_label)[:15]
    match = re.fullmatch(r"IR([0-9]+)", str(irrep_label))
    irrep_index = match.group(1) if match else str(irrep_label)
    prefix = "m" if operation_kind == MAGNETIC_OPERATION_KIND else ""
    return f"{prefix}{k_symbol}{irrep_index}"[:15]


def _first_step_name_index(
    required_payload: dict[str, Any] | None,
    *,
    group_type: str,
) -> dict[str, dict[str, Any]]:
    if not isinstance(required_payload, dict):
        return {}
    branch = required_payload.get("k_representations", {}).get(group_type, {})
    if not isinstance(branch, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in branch.get("required_k", []):
        if not isinstance(row, dict):
            continue
        k_label = str(row.get("k_label") or "")
        if not k_label:
            continue
        irrep_display: dict[str, str] = {}
        for source_key in ("available_irreps", "required_irrep_character_tables"):
            for irrep in row.get(source_key, []) or []:
                if not isinstance(irrep, dict):
                    continue
                label = irrep.get("label")
                display = irrep.get("display_label")
                if label and display:
                    irrep_display[str(label)] = str(display)
        if not irrep_display:
            for label, display in zip(
                row.get("irreps_to_compute", []) or [],
                row.get("display_irreps_to_compute", []) or [],
            ):
                irrep_display[str(label)] = str(display)
        out[k_label] = {
            "fortran_k_label": str(row.get("fortran_k_label") or "") or None,
            "irrep_display": irrep_display,
        }
    return out


def _first_step_irrep_display_label(
    first_step_names: dict[str, dict[str, Any]],
    k_label: str,
    irrep_label: str,
) -> str | None:
    row = first_step_names.get(k_label)
    if not isinstance(row, dict):
        return None
    display = row.get("irrep_display", {}).get(irrep_label)
    return str(display)[:15] if display else None


def _analysis_points_for_group_type(
    analysis_payload: dict[str, Any] | None,
    *,
    group_type: str,
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    if not isinstance(analysis_payload, dict):
        return points
    for point in analysis_payload.get("points", []):
        coordinate = point.get("coordinate_float")
        if not isinstance(coordinate, list) or len(coordinate) != 3:
            continue
        for source in point.get("sources", []):
            if str(source.get("group_type")) != group_type:
                continue
            k_label = source.get("k_label")
            if k_label:
                points.append(
                    {
                        "index": int(point.get("index", len(points) + 1)),
                        "label": str(k_label),
                        "coordinate": [float(value) for value in coordinate],
                    }
                )
            break
    points.sort(key=lambda item: int(item["index"]))
    return points


def export_fortran_tqc_character_table(
    *,
    output: Path,
    summary_path: Path,
    summary: dict[str, Any] | None = None,
    topology_data: dict[str, Any] | None = None,
    operation_kind: str,
    group_type: str,
    data_file: Path | None,
    operation_tolerance: float,
) -> dict[str, Any]:
    if group_type == "all":
        raise ValueError("Fortran TQC table export requires a single group type")
    if summary is None:
        summary, topology_data = _load_topology_input(summary_path)
    paths = _branch_paths(summary, summary_path, operation_kind, topology_data)
    current_data_file = data_file or (Path.cwd() / _operation_data_file_name(operation_kind))
    material_table_check = _material_operation_table_audit(
        operation_kind=operation_kind,
        data_file=current_data_file,
        material_operations_json=paths["material_operations_json"],
        material_operations_payload=paths["material_operations_payload"],
        tolerance=operation_tolerance,
    )
    if material_table_check.get("status") != "matched":
        raise ValueError(
            "first-step material operation table does not match current IRSSG data: "
            f"{material_table_check.get('status')}"
        )

    source_path = paths[f"{group_type}_data_json"]
    source_payload = paths[f"{group_type}_data_payload"]
    branch = _load_rep_branch(source_path, group_type, payload=source_payload)
    k_by_label = branch["k_by_label"]
    branch_sgnum = int(branch["payload"].get("sgnum")) if branch["payload"].get("sgnum") is not None else None
    analysis_payload = paths["analysis_kpoints_payload"]
    if analysis_payload is None and _path_exists(paths["analysis_kpoints_json"]):
        analysis_payload = _load_json(paths["analysis_kpoints_json"])
    required_payload = paths["required_k_representations_payload"]
    if required_payload is None and _path_exists(paths["required_k_representations_json"]):
        required_payload = _load_json(paths["required_k_representations_json"])
    first_step_names = _first_step_name_index(required_payload, group_type=group_type)
    entries = _analysis_points_for_group_type(analysis_payload, group_type=group_type)
    if not entries:
        for item in branch["coordinate_index"]:
            entries.append(
                {
                    "index": len(entries) + 1,
                    "label": str(item["label"]),
                    "coordinate": [float(value) for value in item["coordinate"]],
                }
            )
    if not entries:
        raise ValueError("no fixed k-point entries are available for Fortran TQC table export")

    lines = [
        "IRSSG_TQC_FORTRAN_TABLE_V1",
        f"operation_kind {operation_kind}",
        f"group_type {group_type}",
        f"k_count {len(entries)}",
    ]
    exported = 0
    for entry in entries:
        k_label = str(entry["label"])
        k_payload = k_by_label.get(k_label)
        if not k_payload:
            raise ValueError(f"analysis k point {k_label} is missing from the representation table")
        basis = k_payload.get("basis", {})
        ops = [int(value) for value in basis.get("irssg_unitary_little_group_operation_indices", [])]
        if not ops:
            raise ValueError(f"{k_label} has no IRSSG unitary little-group operation indices")
        phase_values = list(basis.get("irssg_phase", []))
        if not phase_values:
            phase_values = [[1.0, 0.0] for _ in ops]
        if len(phase_values) != len(ops):
            raise ValueError(f"{k_label} phase count does not match operation count")
        irreps = list(basis.get("irreps", []))
        if not irreps:
            raise ValueError(f"{k_label} has no irreps in the first-step representation table")
        first_step_k_symbol = first_step_names.get(k_label, {}).get("fortran_k_label")
        k_symbol = str(first_step_k_symbol) if first_step_k_symbol else _fortran_k_symbol_for_payload(k_payload, branch_sgnum)
        display_k_label = k_symbol or k_label

        coord = [float(value) for value in entry["coordinate"]]
        lines.append(f"KPOINT {display_k_label}")
        lines.append("coord " + " ".join(_format_fortran_float(value) for value in coord))
        lines.append(f"nops {len(ops)}")
        lines.append("ops " + " ".join(str(value) for value in ops))
        lines.append(f"phase {len(phase_values)}")
        lines.extend(_format_fortran_complex_pair(value) for value in phase_values)
        lines.append(f"nirreps {len(irreps)}")
        for irrep in irreps:
            irrep_label = str(irrep.get("label"))
            irrep_torsion = int(irrep.get("torsion") or 0)
            zero_chars = list(irrep.get("characters_zero", []))
            phased_chars = list(irrep.get("characters_with_phase", []))
            if len(zero_chars) != len(ops) or len(phased_chars) != len(ops):
                raise ValueError(f"{k_label}:{irrep_label} character count does not match operation count")
            display_irrep_label = (
                _first_step_irrep_display_label(first_step_names, k_label, irrep_label)
                or _fortran_display_irrep_label(k_symbol, irrep_label, operation_kind)
            )
            lines.append(f"IRREP {display_irrep_label}")
            lines.append(f"torsion {irrep_torsion}")
            lines.append(f"characters_zero {len(zero_chars)}")
            lines.extend(_format_fortran_complex_pair(value) for value in zero_chars)
            lines.append(f"characters_with_phase {len(phased_chars)}")
            lines.extend(_format_fortran_complex_pair(value) for value in phased_chars)
            lines.append("ENDIRREP")
        lines.append("ENDKPOINT")
        exported += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "status": "ok",
        "path": str(output.resolve()),
        "operation_kind": operation_kind,
        "group_type": group_type,
        "k_count": exported,
        "source_tqc_data": str(summary_path.resolve()),
        "operation_table_check": material_table_check,
    }


def _operation_set_score(block_ops: list[int], candidate_ops: list[int]) -> tuple[int, str]:
    block_set = set(block_ops)
    candidate_set = set(candidate_ops)
    if block_ops == candidate_ops:
        return 0, "same_order"
    if block_set == candidate_set:
        return 1, "same_set_reordered"
    if block_set and block_set.issubset(candidate_set):
        return 2, "block_subset_of_material_table"
    return 100, "operation_mismatch"


def _match_k_label(
    block: dict[str, Any],
    branch: dict[str, Any],
    analysis_index: dict[int, dict[str, Any]],
    *,
    tolerance: float,
) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    group_type = branch["group_type"]
    block_coord = block.get("coordinate") or []
    analysis = analysis_index.get(int(block["knum"]))
    if analysis:
        label = analysis.get("labels_by_group", {}).get(group_type)
        if label:
            candidates.append(
                {
                    "label": label,
                    "source": "analysis_kpoints_index",
                    "coordinate": analysis.get("coordinate", []),
                }
            )
    for item in branch["coordinate_index"]:
        candidates.append(
            {
                "label": item["label"],
                "source": "coordinate_search",
                "coordinate": item["coordinate"],
            }
        )

    best: dict[str, Any] | None = None
    seen: set[tuple[str, str]] = set()
    for candidate in candidates:
        key = (str(candidate["label"]), str(candidate["source"]))
        if key in seen:
            continue
        seen.add(key)
        k_payload = branch["k_by_label"].get(str(candidate["label"]))
        if not k_payload:
            continue
        basis = k_payload.get("basis", {})
        candidate_ops = [int(value) for value in basis.get("irssg_unitary_little_group_operation_indices", [])]
        op_score, op_status = _operation_set_score(block["operation_indices"], candidate_ops)
        coord = [float(value) for value in candidate.get("coordinate", [])]
        distance = _coord_distance(block_coord, coord)
        if candidate["source"] == "analysis_kpoints_index":
            analysis_distance = distance
        else:
            analysis_distance = math.inf
        score = (
            op_score,
            0 if candidate["source"] == "analysis_kpoints_index" else 1,
            distance,
            analysis_distance,
        )
        row = {
            "label": str(candidate["label"]),
            "source": candidate["source"],
            "coordinate_distance": None if math.isinf(distance) else distance,
            "operation_status": op_status,
            "operation_score": op_score,
            "score": score,
        }
        if best is None or score < best["score"]:
            best = row
    if best is None:
        return {"status": "unmatched", "reason": "no candidate k label"}
    if best["operation_score"] >= 100:
        return {**best, "status": "unmatched", "reason": "little-group operation set differs"}
    if best["coordinate_distance"] is not None and best["coordinate_distance"] > tolerance:
        return {**best, "status": "unmatched", "reason": "k coordinate differs from material-operation point"}
    return {**best, "status": "matched"}


def _ordered_irrep_characters(
    k_payload: dict[str, Any],
    block_ops: list[int],
) -> tuple[list[dict[str, Any]], str]:
    basis = k_payload.get("basis", {})
    reference_ops = [int(value) for value in basis.get("irssg_unitary_little_group_operation_indices", [])]
    pos_by_op = {op: idx for idx, op in enumerate(reference_ops)}
    missing = [op for op in block_ops if op not in pos_by_op]
    if missing:
        raise ValueError(f"material-operation character table is missing operations {missing}")
    if len(set(block_ops)) != len(block_ops) or set(block_ops) != set(reference_ops):
        raise ValueError("Need all unitary little-group operations exactly once")
    order_status = "same_order" if reference_ops[: len(block_ops)] == block_ops else "reordered"
    rows = []
    for irrep in basis.get("irreps", []):
        raw_chars = [_json_complex(value) for value in irrep.get("characters_with_phase", [])]
        chars = [raw_chars[pos_by_op[op]] for op in block_ops]
        rows.append(
            {
                "label": str(irrep.get("label")),
                "characters": chars,
                "dimension": _irrep_dimension(raw_chars),
            }
        )
    return rows, order_status


def _irrep_dimension(chars: list[complex]) -> int:
    # A unitary character has modulus <= dimension, with equality at identity.
    value = max(map(abs, chars), default=0)
    if not math.isfinite(value) or value < 0.5 or abs(value - round(value)) > 1e-5:
        raise ValueError("Cannot verify irrep dimension")
    return int(round(value))


def _residual(irrep_rows: list[dict[str, Any]], counts: list[int], target: list[complex]) -> float:
    if not target:
        return math.inf
    accum = np.zeros(len(target), dtype=np.complex128)
    for count, row in zip(counts, irrep_rows):
        if count:
            accum += int(count) * np.asarray(row["characters"], dtype=np.complex128)
    return float(np.max(np.abs(accum - np.asarray(target, dtype=np.complex128))))


def _solve_character_multiplicities(
    irrep_rows: list[dict[str, Any]],
    target: list[complex],
) -> tuple[list[int] | None, float, float]:
    if not target or not irrep_rows:
        return None, math.inf, math.inf
    target_vec = np.asarray(target, dtype=np.complex128)
    nops = len(target_vec)
    columns: list[np.ndarray] = []
    for row in irrep_rows:
        chars = np.asarray(row["characters"], dtype=np.complex128)
        if len(chars) != nops:
            raise ValueError("cannot decompose characters with different operation counts")
        columns.append(chars)
    matrix = np.column_stack(columns)
    solution, _, rank, _ = np.linalg.lstsq(matrix, target_vec, rcond=None)
    if rank != len(columns):
        raise ValueError("Non-unique character decomposition")
    counts: list[int] = []
    max_integrality_error = 0.0
    for value in solution:
        rounded = int(round(float(value.real)))
        integrality_error = max(abs(float(value.real) - rounded), abs(float(value.imag)))
        max_integrality_error = max(max_integrality_error, integrality_error)
        counts.append(rounded)
    residual = _residual(irrep_rows, counts, target)
    return counts, residual, max_integrality_error


def _decompose_band(
    irrep_rows: list[dict[str, Any]],
    target: list[complex],
    *,
    tolerance: float,
) -> dict[str, Any]:
    counts, residual, integrality_error = _solve_character_multiplicities(irrep_rows, target)
    method = "character_linear_solve"
    if counts is None:
        return {
            "status": "unmatched",
            "method": method,
            "residual": None if math.isinf(residual) else residual,
            "integrality_error": None if math.isinf(integrality_error) else integrality_error,
            "irrep_multiplicities": {},
            "irreps": [],
        }
    roundoff = 64 * np.finfo(float).eps * max(1.0, *(abs(value) for value in target))
    if any(int(count) < 0 for count in counts):
        status = "negative_multiplicity"
    elif integrality_error > tolerance + roundoff:
        status = "noninteger_multiplicity"
    elif residual > tolerance + roundoff:
        status = "residual_too_large"
    else:
        status = "matched"
    multiplicities = {
        row["label"]: int(count)
        for row, count in zip(irrep_rows, counts)
        if int(count) != 0
    }
    return {
        "status": status,
        "method": method,
        "residual": residual,
        "integrality_error": integrality_error,
        "irrep_multiplicities": multiplicities,
        "irreps": [
            label
            for label, count in multiplicities.items()
            for _ in range(int(count))
        ],
    }


def _band_output_record(band: dict[str, Any], decomp: dict[str, Any]) -> dict[str, Any]:
    return {
        "band": band["band"],
        "ndg": band["ndg"],
        "energy": band["energy"],
        "irssg_label": band["irssg_label"],
        "irssg_labels": band["irssg_labels"],
        "irssg_label_usage": "raw_fort180_provenance_only",
        "status": decomp["status"],
        "method": decomp["method"],
        "residual": decomp["residual"],
        "unmapped_fortran_labels": decomp.get("unmapped_fortran_labels", []),
        "tqc_irrep_multiplicities": decomp["irrep_multiplicities"],
        "tqc_irreps": decomp["irreps"],
    }


def _add_multiplicities(total: dict[str, int], counts: dict[str, int]) -> None:
    for irrep, count in counts.items():
        total[irrep] = int(total.get(irrep, 0)) + int(count)


def _merged_band_characters(bands: list[dict[str, Any]]) -> list[complex]:
    if not bands:
        return []
    nops = len(bands[0].get("characters", []))
    chars = np.zeros(nops, dtype=np.complex128)
    for band in bands:
        values = band.get("characters", [])
        if len(values) != nops:
            raise ValueError("cannot merge band blocks with different character lengths")
        chars += np.asarray(values, dtype=np.complex128)
    return [complex(value) for value in chars]


def _band_range_payload(
    bands: list[dict[str, Any]],
    band_records: list[dict[str, Any]],
    decomp: dict[str, Any],
    *,
    merge_index: int,
) -> dict[str, Any]:
    starts = [int(band["band"]) for band in bands]
    ends = [int(band["band"]) + max(1, int(band.get("ndg", 1))) - 1 for band in bands]
    energies = [float(band["energy"]) for band in bands]
    return {
        "merge_index": merge_index,
        "band_start": min(starts),
        "band_end": max(ends),
        "source_bands": [
            {
                "band": int(band["band"]),
                "ndg": int(band["ndg"]),
                "energy": float(band["energy"]),
                "single_block_status": str(record.get("status")),
            }
            for band, record in zip(bands, band_records)
        ],
        "ndg": sum(max(1, int(band.get("ndg", 1))) for band in bands),
        "energy_min": min(energies),
        "energy_max": max(energies),
        "status": decomp["status"],
        "method": decomp["method"],
        "residual": decomp["residual"],
        "tqc_irrep_multiplicities": decomp["irrep_multiplicities"],
        "tqc_irreps": decomp["irreps"],
    }


class _AmbiguousFilling(ValueError):
    """A complete multiplet exists but does not determine the measured prefix."""


def _decompose_bands_with_local_merge(
    irrep_rows, bands, *, tolerance, energy_tolerance, occupied_band_max, window=None,
):
    """First test the measured occupied prefix. Never use an empty-state trace as occupied."""
    cut = occupied_band_max
    if cut is None:
        raise ValueError("NELECT cutoff required")
    crossing = any(b.get("first_rank", b["band"]) <= cut < b.get("last_rank", _band_end(b)) for b in bands)
    if not crossing and (window is None or window[2] > 0):
        result = _resolve_occupied(irrep_rows, bands, tolerance=tolerance,
                                   energy_tolerance=energy_tolerance, occupied_band_max=cut)
        if not result[3] or window is None:
            return result
    if window is None:
        raise ValueError("Need band-resolved characters across NELECT")

    # Recover the entire candidate multiplet, including any already-resolved
    # components on either side. Stopping at the first integral sum is unsafe.
    left, right, gap = window
    block = [b for b in bands if left < b["band"] <= right]
    if not block or block[0]["band"] != left + 1 or _band_end(block[-1]) != right:
        raise ValueError("Incomplete boundary block")
    prefix = _resolve_occupied(irrep_rows, bands, tolerance=tolerance,
                               energy_tolerance=energy_tolerance, occupied_band_max=left)
    records, merged, counts, failures = prefix
    if failures:
        return prefix
    dec = _decompose_band(irrep_rows, _merged_band_characters(block), tolerance=tolerance)
    if dec["status"] != "matched":
        raise ValueError("Boundary multiplet has no verified character decomposition")
    mult = dec["irrep_multiplicities"]
    dims = {r["label"]: r["dimension"] for r in irrep_rows if r["label"] in mult}
    certificate = filling.proof(mult, dims, left + 1, right, cut)
    if certificate["attainable"]:
        raise _AmbiguousFilling("NELECT can be filled by complete coirreps; not an ESFD certificate. "
                         "Need a resolved occupied trace, not a guessed subset")
    selected = [r for r in records if left < r["band"] <= right]
    for r in selected:
        r.update(topology_usage="boundary_evidence_only", aggregation_status="validated_nelect_cutoff")
    evidence = _band_range_payload(block, selected, dec, merge_index=len(merged) + 1)
    evidence.update(status="nelect_cutoff_incompatible_coreps", semimetal_cutoff=True,
                    validation_status="no_complete_subrepresentation_at_filling",
                    decomposition_status="matched", occupied_band_max=cut,
                    completion_band_start=left + 1, completion_band_end=right,
                    filling_proof=certificate, boundary_gap_eV=gap)
    return records, merged + [evidence], counts, [evidence]


def _resolve_occupied(
    irrep_rows: list[dict[str, Any]],
    bands: list[dict[str, Any]],
    *,
    tolerance: float,
    energy_tolerance: float,
    occupied_band_max: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int], list[dict[str, Any]]]:
    band_records: list[dict[str, Any]] = []
    decompositions: list[dict[str, Any]] = []
    for band in bands:
        usage = _band_topology_usage(band, occupied_band_max)
        if usage == "above_nelect_cutoff":
            decomp = {
                "status": "not_used_for_topology",
                "method": "skipped_above_nelect_cutoff",
                "residual": None,
                "irrep_multiplicities": {},
                "irreps": [],
            }
        else:
            decomp = _decompose_band(irrep_rows, band["characters"], tolerance=tolerance)
        decomp["unmapped_fortran_labels"] = []
        record = _band_output_record(band, decomp)
        record["band_end"] = _band_end(band)
        record["topology_usage"] = usage
        band_records.append(record)
        decompositions.append(decomp)

    merged_records: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    branch_multiplicities: dict[str, int] = {}
    idx = 0
    while idx < len(bands):
        usage = str(band_records[idx].get("topology_usage"))
        if usage == "above_nelect_cutoff":
            band_records[idx]["aggregation_status"] = "not_used_for_topology"
            idx += 1
            continue
        if usage == "crosses_nelect_cutoff":
            raise ValueError("Unresolved boundary in occupied prefix")
        decomp = decompositions[idx]
        if decomp["status"] == "matched":
            band_records[idx]["aggregation_status"] = "used_as_single_block"
            _add_multiplicities(branch_multiplicities, decomp["irrep_multiplicities"])
            idx += 1
            continue

        start = idx
        matched_end: int | None = None
        matched_decomp: dict[str, Any] | None = None
        scan = start
        while scan < len(bands) and str(band_records[scan].get("topology_usage")) == "used_for_topology":
            candidate_decomp = _decompose_band(
                irrep_rows,
                _merged_band_characters(bands[start : scan + 1]),
                tolerance=tolerance,
            )
            candidate_decomp["unmapped_fortran_labels"] = []
            if candidate_decomp["status"] == "matched":
                matched_end = scan + 1
                matched_decomp = candidate_decomp
                break
            scan += 1

        if matched_end is not None and matched_decomp is not None:
            merge_index = len(merged_records) + 1
            for record, single_decomp in zip(
                band_records[start:matched_end],
                decompositions[start:matched_end],
            ):
                record["aggregation_status"] = "used_in_local_merged_block"
                record["merged_block_index"] = merge_index
                record["single_block_status"] = single_decomp["status"]
            merged_record = _band_range_payload(
                bands[start:matched_end],
                band_records[start:matched_end],
                matched_decomp,
                merge_index=merge_index,
            )
            merged_record["merge_strategy"] = "local_adjacent_band_merge"
            merged_records.append(merged_record)
            _add_multiplicities(branch_multiplicities, matched_decomp["irrep_multiplicities"])
            idx = matched_end
            continue

        while (
            idx < len(bands)
            and str(band_records[idx].get("topology_usage")) == "used_for_topology"
            and decompositions[idx]["status"] != "matched"
        ):
            idx += 1
        run_bands = bands[start:idx]
        merged_decomp = _decompose_band(
            irrep_rows,
            _merged_band_characters(run_bands),
            tolerance=tolerance,
        )
        merged_decomp["unmapped_fortran_labels"] = []
        merge_index = len(merged_records) + 1
        for record, single_decomp in zip(
            band_records[start:idx],
            decompositions[start:idx],
        ):
            record["aggregation_status"] = "used_in_merged_block" if merged_decomp["status"] == "matched" else "unresolved"
            record["merged_block_index"] = merge_index
            record["single_block_status"] = single_decomp["status"]
        merged_record = _band_range_payload(
            run_bands,
            band_records[start:idx],
            merged_decomp,
            merge_index=merge_index,
        )
        merged_records.append(merged_record)
        if merged_decomp["status"] == "matched":
            _add_multiplicities(branch_multiplicities, merged_decomp["irrep_multiplicities"])
        else:
            unresolved.append(merged_record)

    return band_records, merged_records, branch_multiplicities, unresolved


def _block_signature(block: dict[str, Any]) -> str:
    parts = [
        str(block.get("knum")),
        str(block.get("spin")),
        ",".join(f"{value:.8f}" for value in (block.get("coordinate") or [])),
        ",".join(str(value) for value in block.get("operation_indices", [])),
    ]
    for band in block.get("bands", []):
        chars = ";".join(f"{value.real:.6f},{value.imag:.6f}" for value in band.get("characters", []))
        parts.append(f"{band.get('band')}:{band.get('ndg')}:{band.get('energy'):.8f}:{chars}")
    return "|".join(parts)


def _empty_multiplicities_from_requirements(
    path: Path | None,
    payload: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if payload is None and not _path_exists(path):
        return result
    if payload is None:
        payload = _load_json(path)
    for group_type, branch in payload.get("k_representations", {}).items():
        by_label = {
            str(variable.get("label")): 0
            for variable in branch.get("variables", [])
        }
        by_display_label = {
            str(variable.get("display_label")): 0
            for variable in branch.get("variables", [])
            if variable.get("display_label")
        }
        nested: dict[str, dict[str, int]] = {}
        variable_label_map: dict[str, list[str]] = {}
        variable_display_label_map: dict[str, list[str]] = {}
        for variable in branch.get("variables", []):
            k_label = str(variable.get("k_label") or variable.get("paper_manifold") or variable.get("manifold"))
            irrep = str(variable.get("irrep"))
            label = str(variable.get("label"))
            nested.setdefault(k_label, {})[irrep] = 0
            variable_label_map.setdefault(f"{k_label}:{irrep}", []).append(label)
            if variable.get("display_label"):
                variable_display_label_map.setdefault(f"{k_label}:{irrep}", []).append(str(variable.get("display_label")))
        result[str(group_type)] = {
            "by_label": by_label,
            "by_display_label": by_display_label,
            "nested_by_k": nested,
            "variable_label_map": variable_label_map,
            "variable_display_label_map": variable_display_label_map,
        }
    return result


def _add_counts(
    aggregate: dict[str, dict[str, Any]],
    group_type: str,
    k_label: str,
    counts: dict[str, int],
) -> None:
    group = aggregate.setdefault(group_type, {"by_label": {}, "nested_by_k": {}})
    nested = group.setdefault("nested_by_k", {})
    by_label = group.setdefault("by_label", {})
    by_display_label = group.setdefault("by_display_label", {})
    variable_label_map = group.setdefault("variable_label_map", {})
    variable_display_label_map = group.setdefault("variable_display_label_map", {})
    k_payload = nested.setdefault(k_label, {})
    for irrep, count in counts.items():
        value = int(count)
        k_payload[irrep] = int(k_payload.get(irrep, 0)) + value
        calc_label = f"{k_label}:{irrep}"
        target_labels = list(variable_label_map.get(calc_label, []) or [calc_label])
        for label in target_labels:
            by_label[label] = int(by_label.get(label, 0)) + value
        for label in variable_display_label_map.get(calc_label, []):
            by_display_label[label] = int(by_display_label.get(label, 0)) + value


def _evaluate_indicator_expressions(
    required_path: Path | None,
    aggregate: dict[str, dict[str, Any]],
    group_type: str = "all",
    required_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if required_payload is None and not _path_exists(required_path):
        return {}
    required = required_payload if required_payload is not None else _load_json(required_path)
    results: dict[str, Any] = {}
    for branch_name, branch in required.get("k_representations", {}).items():
        if group_type != "all" and str(branch_name) != group_type:
            continue
        variables = list(branch.get("variables", []))
        by_label = aggregate.get(str(branch_name), {}).get("by_label", {})
        vector = [int(by_label.get(str(variable.get("label")), 0)) for variable in variables]
        expression_results = []
        for expression in branch.get("indicator_expressions", []):
            coefficients = expression.get("variable_expression", {}).get("coefficients", [])
            numerator = 0
            denominator = 1
            from fractions import Fraction

            value = Fraction(0, 1)
            for coefficient, multiplicity in zip(coefficients, vector):
                frac = Fraction(int(coefficient["numerator"]), int(coefficient["denominator"]))
                value += frac * int(multiplicity)
            modulus = expression.get("modulus")
            if modulus:
                if value.denominator == 1:
                    display_value: Any = int(value) % int(modulus)
                else:
                    display_value = f"{value} mod {modulus}"
            else:
                display_value = int(value) if value.denominator == 1 else str(value)
            expression_results.append(
                {
                    "index": expression.get("index"),
                    "factor": expression.get("factor"),
                    "modulus": modulus,
                    "expression_text": expression.get("expression_text") or expression.get("expression_mod"),
                    "value": display_value,
                    "raw_value": str(value),
                }
            )
        results[str(branch_name)] = {
            "indicator_group": branch.get("indicator_group"),
            "expression_count": len(expression_results),
            "expressions": expression_results,
        }
    return results


def _compact_multiplicity_groups(
    aggregate: dict[str, dict[str, Any]],
    group_type: str,
) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for branch_name, branch in aggregate.items():
        if group_type != "all" and str(branch_name) != group_type:
            continue
        by_label = branch.get("by_label") if isinstance(branch, dict) else {}
        by_display_label = branch.get("by_display_label") if isinstance(branch, dict) else {}
        groups[str(branch_name)] = {
            "by_label": {
                str(label): int(value)
                for label, value in (by_label or {}).items()
            },
            "by_display_label": {
                str(label): int(value)
                for label, value in (by_display_label or {}).items()
            },
        }
    return groups


def preflight_tqc_material_tables(
    *,
    summary_path: Path,
    summary: dict[str, Any] | None = None,
    topology_data: dict[str, Any] | None = None,
    operation_kind: str,
    group_type: str,
    data_file: Path | None,
    operation_tolerance: float,
) -> dict[str, Any]:
    if summary is None:
        summary, topology_data = _load_topology_input(summary_path)
    paths = _branch_paths(summary, summary_path, operation_kind, topology_data)
    selected_paths = {
        "single": paths["single_data_json"],
        "double": paths["double_data_json"],
    }
    selected_payloads = {
        "single": paths["single_data_payload"],
        "double": paths["double_data_payload"],
    }
    if group_type == "all":
        missing = [
            name
            for name, path in selected_paths.items()
            if selected_payloads.get(name) is None and not _path_exists(path)
        ]
    else:
        missing = (
            [group_type]
            if selected_payloads.get(group_type) is None and not _path_exists(selected_paths.get(group_type))
            else []
        )
    if missing:
        return {
            "status": "missing_representation_data",
            "operation_kind": operation_kind,
            "group_type": group_type,
            "missing": missing,
        }
    if data_file is None:
        data_file = Path.cwd() / _operation_data_file_name(operation_kind)
    audit = _material_operation_table_audit(
        operation_kind=operation_kind,
        data_file=data_file,
        material_operations_json=paths["material_operations_json"],
        material_operations_payload=paths["material_operations_payload"],
        tolerance=operation_tolerance,
    )
    return {
        "status": "ok" if audit.get("status") == "matched" else "operation_table_not_matched",
        "operation_kind": operation_kind,
        "group_type": group_type,
        "operation_table_check": audit,
        "representation_data": {
            name: str(path)
            for name, path in selected_paths.items()
            if (
                (path is not None or selected_payloads.get(name) is not None)
                and (group_type == "all" or name == group_type)
            )
        },
    }


def match_band_representations(
    *,
    fort180: Path,
    summary_path: Path,
    summary: dict[str, Any] | None = None,
    topology_data: dict[str, Any] | None = None,
    operation_kind: str,
    group_type: str,
    data_file: Path | None,
    representation_data_output: Path,
    output: Path,
    multiplicities_output: Path,
    write_detail_json: bool,
    k_tolerance: float,
    character_tolerance: float,
    energy_tolerance: float,
    operation_tolerance: float,
    attempts=None,
    reviews=None,
) -> dict[str, Any]:
    from irssg.si_integrity import file_id, seal
    if summary_path.name != MATERIAL_TOPOLOGY_DATA_NAME:
        raise ValueError("Use the packed material tqc.data to bind representation labels")
    table_id = file_id(summary_path)
    summary, topology_data = _load_topology_input(summary_path)
    paths = _branch_paths(summary, summary_path, operation_kind, topology_data)
    current_data_file = data_file
    if current_data_file is None:
        current_data_file = fort180.parent / _operation_data_file_name(operation_kind)
    material_table_check = _material_operation_table_audit(
        operation_kind=operation_kind,
        data_file=current_data_file,
        material_operations_json=paths["material_operations_json"],
        material_operations_payload=paths["material_operations_payload"],
        tolerance=operation_tolerance,
    )
    if material_table_check.get("status") != "matched":
        raise ValueError(
            "TQC material operation table is not usable for this band run: "
            f"{material_table_check.get('status')}"
        )
    all_sources = {
        branch_name: (path, payload)
        for branch_name, path, payload in (
            ("single", paths["single_data_json"], paths["single_data_payload"]),
            ("double", paths["double_data_json"], paths["double_data_payload"]),
        )
        if payload is not None or _path_exists(path)
    }
    if group_type == "all":
        available_sources = all_sources
    else:
        available_sources = {
            branch_name: source
            for branch_name, source in all_sources.items()
            if branch_name == group_type
        }
    if not available_sources:
        raise FileNotFoundError(f"no {group_type} representation data found in material-operation TQC tables")
    branches = {
        branch_name: _load_rep_branch(path, branch_name, payload=payload)
        for branch_name, (path, payload) in available_sources.items()
    }
    analysis_index = _load_analysis_index(paths["analysis_kpoints_json"], paths["analysis_kpoints_payload"])
    blocks = _parse_fort180(fort180)
    from irssg.nominal.occupied_trace import with_fallback, boundary_gap
    electron_info = _read_outcar_electron_info(fort180.parent / "OUTCAR")
    filling.state_count(electron_info)
    if operation_kind != ("msg" if electron_info["has_soc"] else "ssg"):
        raise ValueError("OUTCAR LSORBIT disagrees with selected SSG/MSG mode")
    eigenval = filling.read_eigenval(fort180.parent / "EIGENVAL")
    blocks = list(filling.prepare_blocks(blocks, electron_info, eigenval, _block_signature, recover_from_wave=True))
    if not 0 < character_tolerance < 0.5:
        raise ValueError("An unambiguous character tolerance is required")
    energy_tolerance = filling.RESOLUTION
    aggregate = _empty_multiplicities_from_requirements(
        paths["compatibility_requirements_json"],
        paths["compatibility_requirements_payload"],
    )
    if group_type != "all":
        aggregate = {group_type: aggregate.get(group_type, {"by_label": {}, "nested_by_k": {}})}
    output_blocks: list[dict[str, Any]] = []
    unresolved_decompositions: list[dict[str, Any]] = []
    semimetal_cutoffs: list[dict[str, Any]] = []

    filling_holds = []
    measured = set()
    for block in blocks:
        block_out: dict[str, Any] = {
            "block_index": block["block_index"],
            "knum": block["knum"],
            "spin": block["spin"],
            "kname": block["kname"],
            "coordinate": block["coordinate"],
            "operation_indices": block["operation_indices"],
            "band_count": len(block["bands"]),
            "branches": {},
        }
        block_occupied_band_max = _occupied_band_max_for_block(electron_info, block, eigenval)
        block_out["occupied_band_max"] = block_occupied_band_max
        n = int(electron_info["nelect"])
        context = dict(knum=block["knum"], kname=block["kname"], requested_filling=n,
                       boundary_gap_eV=boundary_gap(electron_info, block, eigenval, n, block_occupied_band_max))
        projector = None
        if (electron_info["is_noncollinear"] or electron_info["has_soc"]) and block["spin"] is None:
            from irssg.dual_trace import projector_trace
            def projector(cut, target):
                return projector_trace(fort180.parent, current_data_file, block, eigenval, cut, target)
        from irssg.nelect_boundary import resolve_point
        resolve = with_fallback(_decompose_bands_with_local_merge, _decompose_band, projector=projector,
                                context=context, attempts=attempts if attempts is not None else [],
                                reviews=reviews)
        for branch_name in ("single", "double"):
            branch = branches.get(branch_name)
            if branch is None:
                continue
            match = _match_k_label(block, branch, analysis_index, tolerance=k_tolerance)
            branch_out: dict[str, Any] = {
                "status": match.get("status"),
                "match": {key: value for key, value in match.items() if key != "score"},
                "bands": [],
            }
            if match.get("status") != "matched":
                unresolved_decompositions.append(
                    {
                        "operation_kind": operation_kind,
                        "branch": branch_name,
                        "block_index": block["block_index"],
                        "knum": block["knum"],
                        "kname": block["kname"],
                        "coordinate": block["coordinate"],
                        "band_start": None,
                        "band_end": None,
                        "status": "unmatched_k_point",
                        "reason": match.get("reason"),
                        "residual": None,
                    }
                )
                block_out["branches"][branch_name] = branch_out
                continue
            k_label = str(match["label"])
            k_payload = branch["k_by_label"][k_label]
            if (branch_name, k_label) in measured:
                raise ValueError(f"Repeated independent spectra for {branch_name} {k_label}")
            measured.add((branch_name, k_label))
            irrep_rows, order_status = _ordered_irrep_characters(k_payload, block["operation_indices"])
            branch_out["character_order_status"] = order_status
            branch_out["available_irreps"] = [
                {"label": row["label"], "dimension": row["dimension"]}
                for row in irrep_rows
            ]
            try:
                (
                    band_records,
                    merged_records,
                    branch_multiplicities,
                    unresolved_runs,
                ) = resolve_point(
                    irrep_rows, block, electron_info, eigenval, fort180.parent, current_data_file,
                    block_occupied_band_max, character_tolerance, _decompose_band, resolve, attempts,
                    dict(context, k_label=k_label, coordinate=block["coordinate"]), _AmbiguousFilling)
            except _AmbiguousFilling as exc:
                # A point without a rank obstruction is not an ESFD witness. Keep testing
                # other k points for an independent obstruction. Never compute an
                # SI or assume a multiplicity for the missing point.
                hold = dict(knum=block["knum"], k_label=k_label,
                            branch=branch_name, reason=str(exc))
                filling_holds.append(hold)
                branch_out.update(status="unresolved_fillable", evidence=hold)
                block_out["branches"][branch_name] = branch_out
                continue
            if not unresolved_runs:
                dimension = sum(r["dimension"] * branch_multiplicities.get(r["label"], 0)
                                for r in irrep_rows)
                if dimension != block_occupied_band_max:
                    raise ValueError(f"Incomplete occupied representation at {k_label}: {dimension}")
            branch_out["bands"] = band_records
            branch_out["merged_band_blocks"] = merged_records
            if unresolved_runs:
                branch_out["status"] = "unresolved_band_decomposition"
                for run in unresolved_runs:
                    run_payload = {
                        "operation_kind": operation_kind,
                        "branch": branch_name,
                        "block_index": block["block_index"],
                        "knum": block["knum"],
                        "kname": block["kname"],
                        "k_label": k_label,
                        "k_symbol": str(k_payload.get("fortran_k_label") or k_label),
                        "coordinate": block["coordinate"],
                        "band_start": run["band_start"],
                        "band_end": run["band_end"],
                        "status": run["status"],
                        "decomposition_status": run.get("decomposition_status"),
                        "validation_status": run.get("validation_status"),
                        "semimetal_cutoff": bool(run.get("semimetal_cutoff")),
                        "occupied_band_max": run.get("occupied_band_max"),
                        "completion_band_start": run.get("completion_band_start"),
                        "completion_band_end": run.get("completion_band_end"),
                        "source_bands": run.get("source_bands", []),
                        "filling_proof": run.get("filling_proof"),
                        "closure": run.get("closure"),
                        "boundary_gap_eV": run.get("boundary_gap_eV"),
                        "residual": run["residual"],
                    }
                    if run.get("semimetal_cutoff"):
                        semimetal_cutoffs.append(run_payload)
                    else:
                        unresolved_decompositions.append(run_payload)
            branch_out["multiplicities_at_k"] = branch_multiplicities
            if not unresolved_runs:
                _add_counts(aggregate, branch_name, k_label, branch_multiplicities)
            block_out["branches"][branch_name] = branch_out
        output_blocks.append(block_out)

    if unresolved_decompositions:
        first = unresolved_decompositions[0]
        raise ValueError(
            "band-character decomposition failed after local adjacent-band merge: "
            f"{len(unresolved_decompositions)} unresolved run(s); "
            f"first {first['operation_kind']} {first['branch']} "
            f"knum={first['knum']} kname={first['kname']} "
            f"bands={first['band_start']}-{first['band_end']} "
            f"status={first['status']} residual={first['residual']}"
        )

    for hold in filling_holds:
        if not any(c["branch"] == hold["branch"] for c in semimetal_cutoffs):
            raise _AmbiguousFilling(hold["reason"] + " at " + hold["k_label"])
    if not semimetal_cutoffs:
        for field in ("compatibility_requirements_payload", "required_k_representations_payload"):
            requirements = (paths.get(field) or {}).get("k_representations", {})
            for branch_name in branches:
                for point in requirements.get(branch_name, {}).get("required_k", []):
                    if (branch_name, str(point["k_label"])) not in measured:
                        raise ValueError(f"Missing occupied representation at {point['k_label']}")
    # SI residues have meaning only after the compatibility lattice check.
    indicator_values = {}
    payload = {
        "schema": "irssg_tqc_band_representations_v1",
        "status": "symmetry_enforced_semimetal" if semimetal_cutoffs else "ok",
        "operation_kind": operation_kind,
        "group_type": group_type,
        "source_fort180": str(fort180.resolve()),
        "tqc_summary": str(summary_path.resolve()),
        "analysis_kpoints_json": str(paths["analysis_kpoints_json"]) if paths["analysis_kpoints_json"] else None,
        "compatibility_requirements_json": (
            str(paths["compatibility_requirements_json"])
            if paths["compatibility_requirements_json"]
            else None
        ),
        "required_k_representations_json": (
            str(paths["required_k_representations_json"])
            if paths["required_k_representations_json"]
            else None
        ),
        "representation_data": {
            group_type: (
                str(branch["path"])
                if branch["path"] is not None and _path_exists(branch["path"])
                else f"{summary_path}:representation_tables:{operation_kind}:{group_type}"
            )
            for group_type, branch in branches.items()
        },
        "compatibility_requirements": paths["compatibility_requirements_payload"],
        "material_operation_table_reuse": {
            "status": "used",
            "operation_table_check": material_table_check,
            "band_character_source": "fort.180 material band characters computed from PW/Wannier wavefunctions",
            "representation_table_source": "first-step tqc.data material-operation representation tables",
            "representation_group_type": group_type,
            "fortran_irrep_labels": "when tqc.data is present, Fortran reads the same first-step representation table before writing fort.180",
        },
        "conventions": {
            "t_convention": "+1 unitary, -1 antiunitary",
            "little_group_operation_order": "unitary operations first, then antiunitary operations, preserving IRSSG operation-table order inside each sector",
            "character_phase": "characters_with_phase / fort.180 band characters include exp(-2*pi*i*k dot tau) on unitary little-group operations",
            "antiunitary_su2_character_convention": "antiunitary SU2 matrices are multiplied by [[0,-1],[1,0]] before character-table construction",
        },
        "notes": [
            "Band characters are read from fort.180; Fortran and Python both reuse the first-step material-operation TQC tables when tqc.data is present.",
            "Multiplicity aggregation skips exact duplicate fort.180 blocks to avoid double counting repeated up/down combined output.",
            "Only occupied band blocks selected from OUTCAR NELECT enter the TQC multiplicity aggregation.",
            "Consecutive failed occupied blocks at the same k-point and branch are merged by summing characters and decomposed once.",
            "Topology multiplicities are recomputed from fort.180 characters and the same first-step representation table.",
        ],
        "block_count": len(output_blocks),
        "blocks": output_blocks,
        "semimetal_cutoffs": semimetal_cutoffs,
        "unresolved_fillable_points": filling_holds,
        "multiplicities": aggregate,
        "indicator_values": indicator_values,
    }
    multiplicities_payload = {
        "schema": "irssg_tqc_filled_compatibility_multiplicities_v1",
        "source_band_representations": str(output.resolve()),
        "source_fort180": str(fort180.resolve()),
        "operation_kind": operation_kind,
        "group_type": group_type,
        "requirements": (
            str(paths["compatibility_requirements_json"])
            if paths["compatibility_requirements_json"]
            else None
        ),
        "compatibility_requirements": paths["compatibility_requirements_payload"],
        "material_operation_table_reuse": payload["material_operation_table_reuse"],
        "groups": aggregate,
    }
    representation_data_payload = {
        "schema": "irssg_tqc_representation_data_v1",
        "status": "symmetry_enforced_semimetal" if semimetal_cutoffs else "ok",
        "operation_kind": operation_kind,
        "group_type": group_type,
        "source_fort180": str(fort180.resolve()),
        "source_tqc_data": str(summary_path.resolve()),
        "material_operation_table_reuse": payload["material_operation_table_reuse"],
        "electron_info": electron_info,
        "semimetal_cutoffs": semimetal_cutoffs,
        "unresolved_fillable_points": filling_holds,
        "block_count": len(output_blocks),
        "groups": _compact_multiplicity_groups(aggregate, group_type),
    }
    if file_id(summary_path) != table_id:
        raise ValueError("tqc.data changed during decomposition")
    seal(representation_data_payload, table_id, topology_data["operations"][operation_kind])
    representation_data_path = _write_tqc_representation_data(
        representation_data_output,
        representation_data_payload,
    )
    payload["representation_data_output"] = str(representation_data_path)
    multiplicities_payload["representation_data_output"] = str(representation_data_path)
    if write_detail_json:
        for path, data in ((output, payload), (multiplicities_output, multiplicities_payload)):
            with path.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reuse material-operation TQC representation tables to relabel IRSSG fort.180 band characters."
    )
    parser.add_argument("--fort180", type=Path, default=Path("fort.180"))
    parser.add_argument("--summary", type=Path, help="Path to tqc.data or summary.json.")
    parser.add_argument(
        "--operation-kind",
        choices=OPERATION_KINDS,
        default=os.environ.get("IRSSG_TQC_OPERATION_KIND", "ssg"),
        help="Use spin-group (ssg) or magnetic-group (msg) material operations.",
    )
    parser.add_argument(
        "--group-type",
        choices=("double", "single", "all"),
        default=os.environ.get("IRSSG_TQC_GROUP_TYPE", "double"),
        help="Representation branch to reuse from the material-operation TQC tables. The IRSSG CLI uses double.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--multiplicities-output", type=Path)
    parser.add_argument("--data-output", type=Path, help="Packed representation data file for --si.")
    parser.add_argument("--detail", action="store_true", help="Also write detailed JSON band and multiplicity files.")
    parser.add_argument(
        "--export-fortran-table",
        type=Path,
        help="Write a temporary first-step character table for the Fortran PW/Wannier matcher.",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        help="Current ssg.data/msg.data used by the PW/Wannier run; defaults to operation-kind data file in cwd.",
    )
    parser.add_argument("--k-tolerance", type=float, default=1e-5)
    parser.add_argument("--character-tolerance", type=float, default=1e-5)
    parser.add_argument(
        "--energy-tolerance",
        type=float,
        help="Legacy compatibility only; does not change filling or ESFD resolution.",
    )
    parser.add_argument("--operation-tolerance", type=float)
    parser.add_argument("--preflight", action="store_true", help="Only check whether the material-operation TQC tables can be reused.")
    parser.add_argument("--strict", action="store_true", help="Return nonzero if no material-operation TQC tables are available.")
    args = parser.parse_args(argv)
    if args.operation_tolerance is None:
        args.operation_tolerance = 1e-4 if args.operation_kind == "ssg" else 1e-8

    cwd = Path.cwd()
    summary_path = _find_topology_input(args.summary, cwd)
    if summary_path is None:
        _debug("No tqc.data or summary.json found; keeping original IRSSG representation output")
        if args.preflight or args.export_fortran_table is not None:
            return 1
        return 1 if args.strict else 0
    try:
        summary, topology_data = _load_topology_input(summary_path)
    except Exception as exc:
        sys.stderr.write(f"WARNING: failed to read TQC material topology data: {exc}\n")
        return 1 if args.strict or args.preflight or args.export_fortran_table is not None else 0
    data_file = args.data_file.expanduser().resolve() if args.data_file else None
    if args.preflight:
        payload = preflight_tqc_material_tables(
            summary_path=summary_path,
            summary=summary,
            topology_data=topology_data,
            operation_kind=args.operation_kind,
            group_type=args.group_type,
            data_file=data_file,
            operation_tolerance=float(args.operation_tolerance),
        )
        if os.environ.get("IRSSG_DEBUG"):
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("status") == "ok" else 1
    if args.export_fortran_table is not None:
        try:
            payload = export_fortran_tqc_character_table(
                output=args.export_fortran_table.expanduser().resolve(),
                summary_path=summary_path,
                summary=summary,
                topology_data=topology_data,
                operation_kind=args.operation_kind,
                group_type=args.group_type,
                data_file=data_file,
                operation_tolerance=float(args.operation_tolerance),
            )
        except Exception as exc:
            sys.stderr.write(f"ERROR: failed to export first-step TQC table for Fortran: {exc}\n")
            return 1
        if os.environ.get("IRSSG_DEBUG"):
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    fort180 = args.fort180.expanduser().resolve()
    if not fort180.exists():
        _debug(f"{fort180} does not exist; skipping TQC representation reuse")
        return 1 if args.strict else 0
    representation_data_output = (
        args.data_output
        or cwd / _operation_default_representation_data_name(args.operation_kind)
    ).resolve()
    output = (args.output or cwd / _operation_default_output_name(args.operation_kind)).resolve()
    multiplicities_output = (
        args.multiplicities_output
        or cwd / _operation_default_multiplicities_name(args.operation_kind)
    ).resolve()
    write_detail_json = bool(args.detail or args.output is not None or args.multiplicities_output is not None)
    try:
        payload = match_band_representations(
            fort180=fort180,
            summary_path=summary_path,
            summary=summary,
            topology_data=topology_data,
            operation_kind=args.operation_kind,
            group_type=args.group_type,
            data_file=data_file,
            representation_data_output=representation_data_output,
            output=output,
            multiplicities_output=multiplicities_output,
            write_detail_json=write_detail_json,
            k_tolerance=float(args.k_tolerance),
            character_tolerance=float(args.character_tolerance),
            energy_tolerance=(
                float(args.energy_tolerance)
                if args.energy_tolerance is not None
                else float(args.character_tolerance)
            ),
            operation_tolerance=float(args.operation_tolerance),
        )
    except Exception as exc:
        message = str(exc)
        sys.stderr.write(f"ERROR: TQC representation reuse failed: {message}\n")
        suggestion = _error_suggestion(message)
        if suggestion:
            sys.stderr.write(suggestion + "\n")
        return 1
    _debug(
        f"TQC representation reuse wrote {representation_data_output} "
        f"({payload['block_count']} blocks)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
