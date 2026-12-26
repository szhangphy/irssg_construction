#!/usr/bin/env python3
"""Run BS/EBR/indicator calculation for a list of identify.pkl SSG labels."""

from __future__ import annotations

from tqc import _compat
import argparse
import concurrent.futures as futures
import html
import json
import os
import re
import subprocess
import sys
import traceback
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from msg_ops_source import load_msg_entry_for_label


if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


@dataclass(frozen=True)
class GroupResult:
    group_type: str
    d_bs: int | None
    d_ai: int | None
    free_rank: int | None
    topology: str
    status: str


@dataclass(frozen=True)
class LabelResult:
    label: str
    groups: tuple[GroupResult, ...]


def safe_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in label).replace(".", "_")


def run_cmd(cmd: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def compact_json_file(path: Path, keys: list[str]) -> None:
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    compact = {key: data[key] for key in keys if key in data}
    path.write_text(json.dumps(compact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def html_text(fragment: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", fragment, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.split())


def html_table_rows(table_html: str) -> list[list[dict[str, str]]]:
    rows: list[list[dict[str, str]]] = []
    for row_html in re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.IGNORECASE | re.DOTALL):
        cells = [
            {
                "html": cell_html.strip(),
                "text": html_text(cell_html),
            }
            for _tag, cell_html in re.findall(
                r"<(td|th)[^>]*>(.*?)</\1>",
                row_html,
                flags=re.IGNORECASE | re.DOTALL,
            )
        ]
        if cells:
            rows.append(cells)
    return rows


def parse_bilbao_number(page_text: str) -> str | None:
    match = re.search(r"\bN(?:o)?\.\s*([0-9]+(?:\.[0-9]+)?)", page_text)
    return match.group(1) if match else None


def parse_dbandrep_html(path: Path) -> dict[str, object]:
    page = path.read_text(encoding="utf-8", errors="ignore")
    tables = re.findall(r"<table[^>]*>(.*?)</table>", page, flags=re.IGNORECASE | re.DOTALL)
    main_table: list[list[dict[str, str]]] = []
    monodromy_table: list[list[dict[str, str]]] = []
    for table in tables:
        rows = html_table_rows(table)
        if not rows:
            continue
        header = [cell["text"] for cell in rows[0]]
        if header[:5] == [
            "Maximal k-vector",
            "Compatibility relations",
            "Intermediate path",
            "Compatibility relations",
            "Maximal k-vector",
        ]:
            main_table = rows
        elif (
            header[:4] == [
                "Maximal k-vector",
                "Intermediate path",
                "Maximal k-vector",
                "Connections",
            ]
            or header[:3] == [
                "Maximal k-vector",
                "Maximal k-vector",
                "Connections",
            ]
        ):
            monodromy_table = rows

    compatibility_rows: list[dict[str, object]] = []
    for idx, cells in enumerate(main_table[1:], start=1):
        if len(cells) < 5:
            continue
        compatibility_rows.append(
            {
                "index": idx,
                "left_maximal": cells[0],
                "left_compatibility": cells[1],
                "path": cells[2],
                "right_compatibility": cells[3],
                "right_maximal": cells[4],
            }
        )

    monodromy_rows: list[dict[str, object]] = []
    for idx, cells in enumerate(monodromy_table[1:], start=1):
        if len(cells) >= 4:
            monodromy_rows.append(
                {
                    "index": idx,
                    "left_maximal": cells[0],
                    "path": cells[1],
                    "right_maximal": cells[2],
                    "connections": cells[3],
                }
            )
        elif len(cells) >= 3:
            monodromy_rows.append(
                {
                    "index": idx,
                    "left_maximal": cells[0],
                    "path": None,
                    "right_maximal": cells[1],
                    "connections": cells[2],
                }
            )

    return {
        "source_file": str(path),
        "bns": parse_bilbao_number(page),
        "compatibility_rows": compatibility_rows,
        "monodromy_rows": monodromy_rows,
    }


def parse_dsitesym_html(path: Path) -> dict[str, object]:
    page = path.read_text(encoding="utf-8", errors="ignore")
    tables = re.findall(r"<table[^>]*>(.*?)</table>", page, flags=re.IGNORECASE | re.DOTALL)
    parsed_tables = [
        html_table_rows(table)
        for table in tables
    ]
    band_table = next(
        (
            table
            for table in parsed_tables
            if any(row and row[0]["text"] == "Band-rep." for row in table)
        ),
        [],
    )
    return {
        "source_file": str(path),
        "bns": parse_bilbao_number(page),
        "rows": [
            {
                "index": idx,
                "cells": row,
            }
            for idx, row in enumerate(band_table, start=1)
        ],
    }


@lru_cache(maxsize=16)
def reference_info_index(info_dir_text: str) -> dict[str, dict[str, Path]]:
    info_dir = Path(info_dir_text)
    index: dict[str, dict[str, Path]] = {}
    if not info_dir.exists():
        return index
    for prefix in ("DBANDREP", "Dsitesym"):
        for path in sorted(info_dir.glob(f"{prefix}-*.html")):
            page = path.read_text(encoding="utf-8", errors="ignore")
            bns = parse_bilbao_number(page)
            if bns is None:
                continue
            index.setdefault(bns, {})[prefix] = path
    return index


def reference_info_for_label(label: str, msg_pkl: Path, info_dir: Path | None) -> dict[str, object]:
    if info_dir is None:
        return {}
    entry = load_msg_entry_for_label(label, msg_pkl=msg_pkl)
    bns = str(entry.get("BNS", "")).strip()
    if not bns:
        return {}
    paths = reference_info_index(str(info_dir.resolve())).get(bns, {})
    payload: dict[str, object] = {
        "bns": bns,
        "info_dir": str(info_dir.resolve()),
    }
    if "DBANDREP" in paths:
        payload["dbandrep"] = parse_dbandrep_html(paths["DBANDREP"])
    if "Dsitesym" in paths:
        payload["dsitesym"] = parse_dsitesym_html(paths["Dsitesym"])
    return payload


def compact_wyckoff_position(position: dict[str, object]) -> dict[str, object]:
    keys = [
        "letter",
        "multiplicity",
        "dimension",
        "representative_coordinate",
        "x0",
        "basis_vecs",
        "site_symmetry",
        "site_symmetry_custom",
        "unitary_site_symmetry",
        "spatial_site_symmetry_custom",
        "stabilizer_order",
        "stabilizer_operation_indices",
    ]
    return {key: position[key] for key in keys if key in position}


def compact_site_irrep_entry(entry: dict[str, object]) -> dict[str, object]:
    keys = [
        "letter",
        "site_symmetry",
        "site_symmetry_custom",
        "unitary_site_symmetry",
        "spatial_site_symmetry_custom",
        "stabilizer_order",
        "unitary_stabilizer_order",
        "group_type",
        "irreps",
    ]
    return {key: entry[key] for key in keys if key in entry}


def compact_web_site_irrep_entry(entry: dict[str, object]) -> dict[str, object]:
    payload = {
        key: entry[key]
        for key in (
            "letter",
            "site_symmetry",
            "site_symmetry_custom",
            "unitary_site_symmetry",
            "spatial_site_symmetry_custom",
            "stabilizer_order",
            "unitary_stabilizer_order",
            "group_type",
        )
        if key in entry
    }
    irreps = entry.get("irreps")
    if isinstance(irreps, list):
        payload["irreps"] = [
            {
                key: irrep[key]
                for key in ("label", "dimension", "torsion")
                if isinstance(irrep, dict) and key in irrep
            }
            for irrep in irreps
            if isinstance(irrep, dict)
        ]
    return payload


def compact_web_ebr_k_label(entry: dict[str, object]) -> dict[str, object]:
    payload = {
        key: entry[key]
        for key in ("label", "nfree", "sample_alpha", "sample_k", "irreps")
        if key in entry
    }
    wyckoff_ebrs = entry.get("wyckoff_ebrs")
    if isinstance(wyckoff_ebrs, list):
        payload["wyckoff_ebrs"] = [
            {
                key: ebr[key]
                for key in ("wyckoff_letter", "site_irrep", "site_irrep_dimension", "multiplicities")
                if isinstance(ebr, dict) and key in ebr
            }
            for ebr in wyckoff_ebrs
            if isinstance(ebr, dict)
        ]
    return payload


def final_variable_k_labels(indicator: dict[str, object]) -> set[str]:
    labels: set[str] = set()
    variables = indicator.get("variables")
    if not isinstance(variables, list):
        return labels
    for variable in variables:
        if not isinstance(variable, dict):
            continue
        for key in ("k_label", "paper_manifold", "manifold"):
            value = variable.get(key)
            if value is not None:
                labels.add(str(value))
                break
    return labels


def compact_atomic_generator_columns(indicator: dict[str, object]) -> list[dict[str, object]]:
    generators = indicator.get("atomic_generators")
    columns = indicator.get("atomic_generator_columns_in_variables")
    if not isinstance(generators, list) or not isinstance(columns, list):
        return []
    entries: list[dict[str, object]] = []
    for generator, column in zip(generators, columns):
        if not isinstance(generator, dict) or not isinstance(column, list):
            continue
        entries.append(
            {
                "generator": dict(generator),
                "multiplicities": column,
            }
        )
    return entries


def compact_ebr_web_payload(data: dict[str, object], indicator: dict[str, object]) -> dict[str, object]:
    real_space = data.get("real_space_wyckoff")
    if not isinstance(real_space, dict):
        real_space = {}
    site_irreps = data.get("site_irreps")
    if not isinstance(site_irreps, dict):
        site_irreps = {}

    wyckoff_positions = real_space.get("wyckoff_positions")
    if not isinstance(wyckoff_positions, list):
        wyckoff_positions = []
    wyckoff_site_irreps = site_irreps.get("wyckoff_site_irreps")
    if not isinstance(wyckoff_site_irreps, list):
        wyckoff_site_irreps = []
    k_label_entries = data.get("k_labels", [])
    if not isinstance(k_label_entries, list):
        k_label_entries = []

    return {
        "schema": "ssg_ebr_web_v1",
        "sgnum": data.get("sgnum"),
        "ssgnum": real_space.get("ssg_label"),
        "group_type": data.get("group_type"),
        "basis": data.get("basis"),
        "source": data.get("source"),
        "real_space_wyckoff": {
            "sgnum": real_space.get("sgnum"),
            "ssg_label": real_space.get("ssg_label"),
            "msg_label": real_space.get("msg_label"),
            "spatial_label": real_space.get("spatial_label"),
            "basis": real_space.get("basis"),
            "source": real_space.get("source"),
            "selected_origin_shift": real_space.get("selected_origin_shift"),
            "wyckoff_positions": [
                compact_wyckoff_position(position)
                for position in wyckoff_positions
                if isinstance(position, dict)
            ],
        },
        "site_irreps": {
            "sgnum": site_irreps.get("sgnum"),
            "ssg_label": site_irreps.get("ssg_label"),
            "msg_label": site_irreps.get("msg_label"),
            "basis": site_irreps.get("basis"),
            "source": site_irreps.get("source"),
            "group_type": site_irreps.get("group_type"),
            "wyckoff_site_irreps": [
                compact_web_site_irrep_entry(entry)
                for entry in wyckoff_site_irreps
                if isinstance(entry, dict)
            ],
        },
        "k_labels": [
            compact_web_ebr_k_label(entry)
            for entry in k_label_entries
            if isinstance(entry, dict)
        ],
    }


def compact_ebr_audit_payload(data: dict[str, object], indicator: dict[str, object]) -> dict[str, object]:
    site_irreps = data.get("site_irreps")
    if not isinstance(site_irreps, dict):
        site_irreps = {}
    wyckoff_site_irreps = site_irreps.get("wyckoff_site_irreps")
    if not isinstance(wyckoff_site_irreps, list):
        wyckoff_site_irreps = []
    return {
        "schema": "ssg_ebr_audit_v1",
        "sgnum": data.get("sgnum"),
        "group_type": data.get("group_type"),
        "basis": data.get("basis"),
        "source": data.get("source"),
        "site_irrep_character_tables": [
            compact_site_irrep_entry(entry)
            for entry in wyckoff_site_irreps
            if isinstance(entry, dict)
        ],
        "atomic_generator_basis": {
            "variable_layer": indicator.get("variable_layer"),
            "variables": indicator.get("variables", []),
        },
        "atomic_generator_columns": compact_atomic_generator_columns(indicator),
        "closed_atomic_columns_in_variables": indicator.get("closed_atomic_columns_in_variables", []),
        "atomic_basis_in_variables": indicator.get("atomic_basis_in_variables", []),
        "valid_raw_atomic_combinations": indicator.get("valid_raw_atomic_combinations", []),
        "closed_raw_atomic_combinations": indicator.get("closed_raw_atomic_combinations", []),
    }


def compact_indicator_payload(indicator: dict[str, object], bs_data: dict[str, object]) -> dict[str, object]:
    keys = [
        "sgnum",
        "group_type",
        "basis",
        "variable_layer",
        "variable_count",
        "bs_rank",
        "raw_atomic_generator_count",
        "accepted_atomic_generator_count",
        "rejected_atomic_generator_count",
        "closed_atomic_generator_count",
        "atomic_rank_in_variable_lattice",
        "atomic_rank_in_bs_lattice",
        "indicator_free_rank",
        "indicator_factors",
        "indicator_group",
        "indicator_expressions",
        "indicator_expression_basis",
        "indicator_status",
        "variables",
        "bs_integer_basis",
        "atomic_smith_diagonal",
        "atomic_smith_left_transform",
        "source",
    ]
    payload = {key: indicator[key] for key in keys if key in indicator}
    payload["dBS"] = bs_data.get("nullity_c")
    payload["dAI"] = indicator.get("atomic_rank_in_bs_lattice")
    return payload


def write_final_success_outputs(
    group_dir: Path,
    label: str,
    *,
    msg_pkl: Path,
    reference_info_dir: Path | None,
    group_types: tuple[str, ...],
) -> None:
    reference_info = reference_info_for_label(label, msg_pkl, reference_info_dir)
    bs_web = {
        "schema": "ssg_bs_web_bundle_v1",
        "ssgnum": label,
        "branches": {},
    }
    ebr_web = {
        "schema": "ssg_ebr_web_bundle_v1",
        "ssgnum": label,
        "branches": {},
    }
    indicator_summary = {
        "schema": "ssg_indicator_summary_v1",
        "ssgnum": label,
        "branches": {},
    }
    audit = {
        "schema": "ssg_audit_bundle_v1",
        "ssgnum": label,
        "branches": {},
    }
    for group_type in group_types:
        bs_data = read_json(group_dir / f"{group_type}_bs.json")
        bs_web_data = read_json(group_dir / f"{group_type}_web.json")
        bs_audit_data = read_json(group_dir / f"{group_type}_audit.json")
        ebr_data = read_json(group_dir / f"{group_type}_ebr.json")
        indicator = read_json(group_dir / f"{group_type}_indicator.json")
        if not isinstance(bs_data, dict) or not isinstance(bs_web_data, dict):
            raise TypeError(f"unexpected BS payload for {label} {group_type}")
        if not isinstance(bs_audit_data, dict):
            raise TypeError(f"unexpected BS audit payload for {label} {group_type}")
        if not isinstance(ebr_data, dict) or not isinstance(indicator, dict):
            raise TypeError(f"unexpected EBR/indicator payload for {label} {group_type}")
        bs_web["branches"][group_type] = bs_web_data
        ebr_web["branches"][group_type] = compact_ebr_web_payload(ebr_data, indicator)
        indicator_summary["branches"][group_type] = compact_indicator_payload(indicator, bs_data)
        audit["branches"][group_type] = {
            "bs": bs_audit_data,
            "ebr": compact_ebr_audit_payload(ebr_data, indicator),
        }
    if reference_info:
        dbandrep = reference_info.get("dbandrep")
        if isinstance(dbandrep, dict):
            bs_web["reference_info"] = {
                "bns": reference_info.get("bns"),
                "info_dir": reference_info.get("info_dir"),
                "dbandrep_source_file": dbandrep.get("source_file"),
                "dbandrep_compatibility_row_count": len(dbandrep.get("compatibility_rows", [])),
                "dbandrep_monodromy_row_count": len(dbandrep.get("monodromy_rows", [])),
            }
        dsitesym = reference_info.get("dsitesym")
        if isinstance(dsitesym, dict):
            ebr_web["reference_info"] = {
                "bns": reference_info.get("bns"),
                "info_dir": reference_info.get("info_dir"),
                "dsitesym_source_file": dsitesym.get("source_file"),
                "dsitesym_row_count": len(dsitesym.get("rows", [])),
            }

    (group_dir / "bs_web.json").write_text(
        json.dumps(bs_web, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (group_dir / "ebr_web.json").write_text(
        json.dumps(ebr_web, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (group_dir / "indicator_summary.json").write_text(
        json.dumps(indicator_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (group_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def cleanup_successful_group(
    group_dir: Path,
    *,
    keep_intermediate: bool,
    save_c_json: bool,
    msg_pkl: Path,
    reference_info_dir: Path | None,
    group_types: tuple[str, ...],
) -> None:
    if keep_intermediate:
        return
    label = _compat.remove_prefix(group_dir.name, "ssg_").replace("_", ".")
    write_final_success_outputs(
        group_dir,
        label,
        msg_pkl=msg_pkl,
        reference_info_dir=reference_info_dir,
        group_types=group_types,
    )
    removable_names = [
        "geometry.json",
        "real_space_wyckoff.json",
        "geometry.log",
        "single_bs.log",
        "single_ebr.log",
        "single_indicator.log",
        "double_bs.log",
        "double_ebr.log",
        "double_indicator.log",
        "single_data.json",
        "double_data.json",
        "single_bs.json",
        "double_bs.json",
        "single_ebr.json",
        "double_ebr.json",
        "single_indicator.json",
        "double_indicator.json",
        "single_web.json",
        "double_web.json",
        "single_audit.json",
        "double_audit.json",
    ]
    if not save_c_json:
        removable_names.extend(["single_c.json", "double_c.json"])
    for name in removable_names:
        path = group_dir / name
        if path.exists():
            path.unlink()


def write_group_html_and_verify(group_dir: Path, label: str, html_out: Path) -> None:
    from generate_web_pages_from_branch_outputs import generate_group
    from verify_self_web_indicators import expected_from_group_dir, parse_indicator_html, safe_label as web_safe_label

    html_out.mkdir(parents=True, exist_ok=True)
    generate_group(
        group_dir,
        html_out,
        write_characters_without_audit=True,
        skip_existing=False,
    )
    html_path = html_out / f"Indicator-self-ssg_{web_safe_label(label)}.html"
    expected = expected_from_group_dir(group_dir)
    actual = parse_indicator_html(html_path)
    failures: list[str] = []
    for branch in ("single", "double"):
        if branch not in expected:
            continue
        if branch not in actual:
            failures.append(f"{label} {branch}: missing HTML row")
            continue
        for key in ("dBS", "dAI", "indicator_group"):
            if actual[branch].get(key) != expected[branch].get(key):
                failures.append(
                    f"{label} {branch} {key}: HTML={actual[branch].get(key)!r} JSON={expected[branch].get(key)!r}"
                )
    log_text = "checked_branch_rows 2\nfailures 0\n" if not failures else "\n".join(failures) + "\n"
    (group_dir / "html_indicator_verify.log").write_text(log_text, encoding="utf-8")
    if failures:
        raise ValueError("HTML indicator verification failed:\n" + "\n".join(failures))


def run_label(
    label: str,
    repo: Path,
    msg_pkl: Path,
    out_root: Path,
    python: str,
    save_c_json: bool,
    write_web_json: bool,
    keep_intermediate: bool,
    reference_info_dir: Path | None,
    html_out: Path | None,
    workers: int = 1,
    group_types: tuple[str, ...] = ("double",),
) -> LabelResult:
    active_group_types = tuple(group_types)
    if not active_group_types:
        raise ValueError("at least one group type must be selected")
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    worker_count = max(1, int(workers))
    if worker_count > 1:
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")

    group_dir = out_root / f"ssg_{safe_label(label)}"
    group_dir.mkdir(parents=True, exist_ok=True)
    geometry = group_dir / "geometry.json"
    real_space = group_dir / "real_space_wyckoff.json"

    try:
        run_cmd(
            [
                python,
                "-u",
                "exact_k_geometry_from_swyckoff.py",
                label,
                str(geometry),
                "--msg-pkl",
                str(msg_pkl),
            ],
            repo,
            group_dir / "geometry.log",
            env,
        )
    except Exception:
        (group_dir / "ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
        return LabelResult(
            label,
            tuple(
                GroupResult(group_type, None, None, None, "ERROR", "geometry_error")
                for group_type in active_group_types
            ),
        )

    def run_group_type(group_type: str) -> GroupResult:
        data_json = group_dir / f"{group_type}_data.json"
        c_json = group_dir / f"{group_type}_c.json"
        bs_json = group_dir / f"{group_type}_bs.json"
        web_json = group_dir / f"{group_type}_web.json"
        audit_json = group_dir / f"{group_type}_audit.json"
        ebr_json = group_dir / f"{group_type}_ebr.json"
        indicator_json = group_dir / f"{group_type}_indicator.json"
        try:
            bs_cmd = [
                python,
                "-u",
                "generate_bs_from_sg.py",
                label,
                "--group-type",
                group_type,
                "--geometry-input",
                str(geometry),
                "--msg-pkl",
                str(msg_pkl),
                "--data-output",
                str(data_json),
                "--output",
                str(bs_json),
                "--workers",
                str(worker_count),
            ]
            if write_web_json:
                bs_cmd += ["--web-output", str(web_json)]
            bs_cmd += ["--audit-output", str(audit_json)]
            if save_c_json:
                bs_cmd += ["--c-output", str(c_json)]
            run_cmd(
                bs_cmd,
                repo,
                group_dir / f"{group_type}_bs.log",
                env,
            )

            ebr_cmd = [
                python,
                "-u",
                "generate_ebr_from_sg.py",
                label,
                "--group-type",
                group_type,
                "--geometry-input",
                str(geometry),
                "--msg-pkl",
                str(msg_pkl),
                "--data-input",
                str(data_json),
                "--output",
                str(ebr_json),
                "--workers",
                str(worker_count),
            ]
            if real_space.exists():
                ebr_cmd += ["--real-space-wyckoff-input", str(real_space)]
            else:
                ebr_cmd += ["--real-space-wyckoff-output", str(real_space)]
            run_cmd(ebr_cmd, repo, group_dir / f"{group_type}_ebr.log", env)

            run_cmd(
                [
                    python,
                    "-u",
                    "compute_topological_indicator.py",
                    "--bs-json",
                    str(bs_json),
                    "--ebr-json",
                    str(ebr_json),
                    "--output",
                    str(indicator_json),
                ],
                repo,
                group_dir / f"{group_type}_indicator.log",
                env,
            )

            bs_data = json.loads(bs_json.read_text(encoding="utf-8"))
            indicator = json.loads(indicator_json.read_text(encoding="utf-8"))
            d_bs = int(bs_data["nullity_c"])
            d_ai = int(indicator["atomic_rank_in_bs_lattice"])
            free_rank = int(indicator["indicator_free_rank"])
            status = "ok" if free_rank == 0 else "free_rank"
            return GroupResult(
                group_type,
                d_bs,
                d_ai,
                free_rank,
                str(indicator["indicator_group"]),
                status,
            )
        except Exception:
            (group_dir / f"{group_type}_ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
            return GroupResult(group_type, None, None, None, "ERROR", "error")

    rows = [run_group_type(group_type) for group_type in active_group_types]
    if all(row.status == "ok" for row in rows):
        if html_out is not None:
            try:
                write_group_html_and_verify(group_dir, label, html_out)
            except Exception:
                (group_dir / "HTML_ERROR.log").write_text(traceback.format_exc(), encoding="utf-8")
                rows = [
                    GroupResult(
                        row.group_type,
                        row.d_bs,
                        row.d_ai,
                        row.free_rank,
                        row.topology,
                        "html_error",
                    )
                    for row in rows
                ]
                return LabelResult(label, tuple(rows))
        cleanup_successful_group(
            group_dir,
            keep_intermediate=keep_intermediate,
            save_c_json=save_c_json,
            msg_pkl=msg_pkl,
            reference_info_dir=reference_info_dir,
            group_types=active_group_types,
        )
    return LabelResult(label, tuple(rows))


def selected_group_types(group_type: str) -> tuple[str, ...]:
    if group_type == "all":
        return ("single", "double")
    if group_type in {"single", "double"}:
        return (group_type,)
    raise ValueError(f"unsupported group type {group_type!r}")


def label_sort_key(label: str) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part for part in label.split("."))


def result_sort_key(result: LabelResult) -> tuple[object, ...]:
    return label_sort_key(result.label)


def resolve_unified_worker_count(
    workers: int,
    *legacy_values: int | None,
) -> int:
    legacy_worker_values = [int(value) for value in legacy_values if value is not None]
    if legacy_worker_values:
        if len(set(legacy_worker_values)) != 1:
            raise SystemExit("Use one unified --workers value; separate worker counts are no longer supported.")
        legacy_worker_count = legacy_worker_values[0]
        if int(workers) != 1 and int(workers) != legacy_worker_count:
            raise SystemExit("Use one unified --workers value; separate worker counts are no longer supported.")
        return max(1, legacy_worker_count if int(workers) == 1 else int(workers))
    return max(1, int(workers))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--msg-pkl", type=Path, required=True)
    parser.add_argument("--labels-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Unified worker count for label jobs and independent tasks inside each active branch.",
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
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--save-c-json",
        action="store_true",
        help="Persist generated C JSON files. Disabled by default because large groups can write hundreds of MB per group type.",
    )
    parser.add_argument(
        "--no-web-json",
        dest="write_web_json",
        action="store_false",
        help="Do not write compact web-facing JSON files.",
    )
    parser.set_defaults(write_web_json=True)
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep geometry, primitive data, real-space Wyckoff cache, and success logs.",
    )
    parser.add_argument(
        "--reference-info-dir",
        type=Path,
        help="Optional directory containing DBANDREP-*.html and Dsitesym-*.html reference pages to embed in final web JSON.",
    )
    parser.add_argument(
        "--html-out",
        type=Path,
        help="Write self-computed HTML pages for each successful label immediately and verify dBS/dAI/indicator.",
    )
    args = parser.parse_args()

    repo = args.repo.resolve()
    msg_pkl = args.msg_pkl.resolve()
    out_root = args.out.resolve()
    html_out = args.html_out.resolve() if args.html_out is not None else None
    reference_info_dir = args.reference_info_dir.resolve() if args.reference_info_dir is not None else None
    worker_count = resolve_unified_worker_count(
        args.workers,
        args.rep_workers,
        args.ebr_workers,
        args.cell_workers,
    )
    group_types = selected_group_types(args.group_type)
    labels = [
        line.strip()
        for line in args.labels_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels.sort(key=label_sort_key)
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[LabelResult] = []
    failed = False
    with futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_by_label = {
            executor.submit(
                run_label,
                label,
                repo,
                msg_pkl,
                out_root,
                args.python,
                args.save_c_json,
                args.write_web_json,
                args.keep_intermediate,
                reference_info_dir,
                html_out,
                worker_count,
                group_types,
            ): label
            for label in labels
        }
        for future in futures.as_completed(future_by_label):
            label = future_by_label[future]
            try:
                result = future.result()
            except Exception:
                result = LabelResult(
                    label,
                    tuple(
                        GroupResult(group_type, None, None, None, "ERROR", "error")
                        for group_type in group_types
                    ),
                )
                (out_root / f"ssg_{safe_label(label)}" / "ERROR.log").write_text(
                    traceback.format_exc(),
                    encoding="utf-8",
                )
            results.append(result)
            for group in result.groups:
                if group.status != "ok":
                    failed = True
            text = " | ".join(
                (
                    f"{group.group_type}: status={group.status} dBS={group.d_bs} "
                    f"dAI={group.d_ai} free={group.free_rank} topology={group.topology}"
                )
                for group in result.groups
            )
            print(f"{result.label} | {text}", flush=True)

    summary = out_root / "summary.tsv"
    with summary.open("w", encoding="utf-8") as handle:
        handle.write("ssgNum\tgroup_type\tstatus\tdBS\tdAI\tfree_rank\ttopology\n")
        for result in sorted(results, key=result_sort_key):
            for group in result.groups:
                handle.write(
                    f"{result.label}\t{group.group_type}\t{group.status}\t"
                    f"{group.d_bs if group.d_bs is not None else ''}\t"
                    f"{group.d_ai if group.d_ai is not None else ''}\t"
                    f"{group.free_rank if group.free_rank is not None else ''}\t"
                    f"{group.topology}\n"
                )
    print(f"summary: {summary}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
