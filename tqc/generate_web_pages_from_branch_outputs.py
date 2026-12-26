#!/usr/bin/env python3
"""Generate self web pages from saved per-branch output directories."""

from __future__ import annotations

from tqc import _compat
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from generate_self_web_pages import (
    h,
    label_sort_key,
    page,
    render_characters,
    render_dbandrep,
    render_dsitesym,
    render_indicator,
    safe_label,
    table,
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def group_label_from_dir(group_dir: Path) -> tuple[str, str]:
    name = group_dir.name
    for prefix in ("ssg_", "msg_"):
        if name.startswith(prefix):
            return prefix[:-1], _compat.remove_prefix(name, prefix).replace("_", ".")
    return "ssg", name.replace("_", ".")


def group_sort_key(group_dir: Path) -> tuple[Any, ...]:
    _prefix, label = group_label_from_dir(group_dir)
    return label_sort_key(label)


def branch_dirs(input_root: Path) -> list[Path]:
    dirs: dict[Path, None] = {}
    for path in input_root.rglob("bs_web.json"):
        group_dir = path.parent
        required = [
            "ebr_web.json",
            "indicator_summary.json",
            "audit.json",
        ]
        if all((group_dir / name).exists() for name in required):
            dirs[group_dir] = None
    for path in input_root.rglob("single_web.json"):
        group_dir = path.parent
        required = [
            "double_web.json",
            "single_bs.json",
            "double_bs.json",
            "single_ebr.json",
            "double_ebr.json",
            "single_indicator.json",
            "double_indicator.json",
        ]
        if all((group_dir / name).exists() for name in required):
            dirs[group_dir] = None
    return sorted(dirs, key=group_sort_key)


def compact_indicator_payload(indicator: dict[str, Any], bs_data: dict[str, Any]) -> dict[str, Any]:
    payload = dict(indicator)
    payload["dBS"] = bs_data.get("nullity_c")
    payload["dAI"] = indicator.get("atomic_rank_in_bs_lattice")
    return payload


def audit_payload(group_dir: Path) -> tuple[dict[str, Any], bool]:
    audit = {
        "schema": "ssg_audit_bundle_v1",
        "ssgnum": group_label_from_dir(group_dir)[1],
        "branches": {},
    }
    found = False
    for group_type in ("single", "double"):
        path = group_dir / f"{group_type}_audit.json"
        bs_audit = read_json(path) if path.exists() else {}
        found = found or bool(bs_audit)
        audit["branches"][group_type] = {"bs": bs_audit, "ebr": {}}
    return audit, found


def web_payloads(group_dir: Path) -> tuple[str, str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bool]:
    prefix, label = group_label_from_dir(group_dir)
    compact_bs = group_dir / "bs_web.json"
    compact_ebr = group_dir / "ebr_web.json"
    compact_indicator = group_dir / "indicator_summary.json"
    compact_audit = group_dir / "audit.json"
    if compact_bs.exists() and compact_ebr.exists() and compact_indicator.exists():
        audit = read_json(compact_audit) if compact_audit.exists() else {
            "schema": "ssg_audit_bundle_v1",
            "ssgnum": label,
            "branches": {},
        }
        return (
            prefix,
            label,
            read_json(compact_bs),
            read_json(compact_ebr),
            read_json(compact_indicator),
            audit,
            compact_audit.exists(),
        )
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
    indicator = {
        "schema": "ssg_indicator_summary_v1",
        "ssgnum": label,
        "branches": {},
    }
    for group_type in ("single", "double"):
        bs_data = read_json(group_dir / f"{group_type}_bs.json")
        bs_web["branches"][group_type] = read_json(group_dir / f"{group_type}_web.json")
        ebr_web["branches"][group_type] = read_json(group_dir / f"{group_type}_ebr.json")
        raw_indicator = read_json(group_dir / f"{group_type}_indicator.json")
        indicator["branches"][group_type] = compact_indicator_payload(raw_indicator, bs_data)
    audit, has_audit = audit_payload(group_dir)
    return prefix, label, bs_web, ebr_web, indicator, audit, has_audit


def generate_group(
    group_dir: Path,
    out_dir: Path,
    *,
    write_characters_without_audit: bool,
    skip_existing: bool = False,
) -> tuple[str, str, str, str, str | None]:
    prefix, label, bs_web, ebr_web, indicator, audit, has_audit = web_payloads(group_dir)
    stem = f"{prefix}_{safe_label(label)}"
    db_file = f"DBANDREP-self-{stem}.html"
    ds_file = f"Dsitesym-self-{stem}.html"
    ind_file = f"Indicator-self-{stem}.html"
    ch_file = f"Characters-self-{stem}.html"
    if not (has_audit or write_characters_without_audit):
        ch_file = None
    expected = [db_file, ds_file, ind_file] + ([ch_file] if ch_file else [])
    if skip_existing and all((out_dir / name).exists() for name in expected):
        return label, db_file, ds_file, ind_file, ch_file
    (out_dir / db_file).write_text(render_dbandrep(label, bs_web, ebr_web, audit), encoding="utf-8")
    (out_dir / ds_file).write_text(render_dsitesym(label, ebr_web, indicator, bs_web, audit), encoding="utf-8")
    (out_dir / ind_file).write_text(render_indicator(label, indicator), encoding="utf-8")
    if ch_file:
        (out_dir / ch_file).write_text(render_characters(label, audit), encoding="utf-8")
    return label, db_file, ds_file, ind_file, ch_file


def generate_group_worker(args: tuple[Path, Path, bool, bool]) -> tuple[str, str, str, str, str | None]:
    group_dir, out_dir, write_characters_without_audit, skip_existing = args
    return generate_group(
        group_dir,
        out_dir,
        write_characters_without_audit=write_characters_without_audit,
        skip_existing=skip_existing,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--write-empty-characters",
        action="store_true",
        help="Write Characters pages even when saved audit payloads are absent.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel HTML writer workers.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Do not rewrite a group's HTML files when all expected files already exist.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    input_dirs = branch_dirs(args.input_root)
    if args.workers > 1:
        work_items = [(group_dir, args.out, args.write_empty_characters, args.skip_existing) for group_dir in input_dirs]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            groups = list(
                executor.map(generate_group_worker, work_items)
            )
    else:
        groups = [
            generate_group(
                group_dir,
                args.out,
                write_characters_without_audit=args.write_empty_characters,
                skip_existing=args.skip_existing,
            )
            for group_dir in input_dirs
        ]
    index_rows = []
    for label, db_file, ds_file, ind_file, ch_file in groups:
        index_rows.append(
            [
                h(label),
                f'<a href="{h(db_file)}">open</a>',
                f'<a href="{h(ds_file)}">open</a>',
                f'<a href="{h(ind_file)}">open</a>',
                f'<a href="{h(ch_file)}">open</a>' if ch_file else "not saved",
            ]
        )
    (args.out / "index.html").write_text(
        page(
            "Self-computed web output index",
            table(["Group", "Canonical PRE DBANDREP", "Dsitesym", "Indicator", "Characters"], index_rows),
        ),
        encoding="utf-8",
    )
    print(f"wrote {len(groups)} groups to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
