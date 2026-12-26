#!/usr/bin/env python3
"""Verify self-generated Indicator HTML against the source JSON outputs."""

from __future__ import annotations

from tqc import _compat
import argparse
import html
import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def safe_label(label: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in label).replace(".", "_")


def group_label_from_dir(group_dir: Path) -> tuple[str, str]:
    name = group_dir.name
    for prefix in ("ssg_", "msg_"):
        if name.startswith(prefix):
            return prefix[:-1], _compat.remove_prefix(name, prefix).replace("_", ".")
    return "ssg", name.replace("_", ".")


class TableCellParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._current_row = []
        elif tag == "td" and self._current_row is not None:
            self._current_cell = []
        elif tag == "br" and self._current_cell is not None:
            self._current_cell.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._current_row is not None and self._current_cell is not None:
            self._current_row.append(clean_text("".join(self._current_cell)))
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None:
            if self._current_row:
                self.rows.append(self._current_row)
            self._current_row = None

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(html.unescape(f"&{name};"))

    def handle_charref(self, name: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(html.unescape(f"&#{name};"))


def clean_text(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


def parse_indicator_html(path: Path) -> dict[str, dict[str, str]]:
    parser = TableCellParser()
    parser.feed(path.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, str]] = {}
    for row in parser.rows:
        if len(row) < 4:
            continue
        branch = row[0]
        if branch not in {"single", "double"}:
            continue
        rows[branch] = {
            "dBS": row[1],
            "dAI": row[2],
            "indicator_group": row[3],
        }
    return rows


def expected_from_group_dir(group_dir: Path) -> dict[str, dict[str, str]]:
    summary = group_dir / "indicator_summary.json"
    if summary.exists():
        data = read_json(summary)
        out: dict[str, dict[str, str]] = {}
        for branch in ("single", "double"):
            payload = data.get("branches", {}).get(branch, {})
            out[branch] = {
                "dBS": str(payload.get("dBS", "")),
                "dAI": str(payload.get("dAI", payload.get("atomic_rank_in_bs_lattice", ""))),
                "indicator_group": str(payload.get("indicator_group", "")),
            }
        return out

    out = {}
    for branch in ("single", "double"):
        bs_path = group_dir / f"{branch}_bs.json"
        ind_path = group_dir / f"{branch}_indicator.json"
        if not bs_path.exists() or not ind_path.exists():
            continue
        bs_data = read_json(bs_path)
        ind_data = read_json(ind_path)
        out[branch] = {
            "dBS": str(bs_data.get("nullity_c", "")),
            "dAI": str(ind_data.get("atomic_rank_in_bs_lattice", "")),
            "indicator_group": str(ind_data.get("indicator_group", "")),
        }
    return out


def iter_group_dirs(input_root: Path) -> list[Path]:
    groups: dict[Path, None] = {}
    for path in input_root.rglob("indicator_summary.json"):
        groups[path.parent] = None
    for path in input_root.rglob("single_indicator.json"):
        group_dir = path.parent
        if (group_dir / "double_indicator.json").exists() and (group_dir / "single_bs.json").exists() and (
            group_dir / "double_bs.json"
        ).exists():
            groups[group_dir] = None
    return sorted(groups)


def verify(input_root: Path, html_root: Path) -> tuple[int, list[str]]:
    checked = 0
    failures: list[str] = []
    for group_dir in iter_group_dirs(input_root):
        prefix, label = group_label_from_dir(group_dir)
        html_path = html_root / f"Indicator-self-{prefix}_{safe_label(label)}.html"
        if not html_path.exists():
            failures.append(f"{label}: missing HTML {html_path}")
            continue
        expected = expected_from_group_dir(group_dir)
        actual = parse_indicator_html(html_path)
        for branch in ("single", "double"):
            if branch not in expected:
                continue
            checked += 1
            if branch not in actual:
                failures.append(f"{label} {branch}: missing HTML row")
                continue
            for key in ("dBS", "dAI", "indicator_group"):
                if actual[branch].get(key) != expected[branch].get(key):
                    failures.append(
                        f"{label} {branch} {key}: HTML={actual[branch].get(key)!r} JSON={expected[branch].get(key)!r}"
                    )
    return checked, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--html-root", type=Path, required=True)
    args = parser.parse_args()

    checked, failures = verify(args.input_root, args.html_root)
    print(f"checked_branch_rows {checked}")
    print(f"failures {len(failures)}")
    for failure in failures[:50]:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
