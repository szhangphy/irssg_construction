#!/usr/bin/env python3
"""
Strict paper-layer bandpath entry from a prebuilt exact-geometry JSON.

This script only wires:
  geometry JSON -> coarse swyckoff group -> paper-layer bandpaths
It does not add exact-layer compatibility decisions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from generate_bandpaths_from_exported_data import (
    build_paper_bandpaths_from_payload,
    mermaid_text,
    print_summary,
)
from msg_ops_source import entry_ssgnum, load_msg_entry_for_label
from swyckoff_manifold_source import require_strict_geometry_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="严格主线：从 Python exact geometry JSON 生成论文层 minimal/independent k-path graph。"
    )
    parser.add_argument("ssgnum", help="Complete spin-group ssgNum, e.g. 46.1.338.1000.")
    parser.add_argument(
        "--geometry-input",
        type=Path,
        help="Python-generated exact geometry JSON used as the unique paper-layer input.",
    )
    parser.add_argument("--output", type=Path, help="Optional bandpaths JSON output path.")
    parser.add_argument("--mermaid-output", type=Path, help="Optional Mermaid graph output path.")
    parser.add_argument("--json", action="store_true", help="Print final JSON.")
    args = parser.parse_args()

    if args.geometry_input is None:
        raise SystemExit(
            "当前严格主线禁止默认旧导出。请先用 Python exact geometry 生成 geometry JSON，"
            "再通过 --geometry-input 进入论文层 minimal-path 主线。"
        )
    geometry_payload = json.loads(args.geometry_input.read_text(encoding="utf-8"))
    try:
        require_strict_geometry_payload(geometry_payload, context="--geometry-input")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    requested_msg_label = entry_ssgnum(load_msg_entry_for_label(args.ssgnum))
    geometry_msg_label = str(geometry_payload.get("metadata", {}).get("msg_label", ""))
    if geometry_msg_label != requested_msg_label:
        raise SystemExit(
            "--geometry-input 的 msg_label 与命令行请求不一致："
            f"geometry={geometry_msg_label!r}, request={requested_msg_label!r}。"
        )

    result = build_paper_bandpaths_from_payload(geometry_payload)
    if args.output is not None:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.mermaid_output is not None:
        args.mermaid_output.write_text(mermaid_text(result), encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_summary(result)


if __name__ == "__main__":
    main()
