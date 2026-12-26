"""IRSSG command entry for material-to-topology classification."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


def _extract_tqc_source(argv: list[str]) -> Path | None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--tqc-source", type=Path)
    parsed, _unknown = parser.parse_known_args(argv)
    explicit = parsed.tqc_source
    if explicit is not None:
        return explicit.expanduser().resolve()
    env_value = os.environ.get("TQC_SOURCE")
    if env_value:
        return Path(env_value).expanduser().resolve()
    return None


def _candidate_tqc_sources(explicit: Path | None) -> list[Path]:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    here = Path(__file__).resolve()
    package_source = here.parents[1] / "tqc"
    candidates.extend(
        [
            package_source,
            Path.cwd(),
            Path.cwd() / "tqc",
            here.parents[2] if len(here.parents) > 2 else here.parent,
        ]
    )
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def _load_material_topology(tqc_source: Path):
    path = tqc_source / "material_topology.py"
    if not path.exists():
        raise FileNotFoundError(path)
    module_name = "_irssg_tqc_material_topology"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    explicit_source = _extract_tqc_source(args)
    last_error: Exception | None = None
    for source in _candidate_tqc_sources(explicit_source):
        try:
            module = _load_material_topology(source)
        except Exception as exc:
            last_error = exc
            continue
        return int(module.main(args))
    sys.stderr.write(
        "Could not find tqc/material_topology.py. Pass --tqc-source or set TQC_SOURCE.\n"
    )
    if last_error is not None:
        sys.stderr.write(f"Last error: {last_error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
