"""Test installed binaries, data and workflows, never modules in the checkout."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import sysconfig
import tarfile
import tempfile

import irssg

EXAMPLES = Path(__file__).resolve().parents[1] / "test"
PACKAGE = Path(irssg.__file__).resolve().parent
CLI = Path(sys.executable).with_name("irssg")


def run(cwd, *args, timeout=900):
    print("+", *args, flush=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    result = subprocess.run(args, cwd=cwd, env=env, timeout=timeout, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        print(result.stdout[-8000:], flush=True)
        for pattern in ("catalogue/raw/*/compute.log", "catalogue/failures.jsonl", "tables/**/ssg.err"):
            for log in cwd.glob(pattern):
                print(log.name, log.read_text(errors="replace")[-2000:], flush=True)
        result.check_returncode()
    return result.stdout


def installed(work):
    assert PACKAGE.parent == Path(sysconfig.get_path("platlib")).resolve(), PACKAGE
    assert "--gmtqc" in run(work, CLI, "--integrated-help")
    capabilities = run(work, CLI, "--character-capabilities")
    assert "pseudo all-electron" in capabilities, capabilities
    run(work, CLI, "--tqc", "--help")
    print(run(work, sys.executable, "-I", "-B", PACKAGE / "engine/GMTQC/verify.py"))
    assert not (PACKAGE / "data/atomic_basis").exists(), "unexpected private calculation tables"
    if sys.platform.startswith("linux"):
        for filename in ("bin/irssg", "ssg/smith_form/libintlng.so"):
            links = run(work, "ldd", PACKAGE / filename)
            assert "not found" not in links, links
            print(links)


def bands(folder, mode):
    text = run(folder, CLI, mode)
    assert "TOTAL END" in text, text[-1400:]
    table = (folder / "fort.180").read_text()
    labels = re.findall(r"^[ \t]*\d+[ \t]+\d+[ \t]+.*? = (.*)$", table, re.M)
    unresolved = sum("??" in label for label in labels)
    print(mode, len(labels), "rows,", unresolved, "unresolved", flush=True)
    assert labels and unresolved < len(labels), table[-900:]
    return labels


def examples(work):
    pw = work / "pw"
    pw.mkdir()
    for name in ("POSCAR", "WAVECAR", "OUTCAR"):
        shutil.copyfile(EXAMPLES / "pw" / name, pw / name)
    log = run(pw, CLI, "-ssg", "-c", "POSCAR")
    match = re.search(r"The SSG number:\s*(\S+)", log)
    assert match, log[-1200:]
    group = match.group(1)
    print("SSG:", group, flush=True)
    standard = work / "standard"
    standard.mkdir()
    run(standard, CLI, "-ssg", "-c", pw / "POSCAR", "--standardize")
    report = run(standard, CLI, "-ssg", "-c", "SPOSCAR", "--identify-only")
    assert json.loads(report.strip().splitlines()[-1])["ssg"] == group, report
    labels = bands(pw, "-pw")

    # Old streams store the serial rather than the international symbol.
    current = (pw / "ssg.data").read_bytes()
    size, = struct.unpack_from("=i", current, 8)
    serial = group.encode("ascii")
    legacy = work / "legacy"
    legacy.mkdir()
    for name in ("WAVECAR", "OUTCAR"):
        shutil.copyfile(pw / name, legacy / name)
    raw = struct.pack("=i", len(serial)) + serial + current[12 + size:]
    (legacy / "irssg.in").write_bytes(raw)
    assert bands(legacy, "-pw") == labels
    assert (legacy / "irssg.in").read_bytes() == raw
    assert (legacy / "ssg.data").read_bytes() == current[:8] + raw

    wann = work / "wann"
    wann.mkdir()
    for name in ("POSCAR", "tbbox.in"):
        shutil.copyfile(EXAMPLES / "wann" / name, wann / name)
    with tarfile.open(EXAMPLES / "wann/symm_hr.dat.tar.gz") as archive:
        member = archive.getmember("symm_hr.dat")
        assert member.isfile()
        with archive.extractfile(member) as src, (wann / member.name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
    run(wann, CLI, "-ssg", "-c", "POSCAR")
    wann_labels = bands(wann, "-wann")
    assert not any("??" in label for label in wann_labels)
    return group


def topology(work, group):
    run(work, CLI, "--gmtqc", "catalogue", "--groups", group, "-j", "1")
    summary = json.loads((work / "catalogue/summary.json").read_text())
    assert summary["complete"] is True, summary
    print(run(work, CLI, "--gmtqc-check", "catalogue", group, "proof.json"))
    proof = json.loads((work / "proof.json").read_text())
    assert proof["group"] == group and proof["results"]
    for result in proof["results"].values():
        assert result["proof"]["status"] == "PASS"
    # Single-worker material table generation can take over 15 minutes on shared runners.
    run(work, CLI, "--tqc", "-c", work / "pw/POSCAR", "--group-type", "double",
        "--workers", "1", "--no-web-json", "--output-dir", "tables", timeout=1800)
    assert (work / "tables/tqc.data").stat().st_size > 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertion checks must be enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also compute GMTQC and material tables")
    parser.add_argument("--quick", action="store_true", help="only check installation and data")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        installed(root)
        if args.full or not args.quick:
            group = examples(root)
            if args.full:
                topology(root, group)
    print("Installed IRSSG checks passed")
