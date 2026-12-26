from __future__ import annotations

import os
import re
import sys
import subprocess
import shutil
import tempfile
import json
from pathlib import Path
from contextlib import contextmanager

try:
    from importlib.resources import files
except ImportError:  # Python <3.9 compatibility
    from importlib_resources import files  # type: ignore


SPIN_OPERATION_KIND = "ssg"
MAGNETIC_OPERATION_KIND = "msg"
MATERIAL_TOPOLOGY_DATA_NAME = "tqc.data"
DATA_FILE_BY_OPERATION_KIND = {
    SPIN_OPERATION_KIND: "ssg.data",
    MAGNETIC_OPERATION_KIND: "msg.data",
}
DEFAULT_PW_TOLE = 1.0e-3


def _operation_kind_from_msg_mode(force_msg: bool) -> str:
    return MAGNETIC_OPERATION_KIND if force_msg else SPIN_OPERATION_KIND


def _data_file_for_operation_kind(operation_kind: str) -> str:
    try:
        return DATA_FILE_BY_OPERATION_KIND[operation_kind]
    except KeyError as exc:
        raise ValueError(f"unsupported operation kind {operation_kind!r}") from exc


def _data_file_for_msg_mode(force_msg: bool) -> str:
    return _data_file_for_operation_kind(_operation_kind_from_msg_mode(force_msg))


def _current_tqc_summary_path() -> str | None:
    env_value = os.environ.get("IRSSG_TQC_SUMMARY")
    if env_value and os.path.exists(env_value):
        return env_value
    if os.path.exists(MATERIAL_TOPOLOGY_DATA_NAME):
        return MATERIAL_TOPOLOGY_DATA_NAME
    return None


def _base_paths():
    base = files("irssg")
    data_dir = base.joinpath("data")
    bin_path = base.joinpath("bin", "irssg")
    return base, data_dir, bin_path


def _has_ssg_data():
    return os.path.exists(_data_file_for_operation_kind(SPIN_OPERATION_KIND))


def _has_msg_data():
    return os.path.exists(_data_file_for_operation_kind(MAGNETIC_OPERATION_KIND))


def _require_file(path: str, err: str) -> int:
    if not os.path.exists(path):
        sys.stderr.write(err + "\n")
        return 1
    return 0


def _has_pw_inputs():
    return os.path.exists("OUTCAR") and os.path.exists("WAVECAR")


def _run_ssg(ssg_args):
    # Run integrated SSG Python tool under irssg namespace
    cmd = [sys.executable, "-m", "irssg.ssg.MOM2SSG"] + ssg_args
    return subprocess.call(cmd)


def _run_tqc(tqc_args):
    cmd = [sys.executable, "-m", "irssg.tqc"] + tqc_args
    return subprocess.call(cmd)


def _run_tqc_results(result_args):
    cmd = [sys.executable, "-m", "irssg.tqc_results"] + result_args
    return subprocess.call(cmd)


def _prepare_fortran_tqc_table(force_msg: bool):
    operation_kind = _operation_kind_from_msg_mode(force_msg)
    summary_path = _current_tqc_summary_path()
    if summary_path is None:
        return None, 1
    fd, path = tempfile.mkstemp(prefix=".irssg_tqc_tables.", suffix=".dat", dir=".")
    os.close(fd)
    cmd = [
        sys.executable,
        "-m",
        "irssg.tqc_band_reps",
        "--summary",
        summary_path,
        "--export-fortran-table",
        path,
        "--operation-kind",
        operation_kind,
        "--group-type",
        "double",
        "--data-file",
        _data_file_for_operation_kind(operation_kind),
    ]
    rc = subprocess.call(cmd)
    if rc != 0:
        try:
            os.remove(path)
        except OSError:
            pass
        return None, rc
    return path, 0


def _run_pw(bin_path, pw_args, reuse_material_operation_tables: bool = False, force_msg: bool = False,
            character_wavefunction: str = "pseudo"):
    for filename in ("fort.177", "fort.180", "chart.dat", "comprel.log", "irssg_character_mode.json",
                     "msg_tqc_reps.data" if force_msg else "tqc_reps.data"):
        if os.path.lexists(filename):
            raise FileExistsError("Use a fresh work directory; refusing to replace " + filename)
    if reuse_material_operation_tables:
        # Emit independent traces before TQC; keep exact ties together.
        # The optional plotting/grouping tolerance must not erase the N/N+1 split.
        pw_args = list(pw_args)
        if "-tolE" not in pw_args:
            pw_args.extend(["-tolE", "0"])
        for i, arg in enumerate(pw_args):
            if arg == "-tolE":
                pw_args[i+1] = "0"
    cmd = [str(bin_path)] + pw_args
    env = os.environ.copy()
    env.pop("IRSSG_PAW_CHARACTER_TABLE", None)
    if character_wavefunction == "all-electron":
        from .paw_characters import CAPABILITY, preflight
        try:
            preflight(Path.cwd(), _data_file_for_msg_mode(force_msg))
            capability = subprocess.run([str(bin_path), "--character-capabilities"], env=env,
                                        capture_output=True, text=True, timeout=20)
            if capability.returncode != 0 or CAPABILITY not in capability.stdout:
                sys.stderr.write("The native IRSSG binary has no PAW character support; rebuild it. No pseudo fallback.\n")
                return 1
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            sys.stderr.write("All-electron preflight failed: {}\n".format(exc))
            return 1
    tqc_table_path = None
    if reuse_material_operation_tables:
        tqc_table_path, rc = _prepare_fortran_tqc_table(force_msg)
        if rc != 0:
            return rc
        env["IRSSG_TQC_TABLE_FILE"] = tqc_table_path
        _debug(f"Fortran will read first-step TQC table from {tqc_table_path}")
    if not env.get("IRSSG_KEEP_LD_LIBRARY_PATH"):
        env.pop("LD_LIBRARY_PATH", None)
        _debug("LD_LIBRARY_PATH removed for PW child process")
    try:
        if character_wavefunction == "pseudo":
            rc = subprocess.call(cmd, env=env)
            if rc == 0:
                Path("irssg_character_mode.json").write_text(json.dumps({
                    "wavefunction_mode": "pseudo", "method": "original native plane-wave characters"}, indent=2) + "\n")
            return rc
        from .paw_characters import prepare
        from numpy.linalg import LinAlgError
        with tempfile.TemporaryDirectory(prefix=".irssg_paw.", dir=".") as temporary:
            temporary = Path(temporary).resolve()
            # A private legacy run supplies the exact native band groups and operation order.
            for name in ("WAVECAR", "OUTCAR", "ssg.data", "msg.data"):
                path = Path(name).resolve()
                if path.is_file():
                    (temporary / name).symlink_to(path)
            with (temporary / "native.log").open("w") as log:
                rc = subprocess.call(cmd, env=env, cwd=temporary, stdout=log, stderr=subprocess.STDOUT)
            if rc != 0:
                sys.stderr.write((temporary / "native.log").read_text())
                return rc
            table = temporary / "paw_characters.dat"
            report = temporary / "mode.json"
            try:
                prepare(Path.cwd(), temporary / "fort.180", table, report,
                        operation_file=_data_file_for_msg_mode(force_msg))
            except (ValueError, OSError, ImportError, AssertionError, LinAlgError) as exc:
                sys.stderr.write("All-electron character calculation failed (no pseudo fallback): {}\n".format(exc))
                return 1
            env["IRSSG_PAW_CHARACTER_TABLE"] = str(table)
            rc = subprocess.call(cmd, env=env)
            if rc == 0:
                shutil.copyfile(report, "irssg_character_mode.json")
            return rc
    finally:
        if tqc_table_path is not None:
            try:
                os.remove(tqc_table_path)
            except OSError:
                pass


def _run_wann(bin_path, wann_args, reuse_material_operation_tables: bool = False, force_msg: bool = False):
    cmd = [str(bin_path), "--wann"] + wann_args
    env = os.environ.copy()
    tqc_table_path = None
    if reuse_material_operation_tables:
        tqc_table_path, rc = _prepare_fortran_tqc_table(force_msg)
        if rc != 0:
            return rc
        env["IRSSG_TQC_TABLE_FILE"] = tqc_table_path
        _debug(f"Fortran will read first-step TQC table from {tqc_table_path}")
    if not env.get("IRSSG_KEEP_LD_LIBRARY_PATH"):
        env.pop("LD_LIBRARY_PATH", None)
        _debug("LD_LIBRARY_PATH removed for WANN child process")
    try:
        return subprocess.call(cmd, env=env)
    finally:
        if tqc_table_path is not None:
            try:
                os.remove(tqc_table_path)
            except OSError:
                pass

def _run_deplicate(extra_args=None):
    # Run post-processing script after successful Fortran run
    args = [] if extra_args is None else list(extra_args)
    cmd = [sys.executable, "-m", "irssg.deplicate_rep"] + args
    return subprocess.call(cmd)

def _pw_energy_tolerance(pw_args):
    tolerance = DEFAULT_PW_TOLE
    for idx, arg in enumerate(pw_args):
        if arg != "-tolE" or idx + 1 >= len(pw_args):
            continue
        try:
            tolerance = float(pw_args[idx + 1])
        except ValueError:
            return None
        break
    return tolerance


def _pw_character_tolerance(pw_args):
    tolerance = _pw_energy_tolerance(pw_args)
    if tolerance is None:
        return None
    return max(1.0e-5, 2.0 * tolerance + 1.0e-8)


def _run_tqc_band_reps(
    force_msg: bool = False,
    character_tolerance: float | None = None,
    energy_tolerance: float | None = None,
):
    # Reuse material-operation TQC representation tables when they exist.
    summary_path = _current_tqc_summary_path()
    if summary_path is None:
        _debug("No current-directory tqc.data found; skipping TQC band-representation reuse")
        return 0
    operation_kind = _operation_kind_from_msg_mode(force_msg)
    cmd = [
        sys.executable,
        "-m",
        "irssg.tqc_band_reps",
        "--summary",
        summary_path,
        "--operation-kind",
        operation_kind,
        "--group-type",
        "double",
        "--data-file",
        _data_file_for_operation_kind(operation_kind),
    ]
    if character_tolerance is not None:
        cmd.extend(["--character-tolerance", f"{character_tolerance:.17g}"])
    if energy_tolerance is not None:
        cmd.extend(["--energy-tolerance", f"{energy_tolerance:.17g}"])
    return subprocess.call(cmd)


def _preflight_tqc_material_tables(force_msg: bool = False) -> int | None:
    summary_path = _current_tqc_summary_path()
    if summary_path is None:
        _debug("No current-directory tqc.data found for TQC preflight")
        return None
    operation_kind = _operation_kind_from_msg_mode(force_msg)
    cmd = [
        sys.executable,
        "-m",
        "irssg.tqc_band_reps",
        "--summary",
        summary_path,
        "--preflight",
        "--operation-kind",
        operation_kind,
        "--group-type",
        "double",
        "--data-file",
        _data_file_for_operation_kind(operation_kind),
    ]
    rc = subprocess.call(cmd)
    _debug(f"TQC preflight operation_kind={operation_kind} rc={rc}")
    return rc


def _resolve_tqc_material_table_reuse(force_msg: bool = False) -> tuple[bool, int]:
    rc = _preflight_tqc_material_tables(force_msg)
    if rc is None:
        return False, 0
    if rc != 0:
        operation_kind = _operation_kind_from_msg_mode(force_msg)
        sys.stderr.write(
            "ERROR: current tqc.data exists, but the current "
            f"{_data_file_for_operation_kind(operation_kind)} does not match its first-step operation table. "
            "Regenerate the first-step files in this directory or remove tqc.data to use the standard IRSSG flow.\n"
        )
        return False, rc
    return True, 0

def _run_band_postprocessing(
    force_msg: bool = False,
    reuse_material_operation_tables: bool = False,
    pw_args=None,
    character_tolerance_override: float | None = None,
):
    rc = _run_deplicate([])
    if rc != 0:
        return rc
    args = [] if pw_args is None else pw_args
    return _run_tqc_band_reps(
        force_msg,
        character_tolerance_override
        if character_tolerance_override is not None
        else (0.01 if reuse_material_operation_tables else _pw_character_tolerance(args)),
        1e-4 if reuse_material_operation_tables else _pw_energy_tolerance(args),
    )

def _debug(msg: str) -> None:
    if os.environ.get("IRSSG_DEBUG"):
        sys.stderr.write(f"[irssg-debug] {msg}\n")


def _ensure_symmetry_data(ssg_args, prefer_msg: bool = False) -> int:
    target = _data_file_for_msg_mode(prefer_msg)
    has_target = _has_msg_data() if prefer_msg else _has_ssg_data()
    _debug(f"has_{target}={has_target}")
    if has_target:
        return 0
    # A serial-first legacy stream is SSG-only, never evidence for an MSG.
    if not prefer_msg and not ssg_args and os.path.lexists("irssg.in"):
        from .legacy_ssg import import_legacy_ssg
        try:
            import_legacy_ssg(Path("irssg.in"), Path(target))
        except (OSError, ValueError) as exc:
            sys.stderr.write(f"Cannot import legacy irssg.in: {exc}\n")
            return 2
        sys.stderr.write(f"Read legacy irssg.in; created {target} without changing the input.\n")
        return 0
    _debug(f"run ssg: {sys.executable} -m irssg.ssg.MOM2SSG {' '.join(ssg_args)}")
    rc = _run_ssg(ssg_args)
    _debug(f"ssg rc={rc}")
    return rc


@contextmanager
def _activate_msg_mode(enabled: bool):
    if not enabled:
        yield
        return

    src = _data_file_for_operation_kind(MAGNETIC_OPERATION_KIND)
    dst = _data_file_for_operation_kind(SPIN_OPERATION_KIND)
    if not _has_msg_data():
        raise FileNotFoundError(src)
    if os.path.lexists(dst):
        raise FileExistsError("Use a fresh MSG work directory without ssg.data")
    os.symlink(src, dst)
    try:
        yield
    finally:
        if os.path.islink(dst) and os.readlink(dst) == src:
            os.unlink(dst)


def _read_outcar_spin_flags(path: str = "OUTCAR"):
    if not os.path.exists(path):
        return None, None, None
    nspin = None
    is_noncollinear = None
    has_soc = None
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if nspin is None and "ISPIN" in line:
                match = re.search(r"\bISPIN\s*=\s*(\d+)", line)
                if match:
                    nspin = int(match.group(1))
            if is_noncollinear is None and "LNONCOLLINEAR" in line:
                match = re.search(r"\bLNONCOLLINEAR\s*=\s*([TF])", line)
                if match:
                    is_noncollinear = (match.group(1) == "T")
            if has_soc is None and "LSORBIT" in line:
                match = re.search(r"\bLSORBIT\s*=\s*([TF])", line)
                if match:
                    has_soc = (match.group(1) == "T")
            if nspin is not None and is_noncollinear is not None and has_soc is not None:
                break
    return nspin, is_noncollinear, has_soc


def _validate_pw_so_mode(force_msg: bool) -> int:
    if not force_msg:
        return 0
    nspin, is_noncollinear, has_soc = _read_outcar_spin_flags()
    _debug(f"OUTCAR ISPIN={nspin} LNONCOLLINEAR={is_noncollinear} LSORBIT={has_soc}")
    if nspin is None:
        sys.stderr.write("ERROR: Failed to determine ISPIN from OUTCAR for -so validation.\n")
        return 1
    if is_noncollinear is None:
        sys.stderr.write("ERROR: Failed to determine LNONCOLLINEAR from OUTCAR for -so validation.\n")
        return 1
    if has_soc is None:
        sys.stderr.write("ERROR: Failed to determine LSORBIT from OUTCAR for -so validation.\n")
        return 1
    if not has_soc:
        sys.stderr.write("ERROR: -so/MSG mode requires LSORBIT=T in OUTCAR.\n")
        return 2
    if nspin == 2 and not is_noncollinear:
        sys.stderr.write(
            "ERROR: -so cannot be used with collinear ISPIN=2 calculations.\n"
        )
        return 2
    return 0


def _resolve_pw_msg_mode(force_msg: bool) -> bool:
    if force_msg:
        return True
    _nspin, _is_noncollinear, has_soc = _read_outcar_spin_flags()
    if has_soc:
        _debug("OUTCAR LSORBIT=T; using MSG operation tables for PW postprocessing")
        return True
    return False


def _extract_tqc_args(argv):
    tqc_tags = {"-tqc", "--tqc", "--topology"}
    if not any(arg in tqc_tags for arg in argv):
        return None

    cleaned = []
    skip_ssg_mode_tag = False
    for arg in argv:
        if arg in tqc_tags:
            continue
        if arg in ("-pw", "--pw", "-wann", "--wann", "-so", "--so"):
            sys.stderr.write(f"ERROR: {arg} cannot be combined with --tqc.\n")
            return []
        if arg in ("-ssg", "--ssg"):
            skip_ssg_mode_tag = True
            continue
        cleaned.append(arg)
    if skip_ssg_mode_tag:
        _debug("Ignoring -ssg mode tag because --tqc runs its own IRSSG identification step")
    return cleaned


def _extract_tqc_result_args(argv):
    result_tags = {"--si"}
    if not any(arg in result_tags for arg in argv):
        return None

    cleaned = []
    force_msg = False
    has_operation_kind = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in result_tags:
            i += 1
            continue
        if arg in ("-pw", "--pw", "-wann", "--wann", "-ssg", "--ssg", "-tqc", "--tqc", "--topology"):
            sys.stderr.write(f"ERROR: {arg} cannot be combined with --si.\n")
            return []
        if arg in ("-so", "--so"):
            force_msg = True
            i += 1
            continue
        if arg == "--operation-kind":
            has_operation_kind = True
        elif arg.startswith("--operation-kind="):
            has_operation_kind = True
        cleaned.append(arg)
        i += 1
    if force_msg and not has_operation_kind:
        cleaned.extend(["--operation-kind", MAGNETIC_OPERATION_KIND])
    return cleaned

def _extract_character_wavefunction(argv):
    mode = "pseudo"
    explicit = False
    cleaned = []
    index = 0
    while index < len(argv):
        argument = argv[index]
        if argument == "--character-wavefunction":
            if index + 1 >= len(argv):
                raise ValueError("--character-wavefunction requires pseudo or all-electron.")
            value = argv[index + 1]
            index += 2
        elif argument.startswith("--character-wavefunction="):
            value = argument.split("=", 1)[1]
            index += 1
        else:
            cleaned.append(argument)
            index += 1
            continue
        if value not in ("pseudo", "all-electron"):
            raise ValueError("--character-wavefunction requires pseudo or all-electron.")
        if explicit and mode != value:
            raise ValueError("Conflicting --character-wavefunction options.")
        mode, explicit = value, True
    return mode, cleaned


def main() -> int:
    # Resolve packaged data path and binary
    _, data_dir, bin_path = _base_paths()
    _debug(f"cwd={os.getcwd()}")
    _debug(f"bin_path={bin_path}")
    _debug(f"data_dir={data_dir}")

    # Ensure IRVSPDATA points to directory containing kLittleGroups/
    os.environ.setdefault("IRVSPDATA", str(data_dir))

    # Parse and classify arguments by option names with optional mode tags
    argv = sys.argv[1:]
    try:
        character_wavefunction, argv = _extract_character_wavefunction(argv)
    except ValueError as exc:
        sys.stderr.write(str(exc) + "\n")
        return 2
    if character_wavefunction == "all-electron" and any(a in (
            "-wann", "--wann", "--tqc", "-tqc", "--topology", "--si") for a in argv):
        sys.stderr.write("--character-wavefunction all-electron is only supported in PW mode.\n")
        return 2
    tqc_result_args = _extract_tqc_result_args(argv)
    if tqc_result_args is not None:
        if not tqc_result_args and any(
            arg in ("-pw", "--pw", "-wann", "--wann", "-ssg", "--ssg", "-tqc", "--tqc", "--topology")
            for arg in argv
        ):
            return 2
        return _run_tqc_results(tqc_result_args)

    tqc_args = _extract_tqc_args(argv)
    if tqc_args is not None:
        if not tqc_args and any(arg in ("-pw", "--pw", "-wann", "--wann", "-so", "--so") for arg in argv):
            return 2
        return _run_tqc(tqc_args)

    modes = {"ssg": [], "pw": [], "wann": []}
    present = {"ssg": False, "pw": False, "wann": False}
    current = None
    force_msg = False
    character_tolerance_override = None

    # Known option specifications
    ssg_spec = {
        "-c": 1,
        "--standardize": 0,
        "--tolerance": 1,
        "--magtolerance": 1,
    }
    pw_spec = {
        "-nk": 2,
        "-nb": 2,
        "-tolE": 1,
    }

    def default_wavefunction_mode():
        # If user explicitly chose -wann and not -pw, prefer wann bucket for PW-like opts
        return "wann" if (present["wann"] and not present["pw"]) else "pw"

    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("-so", "--so"):
            force_msg = True
            i += 1
            continue
        if a == "--character-tolerance":
            if i + 1 >= len(argv):
                sys.stderr.write("--character-tolerance requires one numeric value.\n")
                return 2
            try:
                character_tolerance_override = float(argv[i + 1])
            except ValueError:
                sys.stderr.write("--character-tolerance requires one numeric value.\n")
                return 2
            i += 2
            continue
        if a.startswith("--character-tolerance="):
            try:
                character_tolerance_override = float(a.split("=", 1)[1])
            except ValueError:
                sys.stderr.write("--character-tolerance requires one numeric value.\n")
                return 2
            i += 1
            continue
        # Mode tags
        if a in ("-ssg", "--ssg"):
            present["ssg"] = True
            current = "ssg"
            i += 1
            continue
        if a in ("-pw", "--pw"):
            present["pw"] = True
            current = "pw"
            i += 1
            continue
        if a in ("-wann", "--wann"):
            present["wann"] = True
            current = "wann"
            i += 1
            continue

        # Option classification
        if a.startswith("-"):
            # Known SSG option
            if a in ssg_spec:
                argc = ssg_spec[a]
                modes["ssg"].append(a)
                for _ in range(argc):
                    if i + 1 < len(argv):
                        modes["ssg"].append(argv[i + 1])
                        i += 1
                i += 1
                continue
            # Known PW/Wann option
            if a in pw_spec:
                argc = pw_spec[a]
                bucket = current if current in ("pw", "wann") else default_wavefunction_mode()
                modes[bucket].append(a)
                for _ in range(argc):
                    if i + 1 < len(argv):
                        modes[bucket].append(argv[i + 1])
                        i += 1
                i += 1
                continue

            # Unknown option: route to current mode if set, otherwise to the default wavefunction mode.
            bucket = current if current in ("ssg", "pw", "wann") else default_wavefunction_mode()
            modes[bucket].append(a)
            if i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                modes[bucket].append(argv[i + 1])
                i += 1
            i += 1
            continue

        # Positional argument: route to current mode if set, otherwise to the default wavefunction mode.
        bucket = current if current in ("ssg", "pw", "wann") else default_wavefunction_mode()
        modes[bucket].append(a)
        i += 1

    # No explicit mode flags: default to PW flow
    if not any(present.values()):
        force_msg = _resolve_pw_msg_mode(force_msg)
        rc = _ensure_symmetry_data(modes["ssg"], prefer_msg=force_msg)
        if rc != 0:
            return rc
        # Require WAVECAR and OUTCAR
        _debug(f"has_pw_inputs={_has_pw_inputs()}")
        if not _has_pw_inputs():
            sys.stderr.write("PW mode requires WAVECAR and OUTCAR in current directory.\n")
            return 1
        rc = _validate_pw_so_mode(force_msg)
        if rc != 0:
            return rc
        reuse_material_operation_tables, rc = _resolve_tqc_material_table_reuse(force_msg)
        if rc != 0:
            return rc
        with _activate_msg_mode(force_msg):
            _debug(f"run pw: {bin_path} {' '.join(modes['pw'])}")
            rc = _run_pw(bin_path, modes["pw"], reuse_material_operation_tables, force_msg, character_wavefunction)
            _debug(f"pw rc={rc}")
            if rc != 0:
                return rc
        return _run_band_postprocessing(
            force_msg,
            reuse_material_operation_tables,
            modes["pw"],
            character_tolerance_override,
        )

    # Only SSG
    if present["ssg"] and not present["pw"] and not present["wann"]:
        if character_wavefunction == "all-electron":
            sys.stderr.write("All-electron characters require PW mode, not SSG identification only.\n")
            return 2
        _debug(f"run ssg only: {sys.executable} -m irssg.ssg.MOM2SSG {' '.join(modes['ssg'])}")
        return _run_ssg(modes["ssg"])

    # If both -pw and -wann are specified, this is invalid
    if present["pw"] and present["wann"]:
        sys.stderr.write("Cannot specify both -pw and -wann in one run.\n")
        return 2

    # -ssg with -pw: run SSG first, then PW
    if present["ssg"] and present["pw"] and not present["wann"]:
        _debug(f"run ssg: {sys.executable} -m irssg.ssg.MOM2SSG {' '.join(modes['ssg'])}")
        rc = _run_ssg(modes["ssg"])  # run SSG unconditionally first
        if rc != 0:
            return rc
        force_msg = _resolve_pw_msg_mode(force_msg)
        # Require WAVECAR and OUTCAR
        _debug(f"has_pw_inputs={_has_pw_inputs()}")
        if not _has_pw_inputs():
            sys.stderr.write("PW mode requires WAVECAR and OUTCAR in current directory.\n")
            return 1
        rc = _validate_pw_so_mode(force_msg)
        if rc != 0:
            return rc
        reuse_material_operation_tables, rc = _resolve_tqc_material_table_reuse(force_msg)
        if rc != 0:
            return rc
        with _activate_msg_mode(force_msg):
            _debug(f"run pw: {bin_path} {' '.join(modes['pw'])}")
            rc = _run_pw(bin_path, modes["pw"], reuse_material_operation_tables, force_msg, character_wavefunction)
            _debug(f"pw rc={rc}")
            if rc != 0:
                return rc
        return _run_band_postprocessing(
            force_msg,
            reuse_material_operation_tables,
            modes["pw"],
            character_tolerance_override,
        )

    # -ssg with -wann: run SSG first, then Wann
    if present["ssg"] and present["wann"] and not present["pw"]:
        _debug(f"run ssg: {sys.executable} -m irssg.ssg.MOM2SSG {' '.join(modes['ssg'])}")
        rc = _run_ssg(modes["ssg"])  # run SSG unconditionally first
        if rc != 0:
            return rc
        # Require tbbox.in
        if _require_file("tbbox.in", "WANN mode requires tbbox.in in current directory.") != 0:
            return 1
        reuse_material_operation_tables, rc = _resolve_tqc_material_table_reuse(force_msg)
        if rc != 0:
            return rc
        with _activate_msg_mode(force_msg):
            _debug(f"run wann: {bin_path} --wann {' '.join(modes['wann'])}")
            rc = _run_wann(bin_path, modes["wann"], reuse_material_operation_tables, force_msg)
            _debug(f"wann rc={rc}")
            if rc != 0:
                return rc
        return _run_band_postprocessing(
            force_msg,
            reuse_material_operation_tables,
            character_tolerance_override=character_tolerance_override,
        )

    # PW flow
    if present["pw"] and not present["wann"]:
        force_msg = _resolve_pw_msg_mode(force_msg)
        rc = _ensure_symmetry_data(modes["ssg"], prefer_msg=force_msg)
        if rc != 0:
            return rc
        # Require WAVECAR and OUTCAR
        _debug(f"has_pw_inputs={_has_pw_inputs()}")
        if not _has_pw_inputs():
            sys.stderr.write("PW mode requires WAVECAR and OUTCAR in current directory.\n")
            return 1
        rc = _validate_pw_so_mode(force_msg)
        if rc != 0:
            return rc
        reuse_material_operation_tables, rc = _resolve_tqc_material_table_reuse(force_msg)
        if rc != 0:
            return rc
        with _activate_msg_mode(force_msg):
            _debug(f"run pw: {bin_path} {' '.join(modes['pw'])}")
            rc = _run_pw(bin_path, modes["pw"], reuse_material_operation_tables, force_msg, character_wavefunction)
            _debug(f"pw rc={rc}")
            if rc != 0:
                return rc
        return _run_band_postprocessing(
            force_msg,
            reuse_material_operation_tables,
            modes["pw"],
            character_tolerance_override,
        )

    # WANN flow
    if present["wann"] and not present["pw"]:
        rc = _ensure_symmetry_data(modes["ssg"], prefer_msg=force_msg)
        if rc != 0:
            return rc
        # Require tbbox.in
        if _require_file("tbbox.in", "WANN mode requires tbbox.in in current directory.") != 0:
            return 1
        reuse_material_operation_tables, rc = _resolve_tqc_material_table_reuse(force_msg)
        if rc != 0:
            return rc
        with _activate_msg_mode(force_msg):
            _debug(f"run wann: {bin_path} --wann {' '.join(modes['wann'])}")
            rc = _run_wann(bin_path, modes["wann"], reuse_material_operation_tables, force_msg)
            _debug(f"wann rc={rc}")
            if rc != 0:
                return rc
        return _run_band_postprocessing(
            force_msg,
            reuse_material_operation_tables,
            character_tolerance_override=character_tolerance_override,
        )

    # If both -pw and -wann are specified, this is ambiguous.
    sys.stderr.write("Cannot specify both -pw and -wann in one run.\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
