"""All-electron symmetry characters using the PAW one-center overlap terms.

For a symmetry preserving the PAW datasets, T g = g T, hence
<T C | g T C> = C^dagger S g C. This backend includes both the plane-wave
and one-center terms, and is not a pseudo-wavefunction Gram correction.
"""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

CAPABILITY = "IRSSG_CHARACTER_WAVEFUNCTION_MODES_V1 pseudo all-electron"
TABLE_HEADER = "IRSSG_PAW_CHARACTERS_V1"


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def outcar_lreal(path):
    # The initial INCAR echo is not the setting actually used by VASP.
    pattern = re.compile(r"^\s*LREAL\s*=\s*(\S+)\s+real[- ]space projection", re.I)
    with Path(path).open(errors="replace") as stream:
        for line in stream:
            match = pattern.match(line)
            if match:
                value = match.group(1).strip(".").upper()
                if value in ("F", "FALSE"):
                    return False
                if value in ("T", "TRUE"):
                    return True
                raise ValueError("Unrecognized actual LREAL value in OUTCAR: {}.".format(match.group(1)))
    raise ValueError("OUTCAR does not report the actual LREAL setting; cannot verify the WAVECAR projector convention.")


def preflight(directory, operation_file="ssg.data"):
    from pymatgen.io.vasp.inputs import Incar

    directory = Path(directory)
    for name in ("WAVECAR", "OUTCAR", "POTCAR", "POSCAR", "INCAR", operation_file):
        if not (directory / name).is_file():
            raise ValueError("All-electron mode requires {}.".format(name))
    incar = Incar.from_file(directory / "INCAR")
    if not incar.get("LNONCOLLINEAR", False) and not incar.get("LSORBIT", False):
        raise ValueError("All-electron mode currently supports noncollinear/SOC spinor WAVECARs only.")
    actual_lreal = outcar_lreal(directory / "OUTCAR")
    if actual_lreal:
        raise ValueError("OUTCAR reports real-space projection. All-electron mode currently requires a WAVECAR generated with LREAL=False. Generate a new WAVECAR in a separate fixed-density run (ICHARG=11, LREAL=False) using a complete converged CHGCAR; changing INCAR alone does not convert the old WAVECAR.")
    try:
        import ase  # noqa: F401
        from paw import nonlq  # noqa: F401
    except ImportError as exc:
        raise ValueError("All-electron mode requires the optional ASE/PyVaspWfc dependencies: install irssg[all-electron].") from exc
    if "PAW radial sets" not in (directory / "POTCAR").read_text():
        raise ValueError("POTCAR has no PAW radial datasets; cannot calculate all-electron characters.")
    return {"actual_lreal": actual_lreal, "actual_lreal_source": "OUTCAR",
            "incar_lreal": incar.get("LREAL", False)}


def transform(columns, permutation, phase, spin):
    count = len(permutation)
    source = columns.reshape(2, count, -1)
    rotated = np.einsum("ij,jgb->igb", spin, source)
    result = np.empty_like(rotated)
    result[:, permutation, :] = rotated * phase[None, :, None]
    return result.reshape(2 * count, -1)


def overlap(left, right, beta_left, beta_right, correction):
    value = left.conj().T @ right
    for spin in range(2):
        value += beta_left[spin].conj().T @ correction @ beta_right[spin]
    return value


def character_and_leakage(gram, matrix, transformed_gram):
    if not np.allclose(gram, gram.conj().T, atol=1e-9, rtol=1e-9):
        raise ValueError("PAW overlap matrix is not Hermitian.")
    values = np.linalg.eigvalsh(gram)
    if values[0] <= 1e-10 * values[-1]:
        raise ValueError("PAW band subspace is singular or not positive definite.")
    factor = cho_factor(gram, lower=True)
    representation = cho_solve(factor, matrix)
    remainder = transformed_gram - matrix.conj().T @ representation
    leakage = float(np.trace(cho_solve(factor, remainder)).real / len(gram))
    if leakage < -1e-7:
        raise ValueError("Negative PAW leakage: inconsistent projector/overlap data.")
    return np.trace(representation), max(0., leakage)


def projector_matrix(projector, gpoints):
    lookup = {tuple(g): idx for idx, g in enumerate(projector.Gvec)}
    if len(lookup) != len(gpoints):
        raise ValueError("PAW projector and WAVECAR plane-wave counts differ.")
    try:
        order = np.array([lookup[tuple(g)] for g in gpoints])
    except KeyError as exc:
        raise ValueError("PAW projector and WAVECAR G vectors differ.") from exc
    blocks = []
    for atom, kind in enumerate(projector.element_idx):
        blocks.append(projector.qproj[kind][:, order]
                      * projector.cqfak[kind][:, None]
                      * projector.crexp[order, atom][None, :])
    return np.vstack(blocks)


def prepare(directory, native_report, table_path, report_path, operation_file="ssg.data"):
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp.inputs import Poscar
    from pymatgen.io.vasp.outputs import Wavecar
    from tqc.irssg_data import read_irssg_data_operations
    from . import tqc_band_reps
    from paw import nonlq

    directory = Path(directory).resolve()
    projector_settings = preflight(directory, operation_file)
    protected = {name: file_hash(directory / name) for name in
                 ("WAVECAR", "OUTCAR", "POSCAR", "POTCAR", "INCAR", operation_file)}
    wave = Wavecar(directory / "WAVECAR", vasp_type="ncl")
    if wave.spin != 1:
        raise ValueError("All-electron mode requires a spinor, not an ISPIN=2 scalar WAVECAR.")
    structure = Poscar.from_file(directory / "POSCAR").structure
    np.testing.assert_allclose(structure.lattice.matrix, wave.a, atol=1e-7, rtol=1e-7)
    atoms = AseAtomsAdaptor.get_atoms(structure)
    operations = read_irssg_data_operations(directory / operation_file)
    blocks = tqc_band_reps._parse_fort180(Path(native_report))
    if not blocks or any(not b["bands"] for b in blocks):
        raise ValueError("Native character report has no complete band groups.")
    rows, groups = [], []
    for block in blocks:
        if block["spin"] is not None:
            raise ValueError("All-electron mode does not support collinear spin-channel reports.")
        knum = block["knum"]
        k = np.asarray(wave.kpoints[knum - 1])
        np.testing.assert_allclose(k, block["coordinate"], atol=5.1e-7, rtol=0)
        g = np.rint(wave.Gpoints[knum - 1]).astype(int)
        lookup = {tuple(value): i for i, value in enumerate(g)}
        projector = nonlq(atoms, wave.encut, potcar=str(directory / "POTCAR"), k=k)
        projection = projector_matrix(projector, g)
        correction = block_diag(*[projector.pawpp[t].get_Qij() for t in projector.element_idx])
        count = len(g)
        mappings = []
        for operation_id in block["operation_indices"]:
            op = operation_id - 1
            if operations["time_reversal"][op] != 1:
                raise ValueError("Antiunitary operation cannot be assigned an ordinary character.")
            mapped = (g + k) @ np.linalg.inv(operations["rotations"][op])
            integral = np.rint(mapped - k).astype(int)
            np.testing.assert_allclose(mapped - k, integral, atol=1e-7, rtol=0)
            try:
                permutation = np.array([lookup[tuple(value)] for value in integral])
            except KeyError as exc:
                raise ValueError("Symmetry maps outside the WAVECAR plane-wave basis.") from exc
            if len(np.unique(permutation)) != count:
                raise ValueError("Symmetry plane-wave map is not a permutation.")
            phase = np.exp(-2j * np.pi * (mapped @ operations["translations"][op]))
            mappings.append((operation_id, permutation, phase, operations["su2"][op]))
        for band in block["bands"]:
            start, dimension = band["band"], band["ndg"]
            end = start + dimension - 1
            columns = np.column_stack([wave.coeffs[knum - 1][b - 1].reshape(-1)
                                       for b in range(start, end + 1)])
            components = columns.reshape(2, count, dimension)
            beta = np.array([projection @ c for c in components])
            gram = overlap(columns, columns, beta, beta, correction)
            group = {"knum": knum, "band_start": start, "band_end": end,
                     "paw_gram_identity_error": float(np.max(abs(gram - np.eye(dimension)))),
                     "paw_gram_min_eigenvalue": float(np.linalg.eigvalsh(gram)[0]),
                     "operations": []}
            for operation_id, permutation, phase, spin in mappings:
                transformed = transform(columns, permutation, phase, spin)
                transformed_beta = np.array([projection @ c for c in transformed.reshape(2, count, dimension)])
                matrix = overlap(columns, transformed, beta, transformed_beta, correction)
                transformed_gram = overlap(transformed, transformed, transformed_beta, transformed_beta, correction)
                character, leakage = character_and_leakage(gram, matrix, transformed_gram)
                rows.append((knum, start, dimension, operation_id, character.real, character.imag))
                group["operations"].append({"operation_index": operation_id,
                    "character": [float(character.real), float(character.imag)],
                    "paw_leakage_weight_mean": leakage,
                    "paw_metric_covariance_error": float(np.max(abs(transformed_gram - gram)))})
            group["max_paw_leakage_weight_mean"] = max(o["paw_leakage_weight_mean"] for o in group["operations"])
            groups.append(group)
            print("PAW characters: k={}, bands={}-{}, overlap error={:.3g}, leakage={:.3g}".format(
                knum, start, end, group["paw_gram_identity_error"], group["max_paw_leakage_weight_mean"]), flush=True)
    if protected != {name: file_hash(directory / name) for name in protected}:
        raise ValueError("A protected VASP/operation input changed during PAW processing.")
    lines = [TABLE_HEADER, str(len(rows))]
    lines.extend("{} {} {} {} {:.17e} {:.17e}".format(*row) for row in rows)
    Path(table_path).write_text("\n".join(lines) + "\n")
    report = {"wavefunction_mode": "all-electron", "method": "PAW plane-wave plus one-center augmentation",
              "explicit_all_electron_grid_reconstructed": False,
              "operation_file": operation_file,
              "projector_settings": projector_settings,
              "input_sha256": protected, "input_sha256_unchanged": True,
              "native_band_grouping_preserved": True, "groups": groups}
    Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
    return report
