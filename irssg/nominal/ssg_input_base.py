"""Generate validated, complete noncollinear SSG density-symmetrization inputs."""

import argparse
from pathlib import Path
import re
import warnings

import numpy as np


def read_poscar(file_name="POSCAR"):
    lines = Path(file_name).read_text().splitlines()
    scales = np.array([float(v) for v in lines[1].split()])
    lattice = np.array([[float(v) for v in line.split()[:3]] for line in lines[2:5]])
    if len(scales) == 1:
        factor = scales[0]
        if factor < 0:
            factor = (-factor / abs(np.linalg.det(lattice))) ** (1 / 3)
        if factor <= 0:
            raise ValueError("POSCAR lattice scale must be nonzero.")
        scales = np.full(3, factor)
    elif len(scales) != 3 or np.any(scales <= 0):
        raise ValueError("Invalid POSCAR scale factors.")
    lattice = lattice * scales
    count_line = 5
    if not all(token.isdigit() for token in lines[count_line].split()):
        count_line += 1
    counts = [int(v) for v in lines[count_line].split()]
    numbers = np.repeat(np.arange(1, len(counts) + 1), counts)
    coordinate_line = count_line + 1
    if lines[coordinate_line].strip().lower().startswith("s"):
        coordinate_line += 1
    mode = lines[coordinate_line].strip().lower()
    if not mode.startswith(("d", "c", "k")):
        raise ValueError("Invalid POSCAR coordinate mode.")
    rows = lines[coordinate_line + 1:coordinate_line + 1 + len(numbers)]
    if len(rows) != len(numbers) or len(numbers) == 0:
        raise ValueError("POSCAR atom count is invalid.")
    positions = np.array([[float(v) for v in row.split()[:3]] for row in rows])
    if mode.startswith(("c", "k")):
        positions = positions * scales @ np.linalg.inv(lattice)
    moments = []
    for row in rows:
        try:
            values = [float(v) for v in row.split()[3:6]]
        except ValueError:
            values = []
        if len(values) != 3:
            moments = None
            break
        moments.append(values)
    moments = None if moments is None else np.array(moments)
    if not np.all(np.isfinite(lattice)) or abs(np.linalg.det(lattice)) < 1e-12:
        raise ValueError("POSCAR lattice is invalid.")
    if not np.all(np.isfinite(positions)):
        raise ValueError("POSCAR positions must be finite.")
    return lattice, positions % 1, numbers, moments


def read_incar(path="INCAR"):
    if not Path(path).exists():
        return {}
    text = "\n".join(re.split(r"[!#]", line, maxsplit=1)[0]
                     for line in Path(path).read_text().splitlines())
    text = re.sub(r"\\\s*\n", " ", text)
    pieces = re.split(r"\b([A-Za-z][A-Za-z0-9_]*)\s*=", text)
    return {pieces[i].upper(): pieces[i + 1].strip(" ;\n")
            for i in range(1, len(pieces), 2)}


def real_values(value):
    values = []
    for token in value.replace(",", " ").split():
        if "*" in token:
            count, number = token.split("*", 1)
            values.extend([float(number.replace("D", "E").replace("d", "e"))] * int(count))
        else:
            values.append(float(token.replace("D", "E").replace("d", "e")))
    return np.array(values)


def magnetic_values(value, nions):
    values = real_values(value)
    required = 3 * nions
    if len(values) < required or not np.all(np.isfinite(values)):
        raise ValueError("Noncollinear MAGMOM requires three finite components per atom.")
    if len(values) > required:
        if np.any(values[required:] != 0):
            raise ValueError("MAGMOM contains nonzero components beyond the POSCAR atom count.")
        warnings.warn(f"Ignoring {len(values) - required} trailing MAGMOM zeros beyond the "
                      "POSCAR atom count.", stacklevel=2)
    return values[:required]


def saxis_basis(saxis):
    saxis = np.asarray(saxis, dtype=float)
    if saxis.shape != (3,) or not np.all(np.isfinite(saxis)) or np.linalg.norm(saxis) == 0:
        raise ValueError("Invalid SAXIS.")
    alpha = np.arctan2(saxis[1], saxis[0])
    beta = np.arctan2(np.linalg.norm(saxis[:2]), saxis[2])
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
    return np.array([[cb * ca, -sa, sb * ca], [cb * sa, ca, sb * sa], [-sb, 0, cb]])


def periodic_delta(a, b):
    delta = np.asarray(a) - np.asarray(b)
    return delta - np.rint(delta)


def operation_index(rot, trans, spin, r, t, u, tolerance=1e-4):
    candidates = np.where(np.all(rot == r, axis=(1, 2)))[0]
    matches = [j for j in candidates
               if np.max(np.abs(periodic_delta(trans[j], t))) < tolerance
               and np.max(np.abs(spin[j] - u)) < tolerance]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching complete SSG operation, found {len(matches)}.")
    return matches[0]


def find_inv(rot, trans, spin):
    inverses = []
    for r, t, u in zip(rot, trans, spin):
        ri = np.rint(np.linalg.inv(r)).astype(int)
        inverses.append(operation_index(rot, trans, spin, ri, -ri @ t, u.T))
    return np.array(inverses, dtype=int)


def get_map(rot, trans, lattice, positions, numbers, tolerance=1e-5):
    maps = []
    for r, t in zip(rot, trans):
        # Store the source atom at g^{-1} r_i, not the forward destination.
        source_positions = (positions - t) @ np.linalg.inv(r).T
        mapping = []
        for atom, source in enumerate(source_positions):
            delta = periodic_delta(positions, source) @ lattice
            matches = np.where((np.linalg.norm(delta, axis=1) < tolerance)
                               & (numbers == numbers[atom]))[0]
            if len(matches) != 1:
                raise ValueError(f"Operation cannot uniquely map atom {atom + 1} within its species.")
            mapping.append(matches[0])
        if len(set(mapping)) != len(positions):
            raise ValueError("Atom map is not a permutation.")
        maps.append(mapping)
    return np.array(maps, dtype=int)


def complete_operations(rot, trans, spin, moments, configuration="auto"):
    rot_values = np.asarray(rot, dtype=float)
    if np.max(np.abs(rot_values - np.rint(rot_values))) > 1e-6:
        raise ValueError("SSG spatial rotations must be integer matrices in the POSCAR basis.")
    rot = np.rint(rot_values).astype(int)
    trans, spin = np.asarray(trans, dtype=float), np.asarray(spin, dtype=float)
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or spin.shape != rot.shape or trans.shape != (len(rot), 3):
        raise ValueError("Inconsistent SSG operation shapes.")
    if not np.all(np.isfinite(trans)) or not np.all(np.isfinite(spin)):
        raise ValueError("Nonfinite SSG operation data.")
    if np.max(np.abs(spin @ spin.transpose(0, 2, 1) - np.eye(3))) > 1e-6:
        raise ValueError("Spin matrices are not Cartesian orthogonal matrices.")
    if not np.all(np.abs(np.rint(np.linalg.det(rot))) == 1):
        raise ValueError("Spatial rotations must be unimodular.")
    coplanar = False
    if moments is not None:
        if not np.all(np.isfinite(moments)):
            raise ValueError("Magnetic moments must be finite.")
        _, singular_values, vectors = np.linalg.svd(moments, full_matrices=True)
        threshold = max(1e-8, singular_values[0] * 1e-6)
        rank = np.count_nonzero(singular_values > threshold)
        if rank < 2:
            raise ValueError("This input generator is restricted to noncollinear magnetic structures.")
        coplanar = rank == 2
        if configuration == "coplanar" and not coplanar:
            raise ValueError("The supplied moments are not coplanar.")
        if configuration == "noncoplanar" and coplanar:
            raise ValueError("The supplied moments are coplanar, not noncoplanar.")
        if coplanar:
            normal = vectors[-1]
            mirror = np.eye(3) - 2 * np.outer(normal, normal)
            # Include the missing pure-spin mirror in the actual magnetic plane.
            original = len(rot)
            for k in range(original):
                candidate = mirror @ spin[k]
                duplicates = [j for j in range(len(rot))
                              if np.array_equal(rot[j], rot[k])
                              and np.max(np.abs(periodic_delta(trans[j], trans[k]))) < 1e-4
                              and np.max(np.abs(spin[j] - candidate)) < 1e-4]
                if not duplicates:
                    rot = np.concatenate((rot, rot[k:k + 1]), axis=0)
                    trans = np.concatenate((trans, trans[k:k + 1]), axis=0)
                    spin = np.concatenate((spin, candidate[None]), axis=0)
    elif configuration != "noncoplanar":
        raise ValueError("Provide Cartesian moments in POSCAR or noncollinear MAGMOM in INCAR; "
                         "only an explicitly noncoplanar input can omit them.")
    trans %= 1
    if len(rot) > 8192:
        raise ValueError("SSG operation count exceeds MAX_SYM_OPS=8192.")
    # Check uniqueness, identity, inverses and full multiplication closure.
    operation_index(rot, trans, spin, np.eye(3, dtype=int), np.zeros(3), np.eye(3))
    for r, t, u in zip(rot, trans, spin):
        operation_index(rot, trans, spin, r, t, u)
    inverse = find_inv(rot, trans, spin)
    for i in range(len(rot)):
        for j in range(len(rot)):
            operation_index(rot, trans, spin, rot[i] @ rot[j],
                            rot[i] @ trans[j] + trans[i], spin[i] @ spin[j])
    return rot, trans, spin, inverse, coplanar


def write_inputs(directory, lattice, positions, numbers, rot, trans, spin, inverse, maps, coplanar):
    directory = Path(directory)
    a = lattice.T
    spin_direct = np.linalg.inv(a) @ spin @ a
    spin_reciprocal = np.linalg.inv(spin_direct).transpose(0, 2, 1)
    matrices = {
        "RGRPOP": np.linalg.inv(rot).round().astype(int),
        "RISYMOP": rot.transpose(0, 2, 1),
        "MGRPOP": spin_direct,
        "GMGRPOP": spin_reciprocal,
    }
    contents = {
        "RNROTK": f"{len(rot)}\n",
        "RINVMAP": " ".join(str(i + 1) for i in inverse) + "\n",
        "RGTRANS": "".join(" ".join(f"{v:.17g}" for v in t) + "\n" for t in trans),
        "RMAP": "".join(" ".join(str(i + 1) for i in row) + "\n" for row in maps),
        "LCOLLINEAR": ".FALSE.\n",
        "LCOPLANAR": ".TRUE.\n" if coplanar else ".FALSE.\n",
    }
    for name, array in matrices.items():
        contents[name] = "".join(" ".join(f"{v:.17g}" for v in row) + "\n"
                                 for matrix in array for row in matrix)
    canonical = [f"1 {len(rot)} {len(positions)}"]
    canonical.extend(" ".join(f"{v:.17g}" for v in row) for row in lattice)
    canonical.extend(str(int(n)) + " " + " ".join(f"{v:.17g}" for v in p)
                     for n, p in zip(numbers, positions))
    for k in range(len(rot)):
        canonical.extend(" ".join(str(int(v)) for v in row) for row in rot[k])
        canonical.append(" ".join(f"{v:.17g}" for v in trans[k]))
        canonical.extend(" ".join(f"{v:.17g}" for v in row) for row in spin[k])
        canonical.append(str(inverse[k] + 1))
        canonical.append(" ".join(str(i + 1) for i in maps[k]))
    contents["SSG_NCL_OPS"] = "\n".join(canonical) + "\n"
    for name, content in contents.items():
        temporary = directory / (name + ".tmp")
        temporary.write_text(content)
        temporary.replace(directory / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=["auto", "coplanar", "noncoplanar"], default="auto")
    parser.add_argument("--tolerance", type=float, default=1e-5, help="Atom-map tolerance in Angstrom.")
    args = parser.parse_args()
    if not 0 < args.tolerance <= 1e-5:
        raise ValueError("The fixed-structure runtime validation currently requires tolerance <= 1e-5 Angstrom.")
    incar = read_incar()
    if incar.get("LSORBIT", ".FALSE.").strip(".").upper().startswith("T"):
        raise ValueError("Independent-spin SSG symmetrization requires LSORBIT=.FALSE.")
    if incar.get("LSPIRAL", ".FALSE.").strip(".").upper().startswith("T"):
        raise ValueError("Generalized-Bloch spin spirals are not supported.")
    lattice, positions, numbers, moments = read_poscar()
    if "MAGMOM" in incar:
        values = magnetic_values(incar["MAGMOM"], len(positions))
        basis = saxis_basis(real_values(incar.get("SAXIS", "0 0 1")))
        incar_moments = values.reshape(-1, 3) @ basis.T
        if moments is not None and np.max(np.abs(moments - incar_moments)) > 1e-5:
            raise ValueError("POSCAR Cartesian moments disagree with INCAR MAGMOM/SAXIS.")
        moments = incar_moments
    ops = np.load("ssgop.npy", allow_pickle=True).item()
    rot, trans, spin, inverse, coplanar = complete_operations(
        ops["RotC"], ops["TauC"], ops["spin"], moments, args.configuration)
    a = lattice.T
    metric = a.T @ a
    if np.max(np.abs(rot.transpose(0, 2, 1) @ metric @ rot - metric)) > 1e-6 * max(1, np.max(np.abs(metric))):
        raise ValueError("SSG rotations do not preserve the POSCAR lattice metric.")
    maps = get_map(rot, trans, lattice, positions, numbers, args.tolerance)
    if moments is not None:
        for k in range(len(rot)):
            predicted = moments[maps[k]] @ spin[k].T
            if np.max(np.abs(predicted - moments)) > 1e-5 * max(1, np.max(np.abs(moments))):
                raise ValueError(f"SSG operation {k + 1} does not preserve the supplied magnetic structure.")
    write_inputs(".", lattice, positions, numbers, rot, trans, spin, inverse, maps, coplanar)
    kind = "coplanar" if coplanar else "noncoplanar"
    print(f"Generated SSG_NCL_OPS and legacy files: {len(rot)} complete operations, {len(positions)} atoms, {kind}.")
    print("Use the CPU vasp_ncl build, LNONCOLLINEAR=.TRUE., LSORBIT=.FALSE., ISYM=1 or 2.")
    print("FFT grid dimensions must be compatible with the listed SSG rotations and translations.")


if __name__ == "__main__":
    main()
