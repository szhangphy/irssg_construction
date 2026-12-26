"""Case-independent strict, source-preserving magnetic symmetry validation."""
import numpy as np

def periodic_delta(a, b):
    value = np.asarray(a, float) - np.asarray(b, float)
    return value - np.rint(value)

def same_cell(cell1, cell2, tolm=0.01, tolp=0.01):
    lattice, positions, species, moments = cell1
    other_lattice, other_positions, other_species, other_moments = cell2
    if len(species) != len(other_species) or not np.allclose(lattice, other_lattice, atol=0.01, rtol=0):
        return False
    positions, moments = (np.asarray(positions), np.asarray(moments))
    if not all((np.isfinite(np.asarray(x, float)).all() for x in (positions, moments, other_positions, other_moments))):
        return False
    used = set()
    for position, kind, moment in zip(other_positions, other_species, other_moments):
        hits = [i for i, old in enumerate(positions) if species[i] == kind and np.linalg.norm(periodic_delta(old, position)) < tolp]
        if len(hits) != 1 or hits[0] in used:
            return False
        if np.linalg.norm(moments[hits[0]] - moment) >= tolm:
            return False
        used.add(hits[0])
    return len(used) == len(species)

def validate(cell,operations,tolerance=1e-4):
    from .spatial import validate_ops
    return validate_ops(cell,operations,operations.get('position_tol',tolerance),operations.get('moment_tol',tolerance))[0]

def source_wyckoff(cell, operations, tol=0.01, enforce_spin_invariance=False):
    """Group validated source atoms without averaging positions or local moments."""
    if tol > 0.01:
        raise ValueError('The repaired geometry/moment tolerance remains 1e-4')
    lattice, position, species, elements, moments = cell
    position, species, moments = map(np.asarray, (position, species, moments))
    maps = validate(cell, operations, tol)
    result = {}
    for kind in dict.fromkeys(species):
        used, groups = (set(), {})
        for representative in np.where(species == kind)[0]:
            if representative in used:
                continue
            orbit = sorted(set((int(mapping[representative]) for mapping in maps)))
            if used.intersection(orbit) or representative not in orbit:
                raise ValueError('Nonpartitioning source orbit')
            used.update(orbit)
            stabilizers = []
            for index, mapping in enumerate(maps):
                if mapping[representative] != representative:
                    continue
                spin = operations['spin'][index]
                if enforce_spin_invariance and np.linalg.norm(spin @ moments[representative] - moments[representative]) >= tol:
                    continue
                stabilizers.append([np.asarray(operations['RotC'][index]), np.asarray(operations['TauC'][index]), np.asarray(spin)])
            groups[int(representative)] = dict(position=position[orbit].copy(), magmom=moments[orbit].copy(), symmetry=stabilizers)
        result[int(kind)] = groups
    return ([np.asarray(lattice).copy(), position.copy(), species.copy(), elements, moments.copy()], result)
