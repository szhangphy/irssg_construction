#!/usr/bin/env python3
"""Exhaust all local departure stabilizers; do not infer EBRs from failed search.

For a maximal site carrying one irreducible coirrep rho, a first symmetric
splitting must induce rho from a proper displacement stabilizer. The
finite intersection arrangement of ker(R-I) enumerates every such stabilizer.
If every coirrep of every proper departure stabilizer is excluded, no splitting
is possible. Same-stabilizer motion within a maximal Wyckoff stratum cannot
split the irreducible coirrep; a larger stabilizer is excluded by maximality.

Geometry is rational/exact. Character computations use the archived finite
group routine, with orthogonality, dimension and numerical residual checks.
The certificate is conditional on those input coirrep tables being correct;
it is not a claim of symbolic cyclotomic-arithmetic verification.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import copy
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import sympy as sp

ARGS = None
ENTRIES = {}
TOL = 1e-6
CODE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_rowspace(rows):
    if not rows:
        return ()
    reduced, _ = sp.Matrix(rows).rref()
    return tuple(tuple(row) for row in reduced.tolist() if any(row))


def departure_stabilizers(rotations):
    """Enumerate exact point stabilizers for every nonzero tangent vector.

Every Fix(H) is an intersection of the finitely many Fix(g). Conversely,
the generic vector of each intersection has its pointwise stabilizer.
Subspaces of dimension zero are excluded, since they contain no departure.
"""
    blocks = sorted({canonical_rowspace((r - sp.eye(3)).tolist()) for r in rotations}, key=str)
    spaces = {()}
    for block in blocks:
        for existing in tuple(spaces):
            new = canonical_rowspace(list(existing) + list(block))
            if len(new) < 3:
                spaces.add(new)
    subgroups = {}
    for equations in sorted(spaces, key=str):
        basis = sp.eye(3) if not equations else sp.Matrix.hstack(*sp.Matrix(equations).nullspace())
        ids = tuple(i for i, r in enumerate(rotations) if (r - sp.eye(3)) * basis == sp.zeros(3, basis.cols))
        fixed = canonical_rowspace([row for i in ids for row in (rotations[i] - sp.eye(3)).tolist()])
        require(fixed == equations, 'intersection arrangement closure mismatch')
        subgroups[ids] = {
            'local_operation_indices_zero_based': list(ids),
            'displacement_dimension': basis.cols,
            'displacement_basis_columns': [[str(x) for x in row] for row in basis.tolist()],
            'fixed_space_equations': [[str(x) for x in row] for row in equations],
        }
    return list(subgroups.values()), len(spaces)


def validate_coirreps(irreps, mul, anti, identity):
    unitary = [i for i, a in enumerate(anti) if not a]
    chars = np.array([r['unitary_characters'] for r in irreps], dtype=complex)
    require(chars.shape == (len(irreps), len(unitary)), 'subgroup character shape')
    gram = chars.conj() @ chars.T / len(unitary)
    norms = np.real(np.diag(gram))
    require(np.max(np.abs(gram - np.diag(np.diag(gram)))) < TOL, 'subgroup coirrep orthogonality')
    require(all(min(abs(x - k) for k in (1, 2, 4)) < TOL for x in norms), 'invalid Wigner norms')
    require(abs(sum(int(r['dimension']) ** 2 / norm for r, norm in zip(irreps, norms)) - len(unitary)) < TOL,
            'incomplete subgroup coirrep table')
    for r, values in zip(irreps, chars):
        require(abs(values[unitary.index(identity)] - int(r['dimension'])) < TOL, 'subgroup identity character')
    return unitary, norms.tolist()
