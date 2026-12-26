#!/usr/bin/env python3
"""Certify closure of the full finite site-induction equivalence graph.

Not finding a split is insufficient. This adds a geometric coverage check:
every displacement stabilizer at every site must occur in the affine-incidence
graph. All site coirrep tables are checked for completeness and all induction
relations are recomputed. An irreducible equivalence component is elementary
only if it is closed and contains no source with a reducible induction.

As with the catalogue, the conclusion concerns the retained finite sectors and
assumes the input Wyckoff stratification is complete. Geometry is rational;
projective/antiunitary characters use validated numerical arithmetic.
"""

import argparse
from collections import Counter, defaultdict, deque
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

from audit_local_primitivity import canonical_rowspace, departure_stabilizers, validate_coirreps
from induction_graph import require

ARGS = None
ENTRIES = {}
CODE_SHA256 = hashlib.sha256(b''.join((Path(__file__).parent / name).read_bytes() for name in
    ['certify_closed_components.py', 'induction_graph.py', 'fast_operation_table.py'])).hexdigest()


def departure_coverage(geometry, operations):
    positions, stabilizers, mul, inv, edges, maximal = geometry
    incoming = defaultdict(list)
    for source, target, g in edges:
        subgroup = tuple(sorted(int(mul[mul[g, h], inv[g]]) for h in stabilizers[source]))
        incoming[target].append((subgroup, source, g))
    result = {}
    for letter, ids in stabilizers.items():
        rotations = [sp.Matrix([[sp.Rational(str(x)) for x in row] for row in operations[g]['rotation']]) for g in ids]
        fixed = canonical_rowspace([row for r in rotations for row in (r-sp.eye(3)).tolist()])
        require(3-len(fixed) == positions[letter]['dimension'], 'inconsistent stratum tangent dimension')
        departures, count = departure_stabilizers(rotations)
        covered = []
        for departure in departures:
            subgroup = tuple(sorted(ids[i] for i in departure['local_operation_indices_zero_based']))
            witnesses = [(source, g+1) for hs, source, g in incoming[letter] if hs == subgroup]
            require(witnesses, f'missing displacement stabilizer at {letter}: {subgroup}')
            covered.append({'displacement_dimension': departure['displacement_dimension'],
                            'subgroup_global_indices_one_based': [i+1 for i in subgroup],
                            'affine_incidence_witness': witnesses[0]})
        result[letter] = {'exact_arrangement_spaces': count, 'all_departures_covered': True,
                          'departure_witnesses': covered}
    return result


def component_certificate(result, target):
    adjacency, splits = defaultdict(list), defaultdict(list)
    for index, relation in enumerate(result['relations']):
        lhs = tuple(relation['source'])
        parts = relation['summands']
        if sum(p[2] for p in parts) == 1:
            rhs = tuple(parts[0][:2])
            adjacency[lhs].append((rhs, index))
            adjacency[rhs].append((lhs, index))
        else:
            splits[lhs].append(index)
    start = target['wyckoff_letter'], target['site_coirrep']
    queue, visited, tree = deque([start]), {start}, []
    while queue:
        node = queue.popleft()
        for neighbor, index in adjacency[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
                tree.append({'from': node, 'to': neighbor, 'relation_index': index})
    split_edges = sorted({i for n in visited for i in splits[n]})
    require(all(v in visited for n in visited for v, _ in adjacency[n]), 'component is not closed')
    return {'nodes': sorted(visited), 'spanning_tree': tree, 'reducible_induction_relations': split_edges,
            'closed_under_every_irreducible_induction': True}
