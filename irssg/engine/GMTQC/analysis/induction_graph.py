#!/usr/bin/env python3
"""Audit real-space BR equivalences through site-corepresentation induction.

This is a validation-stage classifier, not a certified complete SSG catalogue.
Inputs are read-only. Every relation is checked against saved characters, factor
systems, dimensions, and (when available) momentum-space BR vectors.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

SITE_TABLE_CACHE = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def complex_array(pairs):
    a = np.asarray(pairs, dtype=float)
    return a[..., 0] + 1j * a[..., 1]


def induced_character(mul, inv, factor, anti, subgroup, character):
    """Induce a semilinear projective corep; return unitary characters only."""
    order = len(mul)
    remaining = set(range(order))
    reps = []
    while remaining:
        p = min(remaining)
        reps.append(p)
        remaining.difference_update(int(mul[p, h]) for h in subgroup)
    result = {}
    for x in range(order):
        if anti[x]:
            continue
        value = 0j
        for p in reps:
            h = int(mul[mul[inv[p], x], p])
            if h in character:
                chi = character[h].conjugate() if anti[p] else character[h]
                value += factor[x, p] / factor[p, h] * chi
        result[x] = value
    return result


def decompose_character(induced, irreps, identity):
    unitary = sorted(induced)
    value = np.array([induced[x] for x in unitary])
    columns = np.array([[r['characters'][x] for x in unitary] for r in irreps]).T
    gram = columns.conj().T @ columns / len(unitary)
    require(np.max(np.abs(gram - np.diag(np.diag(gram)))) < 1e-6,
            'unitary restrictions of coirreps are not orthogonal')
    raw = (columns.conj().T @ value / len(unitary)) / np.diag(gram)
    coeff = np.rint(raw.real).astype(int)
    require(np.max(np.abs(raw - coeff)) < 1e-6 and np.all(coeff >= 0),
            f'nonintegral induction multiplicities: {raw}')
    require(np.max(np.abs(columns @ coeff - value)) < 1e-6,
            'induced character failed reconstruction')
    require(abs(sum(c * r['dimension'] for c, r in zip(coeff, irreps)) - induced[identity]) < 1e-6,
            'induced dimension failed reconstruction')
    return [(r['label'], int(c)) for r, c in zip(irreps, coeff) if c]


def local_group(global_mul, indices):
    lookup = {x: i for i, x in enumerate(indices)}
    mul = np.array([[lookup[int(global_mul[x, y])] for y in indices] for x in indices])
    ident = next(i for i in range(len(indices)) if np.all(mul[i] == np.arange(len(indices))))
    inv = np.array([next(j for j in range(len(indices)) if mul[i, j] == ident) for i in range(len(indices))])
    return lookup, mul, inv, ident


def prepare_geometry(real, operations, operation_table=None):
    from export_maximal_wyckoff_from_web import (
        integer_annihilator_basis, normalized_position, rational_matrix, rational_vector)
    from msg_ops_source import build_point_group_data_from_ops

    if operation_table is None:
        pg = build_point_group_data_from_ops(operations)
        mul = np.array(pg['operation_multiplication'], dtype=int) - 1
        inv = np.array(pg['operation_inverses'], dtype=int) - 1
    else:
        mul, inv = operation_table
    positions = {p['letter']: normalized_position(p) for p in real['wyckoff_positions']}
    stabilizers = {letter: tuple(i - 1 for i in p['stabilizer_operation_indices']) for letter, p in positions.items()}
    edges = []
    nonmax = set()
    seen = set()
    targets = {letter: (rational_vector(p['x0']),
                        [rational_vector(v) for v in p['basis_vecs']])
               for letter, p in positions.items()}
    affine_cache = {}
    for source, p in positions.items():
        hs = stabilizers[source]
        for g, operation in enumerate(operations):
            transported = tuple(int(mul[mul[g, h], inv[g]]) for h in hs)
            spatial_key = (source, tuple(map(tuple, operation['rotation'])),
                           tuple(map(str, operation['translation'])))
            if spatial_key not in affine_cache:
                rotation = rational_matrix(operation['rotation'])
                origin = rotation * rational_vector(p['x0']) + rational_vector(operation['translation'])
                directions = [list(rotation * rational_vector(v)) for v in p['basis_vecs']]
                normals = integer_annihilator_basis(directions)
                affine_cache[spatial_key] = {
                    target for target, (x0, vs) in targets.items()
                    if all(all(n.dot(v) == 0 for v in vs) and n.dot(x0 - origin).q == 1
                           for n in normals)}
            for target, q in positions.items():
                kt = stabilizers[target]
                if len(hs) > len(kt) or not set(transported).issubset(kt):
                    continue
                if target not in affine_cache[spatial_key]:
                    continue
                if len(hs) < len(kt):
                    nonmax.add(source)
                # Different conjugators can transport projective characters
                # differently even when their spatial action is identical.
                key = (source, target, g)
                if key not in seen:
                    seen.add(key)
                    edges.append(key)
    return positions, stabilizers, mul, inv, edges, sorted(set(positions) - nonmax)


def global_double_factor(entry, operations, mul, real, code_root, count_only=False):
    import ssg_reps_source as reps
    from msg_ops_source import build_msg_primitive_ops_from_entry, build_point_group_data_from_ops
    from site_irrep_source import _parse_op, _op_key
    import swyckoff_r as swr

    sgnum = int(str(entry['ssgNum']).split('.')[0])
    primitive = build_msg_primitive_ops_from_entry(entry, sgnum=sgnum)
    # The pinned lift routine uses only this list's length, not multiplication.
    metadata = {'operation_rotations': [op['rotation'] for op in primitive]} if count_only else build_point_group_data_from_ops(primitive)
    lifts = complex_array(reps._global_double_operation_su2(
        reps._load_ssg_module(code_root / 'SSGReps.py'), sgnum, entry,
        metadata, 'double'))
    shift = tuple(Fraction(v) for v in real['selected_origin_shift'])
    by_key = {}
    for op, lift in zip(primitive, lifts):
        parsed = _parse_op(op)
        shifted = swr.shift_op(swr.Op(W=parsed[0], t=parsed[1]), shift)
        by_key[_op_key((parsed[0], shifted.t, parsed[2]))] = lift
    ordered = np.array([by_key[_op_key(_parse_op(op))] for op in operations])
    anti = np.array([np.linalg.det(op['spin_o3']) < 0 for op in operations])
    factor = np.empty(mul.shape, dtype=complex)
    for i in range(len(mul)):
        right = ordered.conj() if anti[i] else ordered
        products = ordered[i] @ right @ ordered[mul[i]].conj().transpose(0, 2, 1)
        factor[i] = np.trace(products, axis1=1, axis2=2) / 2
        require(np.max(np.abs(products - factor[i, :, None, None] * np.eye(2))) < 1e-6,
                'global projective factor is not scalar')
    require(np.max(np.abs(np.abs(factor) - 1)) < 1e-6, 'factor is not unit modulus')
    require(np.max(np.abs(factor - np.rint(factor.real))) < 1e-6,
            'spin-lift factor is not a sign')
    factor = np.rint(factor.real).astype(complex)
    return factor, anti


def build_site_models(payload, operations, mul, factor, anti):
    from site_irrep_source import _canonical_site_op_order, _parse_op, _op_key

    index = {_op_key(_parse_op(op)): i for i, op in enumerate(operations)}
    sites = {p['letter']: p for p in payload['site_irreps']['wyckoff_site_irreps']}
    models = {}
    for p in payload['real_space_wyckoff']['wyckoff_positions']:
        letter = p['letter']
        s = sites[letter]
        require('stabilizer_ops' in p and 'factor_system' in s,
                'full stabilizer operations and character tables are required, not stripped web data')
        ops = _canonical_site_op_order([_parse_op(op) for op in p['stabilizer_ops']])
        ids = [index[_op_key(op)] for op in ops]
        lookup, lm, li, identity = local_group(mul, ids)
        require(np.array_equal(lm, np.asarray(s['multiplication_table']) - 1), 'site multiplication mismatch')
        require(np.max(np.abs(factor[np.ix_(ids, ids)] - complex_array(s['factor_system']))) < 1e-6,
                f'site factor gauge mismatch: {letter}')
        unitary = [i for i, g in enumerate(ids) if not anti[g]]
        irreps = []
        for r in s['irreps']:
            values = complex_array(r['unitary_characters'])
            require(len(values) == len(unitary), 'saved character ordering mismatch')
            irreps.append({'label': r['label'], 'dimension': int(r['dimension']),
                           'characters': dict(zip(unitary, values))})
        from audit_local_primitivity import validate_coirreps
        validate_coirreps([dict(dimension=r['dimension'],unitary_characters=list(r['characters'].values()))
                           for r in irreps],lm,anti[ids],identity)
        models[letter] = {'ids': ids, 'lookup': lookup, 'mul': lm, 'inv': li,
                          'identity': identity, 'irreps': irreps,
                          'factor': factor[np.ix_(ids, ids)], 'anti': anti[ids]}
    return models


def restore_site_tables(payload, operations, mul, factor, anti):
    """Re-run the archived deterministic site routine, checking saved metadata."""
    from site_irrep_source import (
        _canonical_site_op_order, _parse_op, _op_key, decompose_site_regular_representations)
    index = {_op_key(_parse_op(op)): i for i, op in enumerate(operations)}
    sites = {p['letter']: p for p in payload['site_irreps']['wyckoff_site_irreps']}
    for p in payload['real_space_wyckoff']['wyckoff_positions']:
        ids0 = [i - 1 for i in p['stabilizer_operation_indices']]
        ops = [operations[i] for i in ids0]
        ordered = _canonical_site_op_order([_parse_op(op) for op in ops])
        ids = [index[_op_key(op)] for op in ordered]
        _, lm, _, _ = local_group(mul, ids)
        f = factor[np.ix_(ids, ids)]
        cache_key = (lm.shape, lm.tobytes(), f.tobytes(), anti[ids].tobytes())
        if cache_key not in SITE_TABLE_CACHE:
            if len(SITE_TABLE_CACHE) >= 256:
                SITE_TABLE_CACHE.pop(next(iter(SITE_TABLE_CACHE)))
            SITE_TABLE_CACHE[cache_key] = decompose_site_regular_representations(
                lm.tolist(), f, anti[ids].tolist())
        coirreps = SITE_TABLE_CACHE[cache_key]
        site = sites[p['letter']]
        require(len(coirreps) == len(site['irreps']), f'restored coirrep count mismatch: {p["letter"]}')
        for i, (saved, restored) in enumerate(zip(site['irreps'], coirreps), 1):
            require(saved['label'] == f'{p["letter"]}_site_irrep_{i}' and
                    int(saved['dimension']) == int(restored['dimension']) and
                    int(saved['torsion']) == int(restored['torsion']),
                    f'restored coirrep order/metadata mismatch: {saved["label"]}')
            values = np.asarray(restored['unitary_characters'])
            if 'unitary_characters' in saved:
                require(np.max(np.abs(complex_array(saved['unitary_characters']) - values)) < 1e-6,
                        f'restored character differs from original: {saved["label"]}')
            saved['unitary_characters'] = np.stack([values.real, values.imag], axis=-1).tolist()
        p['stabilizer_ops'] = ops
        site['multiplication_table'] = (lm + 1).tolist()
        site['factor_system'] = np.stack([f.real, f.imag], axis=-1).tolist()


def classify(payload, geometry, operations, factor, anti):
    positions, stabilizers, mul, inv, edges, maximal = geometry
    models = build_site_models(payload, operations, mul, factor, anti)
    nodes = [(letter, r['label']) for letter, m in models.items() for r in m['irreps']]
    parent = {n: n for n in nodes}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    relations = []
    seen = set()
    composite = set()
    vectors = {}
    for k in payload['k_labels']:
        for column in k['wyckoff_ebrs']:
            key = (column['wyckoff_letter'], column['site_irrep'])
            vectors.setdefault(key, []).extend(int(x) for x in column['multiplicities'])
    vectors = {key: np.asarray(value, dtype=int) for key, value in vectors.items()}
    for source, target, g in edges:
        sm, tm = models[source], models[target]
        transported = {h: int(mul[mul[g, h], inv[g]]) for h in sm['ids']}
        subgroup = [tm['lookup'][transported[h]] for h in sm['ids']]
        index = len(tm['ids']) // len(sm['ids'])
        for r in sm['irreps']:
            character = {}
            for loc, value in r['characters'].items():
                h = sm['ids'][loc]
                hp = transported[h]
                # D(g) D(h) D(g)^-1 = a(g,h) D(ghg^-1).
                gauge = factor[g, h] * factor[mul[g, h], inv[g]] / factor[g, inv[g]]
                value = value.conjugate() if anti[g] else value
                character[tm['lookup'][hp]] = value / gauge
            chi = induced_character(tm['mul'], tm['inv'], tm['factor'], tm['anti'], subgroup, character)
            require(abs(chi[tm['identity']] - index * r['dimension']) < 1e-6,
                    'induction dimension/index mismatch')
            parts = decompose_character(chi, tm['irreps'], tm['identity'])
            lhs = (source, r['label'])
            key = (lhs, target, tuple(parts))
            if key in seen or (index == 1 and parts == [(r['label'], 1)] and source == target):
                continue
            require(np.array_equal(vectors[lhs], sum(c * vectors[target, label] for label, c in parts)),
                    f'BR-vector mismatch in geometric induction: {lhs} -> {target} {parts}, g={g + 1}')
            seen.add(key)
            relations.append({'source': list(lhs), 'target_position': target,
                              'conjugator_index': g + 1, 'subgroup_index': index,
                              'summands': [[target, label, c] for label, c in parts]})
            if sum(c for _, c in parts) == 1:
                union(lhs, (target, parts[0][0]))
            else:
                composite.add(lhs)
    composite_roots = {find(n) for n in composite}
    records = []
    for letter, r in nodes:
        node = (letter, r)
        is_composite = find(node) in composite_roots
        dim = next(x['dimension'] for x in models[letter]['irreps'] if x['label'] == r)
        records.append({'wyckoff_letter': letter, 'site_coirrep': r, 'site_dimension': dim,
                        'band_dimension': dim * positions[letter]['multiplicity'],
                        'maximal_position': letter in maximal,
                        'equivalence_root': list(find(node)),
                        'status': 'composite_witness' if is_composite else 'no_decomposition_found'})
    candidates = [r for r in records if r['maximal_position'] and r['status'] == 'no_decomposition_found']
    require(candidates, 'no EBR candidates remain')
    return {'stage': 'validation_only', 'sector': payload['group_type'],
            'maximal_positions': maximal, 'source_count': len(records),
            'maximal_candidate_count': len(candidates),
            'candidate_minimum': min(r['band_dimension'] for r in candidates),
            'candidate_maximum': max(r['band_dimension'] for r in candidates),
            'candidate_dimensions': sorted(r['band_dimension'] for r in candidates),
            'records': records, 'relations': relations}
