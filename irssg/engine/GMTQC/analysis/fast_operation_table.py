"""Exact lattice-operation products, factoring repeated rotation/spin work."""
from tqc._compat import lcm

import numpy as np


def operation_table(operations):
    from msg_ops_source import (full_operation_lookup_signature, spin_o3_key,
                                _spin_o3_equivalence_key, _matmul_spin_o3)
    signatures = [full_operation_lookup_signature(op['rotation'], op['translation'], op['spin_o3']) for op in operations]
    assert len(set(signatures)) == len(signatures), 'duplicate operation'
    rotations, spins = {}, {}
    spin_matrices = []
    for op, (r, t, s) in zip(operations, signatures):
        if r not in rotations:
            rotations[r] = len(rotations)
        if s not in spins:
            spins[s] = len(spins)
            spin_matrices.append(spin_o3_key(op['spin_o3']))
    rs = np.array(list(rotations), dtype=np.int64)
    rprod = np.array([[rotations[tuple(map(tuple, a @ b))] for b in rs] for a in rs])
    sprod = np.array([[spins[_spin_o3_equivalence_key(_matmul_spin_o3(a, b))] for b in spin_matrices] for a in spin_matrices])
    denominator = lcm(*(x.denominator for _, t, _ in signatures for x in t))
    assert denominator * 3 * max(1, int(np.max(np.abs(rs)))) < 2**60, 'integer arithmetic could overflow'
    translations = np.array([[int(x*denominator) for x in t] for _, t, _ in signatures], dtype=np.int64)
    rid = np.array([rotations[r] for r, _, _ in signatures])
    sid = np.array([spins[s] for _, _, s in signatures])
    lookup = {(r, tuple(t), s): i for i, (r, t, s) in enumerate(zip(rid, translations, sid))}
    rows = []
    for i in range(len(operations)):
        t = (translations @ rs[rid[i]].T + translations[i]) % denominator
        rows.append([lookup[(r, tuple(v), s)] for r, v, s in zip(rprod[rid[i], rid], t, sprod[sid[i], sid])])
    mul = np.array(rows, dtype=int)
    ident_signature = full_operation_lookup_signature(np.eye(3, dtype=int), [0, 0, 0], np.eye(3))
    identity = signatures.index(ident_signature)
    assert np.array_equal(mul[identity], np.arange(len(operations)))
    assert np.array_equal(mul[:, identity], np.arange(len(operations)))
    inverses = []
    for i, row in enumerate(mul):
        candidates = np.flatnonzero(row == identity)
        assert len(candidates) == 1 and mul[candidates[0], i] == identity, 'invalid inverse'
        inverses.append(candidates[0])
    return mul, np.array(inverses, dtype=int)
