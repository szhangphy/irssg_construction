"""Independent integer-lattice certificates for the exact manifold system."""
from tqc._compat import gcd
import sympy as sp
from sympy.matrices.normalforms import hermite_normal_form

def exact_rank(rows):
    # Fraction-free elimination. Removing a row gcd preserves rational rank.
    pivots = {}
    for sparse in sorted(rows,key=len):
        row = dict(sparse)
        while row:
            i = min(row)
            if i not in pivots:
                pivots[i] = row
                break
            prev = pivots[i]
            a,b = prev[i],row[i]
            new = {j:a*row.get(j,0)-b*prev.get(j,0) for j in row.keys()|prev.keys()}
            d = gcd(*new.values())
            row = {j:x//d for j,x in new.items() if x}
    return len(pivots)

def certify(variables, rows, K, projected, certificates):
    n,r = len(variables),len(K)
    if not r or len(projected)!=r or any(len(x)!=n for x in K):
        raise ValueError('empty kernel, inconsistent size, or non-injective maximal projection')
    for v in K:
        if any(sum(v[i]*c for i,c in row) for row in rows):
            raise ValueError('kernel vector violates a full compatibility equation')
    if exact_rank(rows)+r != n:
        raise ValueError('independent rank check failed')
    # The columns of the r x n matrix must generate Z^r. Equivalently the
    # row lattice is primitive, hence it equals the full integer kernel.
    if hermite_normal_form(sp.Matrix(K)) != sp.eye(r):
        raise ValueError('unsaturated integer kernel')
    for c in certificates:
        indices = {}
        for i,v in enumerate(variables):
            if v['cell']==c['cell']:
                if v['irrep'] in indices:
                    raise ValueError('ambiguous labels for deck certificate')
                indices[v['irrep']] = i
        labels = c['labels']
        if len(indices)!=len(labels) or set(indices)!=set(labels):
            raise ValueError('deck chart is not identified in the full kernel')
        for v in K:
            x = [v[indices[label]] for label in labels]
            if x != [x[j] for j in c['deck']]:
                raise ValueError('deck action changes the kernel')
            if len({tuple(x[j] for j in p) for p in c['maps']})!=1:
                raise ValueError('witness-dependent multiplicities')
    return dict(full_rank=n-r, kernel_rank=r, primitive=True,
                deck_charts_checked=len(certificates))
