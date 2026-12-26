"""Positive parts of a band vector in the FULL integer compatibility lattice."""
from tqc import _compat
import sympy as sp
from functools import lru_cache

def lift_basis(B, pivots, bs):
    K = sp.Matrix(bs['full_integer_kernel'])
    P = K[:,bs['paper_maximal_variable_indices']]
    if K.rows != B.rows or K.cols != len(bs['full_variables']):
        raise ValueError('projection did not preserve the kernel rank or width')
    U = B[:,pivots] * P[:,pivots].inv()
    if any(x.q != 1 for x in U) or abs(U.det()) != 1 or U*P != B:
        raise ValueError('inconsistent integer change of basis')
    return U*K

def subparts(B, v):
    # Choose independent integer multiplicities. Each has bounds [0,v_i].
    order = sorted(range(len(v)), key=v.__getitem__)
    piv = [order[j] for j in B[:,order].rref()[1]]
    inv = B[:,piv].inv()
    active = [i for i,j in enumerate(piv) if v[j]]
    if not active:
        raise ValueError('vanishing EBR on all independent coordinates')
    den = int(sp.ilcm(1,1,*(int(x.q) for x in inv)))
    A = (den*inv)[active,:]
    M = [tuple(map(int,r)) for r in (A*B).tolist()]
    bounds = [v[piv[i]] for i in active]
    top = tuple(den*x for x in v)
    zero = (0,)*len(v)
    lo,hi = [zero],[zero]
    for row,b in reversed(list(_compat.strict_zip(M,bounds))):
        lo.append(tuple(s+min(0,b*x) for s,x in zip(lo[-1],row)))
        hi.append(tuple(s+max(0,b*x) for s,x in zip(hi[-1],row)))
    # Remaining coordinates give rigorous outer intervals, never a cutoff.
    stack = [(0,zero,())]
    while stack:
        i,w,digits = stack.pop()
        if i == len(M):
            if w == zero or w == top:
                continue
            coeff = sp.Matrix([digits])*A
            if any(int(x)%den for x in coeff):
                continue
            coeff = tuple(int(x)//den for x in coeff)
            part = tuple(x//den for x in w)
            if any(x%den for x in w) or not all(0<=x<=y for x,y in zip(part,v)):
                raise ValueError('invalid integer part')
            yield part,coeff
            continue
        r = len(M)-i-1
        for digit in range(bounds[i],-1,-1):
            z = tuple(x+digit*y for x,y in zip(w,M[i]))
            if all(a+l<=t and a+h>=0 for a,l,h,t in zip(z,lo[r],hi[r],top)):
                stack.append((i+1,z,digits+(digit,)))

def split_patterns(B,v,E,smith):
    left,diag = smith['left_transform'],smith['diagonal']
    def fits(a,b):
        return all(x<=y for x,y in _compat.strict_zip(a,b))
    # A proper part is decomposable iff a smaller indecomposable part fits.
    atoms = []
    kinds = {}
    for w,c in sorted(subparts(B,v), key=lambda pair:sum(pair[0])):
        if any(fits(u,w) for u in atoms):
            continue
        residues = [sum(int(x)*y for x,y in _compat.strict_zip(c,row))%m
                    for row,m in _compat.strict_zip(left,diag)]
        kind = 'S' if any(residues) else 'E' if w in E else 'F'
        if w in E and kind!='E':
            raise ValueError('an EBR has a nonzero indicator')
        atoms.append(w)
        kinds[w] = kind
    if not atoms:
        return [],[]
    @lru_cache(None)
    def decompose(rem,start):
        if not any(rem):
            return {'':()}
        answers = {}
        for j in range(start,len(atoms)):
            w = atoms[j]
            if fits(w,rem):
                rest = tuple(x-y for x,y in zip(rem,w))
                for s,indices in decompose(rest,j).items():
                    pattern = ''.join(sorted(s+kinds[w]))
                    answers.setdefault(pattern,(j,)+indices)
        return answers
    choices = decompose(v,0)
    if not choices:
        raise ValueError('proper part but no finest decomposition')
    witnesses = []
    for key in sorted(choices):
        ws = [atoms[j] for j in choices[key]]
        if tuple(map(sum,zip(*ws)))!=v or len(ws)<2:
            raise ValueError('invalid decomposition')
        witnesses.append(dict(pattern=key,parts=[dict(kind=kinds[w],vector=w) for w in ws]))
    return sorted(choices),witnesses
