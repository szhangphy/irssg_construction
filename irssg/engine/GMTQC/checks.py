"""Exact checks with synthetic data only. No catalogue calculations or reference tables."""
import sys
sys.dont_write_bytecode=True
import verify
from itertools import permutations,product
from pathlib import Path
from math import gcd
base=Path(__file__).resolve().parent
sys.path[:0]=[str(base/'analysis'),str(base/'src')]
import sympy as sp
from positive import subparts,lift_basis,split_patterns
from lattice_audit import certify,exact_rank
from generate_c_from_exported_data import common_deck_powers
from solve_bs_from_c import equality_reduced_kernel_basis,column_lattice_basis
from br_proof import reductions
from fresh import sectors

if not __debug__:
    raise RuntimeError('assertions disabled')
def fails(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('invalid data accepted')

def deck_check():
    ntests=0
    for n in range(1,6):
        perms=list(permutations(range(n)))
        for deck in perms:
            origin=perms[-1]
            powers={}
            p=origin
            while p not in powers:
                powers[p]=len(powers)
                p=tuple(deck[i] for i in p)
            for p in perms:
                result=common_deck_powers(deck,origin,[p])
                assert result==([powers[p]] if p in powers else None)
                ntests+=1
    assert common_deck_powers([1,0,3,2],list(range(4)),[[1,0,2,3]]) is None
    print('Cyclic actions checked:',ntests)

def lattice_check():
    variables=[dict(cell='x',irrep=str(i)) for i in range(3)]
    count=0
    for a,b,c in product(range(-2,3),repeat=3):
        if not any((a,b,c)):
            continue
        row=[a,b,c]
        rows=[row,[-2*x for x in row]]
        sparse=[[(j,x) for j,x in enumerate(r) if x] for r in rows]
        K,_=equality_reduced_kernel_basis(rows,3)
        assert len(K)==2
        B=column_lattice_basis(K,3)
        certify(variables,sparse,K,B,[])
        B=sp.Matrix(B)
        assert lift_basis(B,B.rref()[1],dict(full_integer_kernel=K,full_variables=variables,
            paper_maximal_variable_indices=[0,1,2]))==B
        for v in product(range(3),repeat=3):
            if not any(v) or sum(x*y for x,y in zip(row,v)):
                continue
            direct={u for u in product(*(range(t+1) for t in v)) if any(u) and u!=v
                    and not sum(x*y for x,y in zip(row,u))}
            found={u for u,coeff in subparts(B,v)}
            assert found==direct,(row,v,found,direct)
            count+=1
    fails(certify,variables,[[(2,1)]],[[2,0,0],[0,1,0]],[[2,0],[0,1]],[])
    fails(certify,variables,[[(2,1)]],[[1,0,0]],[[1]],[])
    cert=dict(cell='x',labels=['0','1','2'],maps=[[0,1,2],[1,0,2]],deck=[1,0,2])
    fails(certify,variables,[[(2,1)]],[[1,0,0],[0,1,0]],[[1,0],[0,1]],[cert])
    certify(variables,[[(0,1),(1,-1)]],[[1,1,0],[0,0,1]],[[1,0],[0,1]],[cert])
    assert exact_rank([[(0,1),(1,1)],[(0,2),(1,1)]])==2
    # A projected positive part can be negative on the omitted coordinate.
    assert not list(subparts(sp.Matrix([[1,0,1],[0,1,-1]]),(1,1,0)))
    assert not list(subparts(sp.Matrix([[2]]),(2,)))
    s=dict(left_transform=sp.eye(3).tolist(),diagonal=[1,1,2])
    patterns,proofs=split_patterns(sp.eye(3),(1,1,2),{(1,0,0),(1,1,2)},s)
    assert patterns==['EFSS'] and len(proofs)==1
    print('Exact positive boxes checked:',count)

def site_check():
    nodes=[dict(wyckoff_letter=w,site_coirrep='a',equivalence_root=[w,'a'],band_dimension=d)
           for w,d in zip('abc',[1,2,4])]
    edges=[dict(source=[x,'a'],summands=[[y,'a',2]]) for x,y in [('c','b'),('b','a')]]
    graph=dict(records=nodes,relations=edges)
    original={(w,'a'):[v] for w,v in zip('abc',[1,2,4])}
    sources=[dict(wyckoff_letter='a',site_coirrep='a',vector_index=0)]
    assert reductions(graph,sources,original)[-1]['ebr_sum']==[(0,4)]
    fails(reductions,dict(records=nodes,relations=edges[:1]),sources,original)
    print('Induction recursion and missing-edge rejection checked')

if __name__=='__main__':
    deck_check()
    lattice_check()
    site_check()
    print('Synthetic checks only. No SSG was classified.')
