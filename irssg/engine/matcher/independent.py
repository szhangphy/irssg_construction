"""Second route: reconstruct the primitive saturation of the real-space column lattice.

No import of the production code. No paper table inputs. Input: completed local
cell inductions and the identities of the chosen sources. The row rank of the
induced columns must equal ker C's dimension. Then sat(A) = ker_Z(C), so the
Smith factors of A directly give the quotient. All nonnegative subvectors
are enumerated in rational pivot coordinates with exact integer tests.
"""
from tqc import _compat
import sys,math,hashlib,time,os,gzip,traceback,json,itertools
from collections import Counter
from functools import lru_cache
from pathlib import Path
from sympy import Matrix,ZZ
from sympy.matrices.normalforms import hermite_normal_form,smith_normal_form
from fractions import Fraction
base=Path(__file__).resolve().parent
src=base/'calculation'
out=base/'independent'
def read(p):
    return json.loads(p.read_bytes())
def write(p,value):
    with p.open('x') as f:
        json.dump(value,f,separators=(',',':'))
        f.write('\n')
def source(a):
    return a['wyckoff_letter'],a['site_irrep'] if 'site_irrep' in a else a['site_coirrep']
def native(data):
    lookup={}
    order=None
    for cell in data['local_cells']:
        by={source(a):a['multiplicities'] for a in cell['wyckoff_ebrs']}
        if order is None:
            order=sorted(by)
        assert sorted(by)==order and len(by)==len(cell['wyckoff_ebrs'])
        for j,label in enumerate(cell['irreps']):
            v=tuple(by[k][j] for k in order)
            assert lookup.setdefault((cell['label'],label),v)==v
    return order,lookup

def types(W,A,v,E,raw):
    # Independent coordinates are the lexicographically last free choices
    # among equal bounds; no kernel coordinates or SNF transforms are used.
    order=sorted(range(len(v)),key=lambda i:(v[i],-i))
    pivots=[order[j] for j in W[order,:].T.rref()[1]]
    T=W*W[pivots,:].inv()
    assert T*Matrix([v[i] for i in pivots])==Matrix(v)
    H=hermite_normal_form(A[pivots,:]).inv()
    J=[j for j,i in enumerate(pivots) if v[i]]
    assert J
    T=T[:,J]
    H=H[:,J]
    denom=_compat.lcm(*(int(x.q) for x in T))
    scale=_compat.lcm(*(int(x.q) for x in H))
    L=[[(i,int(denom*x)) for i,x in enumerate(row) if x] for row in T.tolist()]
    F=[[(i,int(scale*x)) for i,x in enumerate(row) if x] for row in H.tolist()]
    bounds=[v[pivots[i]] for i in J]
    # For each coordinate enforce the original bound as soon as it is determined.
    checks=[[] for _ in J]
    for eq,m in zip(L,v):
        if eq:checks[eq[-1][0]].append((eq,denom*m))
    digits=[0]*len(J)
    def evaluate(row):
        return sum(digits[i]*x for i,x in row)
    allowed={}
    def search(t):
        if t==len(digits):
            if not any(digits):return
            w=tuple(evaluate(eq)//denom for eq in L)
            stable=any(evaluate(eq)%scale for eq in F)
            assert not (stable and w in raw)
            allowed[w]='S' if stable else 'E' if w in E else 'F'
            return
        for x in range(bounds[t]+1):
            digits[t]=x
            for eq,upper in checks[t]:
                z=evaluate(eq)
                if z<0 or z>upper or z%denom:break
            else:search(t+1)
    search(0)
    assert allowed[v]=='E'
    @lru_cache(None)
    def trees(s):
        result=set()
        for x in allowed:
            if x==s:continue
            y=tuple(a-b for a,b in zip(s,x))
            if x>y or y not in allowed:continue
            for a in trees(x):
                for b in trees(y):
                    result.add(''.join(sorted(a+b)))
        if result:return result
        assert allowed[s]!='F' or s not in raw
        return {allowed[s]}
    result=trees(v)
    return (sorted(result) if result!={'E'} else []),len(allowed)-1

def evaluate(g,s,obj):
    folder=src/'raw'/g/s
    bs=read(folder/'bs.json')
    e=read(folder/'ebr.json')
    order,lookup=native(e)
    idx={p:i for i,p in enumerate(order)}
    V=[lookup[x['cell'],x['irrep']] for x in bs['full_variables']]
    for eq in bs['full_c_sparse_rows']:
        assert not any(sum(a*V[i][j] for i,a in eq) for j in range(len(order)))
    ids=bs['paper_maximal_variable_indices']
    U=sorted(set(V))
    A=Matrix(U)
    col=A.rref()[1]
    W=A[:,col]
    rank=len(col)
    assert rank==len(bs['full_variables'])-bs['rank_full_c']
    assert Matrix([V[j] for j in ids]).rank()==rank
    # HNF of the transposed restriction gives a basis of the row lattice.
    # Coordinate gcd of the band-count functional in that basis is nu_CR.
    R=hermite_normal_form(W.T)
    full=R.inv()*W.T
    assert all(x.q==1 for x in full)
    mult={v['letter']:v['multiplicity'] for v in e['real_space_wyckoff']['wyckoff_positions']}
    D={(w['letter'],q['label']):q['dimension']*mult[w['letter']]
       for w in e['site_irreps']['wyckoff_site_irreps'] for q in w['irreps']}
    assert set(D)==set(order)
    bands=Matrix([D[order[i]] for i in col])
    piv=W.T.rref()[1]
    assert bands.T*W[piv,:].inv()*A[piv,:]==Matrix([[D[k] for k in order]])
    F=R.inv()*bands
    assert all(x.q==1 for x in F)
    diag=[abs(int(x)) for x in smith_normal_form(hermite_normal_form(A),domain=ZZ).diagonal() if x]
    assert len(diag)==rank
    actual=dict(d_CR=rank,d_BR=rank,SI='x'.join(str(d) for d in diag if d>1) or '0',
        nu_CR=_compat.gcd(*map(int,F)),nu_BR=_compat.gcd(*D.values()),nu_P=_compat.gcd(*mult.values()))
    raw={tuple(int(x) for x in column) for column in zip(*U)}
    reps={}
    for rec in obj['branch']['ebr_sources']:
        j=idx[source(rec)]
        key=rec['vector_index']
        vec=tuple(row[j] for row in U)
        assert reps.setdefault(key,vec)==vec
        assert obj['branch']['ebr_vectors'][key]==[V[i][j] for i in ids]
    assert set(reps)==set(range(len(obj['patterns']))) and len(reps)==len(set(reps.values()))
    E=set(reps.values())
    observed={}
    count=0
    for key,v in reps.items():
        answer,n=types(W,A,v,E,raw)
        observed[key]=answer
        count+=n
    all_sources=obj['branch']['ebr_sources']
    actual['n_EBR']=len(all_sources)
    actual['n_split']=sum(bool(observed[a['vector_index']]) for a in all_sources)
    diff={k:[v,obj['metrics'][k]] for k,v in actual.items() if obj['metrics'][k]!=v}
    detail={k:[v,obj['patterns'][k]] for k,v in observed.items() if obj['patterns'][k]!=v}
    return dict(status='DIFF' if diff or detail else 'PASS',metrics=actual,metric_diff=diff,pattern_diff=detail,
        rows=len(V),unique_rows=len(U),raw_br=len(order),ebr_vectors=len(E),proper_parts=count)
