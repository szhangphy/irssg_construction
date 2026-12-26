"""Compute invariants and check the complete positive BR reductions."""
from positive import split_patterns,lift_basis
from tqc._compat import gcd
import sympy as sp
import compute_topological_indicator as si

def check(ok, detail):
    if not ok:
        raise ValueError(detail)

def metrics(b,bs,atomic_basis):
    basis=b['cr_integer_basis_columns']
    cols=b['ebr_vectors']
    sizes=b['ebr_vector_band_dimensions']
    labels=[v[0] for v in b['variables']]
    sources=b['ebr_sources']
    E=set(map(tuple,cols))
    check(len(E)==len(sizes)==len(cols),'duplicate or missing EBR vector')
    check(all(len(v)==len(labels) and min(v)>=0 and any(v) for v in cols),'invalid EBR vector')
    check(set(x['vector_index'] for x in sources)==set(range(len(cols))),'source index')
    for a in sources:
        check(a['bands']==sizes[a['vector_index']]==a['wyckoff_multiplicity']*a['site_dimension'],'band count')
    for item in b.get('all_original_br_vector_decompositions',[]):
        terms=item['ebr_sum']
        check(all(c>0 for i,c in terms),'nonpositive multiplicity')
        check([sum(cols[i][j]*c for i,c in terms) for j in range(len(labels))]==item['br_vector'],'BR witness')
    B=sp.Matrix(basis)
    p=B.rref()[1]
    check(len(p)==B.rows,'dependent CR basis')
    X=sp.Matrix(cols)[:,p]*B[:,p].inv()
    check(all(x.q==1 for x in X) and X*B==sp.Matrix(cols),'EBR outside integer CR lattice')
    H=si._column_lattice_basis(X.tolist(),B.rows)
    smith=si._smith_indicator_data(H,B.rows)
    check(smith['free_rank']==0,'free part in SI')
    bands=X.gauss_jordan_solve(sp.Matrix(sizes))[0]
    check(all(x.q==1 for x in bands),'fractional filling')
    check(si._column_lattice_basis(cols,len(labels))==atomic_basis,'BR and EBR lattices differ')
    full=lift_basis(B,p,bs)
    lifted=[tuple(map(int,c)) for c in (X*full).tolist()]
    check(all(min(c)>=0 for c in lifted),'negative lifted EBR')
    all_ebr=set(lifted)
    splits=[split_patterns(full,c,all_ebr,smith) for c in lifted]
    spl=[t[0] for t in splits]
    b['full_split_witnesses']=[t[1] for t in splits]
    return dict(d_CR=B.rows,d_BR=smith['rank'],SI='x'.join(map(str,smith['torsion'])) or '0',
        nu_CR=gcd(*map(int,bands)),nu_BR=gcd(*sizes),
        nu_P=b['wyckoff_gcd'],
        n_EBR=len(sources),n_split=sum(bool(spl[t['vector_index']]) for t in sources)),spl

