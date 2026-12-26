"""Reconstruct the twisted group algebra without calling the representation code."""
from tqc import _compat
from fractions import Fraction as F
import numpy as np
import math
from collections import Counter
TOL=1e-4
def grid(x):
    a=np.asarray(x)
    z=[F(str(v)) for v in a.flat]
    den=_compat.lcm(*(v.denominator for v in z))
    assert den<1000000
    return np.array([int(v*den) for v in z],dtype=np.int64).reshape(a.shape),den
def complex_array(x):
    a=np.asarray(x,dtype=float)
    return a[...,0]+1j*a[...,1]
def certify(raw,sector):
    if not __debug__:raise RuntimeError('Assertions are required')
    assert sector in ('single','double')
    pg=raw['point_group_data']
    R=np.asarray(pg['operation_rotations'],dtype=np.int64)
    U=np.asarray(pg['operation_spin_o3'],float)
    t,D=grid(pg['operation_translations'])
    n=len(R)
    idx=np.arange(n)
    signs=np.rint(np.linalg.det(U)).astype(int)
    err={}
    def bound(label,x,tol=1.e-7):
        v=float(np.max(np.abs(x),initial=0.))
        assert np.isfinite(v) and v < tol,(label,v)
        err[label]=max(err.get(label,0.),v)
    bound('orthogonal',U@U.transpose(0,2,1)-np.eye(3),TOL)
    assert (abs(signs)==1).all()
    M=np.asarray(pg['operation_multiplication'],int)-1
    inv=np.asarray(pg['operation_inverses'],int)-1
    assert M.shape==(n,n) and np.array_equal(np.sort(M,axis=1),np.tile(idx,(n,1)))
    assert np.array_equal(np.sort(M,axis=0),np.tile(idx[:,None],(1,n)))
    e=int(M[0,inv[0]])
    assert (M[idx,inv]==e).all() and (M[inv,idx]==e).all()
    assert np.array_equal(M[e],idx) and np.array_equal(M[:,e],idx)
    # Equality is exact for space rotations and translations mod lattice.
    # For each such bucket require distinct spin actions at 1e-4.
    seen={}
    for i in idx:
        key=(tuple(R[i].flat),tuple(t[i]%D))
        others=seen.setdefault(key,[])
        if others:assert np.min(np.max(abs(U[others]-U[i]),axis=(1,2)))>2*TOL
        others.append(i)
    assert np.array_equal(R[:,None]@R[None,:],R[M])
    bound('spin_product',U[:,None]@U[None,:]-U[M],TOL)
    assert np.array_equal(signs[:,None]*signs[None,:],signs[M])
    rt=np.einsum('gij,hj->ghi',R,t)
    assert not ((rt+t[:,None]-t[M])%D).any()
    B=signs[:,None,None]*R[inv].transpose(0,2,1)
    assert np.array_equal(B,pg['operation_magnetic_k_rotations'])
    Z=np.ones((n,n),int)
    if sector=='double':
        L=complex_array(pg['operation_su2'])
        bound('spinor_unitary',L@L.transpose(0,2,1).conj()-np.eye(2))
        product=L[:,None]@np.where((signs<0)[:,None,None,None],L[None,:].conj(),L[None,:])
        Z=np.where(np.max(abs(product-L[M]),axis=(2,3))<TOL,1,-1)
        bound('spinor_product',product-Z[:,:,None,None]*L[M],TOL)
    else:assert pg.get('operation_su2') is None
    assert np.all(Z[e]==1) and np.all(Z[:,e]==1)
    # W(g) = exp(2 pi i k.t_g) D(g). In this gauge the exponent
    # of W(g) W(h) / W(gh) is k.(s_g t_h - R_g t_h) in turns.
    delta=signs[:,None,None]*t[None,:,:]-rt
    types=Counter()
    tests=Counter()
    for entry in raw['k_labels']:
        h=entry['basis']
        assert h['character_mode']=='projective_only'
        k,K=grid(h['kv']['constant_vector'])
        Fm,Q=grid(h['kv']['free_matrix'])
        mag=np.asarray(h['magnetic_little_group_operation_indices'],int)-1
        H=np.asarray(h['little_group_operation_indices'],int)-1
        valid=np.logical_and(np.all((B@k-k)%K==0,axis=1),np.all(B@Fm==Fm,axis=(1,2)))
        assert np.array_equal(np.sort(mag),idx[valid]),entry['label']
        assert np.array_equal(np.sort(H),idx[valid & (signs==1)])
        anti=mag[signs[mag]<0]
        count=len(H)
        index=np.full(n,-1,dtype=int);index[H]=np.arange(count)
        assert index[e]>=0
        ir=h['irreps']
        v=complex_array([r['characters_zero'] for r in ir])
        dims=np.array([r['rep_degree'] for r in ir])
        norms=np.array([max(1,r['torsion']) for r in ir])
        assert set(norms)<={1,2,4}
        bound('dimension',v[:,index[e]]-dims)
        bound('character_gram',v@v.T.conj()/count-np.diag(norms))
        turns=(delta[np.ix_(mag,mag)]@k)%(D*K)
        assert not np.any(delta[np.ix_(mag,mag)]@Fm)
        W=np.zeros((n,n),complex)
        W[np.ix_(mag,mag)]=Z[np.ix_(mag,mag)]*np.exp(2j*np.pi*turns/(D*K))
        # W(g) acts by conjugation (semilinearly for antiunitary g).
        conj=M[M[np.ix_(mag,H)],inv[mag,None]]
        J=index[conj]
        assert J.min()>=0
        factor=W[conj,mag[:,None]]/W[np.ix_(mag,H)]
        for a in v:
            target=a[J]
            rhs=np.where(signs[mag,None]<0,a.conj(),a)*factor
            bound('inner',target-rhs)
        tests['conjugations']+=int(len(ir)*len(mag)*count)
        if len(anti):
            assert len(anti)==count
            sq=index[M[anti,anti]]
            assert sq.min()>=0
            # For restriction to the unitary subgroup: real, a complex
            # pair, and two quaternionic copies have sums 1, 0, -2.
            wigner=v[:,sq]@W[anti,anti]/count
            bound('wigner',wigner-np.array([{1:1,2:0,4:-2}[int(t)] for t in norms]))
            types.update({key:int(np.sum(norms==val)) for val,key in [(1,'real'),(2,'pair'),(4,'quaternionic')]})
        else:
            assert np.all(norms==1)
            types['unitary']+=int(len(ir))
        # Central projections in the twisted algebra of the unitary half.
        P=dims[:,None]*v.conj()/(norms[:,None]*count)
        bound('complete',P.sum(axis=0)-(H==e))
        prod=index[M[np.ix_(H,H)]].ravel()
        assert prod.min()>=0
        omega=W[np.ix_(H,H)]
        for p in P:
            q=(p[:,None]*p[None,:]*omega).ravel()
            c=np.bincount(prod,weights=q.real)+1j*np.bincount(prod,weights=q.imag)
            bound('projector',c-p)
        tests['projections']+=len(ir)
    return dict(order=n,k_tables=len(raw['k_labels']),types=types,tests=tests,max_errors=err)
