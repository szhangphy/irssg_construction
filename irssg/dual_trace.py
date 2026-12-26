"""Basis-independent trace on a complete spinor subspace.

For a full-rank plane-wave coefficient matrix V, W = V(V*V)^(-1)
is its dual. tr(W* U V) is invariant under V -> V C for any nonsingular C.
It is a character only for a symmetry-invariant subspace; the integer and
character residual checks remain mandatory. This is not PAW augmentation.
"""
from pathlib import Path
import numpy as np
from scipy.linalg.blas import zgemm
from scipy.linalg import cho_factor, cho_solve
from tqc.irssg_data import read_irssg_data_operations

def wavepoint(path,block,cut,expected,source_index):
    with path.open('rb') as fp:
        size,ns,typ=map(int,np.fromfile(fp,'<f8',3))
        if not (ns==1 and typ in (45200,45210)): raise ValueError("Incompatible spinor WAVECAR format, cutoff or basis")
        fp.seek(size)
        nk,nb,emax,*a=np.fromfile(fp,'<f8',12)
        a=np.array(a).reshape(3,3)
        nb=int(nb)
        num=source_index
        if not (num<=nk and cut<=nb): raise ValueError("Incompatible spinor WAVECAR format, cutoff or basis")
        offset=(2+(num-1)*(nb+1))*size
        fp.seek(offset)
        npw,*k=np.fromfile(fp,'<f8',4)
        npw=int(npw)
        levels=np.fromfile(fp,'<f8',3*cut)[::3]
        np.testing.assert_allclose(levels,expected[:cut],atol=1.e-4,rtol=0)
        np.testing.assert_allclose(k,block['coordinate'],atol=5.1e-7,rtol=0)
        k=np.array(k)
        # Dual-vector Cauchy bound on each index. VASP order has Gx fastest.
        radius=(emax*0.262465831)**0.5
        m=np.ceil(np.linalg.norm(a,axis=1)*radius/(2*np.pi)+abs(k)).astype(int)
        a3=np.mgrid[-m[2]:m[2]+1,-m[1]:m[1]+1,-m[0]:m[0]+1]
        g=(np.roll(a3,tuple(-m[::-1]),axis=(1,2,3))[::-1].reshape(3,-1).T)
        q=np.einsum('ij,jk->ik',g+k,2*np.pi*np.linalg.inv(a).T)
        g=g[np.sum(q*q,axis=1)<radius**2]
        if not (2*len(g)==npw): raise ValueError("Incompatible spinor WAVECAR format, cutoff or basis")
        dt=np.dtype('<c8' if typ==45200 else '<c16')
        if not (size>=npw*dt.itemsize): raise ValueError("Incompatible spinor WAVECAR format, cutoff or basis")
        raw=np.memmap(path,dtype=dt,mode='r',offset=offset+size,shape=(cut,size//dt.itemsize))
        return np.array(raw[:,:npw].T,dtype='complex128',order='F'),g,k

def dual_basis(V):
    G = zgemm(1.,V,V,trans_a=2)
    factor=cho_factor(G,lower=True)
    inv=cho_solve(factor,np.eye(G.shape[0]))
    if np.linalg.norm(G,1)*np.linalg.norm(inv,1)*np.finfo(float).eps >= 1.e-8:
        raise ValueError("Ill-conditioned occupied Gram matrix")
    return zgemm(1.,V,inv),np.diag(G).real

def characters(V,g,k,ops,indices):
    W,norm=dual_basis(V)
    size=len(g)
    lookup={tuple(m):i for i,m in enumerate(g)}
    W=W.conjugate()
    # Keep the band index contiguous for the contracted trace.
    W=np.ascontiguousarray(W.reshape(2,size,-1))
    V=np.ascontiguousarray(V.reshape(2,size,-1))
    for index in indices:
        j=index-1
        if j<0 or ops['time_reversal'][j]!=1:
            raise ValueError("An antiunitary map has no ordinary character")
        rotated=np.einsum('ij,jk->ik',g+k,np.linalg.inv(ops['rotations'][j]))
        pts=np.rint(rotated-k).astype(int)
        np.testing.assert_allclose(pts,rotated-k,atol=1.e-7,rtol=0)
        perm=np.array([lookup[tuple(m)] for m in pts])
        if len(np.unique(perm))!=size:
            raise ValueError("Plane-wave image is not bijective")
        phase=np.exp(-2j*np.pi*np.einsum('ij,j->i',rotated,ops['translations'][j]))
        spin=ops['su2'][j]
        np.testing.assert_allclose(spin.conj().T@spin,np.eye(2),atol=1.e-7,rtol=0)
        value=0j
        diagonal=np.zeros(len(norm),dtype=complex)
        for s in range(2):
            for lo in range(0,size,512):
                sl=slice(lo,lo+512)
                right=spin[s,0]*V[0,sl]+spin[s,1]*V[1,sl]
                right*=phase[sl,None]
                value+=np.einsum('ij,ij->',W[s,perm[sl]],right)
                diagonal+=np.einsum('ij,ij->j',V[s,perm[sl]].conj(),right)
        yield value,np.sum(diagonal/norm)

def projector_trace(directory,opfile,block,eigenval,cut,measured):
    i=block['knum']
    path=directory/'WAVECAR'
    index=i
    if not path.exists():
        part=directory/('point_'+str(i))
        path=part/'WAVECAR'
        if not path.is_file():
            raise ValueError('No corresponding WAVECAR for occupied projection')
        from irssg.tqc_band_reps import _parse_fort180
        native,=_parse_fort180(part/'fort.180')
        index=native['knum']
        if native['operation_indices']!=block['operation_indices'] or native['coordinate']!=block['coordinate']:
            raise ValueError('Unbound wavefunction batch')
    before=path.stat()
    energies=eigenval.eigenvalues['up'][i-1,:,0]
    V,g,k=wavepoint(path,block,cut,energies,index)
    ops=read_irssg_data_operations(opfile)
    projected,raw=zip(*characters(V,g,k,ops,block['operation_indices']))
    native_error=float(np.max(abs(np.asarray(raw)-measured)))
    if not np.isfinite(projected).all() or not np.isfinite(native_error) or native_error>1.e-6:
        raise ValueError('WAVECAR does not reproduce the input character trace: '+str(native_error))
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("WAVECAR changed during projection")
    return list(projected),dict(wave=str(path.resolve()),source_k=index,native_error=native_error,
                               size=before.st_size,mtime_ns=before.st_mtime_ns)
