"""Nested wavefunction subspaces at one k. All indices below are state counts."""
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.blas import zgemm
from tqc.irssg_data import read_irssg_data_operations
from irssg.dual_trace import wavepoint

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def wave_data(directory, block, eig, ranks):
    i = block["knum"]
    path = directory / "WAVECAR"
    ik = i
    if not path.is_file():
        from irssg.tqc_band_reps import _parse_fort180
        part = directory / ("point_" + str(i))
        path = part / "WAVECAR"
        native, = _parse_fort180(part / "fort.180")
        ik = native["knum"]
        require(native["operation_indices"] == block["operation_indices"] and
                native["coordinate"] == block["coordinate"], "Unbound wavefunction batch")
    stat = path.stat()
    up = eig.eigenvalues["up"][i-1,:,0]
    if not eig.eigenvalues["down"].size:
        V, g, k = wavepoint(path, block, ranks, up, ik)
    else:
        # Two scalar WAVECAR spin records form one jointly ordered spinor basis.
        with path.open("rb") as f:
            size, ns, tag = map(int, np.fromfile(f,"<f8",3))
            f.seek(size)
            nk, nb, encut, *lat = np.fromfile(f,"<f8",12)
            nk, nb = int(nk), int(nb)
            require(ns==2 and tag in (45200,45210) and nb==eig.nbands and
                    1 <= ik <= nk and ranks <= 2*nb, "Incompatible two-channel WAVECAR")
            dtype = np.dtype("<c8" if tag == 45200 else "<c16")
            levels = np.concatenate((up,eig.eigenvalues["down"][i-1,:,0]))
            order = np.argsort(levels,kind="stable")[:ranks]
            for s in range(2):
                off = size*(2+(s*nk+ik-1)*(nb+1))
                f.seek(off)
                ng,*coord = np.fromfile(f,"<f8",4)
                ng = int(ng)
                np.testing.assert_allclose(coord,block["coordinate"],atol=5.1e-7,rtol=0)
                vals = np.fromfile(f,"<f8",3*nb)[::3]
                np.testing.assert_allclose(vals,levels[s*nb:(s+1)*nb],atol=1.e-4,rtol=0)
                if s==0:
                    k=np.array(coord)
                    a=np.array(lat).reshape(3,3)
                    radius=(encut*0.262465831)**0.5
                    m=np.ceil(np.linalg.norm(a,axis=1)*radius/(2*np.pi)+abs(k)).astype(int)
                    grid=np.mgrid[-m[2]:m[2]+1,-m[1]:m[1]+1,-m[0]:m[0]+1]
                    g=np.roll(grid,tuple(-m[::-1]),axis=(1,2,3))[::-1].reshape(3,-1).T
                    q=(g+k)@(2*np.pi*np.linalg.inv(a).T)
                    g=g[np.sum(q*q,axis=1)<radius**2]
                    V=np.zeros((2*ng,ranks),complex,order="F")
                require(len(g)==ng and ng*dtype.itemsize<=size,"Inconsistent scalar plane-wave basis")
                raw=np.memmap(path,dtype=dtype,mode="r",offset=off+size,shape=(nb,size//dtype.itemsize))
                use=np.where(order//nb==s)[0]
                V[s*ng:(s+1)*ng,use]=raw[order[use]%nb,:ng].T
    after = path.stat()
    require((stat.st_ino,stat.st_size,stat.st_mtime_ns)==
            (after.st_ino,after.st_size,after.st_mtime_ns),"WAVECAR changed while reading")
    return V,g,k,dict(path=str(path.resolve()),bytes=stat.st_size,mtime=stat.st_mtime_ns,index=ik)

def orthonormalize(V):
    # Q = V R^-1 with R upper triangular: span of every prefix is preserved.
    R=cholesky(zgemm(1.,V,V,trans_a=2),lower=False)
    inv=solve_triangular(R,np.eye(len(R)))
    require(np.linalg.norm(R,1)*np.linalg.norm(inv,1)*np.sqrt(np.finfo(float).eps)<1.e-4,
            "Unstable wavefunction basis")
    return zgemm(1.,V,inv)

def losses(M):
    # n - ||Q_n^dagger g Q_n||_F^2, also valid for antiunitary g.
    weights=np.abs(M)**2
    edge=np.tril(weights).sum(axis=1)+np.triu(weights,1).sum(axis=0)
    v=np.cumsum(1.-edge)
    require(np.isfinite(v).all() and v.min()>-1.e-6, "Non-isometric symmetry action")
    return np.maximum(v,0.)

def profile(directory, opfile, block, eig, ranks):
    V,g,k,binding=wave_data(directory,block,eig,ranks)
    Q=orthonormalize(V)
    del V
    ops=read_irssg_data_operations(opfile)
    lookup={tuple(m):i for i,m in enumerate(g)}
    traces={}
    loss={1:[], -1:[]}
    for j,sign in enumerate(ops["time_reversal"]):
        require(sign in (-1,1),"Invalid operation sign")
        inv=sign*np.linalg.inv(ops["rotations"][j])
        delta=k@inv-k
        if np.max(abs(delta-np.rint(delta)))>1.e-4:
            continue
        rotated=(g+k)@inv
        pts=np.rint(rotated-k).astype(int)
        np.testing.assert_allclose(pts,rotated-k,atol=1.e-7,rtol=0)
        perm=np.array([lookup[tuple(m)] for m in pts])
        require(len(set(perm))==len(g),"Non-bijective plane-wave transformation")
        phase=np.exp(-2j*np.pi*(rotated@ops["translations"][j]))
        spin=ops["su2"][j]
        if sign==-1:
            spin=spin@np.array([[0,-1],[1,0]])
        np.testing.assert_allclose(spin.conj().T@spin,np.eye(2),atol=1.e-7,rtol=0)
        T=np.empty_like(Q)
        for lo in range(0,ranks,32):
            sl=slice(lo,lo+32)
            X=Q[:,sl].reshape(2,len(g),-1)
            if sign==-1:
                X=X.conj()
            for s in range(2):
                T[s*len(g)+perm,sl]=(spin[s,0]*X[0]+spin[s,1]*X[1])*phase[:,None]
        M=zgemm(1.,Q,T,trans_a=2)
        if sign==1:
            traces[j+1]=np.cumsum(np.diag(M))
        loss[sign].append((j+1,losses(M)))
        del T
    require(set(traces)==set(block["operation_indices"]) and traces,"Unitary little group mismatch")
    chars=np.column_stack([traces[t] for t in block["operation_indices"]])
    def reduced(sign):
        return np.max([v for _,v in loss[sign]],axis=0) if loss[sign] else np.zeros(ranks)
    binding.update(unitary=[j for j,_ in loss[1]],antiunitary=[j for j,_ in loss[-1]])
    return chars,reduced(1),reduced(-1),binding
