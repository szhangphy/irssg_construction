"""Read only existing VASP wavefunctions. Preserve all NELECT flags."""
from pathlib import Path
import numpy as np
from scipy.linalg.blas import zgemm
from scipy.linalg import cholesky,solve_triangular

HSQ=13.605826*0.529177249**2
def need(ok,reason):
    if not ok:raise ValueError(reason)

def headers(path):
    path=Path(path)
    with path.open("rb") as fp:
        record,ns,tag=map(int,np.fromfile(fp,'<f8',3))
        need(tag in (45200,45210) and ns in (1,2) and record>=96,'WAVECAR format')
        fp.seek(record)
        nk,nb,cut,*a=np.fromfile(fp,'<f8',12)
        nb,nk=int(nb),int(nk)
        need(nb>0 and nk>0 and (4+nb*3)*8<=record and cut>0,'bad wave header')
        for i in range(nk):
            bands=[];offsets=[]
            for c in range(ns):
                off=record*(2+(c*nk+i)*(nb+1))
                fp.seek(off)
                ng,*p=np.fromfile(fp,'<f8',4)
                if c:need(np.allclose(k,p,atol=1e-8,rtol=0) and ng==size,'spin basis mismatch')
                k=np.array(p);size=int(ng)
                bands.append(np.fromfile(fp,'<f8',nb*3)[::3])
                offsets.append(off+record)
            yield dict(i=i+1,k=k,path=path,nb=nb,nk=nk,cut=cut,lat=np.array(a).reshape(3,3),
                       ns=ns,ng=size,step=record,offsets=offsets,energy=np.array(bands),
                       dtype=np.dtype('<c8' if tag==45200 else '<c16'))

def order(h):
    e=h['energy']
    need(np.isfinite(e).all() and e.shape==(h['ns'],h['nb']),'invalid energies')
    ix=np.argsort(e.ravel(),kind='stable')
    return ix,e.ravel()[ix]

def basis(h):
    k=h['k'];a=h['lat'];rad=h['cut']/HSQ
    lim=np.ceil(np.linalg.norm(a,axis=1)*np.sqrt(rad)/(2*np.pi)+abs(k)).astype(int)
    grid=np.mgrid[-lim[2]:lim[2]+1,-lim[1]:lim[1]+1,-lim[0]:lim[0]+1]
    g=np.roll(grid,tuple(-lim[::-1]),axis=(1,2,3))[::-1].reshape(3,-1).T
    q=(g+k)@(2*np.pi*np.linalg.inv(a).T)
    g=g[np.sum(q*q,axis=1)<rad]
    need(2*len(g)==h['ng']*h['ns'],'plane wave cutoff or spin representation mismatch')
    return g

def read(h,g,indices):
    ng=h['ng'];dt=h['dtype'];nb=h['nb']
    need(ng*dt.itemsize<=h['step'],'record too small')
    v=np.zeros((2*len(g),len(indices)),complex,order='F')
    for c,offset in enumerate(h['offsets']):
        raw=np.memmap(h['path'],dtype=dt,mode='r',offset=offset,shape=(nb,h['step']//dt.itemsize))
        cols=np.where(indices//nb==c)[0]
        for lo in range(0,len(cols),32):
            u=cols[lo:lo+32]
            v[c*ng:(c+1)*ng,u]=raw[indices[u]%nb,:ng].T
    return v

def orth(v):
    R=cholesky(zgemm(1.,v,v,trans_a=2),lower=False)
    inv=solve_triangular(R,np.eye(len(R)))
    need(np.linalg.norm(R,1)*np.linalg.norm(inv,1)*np.sqrt(np.finfo(float).eps)<1.e-4,'unstable basis')
    return zgemm(1.,v,inv)

def little(ops,k):
    result=[]
    for i,(s,r,t,u) in enumerate(zip(ops["time_reversal"],ops["rotations"],ops["translations"],ops["su2"]),1):
        need(s in (-1,1),'invalid operation')
        inv=s*np.linalg.inv(r)
        delta=k@inv-k
        if np.max(abs(delta-np.rint(delta)))>1e-4:continue
        if s==-1:u=u@np.array([[0,-1],[1,0]])
        need(np.max(abs(u.conj().T@u-np.eye(2)))<1e-6,'spin operation not unitary')
        result.append((i,int(s),inv,np.asarray(t),u))
    need(result,'empty little group')
    return result

def action(g,k,group,Q):
    # The spin matrices include i sigma_y (up to a phase) for antiunitary operations.
    n=len(g);m=Q.shape[1]
    bound=2*np.max(abs(g),axis=0)+1
    strides=np.array([1,bound[0],bound[0]*bound[1]])
    codes=g@strides
    order=np.argsort(codes);ss=codes[order]
    T=np.empty_like(Q)
    cache={}
    for i,s,inv,t,u in group:
        if s==1 and np.max(abs(inv-np.eye(3)))<1e-9 and np.max(abs(t))<1e-10 and np.max(abs(u-u[0,0]*np.eye(2)))<1e-10:
            yield i,s,u[0,0]*np.eye(m,dtype=complex)
            continue
        key=inv.tobytes()
        if key not in cache:
            rot=(g+k)@inv
            pts=np.rint(rot-k).astype(int)
            need(np.max(abs(pts-rot+k))<1e-6,'rotation not on G grid')
            perm=order[np.searchsorted(ss,pts@strides)]
            need(np.array_equal(g[perm],pts) and np.unique(perm).size==n,'nonbijective G action')
            cache[key]=(perm,rot)
        perm,rot=cache[key]
        phase=np.exp(-2j*np.pi*(rot@t))[:,None]
        for l in range(0,m,24):
            sl=slice(l,l+24)
            X=Q[:,sl].reshape(2,n,-1)
            if s<0:X=X.conj()
            for c in range(2):T[c*n+perm,sl]=(u[c,0]*X[0]+u[c,1]*X[1])*phase
        yield i,s,zgemm(1.,Q,T,trans_a=2)

def loss(M):
    w=np.abs(M)**2
    a=np.cumsum(1.-np.tril(w).sum(axis=1)-np.triu(w,1).sum(axis=0))
    need(np.isfinite(a).all() and a.min()>-1e-6,'nonisometric action')
    return np.maximum(a,0.)

def projections(h,group,ranks,only=None):
    st=h['path'].stat()
    g=basis(h)
    ix,levels=order(h)
    ix=ix[:ranks] if only is None else ix[only]
    Q=orth(read(h,g,ix))
    u=np.zeros(len(ix));a=np.zeros_like(u);chars=[];indices=[]
    for i,s,M in action(g,h['k'],group,Q):
        if s==1:
            indices.append(i);chars.append(np.cumsum(np.diag(M)))
            u=np.maximum(u,loss(M))
        else:a=np.maximum(a,loss(M))
    aft=h['path'].stat()
    need((st.st_ino,st.st_size,st.st_mtime_ns)==(aft.st_ino,aft.st_size,aft.st_mtime_ns),'WAVECAR changed')
    return indices,np.column_stack(chars),u,a
