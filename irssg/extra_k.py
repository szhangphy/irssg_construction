"""Independent additional-k witness search; no group-specific tables."""
from irssg.wave_flags import *
import hashlib,json,os,sys,traceback
TOL=0.01
def product(a,b):
    # Apply b first. Antiunitarity conjugates the right-hand scalar and spin action.
    _,s,D,t,U=a
    _,v,E,p,V=b
    return (0,s*v,E@D,t+s*np.linalg.solve(D,p),U@(V if s==1 else V.conj()))

def equal(a,b,k):
    if a[1]!=b[1] or np.max(abs(a[2]-b[2]))>1.e-4:return False
    delta=a[3]-b[3]
    return (np.max(abs(delta-np.rint(delta)))<1.e-7 and
            np.max(abs(a[4]*np.exp(-2j*np.pi*(k@delta))-b[4]))<1.e-4)

def one_dimensional(group,k):
    # Commuting unitaries have common eigenlines. A^2=+1 and A U A^-1=U^-1
    # let each joint eigenspace be split into A-real lines.
    H=[a for a in group if a[1]==1]
    if not all(equal(product(u,v),product(v,u),k) for j,u in enumerate(H) for v in H[:j]):return False
    A=next((a for a in group if a[1]<0),None)
    if A is None:return True
    identity=(0,1,np.eye(3),np.zeros(3),np.eye(2))
    return equal(product(A,A),identity,k) and all(equal(product(product(u,A),u),A,k) for u in H)

def block_proof(h,group,g,ix,lo,hi):
    Q=orth(read(h,g,ix[lo:hi]))
    mats=list(action(g,h['k'],group,Q))
    m=hi-lo
    leak=max(float(m-np.linalg.norm(M,'fro')**2) for i,s,M in mats)
    if leak>TOL:return None
    # The real trace of conjugation on Hermitian matrices is |tr U|^2
    # for U and tr(A conjugate(A)) for AK. Its group average counts
    # invariant Hermitian parameters. Only scalars -> irreducible.
    dim=float(sum(abs(np.trace(M))**2 if s==1 else np.trace(M@M.conj()).real for i,s,M in mats)/len(mats))
    return dict(low=lo,high=hi,pair_loss=leak,hermitian_dimension=dim,
                chars=[[i,*[float(x) for x in (np.trace(M).real,np.trace(M).imag)]] for i,s,M in mats if s==1],
                anti_exchange=max((float(abs(M[0,1])) for i,s,M in mats if s<0 and m==2),default=None))

def interior(h,n,group):
    ix,e=order(h)
    need(0<n<len(e),'no boundary states')
    g=basis(h)
    def sep(j):return j==0 or j==len(e) or e[j]!=e[j-1]
    # Screen at increasing ranks, never with an energy tolerance. A closed ray
    # at a distinct boundary cannot by itself be one part of an irreducible pair.
    if sep(n) and sep(n-1):
        a=block_proof(h,group,g,ix,n-1,n)
        if a:return dict(decision='invariant_ray',loss=a['pair_loss'])
    # For an isolated irrep a width exceeding the order of the group is
    # unnecessary. A probe that cannot close is explicitly marked incomplete.
    radius=min(len(group),len(e))
    size=2
    while True:
        l=max(0,n-size);r=min(len(e),n+size)
        y=ix[l:r]
        Q=orth(read(h,g,y))
        matrices=list(action(g,h['k'],group,Q))
        w=np.stack([np.abs(M)**2 for i,s,M in matrices])
        del Q,matrices
        sums=np.pad(w.cumsum(axis=1).cumsum(axis=2),((0,0),(1,0),(1,0)))
        def closed(i,j):
            a=i-l;b=j-l
            q=sums[:,b,b]+sums[:,a,a]-sums[:,a,b]-sums[:,b,a]
            return (j-i-q).max()<=TOL
        if sep(n) and any(sep(i) and closed(i,n) for i in range(n-1,l-1,-1)):
            return dict(decision='intact_near_cut')
        candidates=[(j-i,i,j) for i in range(l,n) if sep(i)
                    for j in range(n+1,r+1) if sep(j) and closed(i,j)]
        for _,i,j in sorted(candidates):
            z=block_proof(h,group,g,ix,i,j)
            if not z:continue
            if abs(z['hermitian_dimension']-1)>TOL:
                return dict(decision='composite_or_unresolved',**z)
            # A local witness alone is insufficient. Recheck the three full prefixes.
            ids,C,u,a=projections(h,group,j)
            lossmax=np.maximum(u,a)
            loss3=[float(lossmax[t-1]) if t else 0. for t in (i,n,j)]
            residual=max(abs(C[j-1]-(C[i-1] if i else 0)-np.array([complex(x,y) for t,x,y in z['chars']])))
            ok=loss3[0]<=TOL and loss3[1]>TOL and loss3[2]<=TOL and residual<=TOL
            return dict(decision='obstructed' if ok else 'prefix_unresolved',**z,loss3=loss3,
                        residual=float(residual),gap_meV=float(1000*(e[n]-e[n-1])),required=n-i)
        if size>=radius or (l==0 and r==len(e)):break
        size=min(radius,size*2)
    return dict(decision='no_isolated_shell')

def outside(q,p,ops,n,settings):
    need(settings(q)==settings(p),'SCF and TQC mode/filling')
    known=np.array([list(map(float,z.split()[:3])) for z in (q/'EIGENVAL').read_text().splitlines()[6:] if len(z.split())==4])
    stats={};records=[]
    path=p/'WAVECAR'
    if not path.is_file():return dict(source=str(p),missing=True)
    first=path.stat()
    for h in headers(path):
        k=h['k']
        if known.size and np.max(abs(known-k-np.rint(known-k)),axis=1).min()<1e-6:decision='duplicate_k'
        else:
            group=little(ops,k)
            if one_dimensional(group,k):decision='only_1D'
            else:
                try:res=interior(h,n,group)
                except Exception as ex:res=dict(decision='error',reason=str(ex))
                decision=res['decision']
                if decision not in ('intact_near_cut','invariant_ray'):
                    records.append(dict(index=h['i'],k=k.tolist(),**res))
        stats[decision]=stats.get(decision,0)+1
    need(sum(stats.values())==h['nk'] and path.stat().st_mtime_ns==first.st_mtime_ns,'incomplete grid')
    return dict(source=str(p),stats=stats,n=n,issues=records,lat=h['lat'].tolist(),
                opcount=len(ops['rotations']),size=first.st_size,mtime=first.st_mtime_ns)
