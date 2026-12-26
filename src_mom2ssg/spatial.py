"""Magnetic symmetry determined by the action of site permutations on moments."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from .eqvpg2label import normalize_eqv_pg_label
import numpy as np
import spglib
from .msg import _get_field
from scipy.spatial import cKDTree

OP=1e-4
I=np.eye(3)

def require(condition,message):
    if not condition:
        raise ValueError(message)

def delta(x):
    return x-np.rint(x)

def largest(a):
    return np.max(np.linalg.norm(a,axis=-1),initial=0.)

def project(m,tolm):
    """Lowest principal span whose spin-only group fixes every moment."""
    m=np.asarray(m,float)
    require(tolm>0 and np.isfinite(m).all() and largest(m)>=tolm,'No ordered moments')
    _,_,v=np.linalg.svd(m,full_matrices=(len(m)<3))
    for d in (1,2):
        b=v[:d].T
        # The stabilizer contains the sign reversal of the whole complement.
        # Its displacement is twice the distance to the axis or plane.
        if 2*largest(m-(m@b)@b.T)<tolm:
            return b
    return v.T


def action_error(projected,perp,U,p):
    # For all possible spin-only factors the worst transverse error is
    # the sum of the two norms. The longitudinal error is orthogonal to it.
    in_span=np.linalg.norm(projected@U.T-projected[p],axis=1)
    return np.max(np.hypot(in_span,perp+perp[p]))


def check_cell(cell,tol,tolm):
    l,x,z,m=[np.asarray(a) for a in (cell[0],cell[1],cell[2],cell[-1])]
    require(tol>0 and tolm>0,'Nonpositive tolerance')
    require(len(z)>0 and x.shape==m.shape==(len(z),3) and l.shape==(3,3),'Invalid input shape')
    require(all(np.isfinite(a).all() for a in (l,x,z,m)),'Nonfinite input')
    return l,x,z,m

def permutations(l,x,z,tol):
    x=np.remainder(x,1.)
    x[x>=1]=0.
    tree=cKDTree(x,boxsize=1.)
    radius=tol*np.linalg.norm(np.linalg.inv(l),ord=2)
    require(radius<.5,'Invalid fractional search radius')
    for i,j in tree.query_pairs(radius):
        require(np.linalg.norm(delta(x[i]-x[j])@l)>=tol,'Coincident atomic positions')
    def action(r,t):
        y=x@r.T+t
        dist,p=tree.query(y,k=2)
        require(not np.any(dist[:,0]>radius),'No mapped atom')
        p=p[:,0].copy()
        for i in np.flatnonzero(dist[:,1]<=radius):
            candidates=tree.query_ball_point(y[i],radius)
            hits=[j for j in candidates if z[j]==z[i] and np.linalg.norm(delta(y[i]-x[j])@l)<tol]
            require(len(hits)==1,'Nonunique periodic mapping')
            p[i]=hits[0]
        err=largest(delta(y-x[p])@l)
        require(err<tol and np.array_equal(z,z[p]) and len(np.unique(p))==len(x),'Not a same-species bijection')
        return p,err
    return action

def validate_ops(cell,ops,tol,tolm):
    l,x,z,m=check_cell(cell,tol,tolm)
    r,t,u=(np.asarray(ops[k]) for k in ('RotC','TauC','spin'))
    n=len(r)
    require(n>0 and r.shape==u.shape==(n,3,3) and t.shape==(n,3),'Operation shapes')
    require(np.max(abs(r-np.rint(r)))<OP and np.max(abs(abs(np.linalg.det(r))-1))<OP,'Noncrystallographic rotation')
    require(np.max(abs(u@u.transpose(0,2,1)-I))<OP,'Nonorthogonal spin action')
    r=np.rint(r).astype(np.int64)
    cart=l.T@r@np.linalg.inv(l.T)
    a,_,b=np.linalg.svd(cart)
    metric=largest(((cart-a@b)@l.T).transpose(0,2,1))
    require(metric<tol,'Lattice isometry residual %.9g A'%metric)
    action=permutations(l,x,z,tol)
    perms,errs=zip(*(action(R,v) for R,v in zip(r,t)))
    p=np.array(perms)
    spinerr=max(largest(m@U.T-m[P]) for U,P in zip(u,p))
    require(spinerr<tolm,'Moment residual %.9g'%spinerr)
    # A spatial operation is fixed by its rotation and the image of one site.
    keys={(R.tobytes(),int(P[0])):j for j,(R,P) in enumerate(zip(r,p))}
    require(len(keys)==n,'Duplicate spatial operation')
    ids=np.where((np.max(abs(r-I),axis=(1,2))<OP)&(np.max(abs(delta(t)),axis=1)<OP)&(np.max(abs(u-I),axis=(1,2))<OP))[0]
    require(len(ids)==1,'Missing identity')
    for R,v,U,P in zip(r,t,u,p):
        idx=np.array([keys.get((a.tobytes(),int(j)),-1) for a,j in zip(R@r,P[p[:,0]])])
        require(min(idx)>=0 and np.unique(idx).size==n and ids[0] in idx,'Missing product or inverse')
        require(np.array_equal(P[p],p[idx]),'Inconsistent permutation product')
        require(np.max(abs(delta(t@R.T+v-t[idx])))<OP,'Translation product')
        require(np.max(abs(U@u-u[idx]))<OP,'Spin product')
    return p,dict(n_ops=n,products=n*n,position_A=float(max(errs)),lattice_A=float(metric),moment=float(spinerr))

def fingerprint(ops):
    u=np.asarray(ops)
    return tuple(sorted(zip(np.rint(np.linalg.det(u)).astype(int),np.round(np.trace(u,axis1=1,axis2=2),6))))

@lru_cache(None)
def point_labels():
    table=np.load(Path(__file__).parent/'ssg_data/PG_dic_list.npy',allow_pickle=True)
    groups=defaultdict(set)
    for pg in table:
        groups[fingerprint(pg['ops'])].add(normalize_eqv_pg_label(str(pg['sch_label'])))
    return groups

def spin_group(spins,d):
    unique=[]
    for u in spins:
        if not any(np.max(abs(v-u))<OP for v in unique):
            unique.append(u)
    if d==1:
        require(len(unique) in (1,2),'Unexpected line action')
        return ('1' if len(unique)==1 else 'm'),len(unique)
    found=point_labels().get(fingerprint(unique),set())
    require(len(found)==1,'Unidentified spin point group '+str(found))
    return next(iter(found)),len(unique)

def spatial_type(l,r,t,tol):
    # Four independently labelled general orbits determine the affine group.
    seeds=np.array([[.1722,.6933,.9344],[.8399,.5677,.0655],[.1234,.4567,.0876],[.2468,.5721,.7834]])
    sites=(r@seeds.T+t[:,:,None]).transpose(0,2,1).reshape(-1,3)
    dataset=spglib.get_symmetry_dataset((l,sites,np.tile(np.arange(1,5),len(r))),symprec=tol)
    rotations = _get_field(dataset, 'rotations')
    require(rotations is not None and len(rotations)==len(r),'Spatial standardization failed')
    target=defaultdict(list)
    for R,v in zip(rotations, _get_field(dataset, 'translations')):
        target[tuple(R.flat)].append(v)
    for R,v in zip(r,t):
        require(sum(np.max(abs(delta(v-w)))<OP for w in target[tuple(R.flat)])==1,'Projection changed on standardization')
    return dataset

def spatial_actions(l,x,z,tol):
    """Enumerate the lattice point group and solve translations by permutations.

    Each valid permutation takes a fixed atom to a member of its species.
    The trial translation from one pair can err by one site residual, so
    the other pairs can be at most two residuals away (triangle inequality).
    Only the fitted translation on ALL sites is tested, at the original tol.
    """
    lattice=spglib.get_symmetry((l,[[0.,0.,0.]],[1]),symprec=tol)
    require(lattice is not None,'Cannot identify lattice point group')
    action=permutations(l,x,z,tol)
    types,counts=np.unique(z,return_counts=True)
    anchors=np.flatnonzero(z==types[np.argmin(counts)])
    wrapped=np.remainder(x,1.)
    wrapped[wrapped>=1.]=0.
    tree=cKDTree(wrapped,boxsize=1.)
    radius=2*tol*np.linalg.norm(np.linalg.inv(l),ord=2)
    require(not tree.query_pairs(2*radius),'Assignment cannot be certified for overlapping sites')
    L=l.T
    inv=np.linalg.inv(L)
    for r in lattice['rotations']:
        cart=L@r@inv
        a,_,b=np.linalg.svd(cart)
        if largest(((cart-a@b)@L).T)>=tol:
            continue
        y=x@r.T
        for j in anchors:
            seed=x[j]-y[anchors[0]]
            _,p=tree.query(y+seed,distance_upper_bound=radius)
            if (p==len(x)).any() or not np.array_equal(z,z[p]) or np.unique(p).size!=len(x):
                continue
            # The equal-weight centroid translation respects composition
            # of the permutations, independently of which site seeded it.
            err=delta(x[p]-y-seed)
            t=seed+np.mean(err,axis=0)
            t=t-np.floor(t)
            t[t>=1.]=0.
            if largest(delta(y+t-x[p])@l)>=tol:
                continue
            mapping,_=action(r,t)
            require(np.array_equal(mapping,p),'Inconsistent fitted assignment')
            yield r,t,p

def findAllOp(cell,tol=1e-4,tolm=1e-4):
    l,x,z,m=check_cell(cell,tol,tolm)
    B=project(m,tolm)
    d=B.shape[1]
    projected=m@B
    perp=np.linalg.norm(m-projected@B.T,axis=1) if d<3 else np.zeros(len(m))
    take=[]
    for r,t,p in spatial_actions(l,x,z,tol):
        # Orthogonal Procrustes on the whole span, not selected moment pairs.
        a,_,b=np.linalg.svd(projected[p].T@projected)
        U=a@b
        # Extend the measured action by the identity on the complement.
        # On a line the reversing representative is a mirror, not inversion.
        u=I+B@(U-np.eye(d))@B.T
        if action_error(projected,perp,U,p)<tolm and largest(m@u.T-m[p])<tolm:
            take.append((r,t,u))
    require(take,'Empty magnetic symmetry set')
    r,t,u=map(np.asarray,zip(*take))
    ops=dict(RotC=r,TauC=t,spin=u,dimension=d,position_tol=tol,moment_tol=tolm)
    _,check=validate_ops(cell,ops,tol,tolm)
    kernel=np.max(abs(u-I),axis=(1,2))<OP
    h,k=r[kernel],t[kernel]
    G=spatial_type(l,r,t,tol)
    H=G if len(h)==len(r) else spatial_type(l,h,k,tol)
    it,rem=divmod(len(np.unique(r,axis=0)),len(np.unique(h,axis=0)))
    require(rem==0 and it>0,'Invalid point index')
    ik,rem=divmod(len(r),len(h)*it)
    label,count=spin_group(u,d)
    require(rem==0 and ik*it==count,'Invalid kernel index')
    ops.update(HRotC=h,HTauC=k,Gnum=int(_get_field(G, 'number')),Hnum=int(_get_field(H, 'number')),It=it,Ik=ik,QLabel=label,
               transformation_matrix=_get_field(G, 'transformation_matrix'),
               original_shift=_get_field(G, 'origin_shift'),checks=check)
    return ops
