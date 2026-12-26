"""Match affine groups by solving congruences and comparing every operation."""
from itertools import combinations, product
from functools import lru_cache
from collections import Counter, defaultdict
import numpy as np
from .SG_utils import identify_SG_lattice
from .spatial import OP, findAllOp


eps=OP
ident=np.eye(3)
def nearint(x):return np.max(np.abs(x-np.rint(x)),initial=0.)<eps
def key(r):return tuple(np.rint(r).astype(int).ravel())
def lifts(mat,y):
 # Torus linear system, eliminate continuous kernel by pivot columns.
 if not nearint(mat):return []
 k=np.rint(mat).astype(int)
 zeros=~np.any(k,axis=1)
 if not nearint(y[zeros]):return []
 piv=[];rank=0
 for j in np.argsort(np.sum(abs(k),axis=1)):
  if zeros[j]:continue
  if np.linalg.matrix_rank(k[piv+[j]])>rank:
   piv.append(j);rank+=1
   if rank==3:break
 if not rank:return [np.zeros(3)]
 col=min((c for c in combinations(range(3),rank) if abs(np.linalg.det(k[piv][:,c]))>.5),key=lambda c:abs(np.linalg.det(k[piv][:,c])))
 u=k[piv][:,col]
 d=abs(round(np.linalg.det(u)))
 iv=np.linalg.inv(u)
 adj=np.rint(d*iv).astype(int)
 queue=[np.zeros(rank,dtype=int)];seen={tuple(queue[0])}
 for q in queue:
  for g in adj.T:
   w=(q+g)%d
   if tuple(w) not in seen:queue.append(w);seen.add(tuple(w))
 assert len(queue)==d
 z=np.zeros((len(queue),3));z[:,col]=(np.array(queue)/d+iv@y[piv])%1
 diff=z@k.T-y
 return z[np.max(abs(diff-np.rint(diff)),axis=1)<eps]
def allowed(a,q,A,P,B):
 ai=np.linalg.inv(A);bi=np.linalg.inv(B);pi=np.linalg.inv(P)
 T=bi@A
 if not nearint(T) or not np.isclose(abs(np.linalg.det(T))*len(a['HRotC']),len(q['HRotC']),rtol=0,atol=eps):return []
 if any(not nearint(bi@A@t) for r,t in zip(q['HRotC'],q['HTauC']) if np.max(abs(r-ident))<eps):return []
 mat=[];rhs=[]
 for pref,ref,M in [('H','H',bi),('Q','',pi)]:
  lookup={key(r):t for r,t in zip(q[ref+'RotC'],q[ref+'TauC'])}
  for r,t in zip(a[pref+'RotC'],a[pref+'TauC']):
   rot=ai@r@A
   if not nearint(rot) or key(rot) not in lookup:return []
   mat.extend(M@(r-ident)@B)
   rhs.extend(M@(A@lookup[key(rot)]-t))
 return [B@u for u in lifts(np.array(mat),np.array(rhs))]
def independent(a,q,A,s,B,dim):
 # Reverse check all operations, including full lattice index and point group.
 bi=np.linalg.inv(B);ai=np.linalg.inv(A)
 m=abs(round(np.linalg.det(bi@A)))
 if len(q['RotC'])!=m*len(a['QRotC'])*len(a['HRotC']):return False
 tgts=defaultdict(list)
 for u,(r,t) in enumerate(zip(a['QRotC'],a['QTauC'])):
  for h,k in zip(a['HRotC'],a['HTauC']):
   tgts[key(r@h)].append((r@k+t,u))
 labels=[];freq=Counter()
 for r,t in zip(q['RotC'],q['TauC']):
  R=A@r@ai
  if not nearint(R):return False
  found=[u for term,u in tgts[key(R)] if nearint(bi@(A@t+(ident-R)@s-term))]
  if len(found)!=1:return False
  freq[key(R),found[0]]+=1;labels.append(found[0])
 if len(freq)!=len(a['QRotC'])*len(a['HRotC']) or any(z!=m for z in freq.values()):return False
 def ch(rots):return np.linalg.det(rots) if dim==1 else np.trace(rots,axis1=-2,axis2=-1)
 for j,us in enumerate(a['URot']):
  if np.max(abs(ch(q['spin'])-ch(np.asarray(us)[labels])))<eps:
   return {'variant':j,'labels':labels,'index':m}
 return False

@lru_cache(None)
def elementary():
    # Orientation-preserving changes of primitive basis. Order by complexity.
    W=np.array(list(product((-1,0,1),repeat=9))).reshape(-1,3,3)
    W=W[np.rint(np.linalg.det(W))==1]
    return W[np.argsort(np.sum(abs(W-ident),axis=(1,2)),kind='stable')]

@lru_cache(128)
def normalizer(point):
    rotations=np.array(point).reshape(-1,3,3)
    W=elementary()
    inv=np.rint(np.linalg.inv(W)).astype(int)
    for R in rotations:
        test=W@R@inv
        ok=np.zeros(len(test),bool)
        for Z in rotations:
            ok|=np.all(test==Z,axis=(1,2))
        W,inv=W[ok],inv[ok]
    return W

def orientations(q,P):
    T=q['transformation_matrix']
    yield T
    Pi=np.linalg.inv(P)
    X=Pi@T
    pg=tuple(sorted({key(X@r@np.linalg.inv(X)) for r in q['RotC']}))
    generators=normalizer(pg)
    for W in generators:
        if np.any(W!=ident):
            yield P@W@X
    # Compose point normalizers on a finite quotient. The centring and
    # screw components are sampled only modulo the H translation lattice.
    # Common origin is irrelevant: the torus solve already covers it.
    from fractions import Fraction
    from tqc._compat import lcm
    denom=1
    for R,t in zip(q['RotC'],q['TauC']):
        y=T@t+(ident-T@R@np.linalg.inv(T))@q['original_shift']
        for v in (Pi@y-np.rint(Pi@y)):
            f=Fraction(float(v)).limit_denominator(48)
            if abs(float(f)-v)>eps:
                raise ValueError('Non-rational standardized translation')
            denom=lcm(denom,f.denominator)
    modulus=denom*int(q['Ik'])
    # Include the induced automorphism of the point group: congruent
    # matrices need not give the same point-group action.
    R=np.asarray(pg).reshape(-1,3,3)
    def state(W):
        V=np.rint(np.linalg.inv(W)).astype(int)
        return ((W%modulus).tobytes(),(W@R@V).tobytes())
    seen={}
    for W in generators:
        seen.setdefault(state(W),W)
    queue=list(seen.values())
    steps=queue.copy()
    for W in queue:
        for Z in steps:
            Y=W@Z
            signature=state(Y)
            if signature not in seen:
                seen[signature]=Y
                queue.append(Y)
                yield P@Y@X

def signature(rots,d):
    if d==1:
        return sorted(np.linalg.det(rots))
    return sorted(np.trace(rots,axis1=-2,axis2=-1))

def index_database(db):
    groups=defaultdict(list)
    for a in db:
        groups[int(a['dim']),str(a['search']),int(a['Hid'])].append(a)
    return groups

def identify(q,db):
    dim=q['dimension']
    search='.'.join(str(q[k]) for k in ('Gnum','Ik','It'))
    k=(dim,search,q['Hnum'])
    candidates=db.get(k,[]) if isinstance(db,dict) else [a for a in db if (a['dim'],a['search'],a['Hid'])==k]
    measured=np.array(signature(q['spin'],dim))
    def possible(a):
        factor,rem=divmod(len(measured),len(a['QRotC']))
        return not rem and any(np.max(abs(measured-np.repeat(signature(o,dim),factor)))<eps for o in a['URot'])
    P=identify_SG_lattice(q['Gnum'])[1]
    choices=[(a,P@a['superCell']) for a in candidates if possible(a)]
    if not choices:
        raise ValueError('No catalogue candidate for '+str(k)+' with matching spin character spectrum')
    for A in orientations(q,P):
        witnesses={}
        for a,B in choices:
            for s in allowed(a,q,A,P,B):
                proof=independent(a,q,A,s,B,dim)
                if proof:
                    witnesses[a['ssgNum']]=dict(proof,A=A.tolist(),shift=s.tolist(),candidates=len(choices))
                    break
        if len(witnesses)>1:
            raise ValueError('Ambiguous equivalence '+str(sorted(witnesses)))
        if witnesses:
            return next(iter(witnesses.items()))
    raise ValueError('No verified affine map for '+str(k)+' candidates='+str(len(choices)))

def search4ssg(cell,ssg_list,tol=1e-4,tolm=1e-4):
    return identify(findAllOp(cell,tol,tolm),ssg_list)[0]
