#!/usr/bin/env python3
"""Standard-setting identification preserving BOTH spin and spatial actions."""
from collections import Counter,defaultdict,deque
import json
from itertools import permutations,product
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def signature(ops):
    result=[]
    for op in ops:
        values=[]
        for key in ['U','R']:
            a=np.asarray(op[key],float)
            values.extend([np.trace(a),np.linalg.det(a),np.trace(a@a)])
        result.append(tuple(round(float(v),6) for v in values))
    return result


def fingerprint(ops):return tuple(sorted(Counter(signature(ops)).items()))


def multiplication(ops):
    arrays=np.asarray([[op['U'],op['R']] for op in ops],float)
    flat=arrays.reshape(len(ops),-1)
    out=[]
    for a in arrays:
        products=(a[None]@arrays).reshape(len(ops),-1)
        dist=np.max(np.abs(products[:,None,:]-flat[None,:,:]),axis=-1)
        if not np.all((dist<1e-6).sum(axis=1)==1):raise ValueError('Operations not a finite group')
        out.append(dist.argmin(axis=1).tolist())
    m=np.asarray(out,int)
    identities=np.flatnonzero(np.all(m==np.arange(len(ops)),axis=1))
    if len(identities)!=1:raise ValueError('No unique identity')
    return m,int(identities[0])


def isomorphism(source,target,source_mul=None,target_mul=None):
    """Backtrack generator images, propagate products, reject every conflict."""
    if fingerprint(source)!=fingerprint(target):return None
    ma,ea=multiplication(source) if source_mul is None else source_mul
    mb,eb=multiplication(target) if target_mul is None else target_mul
    ca,cb=signature(source),signature(target);n=len(source)
    choices=[[j for j in range(n) if ca[i]==cb[j]] for i in range(n)]
    def extend(mapping,a,b):
        mapping=dict(mapping);inverse={v:k for k,v in mapping.items()};queue=deque([(a,b)])
        while queue:
            i,j=queue.popleft()
            if i in mapping:
                if mapping[i]!=j:return None
                continue
            if j in inverse or ca[i]!=cb[j]:return None
            mapping[i]=j;inverse[j]=i
            for k,l in list(mapping.items()):
                queue.append((int(ma[i,k]),int(mb[j,l])))
                queue.append((int(ma[k,i]),int(mb[l,j])))
        return mapping
    def search(mapping):
        if len(mapping)==n:return [mapping[i] for i in range(n)]
        used=set(mapping.values())
        i=min((i for i in range(n) if i not in mapping),key=lambda i:len(set(choices[i])-used))
        for j in choices[i]:
            if j in used:continue
            new=extend(mapping,i,j)
            if new is not None:
                answer=search(new)
                if answer is not None:return answer
        return None
    answer=search({ea:eb})
    if answer is not None:
        p=np.asarray(answer)
        if not np.array_equal(p[ma],mb[p[:,None],p]):raise ValueError('Invalid operation bijection')
    return answer


def intertwiner(source,target,bijection,key):
    """Return S with source(g) S = S target(f(g)), and verify every operation."""
    a=np.asarray([x[key] for x in source],float)
    b=np.asarray([target[j][key] for j in bijection],float)
    for perm in permutations(range(3)):
        for signs in product([1,-1],repeat=3):
            simple=np.eye(3)[:,perm]*np.asarray(signs)
            if key=='U' and np.linalg.det(simple)<0:continue
            residual=float(np.max(np.abs(a@simple-simple@b)))
            if residual<1e-7:
                return {'matrix':simple.tolist(),'maximum_residual':residual,
                        'convention':'source(g) S = S standard(f(g))'}
    equations=np.concatenate([np.kron(np.eye(3),x)-np.kron(y.T,np.eye(3)) for x,y in zip(a,b)])
    _,s,vh=np.linalg.svd(equations,full_matrices=False)
    basis=vh[s<1e-7]
    if not len(basis):raise ValueError('No real intertwiner')
    rng=np.random.default_rng(1729)
    tests=[*np.eye(len(basis)),*rng.normal(size=(32,len(basis)))]
    best=None;score=-1
    for weights in tests:
        z=(weights@basis).reshape(3,3,order='F')
        z/=np.linalg.norm(z)
        quality=abs(np.linalg.det(z))
        if quality>score:best=z;score=quality
    if score<1e-7:raise ValueError('Singular intertwiner')
    if key=='U' and max(np.max(np.abs(x.transpose(0,2,1)@x-np.eye(3))) for x in [a,b])<1e-6:
        left,_,right=np.linalg.svd(best);best=left@right
        if np.linalg.det(best)<0:best=-best
    residual=float(np.max(np.abs(a@best-best@b)))
    if residual>1e-6:raise ValueError('Intertwiner verification failed')
    return {'matrix':np.round(best,12).tolist(),'maximum_residual':residual,
            'convention':'source(g) S = S standard(f(g))'}


def canonical_lifts(ops,return_matrices=False):
    from scipy.spatial.transform import Rotation
    u=np.asarray([x['U'] for x in ops],float)
    metric=np.sum(u.transpose(0,2,1)@u,axis=0)/len(u)
    values,vectors=np.linalg.eigh(metric)
    frame=(vectors*np.sqrt(values))@vectors.T
    orth=frame@u@np.linalg.inv(frame)
    if np.max(np.abs(orth.transpose(0,2,1)@orth-np.eye(3)))>1e-6:raise ValueError('Invalid spin metric')
    anti=np.linalg.det(orth)<0
    proper=orth*np.where(anti,-1,1)[:,None,None]
    quaternions=Rotation.from_matrix(proper).as_quat()
    # Pick the w >= 0 lift, also on SciPy versions without canonical=True.
    # At pi, use the first significant axis component instead of signed noise.
    for q in quaternions:
        if abs(q[3])<1e-8:
            q[3]=0
            lead=next(x for x in q[:3] if abs(x)>1e-8)
            if lead<0:q*=-1
        elif q[3]<0:
            q*=-1
    pauli=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
    lifts=quaternions[:,3,None,None]*np.eye(2)-1j*np.einsum('ni,ijk->njk',quaternions[:,:3],pauli)
    time_reversal=np.array([[0,-1],[1,0]],complex)
    lifts[anti]=lifts[anti]@time_reversal
    m,_=multiplication(ops)
    factor=np.empty((len(ops),len(ops)),int)
    for i in range(len(ops)):
        products=lifts[i]@(lifts.conj() if anti[i] else lifts)@lifts[m[i]].conj().transpose(0,2,1)
        z=np.trace(products,axis1=1,axis2=2)/2
        if np.max(np.abs(products-z[:,None,None]*np.eye(2)))>1e-6:raise ValueError('Non-scalar spin cocycle')
        if np.max(np.abs(z-np.rint(z.real)))>1e-6:raise ValueError('Non-sign spin cocycle')
        factor[i]=np.rint(z.real).astype(int)
    return (factor,anti,frame,lifts) if return_matrices else (factor,anti,frame)


def sign_gauge(source_factor,target_factor,mul,fixed=None):
    """Solve source/target = a(g)a(h)/a(gh); return an explicit real cochain."""
    source_factor=np.asarray(source_factor,int);target_factor=np.asarray(target_factor,int)
    mul=np.asarray(mul,int);n=len(mul);pivots={}
    equations=[(1<<int(i),int(v==-1)) for i,v in (fixed or {}).items()]
    equations.extend(((1<<i)^(1<<j)^(1<<int(mul[i,j])),int(source_factor[i,j]!=target_factor[i,j]))
                     for i in range(n) for j in range(n))
    for bits,rhs in equations:
        while bits:
            p=bits.bit_length()-1
            if p not in pivots:pivots[p]=(bits,rhs);break
            bits^=pivots[p][0];rhs^=pivots[p][1]
        if not bits and rhs:return None
    answer=0
    for p,(bits,rhs) in sorted(pivots.items()):
        if (bin(bits&answer).count('1')%2)^rhs:answer|=1<<p
    signs=np.array([-1 if answer&(1<<i) else 1 for i in range(n)])
    if not np.array_equal(source_factor,target_factor*signs[:,None]*signs[None,:]*signs[mul]):
        raise ValueError('Cochain readback failed')
    if any(signs[int(i)]!=v for i,v in (fixed or {}).items()):raise ValueError('Fixed gauge mismatch')
    return signs.tolist()


def match_character_rows(source,target,bijection,gauge):
    source_unit=np.flatnonzero(~np.asarray(source['antiunitary'],bool))
    target_unit=np.flatnonzero(~np.asarray(target['antiunitary'],bool))
    column={int(x):i for i,x in enumerate(target_unit)}
    perm=[column[bijection[int(i)]] for i in source_unit]
    target_chars=[]
    for r in target['irreps']:
        a=np.asarray(r['unitary_characters']);target_chars.append((a[:,0]+1j*a[:,1])[perm])
    mapping=[]
    for r in source['irreps']:
        a=np.asarray(r['unitary_characters']);v=(a[:,0]+1j*a[:,1])*np.asarray(gauge)[source_unit]
        matches=[j for j,w in enumerate(target_chars) if np.max(np.abs(v-w))<1e-6]
        if len(matches)!=1:raise ValueError('Character match not unique')
        j=matches[0]
        if r['wigner_type']!=target['irreps'][j]['wigner_type']:raise ValueError('Wigner type mismatch')
        mapping.append(j+1)
    if sorted(mapping)!=list(range(1,len(target['irreps'])+1)):raise ValueError('Character mapping not onto')
    return mapping
