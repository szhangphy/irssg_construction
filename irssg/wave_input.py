"""Wave-only input stage; independent of paper labels and legacy verdicts."""
from irssg.wave_flags import headers,order,little,projections,need
from pathlib import Path
import re,hashlib,json,os,sys,time,traceback
import numpy as np

def readjson(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def srcs(q,scf):
    if (q/'WAVECAR').is_file():return [q/'WAVECAR']
    pieces=sorted(q.glob('points/*/WAVECAR'))
    if pieces:return pieces
    if (q/'batched_point_evidence.json').exists():
        return sorted(q.glob('WAVECAR.part*'))+[scf/'WAVECAR']
    f=q.parent/'source_binding.json'
    if f.exists():
        row=readjson(f)['tqc/EIGENVAL']
        src=Path(row['source'])
        need(sha(q/'EIGENVAL')==row['sha256']==sha(src),'unbound parent')
        for tag in ('OUTCAR','POSCAR','tqc.data','ssg.data','msg.data'):
            if (q/tag).exists():need(sha(q/tag)==sha(src.parent/tag),'mismatched restored '+tag)
        return [src.parent/'WAVECAR']
    raise FileNotFoundError(str(q/'WAVECAR'))

def settings(p):
    out=(p/'OUTCAR').read_text(errors='replace')
    n=float(re.findall(r'\bNELECT\s*=\s*([0-9.]+)',out)[-1])
    need(n==int(n) and n>0,'nonintegral electrons')
    return int(n),bool(re.search(r'\bLSORBIT\s*=\s*T',out))

def match(q,scf,eig):
    paths=srcs(q,scf)
    allh=[h for p in dict.fromkeys(p.resolve() for p in paths) for h in headers(p)]
    for j,k in enumerate(eig.coordinates):
        e=np.array([ar[j,:,0] for ar in eig.eigenvalues.values() if ar.size])
        candidates=[h for h in allh if np.max(abs(h['k']-k[:3]))<1.e-6 and h['ns']==e.shape[0] and h['nb']>=e.shape[1] and np.max(abs(h['energy'][:,:e.shape[1]]-e))<=1e-4]
        need(len(candidates)==1,'missing or ambiguous bound WAVECAR at k '+str(j+1))
        yield candidates[0]

def packed(h,ops,n,padding):
    group=little(ops,h['k'])
    ix,e=order(h)
    top=min(len(e),n+padding)
    need(n<len(e),'no unoccupied state')
    while top<len(e) and e[top-1]==e[top]:top+=1
    ids,c,u,a=projections(h,group,top)
    if top<len(e) and max(u[n-1],a[n-1])>.01 and not any(max(u[t-1],a[t-1])<=.01 and (t==len(e) or e[t-1]!=e[t]) for t in range(n+1,top+1)):
        ids,c,u,a=projections(h,group,len(e))
    return dict(wave=str(h['path']),i=h['i'],k=h['k'].tolist(),n=n,
                anti=[i for i,s,*_ in group if s==-1],ids=ids,levels=e.tolist(),
                re=c.real.tolist(),im=c.imag.tolist(),u=u.tolist(),a=a.tolist())

def take(row,output):
    from irssg.electron_filling import read_eigenval
    from tqc.irssg_data import read_irssg_data_operations
    import gzip
    mid=row["id"];mode=row["mode"]
    q=Path(row["tqc"]);scf=q.parent/'scf' if row['au'] else Path(row['scf'])
    kind="msg" if mode=="soc" else "ssg"
    op=q/(kind+'.data')
    n,soc=settings(q)
    need(soc==(mode=='soc'),'wrong SOC setting')
    need(settings(scf)==(n,soc),'SCF filling/mode mismatch')
    eig=read_eigenval(q/'EIGENVAL')
    need(eig.nelect==n,'inconsistent NELECT')
    ops=read_irssg_data_operations(op)
    name=output/(mode+'_'+mid+'.json.gz')
    with gzip.open(name,'xt',compresslevel=2) as f:
        print(json.dumps(dict(mode=mode,id=mid,tqc=str(q),n=n,nk=eig.nkpoints,
               digests={p.name:sha(p) for p in [q/'tqc.data',q/'EIGENVAL',q/'OUTCAR',op]})),file=f)
        for j,h in enumerate(match(q,scf,eig)):
            part=packed(h,ops,n,8)
            print(json.dumps(part,separators=(',',':'),allow_nan=False),file=f)
    return eig.nkpoints

