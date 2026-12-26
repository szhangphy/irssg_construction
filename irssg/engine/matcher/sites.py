"""Reference-only: name site coreps using paired operations, factors and characters."""
import sys,json,hashlib,sqlite3,os
from pathlib import Path
from collections import defaultdict
import numpy as np
here=Path(__file__).resolve().parent
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root.parent/'GMTQC/src'),str(root)]
import site_irrep_source as site
import rep_utils
import name_sites as ns
import standard_groups as std
def read(p):return json.loads(p.read_bytes())
file=root/'standard_groups.json'
refhash=hashlib.sha256(file.read_bytes()).hexdigest()
assert refhash=='16ce3371246f2eae0bc8c3d2278606bfbc0ffaac136703fc161614dade30dca7'
standards=read(file)['groups']
by={r['number']:r for r in standards}
groups=defaultdict(list)
for r in standards:
    groups[r['family'],std.fingerprint(r['operations'])].append(r)
cache={}

def name(family,w,table):
    seq=site._canonical_site_op_order([site._parse_op(a) for a in w['stabilizer_ops']])
    ops=[dict(R=[list(row) for row in a],U=np.asarray(u).tolist()) for a,t,u in seq]
    anti=np.array([np.linalg.det(o['U'])<0 for o in ops])
    mul=np.array(table['multiplication_table'])-1
    assert np.array_equal(mul,site._multiplication_table(seq))
    factor=np.array(table['factor_system'])
    fs=np.rint(factor[:,:,0]).astype(int)
    assert np.all(abs(fs)==1) and np.max(abs(factor[:,:,1]))<1e-6 and np.max(abs(fs-factor[:,:,0]))<1e-6
    s=table['group_type']
    source=dict(operations=ops,family=family)
    k=json.dumps(source,sort_keys=True)
    if k not in cache:
        link=ns.identify(source,groups)
        target=by[link['standard_number']]
        gauge,err=ns.physical_unitary_gauge(source,target,link['operation_bijection'],link['basis_intertwiners']['U'])
        cache[k]=(link,gauge,err)
    link,gauge,err=cache[k]
    target=by[link['standard_number']]['tables'][s]
    p=np.array(link['operation_bijection'])
    assert np.array_equal(anti,np.array(target['antiunitary'])[p])
    assert np.array_equal(p[mul],np.array(target['multiplication'])[p[:,None],p])
    rows=[]
    for row in table['irreps']:
        chars=row['unitary_characters']
        a=np.array(chars)
        norm=float((a*a).sum()/len(chars))
        assert abs(norm-round(norm))<1e-6
        typ={1:'a',2:'c',4:'b'}[round(norm)] if any(anti) else 'unitary'
        rows.append(dict(unitary_characters=chars,wigner_type=typ))
    raw=dict(irreps=rows,sector=s,factor=fs.tolist(),multiplication=mul.tolist(),antiunitary=anti.tolist())
    result=ns.name_table(raw,target,p.tolist(),gauge if s=='double' else None)
    return dict(number=link['standard_number'],operations=p.tolist(),gauge=result['source_to_standard_sign_cochain'],
                rows=result['source_to_standard_rows'],lift_residual=err,
                frame_residual=max(m['maximum_residual'] for m in link['basis_intertwiners'].values()))

def identify_all(d,g,selection=None):
    family='L' if g.endswith('.L') else 'P' if g.endswith('.P') else 'N'
    out={}
    for f in sorted((d/g).glob('*/ebr.json')):
        e=read(f)
        assert e['real_space_wyckoff']['ssg_label']==g and e['group_type']==f.parent.name
        s=e['group_type']
        sites={i['letter']:i for i in e['real_space_wyckoff']['wyckoff_positions']}
        out[s]={}
        for t in e['site_irreps']['wyckoff_site_irreps']:
            l=t['letter']
            if selection is not None and l not in selection[s]:continue
            data=name(family,sites[l],t)
            out[s][l]=data
        if selection is not None:assert set(out[s])==selection[s]
    return out
