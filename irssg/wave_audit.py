"""NELECT audit from measured projectors. Does not read expected labels."""
from tqc import _compat
from pathlib import Path
from fractions import Fraction
import numpy as np
from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form
import gzip,json,hashlib,copy
from irssg.nelect_boundary import assess,Indeterminate
from irssg.electron_filling import read_eigenval
from irssg.wave_flags import need
from irssg.wave_input import sha,settings,take
from irssg.extra_k import outside

def clean(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)

def store(p,x):
    data=json.dumps(x,allow_nan=False,default=clean)
    with p.open('x') as f:f.write(data+'\n')

def verify_ops(t,ops):
    # Material summaries use translations modulo 1. The actual Bloch phase
    # requires the unreduced Seitz lifts stored in the raw IRSSG operation list.
    raw=t['operations']['operations']
    need(len(raw)==len(ops['rotations']),'operation count')
    for j,z in enumerate(raw):
        need(z['index']==j+1 and z['time_reversal']==ops['time_reversal'][j],'order or antiunitarity')
        for key,field in [('rotation','rotations'),('translation','translations'),('spin_o3','spin_o3')]:
            need(np.max(abs(np.array(z[key])-ops[field][j]))<=1.e-4,'operation mismatch '+field)
        u=np.asarray(z['su2'])
        need(np.max(abs(u[...,0]+1j*u[...,1]-ops['su2'][j]))<=1.e-4,'spinor lift mismatch')

def exact_membership(cols,vec):
    b=Matrix(cols).T
    return hermite_normal_form(b.row_join(Matrix(vec)))==hermite_normal_form(b)

def check_proof(t):
    possible={0}
    for lab,num in t['multiplicities'].items():
        possible={a+i*t['dimensions'][lab] for i in range(num+1) for a in possible}
    need(t['required'] not in possible and max(possible)==t['end']-t['start']+1 and not t['attainable'],'invalid cutoff')

def points(n,t,meas,nelect):
    targets=t['analysis_kpoints']['points']
    table=t['representation_tables']['double']['k_labels']
    labels={z['label']:z for z in table}
    need(len(targets)==len(meas)>0,'incomplete TQC grid')
    counts={};audit=[]
    for idx,(p,w) in enumerate(zip(targets,meas),1):
        need(w['n']==nelect and idx==p['index'] and
             np.max(abs(np.array(w['k'])-p['coordinate_float']))<=1e-6,'wavefunction coordinate/NELECT')
        sources={s['k_label']for s in p['sources'] if s['group_type']=='double'}
        need(sources,'missing double-valued basis')
        for label in sorted(sources):
            rows,_=n.bands._ordered_irrep_characters(labels[label],w['ids'])
            e=np.array(w['levels'])
            z=dict(k=w['k'],label=label,index=idx,wave=w['wave'],record=w['i'],
                   gap_meV=float((e[nelect]-e[nelect-1])*1000))
            try:
                result,test=assess(rows,nelect,e,np.array(w['re'])+1j*np.array(w['im']),
                    np.array(w['u']),np.array(w['a']),n.bands._decompose_band,.01,z)
                if test:check_proof(test)
                else:
                    for row in rows:counts[label,row['label']]=result['irrep_multiplicities'].get(row['label'],0)
            except Indeterminate as exc:z['reason']=str(exc)
            audit.append(z)
    return counts,audit

def external_basis(table,kind):
    import os
    directory=os.environ.get("IRSSG_ATOMIC_BASIS")
    if not directory:return []
    folder=Path(directory)
    receipt=folder/'manifest.json'
    if not receipt.is_file():return []
    manifest=json.loads(receipt.read_bytes())
    fingerprint=kind+'_'+sha(table)
    if fingerprint not in manifest:return []
    candidate=folder/(fingerprint+'.data')
    need(sha(candidate)==manifest[fingerprint]['augmented'],'atomic basis checksum')
    return [candidate]

def restore(n,data,kind,candidates):
    branch=data['operations'][kind]['compatibility_requirements']['k_representations']['double']
    if branch.get('physical_atomic_generators',{}).get('status')=='complete':return None
    for path in candidates:
        if not path.is_file():continue
        newer=n.topology._load_material_topology_data(path)
        a=newer['operations'][kind]['compatibility_requirements']['k_representations']['double'].pop('physical_atomic_generators',{})
        if newer==data and a.get('status')=='complete':
            branch['physical_atomic_generators']=a
            return dict(path=str(path),sha256=sha(path))
    return None

def solve(n,t,mapping,out):
    b=t['compatibility_requirements']['k_representations']['double']
    m={v['label']:mapping[v['k_label'],v['irrep']] for v in b['variables']}
    vec=[m[k] for k in b['variable_order']]
    cols=b['compatibility_check']['integer_lattice_basis_columns']
    cr=n.topology._check_lattice_membership(cols,vec)
    need(cr['compatible']==exact_membership(cols,vec),'CR crosscheck')
    out.update(multiplicities=m,cr=cr['compatible'])
    if not cr['compatible']:return 'ESM'
    required=t['required_k_representations']
    expr=required['k_representations']['double']
    raw=[]
    for term in expr['indicator_expressions']:
        c=term['variable_expression']['coefficients']
        need(len(c)==len(expr['variables']),'coefficient count')
        val=sum(Fraction(u['numerator'],u['denominator'])*m[v['label']] for u,v in zip(c,expr['variables']))
        need(val.denominator==1,'nonintegral SI')
        raw.append(int(val)%term['modulus'])
    vals=n.bands._evaluate_indicator_expressions(None,{'double':{'by_label':m}},'double',required)['double']
    need([x['value']for x in vals.get('expressions',[])]==raw,'SI crosscheck')
    out['SI']=raw
    a=n.topology._atomic_decomposition_for_branch(b,{'by_label':m},cr,time_limit=60.,max_states=100000)
    out['atomic']=a['status']
    gen=b.get('physical_atomic_generators',{})
    if gen.get('status')=='complete':
        signed=exact_membership(gen['columns'],vec)
        need(signed==a['signed_integer_decomposition_exists'] and signed!=any(raw),'atomic integer crosscheck')
        if a['status']=='atomic_compatible':
            w=a['coefficients']
            need(all(type(i)==int and i>=0 for i in w) and Matrix(gen['columns']).T*Matrix(w)==Matrix(vec),'atomic witness')
            out['atomic_witness']=w
            return 'Conv./Trivial'
        if signed and a['status']=='symmetry_indicated_fragile':return 'Fragile'
    if any(raw):return 'SITM'
    out['reason']=a.get('reason','no nonnegative certificate')
    return 'Unresolved'

def finish(n,t,counts,out,point_checks,grids):
    out.update(points=point_checks,extra=grids,scope='available samples only; no exclusion between samples')
    witness=[p for p in point_checks if p['decision']=='obstructed']
    off=[z for g in grids for z in g.get('issues',[]) if z['decision']=='obstructed']
    for z in off:
        need(z['low']<out['n']<z['high'] and abs(z['hermitian_dimension']-1)<=.01 and z['pair_loss']<=.01
              and z['loss3'][1]>.01 and max(z['loss3'][::2])<=.01 and z['residual']<=.01,'invalid extra witness')
    out.update(standard_witnesses=len(witness),extra_witnesses=len(off))
    if witness or off:return 'ESFD'
    if any(p['decision']!='closed_occupied' for p in point_checks):return 'Unresolved'
    return solve(n,t,counts,out)

import math
from collections import Counter
def modulus(t):
 b=t['compatibility_requirements']['k_representations']['double']
 vv={v['label']:v for v in b['variables']}
 d={(a['label'],ir['label']):int(ir['rep_degree']) for a in t['representation_tables']['double']['k_labels']for ir in a['basis']['irreps']}
 labels=[vv[s]for s in b['variable_order']]
 cols=b['compatibility_check']['integer_lattice_basis_columns']
 deg=[]
 for c in cols:
  z=Counter()
  for v,a in zip(labels,c):z[v['k_label']]+=d[(v['k_label'],v['irrep'])]*a
  need(len(set(z.values()))==1 and len(labels)==len(c),"CR dimensions across k points")
  deg.append(next(iter(z.values())))
 return _compat.gcd(*deg)

def decide(engine,table,counts,result,checks,grids,case):
    """Keep a spectral witness even when electron counting alone forces a metal."""
    nu=modulus(table)
    need(nu>0,'missing CR filling modulus')
    result['nu_CR']=nu
    result['spectral']=finish(engine,table,counts,result,checks,grids)
    classification=result['spectral']
    if result.get('deduced') and classification!='ESFD':
        result['conditional']=classification
        classification='Unresolved'
    if result['n']%nu:
        # nu_P divides every species count. Their gcd is an upper bound, not nu_P.
        lines=(Path(case)/'POSCAR').read_text(errors='replace').splitlines()
        species=lines[5].split()
        if not all(s.isdigit() for s in species):species=lines[6].split()
        upper=_compat.gcd(*map(int,species))
        need(upper>0,'missing stoichiometry')
        result['nu_P_upper_bound']=upper
        if nu>upper:classification='FEM'
    result['status']=classification
    return classification

def read_grid(record,q,n):
    grids=[]
    for g in record.get('grids',[]):
        if g.get('missing'):continue
        need(g['n']==n,'extra grid NELECT')
        for z in g['issues']:
            if z['decision']=='obstructed':
                need(z['high']-z['low']>1 and 0<z['required']<z['high']-z['low'],'rank')
        grids.append(g)
    return grids

def audit(n,q,mode,wave,record,candidates=(),scf=None):
    from tqc.irssg_data import read_irssg_data_operations
    kind='msg' if mode=='soc' else 'ssg'
    with gzip.open(wave,'rt') as f:
        header=json.loads(next(f))
        measured=[json.loads(line) for line in f]
    need(len(measured)==header['nk'],'truncated measurement')
    need(header['mode']==mode,'wrong sector')
    if scf is not None:
        allowed={q.resolve(),Path(scf).parent/'tqc'}
        need(Path(header['tqc']) in allowed,'not from bound TQC directory')
        need(Path(record['scf'])==Path(scf),'grid path mismatch')
        need(header['id']==record['id'] and header['mode']==record['mode'],'branch mismatch')
    for name,h in header['digests'].items():need(sha(q/name)==h,'input changed: '+name)
    nelect=header['n']
    need(settings(q)==(nelect,mode=='soc'),'NELECT or SOC mismatch')
    table=n.topology._load_material_topology_data(q/'tqc.data')
    added=restore(n,table,kind,[*external_basis(q/'tqc.data',kind),*candidates])
    t=table['operations'][kind]
    ops=read_irssg_data_operations(q/(kind+'.data'))
    verify_ops(t,ops)
    for w in measured:
        from irssg.wave_flags import little
        group=little(ops,np.array(w['k']))
        need(w['ids']==[i for i,s,*_ in group if s>0] and w['anti']==[i for i,s,*_ in group if s<0],'incomplete operation list')
    context=t['operations']['irssg']
    ident=context.get('ssg_number') if mode=='nsoc' else (context.get('msg_number') or '').split(' (OG')[0]
    out=dict(id=header['id'],mode=mode,n=nelect,group=ident,tqc=header['tqc'],table=header['digests']['tqc.data'],
             metadata=header['digests'],atomic_source=added,measurement=sha(wave))
    mapping,checks=points(n,t,measured,nelect)
    grids=read_grid(record,q,nelect)
    out['grid_status']='supplementary_samples' if grids else 'TQC_only'
    if record.get('error'):out['grid_warning']=record['error']
    decide(n,t,mapping,out,checks,grids,q)
    out['extra_unresolved']=sum(g.get('stats',{}).get(tag,0) for g in grids
                                 for tag in ('error','prefix_unresolved','no_isolated_shell','composite_or_unresolved'))
    out['sampling_caveat']=not grids or bool(out['extra_unresolved']) or bool(record.get('error'))
    if out['spectral']=='ESFD':out['node_geometry']='not yet determined'
    return out

def at_filling(n,case,out,filling):
    from tqc.irssg_data import read_irssg_data_operations
    total,soc=settings(case)
    need(filling is None or filling==total,'explicit filling must equal NELECT')
    mode='soc' if soc else 'nsoc'
    scf=case.parent/'scf'
    standalone=not (scf/'OUTCAR').is_file()
    if standalone:scf=case
    info=dict(id=case.name,mode=mode,tqc=str(case),scf=str(scf),au=False)
    out.mkdir(parents=True)
    take(info,out)
    ops=read_irssg_data_operations(case/('msg.data' if soc else 'ssg.data'))
    record=dict(info,grids=[])
    for p in (scf,case.parent/'band'):
        source=p/'WAVECAR'
        if p==case or not source.is_file() or not source.stat().st_size:continue
        record['grids'].append(outside(case,p,ops,total,settings))
    report=audit(n,case,mode,out/(mode+'_'+case.name+'.json.gz'),record)
    report.update(requested_filling=total,new_classification_status=report['status'],
                  new_indicators={'double':report.get('SI',[])},atomic_status=report.get('atomic'),
                  complete_representation_at_filling='cr' in report,
                  decomposition_status=('ok' if 'cr'in report else report['status']),
                  indicator_evaluation_attempted='SI' in report)
    store(out/'classification.json',report)
    return {k:report[k] for k in ('status','spectral','nu_CR','requested_filling','standard_witnesses','extra_witnesses',
                                  'grid_status','new_indicators','scope')}
