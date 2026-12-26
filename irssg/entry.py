"""IRSSG launchers. Catalogue indices are not material-operation indices."""
from tqc import _compat
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PKG=Path(__file__).resolve().parent
ENGINE=PKG/'engine'
HELP="""IRSSG integrated extensions (NEW paths must not already exist)
  --gmtqc NEW --groups ID [ID ...] [-j N]    standard SSG: CR, EBR, SI and splits
  --gmtqc NEW --list FILE [-j N]             one or more IDs, whitespace-separated
  --gmtqc-check CALC ID NEW.json             independent arithmetic and site matching
  --gmtqc-material CASE NEW [--filling N]    pre-SCF SSG + standard-group cross-check
  --at-filling CASE NEW [--filling N]        NSOC SSG / SOC MSG; N must equal NELECT
  --export-table CASE NEW.dat                table from pre-SCF tqc.data and ssg.data
  --basis INPUT_SSG NEW_SSG X Y Z            common spin basis BEFORE generating tqc.data
  --character-capabilities                    compiled native backend
  --native [args]                             direct backend; use a fresh working directory
Original irssg arguments (including -ssg, -pw, -wann, --tqc) retain their original CLI.
The catalogue excludes collinear single-valued branches. See README.md.
"""

def fresh(s):
    p=Path(s).absolute()
    if p.is_symlink() or p.exists():
        raise FileExistsError(p)
    if _compat.is_relative_to(p.resolve(), PKG):
        raise ValueError('Output inside package')
    return p

def save(p,data):
    with p.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')

def engine(script,*args):
    # Never mix the legacy material-operation modules with the catalogue modules.
    env=os.environ.copy()
    for k in ('PYTHONPATH','PYTHONSAFEPATH','PYTHONHOME','PYTHONOPTIMIZE'):
        env.pop(k,None)
    for line in (ENGINE/'SHA256SUMS').read_text().splitlines():
        h,rel=line.split('  ',1)
        if hashlib.sha256((ENGINE/rel).read_bytes()).hexdigest()!=h:
            raise ValueError('Engine changed: '+rel)
    subprocess.run([sys.executable,'-B','-s',ENGINE/script,*args],env=env,check=True)

def verify_group(calc,g,p):
    engine('inspect_group.py',calc,g,fresh(p))
    return json.loads(p.read_bytes())

def analysis():
    sys.path.insert(0,str(PKG/'nominal'))
    import nominal_filling_SSG_postprocess_20261015 as nominal
    return nominal

def fill(n,case,out,filling):
    from .wave_audit import at_filling
    return at_filling(n,case,fresh(out),filling)

def factors(text):
    # Only compare finite Abelian groups, never relabel an occupied-sector SI.
    s=re.sub(r'[\s_{}$]','',str(text)).replace('\\mathbb','').replace('\\times','x')
    if s.lower() in ('0','1','trivial','z1','z0'):
        return []
    if not re.fullmatch(r'Z?\d+(?:xZ?\d+)*',s):
        return None
    import sympy
    from sympy.matrices.normalforms import smith_normal_form
    d=smith_normal_form(sympy.diag(*map(int,re.findall(r'\d+',s))),domain=sympy.ZZ)
    return [abs(int(v)) for v in d.diagonal() if abs(v)>1]

def combined(n,case,out,filling):
    branch=n.topology._load_material_topology_data(case/'tqc.data')['operations']['ssg']
    g=branch['operations']['irssg']['ssg_number']
    if not re.fullmatch(r'\d+\.\d+\.\d+\.\d+(?:\.[A-Za-z]+)?',g):
        raise ValueError('No standard SSG identifier in pre-SCF material')
    groups=[r for r in branch['classification']['groups'] if r['group_type']=='double']
    if len(groups)!=1 or groups[0]['status']!='ok':
        raise ValueError('Expected one complete double-valued SSG table')
    mat=groups[0]
    if n.bands._read_outcar_electron_info(case/'OUTCAR')['has_soc']:
        raise ValueError('Use a magnetic rather than a spin group for SOC')
    out.mkdir()
    calc=out/'catalogue'
    engine('GMTQC/run.py',calc,'--groups',g,'-j','1')
    proof=verify_group(calc,g,out/'independent.json')
    measured=fill(n,case,out/'material',filling)
    metrics=json.loads((calc/'physical'/g/'physical.json').read_bytes())['double']['metrics']
    m,c=factors(mat.get('topology')),factors(metrics['SI'])
    compare=dict(SI=m is not None and c is not None and m==c and mat.get('free_rank')==0,
                 d_CR=mat.get('dBS')==metrics['d_CR'],d_BR=mat.get('dAI')==metrics['d_BR'])
    report=dict(pre_scf_ssg=g,material_table=mat,standard_metrics=metrics,
            standard_checks={k:v['proof']['status'] for k,v in proof['results'].items()},
            same_invariants=compare,material_result=measured,
            comparison_scope='Group ranks and abstract SI only. No identification of irrep row numbers or SI generators.',
            input_sha256=n.sha(case/'tqc.data'))
    save(out/'report.json',report)
    print(json.dumps(report))
    return 0 if all(compare.values()) else 2

def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertion checks')
    arg=sys.argv[1:]
    mode=arg[0] if arg else ''
    if mode=='--integrated-help':
        print(HELP)
        return 0
    if mode=='--gmtqc':
        engine('GMTQC/run.py',*arg[1:])
        return 0
    if mode=='--gmtqc-check':
        folder,g,p=arg[1:]
        verify_group(Path(folder).resolve(),g,Path(p))
        return 0
    if mode in ('--native','--character-capabilities'):
        exe=PKG/'bin/irssg'
        os.environ['IRVSPDATA']=str(PKG/'data')
        os.execv(exe,[str(exe),*(arg[1:] if mode=='--native' else arg)])
    if mode=='--basis':
        source,target,x,y,z=arg[1:]
        analysis()
        from collinear_basis import spin_basis_data
        import numpy as np
        axis=np.array([x,y,z],dtype=float)
        if not np.isfinite(axis).all() or np.linalg.norm(axis)==0:
            raise ValueError('Expected a nonzero, finite spin axis')
        print(spin_basis_data(Path(source),fresh(target),axis/np.linalg.norm(axis)))
        return 0
    if mode in ('--at-filling','--gmtqc-material','--export-table'):
        p=argparse.ArgumentParser(prog='irssg '+mode)
        p.add_argument('case',type=Path)
        p.add_argument('output',type=Path)
        if mode!='--export-table':
            p.add_argument('--filling',type=int)
        a=p.parse_args(arg[1:])
        case=a.case.resolve(strict=True)
        out=fresh(a.output)
        if _compat.is_relative_to(out.resolve(), case):
            raise ValueError('Choose a new output outside the input case')
        n=analysis()
        if mode=='--export-table':
            n.bands.export_fortran_tqc_character_table(summary_path=case/'tqc.data',
                data_file=case/'ssg.data',operation_kind='ssg',group_type='double',
                operation_tolerance=1e-4,output=out)
            return 0
        if mode=='--gmtqc-material':
            return combined(n,case,out,a.filling)
        try:
            report = fill(n,case,out,a.filling)
        except (ValueError, FileNotFoundError) as error:
            print("No classification: " + str(error), file=sys.stderr)
            return 2
        print(json.dumps(report))
        return 0
    from .cli import main as original
    return original()
if __name__=='__main__':
    sys.exit(main())
