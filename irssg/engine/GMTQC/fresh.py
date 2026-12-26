"""One new group directory per run, with an isolated input record per worker."""
from pathlib import Path
import os,sys,json,pickle,traceback,time
from run import save

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'

def sectors(group):
    return ('double',) if group.endswith('.L') else ('double','single')

def job(args):
    import subprocess
    group,parent,entry=args
    if entry['ssgNum']!=group or Path(group).name!=group or group in ('','.','..'):
        raise ValueError('invalid input record')
    dest=(parent/group).resolve()
    dest.mkdir()
    with (dest/'input.pkl').open('xb') as f:
        pickle.dump([entry],f)
    env=dict(os.environ,MSG_PKL=str(dest/'input.pkl'),SWYCKOFF_K_PATH=str(SRC/'swyckoff_k.py'),
             PYTHONPATH=os.pathsep.join(map(str,[SRC,ROOT/'tools'])),PYTHONDONTWRITEBYTECODE='1',
             GMTQC_WRITE_ROOT=str(dest),TMPDIR=str(dest),XDG_CACHE_HOME=str(dest/'cache'),
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0')
    with (dest/'compute.log').open('x') as f:
        res=subprocess.run([sys.executable,'-B','-u',str(ROOT/'fresh.py'),group],
                           cwd=dest,env=env,stdout=f,stderr=f)
    return res.returncode==0

def calculate(g):
    from exact_k_geometry_from_swyckoff import build_exact_geometry_payload
    from ssg_reps_source import build_representations_from_ssg, DEFAULT_SSG_REPS
    from msg_ops_source import rewrite_exported_payload_with_msg_ops
    from algebra_certificate import certify
    from torus_cr import generate_c_from_exported_data
    from solve_bs_from_c import solve_from_c
    from generate_ebr_from_sg import build_ebr_payload
    from compute_topological_indicator import compute_indicator,_json_safe_exact_payload
    path=Path('input.pkl').resolve()
    t=time.monotonic()
    report={'group':g}
    geom=build_exact_geometry_payload(g,msg_pkl=path)
    save(Path('geometry.json'),geom)
    print('geometry',time.monotonic()-t)
    for s in sectors(g):
        d=Path(s)
        d.mkdir()
        raw=build_representations_from_ssg(geom, ssg_reps_path=DEFAULT_SSG_REPS,
               msg_pkl=path,msg_label=g,group_type=s,optimize=False)
        raw=rewrite_exported_payload_with_msg_ops(raw,sgnum=int(geom['sgnum']),msg_label=g,msg_pkl=path)
        certify(raw,s)
        save(d/'representations.json',raw)
        print(s,'irreps',time.monotonic()-t)
        c=generate_c_from_exported_data(raw)
        save(d/'c.json',c)
        bs=solve_from_c(c)
        save(d/'bs.json',bs)
        print(s,'kernel',bs['nullity_c'],c['debug_summary'],time.monotonic()-t)
        e=build_ebr_payload(geom, group_type=s,msg_pkl=path,msg_label=g,
                            ssg_reps=DEFAULT_SSG_REPS,optimize=False,merged_data=raw)
        save(d/'ebr.json',e)
        si=_json_safe_exact_payload(compute_indicator(bs,e))
        save(d/'indicator.json',si)
        report[s]={k:si[k] for k in ('bs_rank','atomic_rank_in_bs_lattice','indicator_status',
                    'indicator_factors','rejected_atomic_generator_count','indicator_free_rank')}
        if si['indicator_status']!='complete' or si['rejected_atomic_generator_count'] or si['indicator_free_rank']:
            raise ValueError(report[s])
        print(s,report[s],time.monotonic()-t)
    report.update(status='FINITE_OK',seconds=time.monotonic()-t)
    save(Path('finite.json'),report)

if __name__=='__main__':
    if not __debug__ or Path.cwd().resolve()!=Path(os.environ['GMTQC_WRITE_ROOT']).resolve():
        raise RuntimeError('use run.py, with assertions enabled')
    calculate(sys.argv[1])
