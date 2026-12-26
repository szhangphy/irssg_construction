"""Group-level GMTQC. Use a new output directory for every run."""
from tqc import _compat
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'

def save(path, obj):
    def scalar(v):
        import numpy as np
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, default=scalar, allow_nan=False, separators=(',',':'))
        f.write('\n')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    sel = p.add_mutually_exclusive_group(required=True)
    sel.add_argument('--groups', nargs='+')
    sel.add_argument('--list', type=Path)
    sel.add_argument('--all', action='store_true', help='entire operation catalogue')
    p.add_argument('-j', type=int, default=1, help='concurrent groups')
    p.add_argument('--plan-only', action='store_true', help='verify inputs and write plan only')
    a = p.parse_args()
    if not __debug__ or a.j < 1 or sys.version_info < (3,8):
        p.error('Use Python >= 3.8 without optimization and a positive worker count')
    out = a.output.resolve()
    if out.exists() or _compat.is_relative_to(out, ROOT):
        p.error('Choose a NEW path outside the package')
    import verify
    from fresh import job, sectors
    from analyze import inputs, analyze
    ids = a.list.read_text().split() if a.list else a.groups
    if ids is not None and (not ids or len(set(ids)) != len(ids)):
        p.error('empty list or duplicate group IDs')
    data = inputs(None if a.all else set(ids))
    if a.all:
        ids = sorted(data)
    count = sum(len(sectors(g)) for g in ids)
    out.mkdir(parents=True)
    plan = dict(groups=ids, group_count=len(ids), sector_count=count,
                collinear_single=False, workers=a.j, plan_only=a.plan_only,
                manifest=hashlib.sha256((ROOT/'SHA256SUMS').read_bytes()).hexdigest())
    save(out/'plan.json',plan)
    print(len(ids),'groups,',count,'sectors',flush=True)
    if a.plan_only:
        return 0
    raw, physical = out/'raw', out/'physical'
    raw.mkdir()
    physical.mkdir()
    fields = 'group sector d_CR d_BR SI nu_CR nu_BR nu_P n_EBR n_split'.split()
    done = rows = 0
    iterator = iter(ids)
    with (out/'metrics.csv').open('x',newline='') as csvfile, \
         (out/'failures.jsonl').open('x') as failures, ThreadPoolExecutor(a.j) as pool:
        table = csv.DictWriter(csvfile,fieldnames=fields)
        table.writeheader()
        while batch := list(islice(iterator, a.j)):
            jobs = [(g,pool.submit(job,(g,raw,data[g]))) for g in batch]
            for g, future in jobs:
                try:
                    if not future.result():
                        raise RuntimeError('See raw/'+g+'/compute.log')
                    obj = analyze(raw,g,data[g])
                    records = [dict(group=g,sector=s,**obj[s]['metrics']) for s in sectors(g)]
                    if any(set(r)!=set(fields) for r in records):
                        raise ValueError('incomplete metric schema')
                    (physical/g).mkdir()
                    save(physical/g/'physical.json',obj)
                except Exception:
                    failures.write(json.dumps(dict(group=g,error=traceback.format_exc()))+'\n')
                    failures.flush()
                    print(g,'FAILED',flush=True)
                    continue
                table.writerows(records)
                csvfile.flush()
                done += 1
                rows += len(records)
                print(g,'OK',done,'completed',flush=True)
    complete = done == len(ids) and rows == count
    save(out/'summary.json',dict(complete=complete, requested_groups=len(ids),
         complete_groups=done, failed_groups=len(ids)-done, requested_sectors=count,
         complete_sectors=rows))
    return int(not complete)

if __name__ == '__main__':
    sys.exit(main())
