"""Check one complete group without a manuscript or an answer file."""
import json,sys,os,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'matcher'))
from sites import identify_all,refhash
import independent

def check(folder,g):
    if not __debug__ or g in ('','.','..') or Path(g).name!=g:
        raise ValueError('invalid input')
    payload=folder/'physical'/g/'physical.json'
    obj=json.loads(payload.read_bytes())
    assert obj['group']==g
    independent.src=folder
    names=identify_all(folder/'raw',g)
    results={}
    for sector,tables in names.items():
        b=obj[sector]
        verify=independent.evaluate(g,sector,b)
        branch=b['branch']
        sources=[]
        for a in branch['ebr_sources']:
            w=a['wyckoff_letter']
            row=int(a['site_coirrep'].rsplit('_',1)[1])
            group=tables[w]
            label=group['rows'][row-1]
            sources.append(dict(wyckoff=str(a['wyckoff_multiplicity'])+w,site_spg=group['number'],
                           local_row=row,standard_row=label,parts=b['patterns'][a['vector_index']]))
        results[sector]=dict(proof=verify,sites=tables,sources=sources)
    assert set(results)==({'double'} if g.endswith('.L') else {'double','single'})
    return dict(group=g,finite_labels_only=g.endswith('.L'),standard_reference=refhash,
                solver_manifest=hashlib.sha256((root/'GMTQC/SHA256SUMS').read_bytes()).hexdigest(),
                physical_sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),results=results)
if __name__=='__main__':
    folder,g,out=sys.argv[1:]
    result=check(Path(folder),g)
    with Path(out).open('x') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print(g,{s:q['proof']['status'] for s,q in result['results'].items()})
    if any(q['proof']['status']!='PASS' for q in result['results'].values()):sys.exit(1)
