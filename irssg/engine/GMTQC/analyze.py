"""Convert freshly computed groups to the physical branches used for Tables S11-S16."""
from tqc import _compat
import json, pickle, sys
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'
sys.path[:0]=[str(SRC),str(ROOT/'analysis')]
from geometric import reconcile,filling
from metrics import metrics,check
from export_maximal_wyckoff_from_web import shifted_full_operations
from induction_graph import prepare_geometry,global_double_factor,classify
from certify_closed_components import departure_coverage,component_certificate

def read(d,f):
    return json.loads((d/(f+'.json')).read_bytes())

from br_proof import reductions
from fresh import sectors

def inputs(gids):
    records={}
    with (SRC/'identify.pkl').open('rb') as f:
        for e in pickle.load(f):
            g=e['ssgNum']
            if gids is not None and g not in gids:
                continue
            check(g not in records,'duplicate group in operation catalogue: '+g)
            records[g]=e
    check(records and (gids is None or set(records)==gids),'missing group in operation catalogue')
    return records

def analyze(path,g,entry):
    check(read(path/g,'finite')['status']=='FINITE_OK','incomplete finite run')
    obj={'group':g}
    for sector in sectors(g):
        d=path/g/sector
        e=read(d,'ebr')
        raw=read(d,'indicator')
        real=e['real_space_wyckoff']
        check(real['ssg_label']==g and raw['group_type']==sector,'wrong group or branch')
        if sector=='double':
            ops=shifted_full_operations(entry,tuple(Fraction(v) for v in real['selected_origin_shift']))
            geom=prepare_geometry(real,ops)
            factors,anti=global_double_factor(entry,ops,geom[2],real,SRC)
            obj['departures']=departure_coverage(geom,ops)
        result=classify(e,geom,ops,factors if sector=='double' else np.ones_like(factors),anti)
        aliases=reconcile(real,ops,result)
        result["position_equivalences"]=aliases
        mult={x['letter']:x['multiplicity'] for x in real['wyckoff_positions']}
        bysource={(a['wyckoff_letter'],a['site_irrep']):v for a,v in
                   _compat.strict_zip(raw['atomic_generators'],raw['atomic_generator_columns_in_variables'])}
        vectors=[];dims=[];sources=[];seen={}
        for item in result['records']:
            if not item['maximal_position'] or item['status']=='composite_witness':continue
            cert=component_certificate(result,item)
            check(not cert['reducible_induction_relations'],'reducible source')
            w=item['wyckoff_letter']
            if w in aliases:continue
            v=bysource[w,item['site_coirrep']]
            if tuple(v) not in seen:
                seen[tuple(v)]=len(vectors);vectors.append(v);dims.append(item['band_dimension'])
            sources.append(dict(wyckoff_letter=w,site_coirrep=item['site_coirrep'],vector_index=seen[tuple(v)],
                bands=item['band_dimension'],site_dimension=item['site_dimension'],wyckoff_multiplicity=mult[w]))
        b=dict(wyckoff_gcd=filling(real),cr_integer_basis_columns=raw['bs_integer_basis'],ebr_vectors=vectors,ebr_vector_band_dimensions=dims,
               ebr_sources=sources,variables=[[x['k_label'],x['irrep']] for x in raw['variables']])
        check(len(bysource)==len(raw['atomic_generators']),'repeated BR source')
        b['all_original_br_vector_decompositions']=reductions(result,sources,bysource)
        bs=read(d,'bs')
        check(raw['variables']==bs['variables'] and raw['bs_integer_basis']==bs['bs_integer_basis'],'basis mismatch')
        row,patterns=metrics(b,bs,raw['atomic_basis_in_variables'])
        check(row['d_CR']==raw['bs_rank'] and row['d_BR']==raw['atomic_rank_in_bs_lattice'],'rank mismatch')
        check(row['SI']==('x'.join(map(str,raw['indicator_factors'])) or '0'),'nonmatching quotient')
        obj[sector]=dict(metrics=row,branch=b,patterns=patterns,induction=result)
    return obj

