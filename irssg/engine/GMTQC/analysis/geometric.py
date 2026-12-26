"""Site orbits on the primitive lattice, not momentum-space fingerprints."""
from tqc._compat import gcd
from export_maximal_wyckoff_from_web import affine_specialization_holds
def classes(real,ops):
    positions=real['wyckoff_positions']
    reps=[];alias={}
    for p in sorted(positions,key=lambda v:v['letter']):
        w=p['letter']
        for q in reps:
            if (p['multiplicity'],p['dimension'])!=(q['multiplicity'],q['dimension']):continue
            # Containment of connected affine subtori of equal dimension is equality.
            # The annihilator basis in affine_specialization_holds is saturated over Z.
            if p['dimension']==3:
                raise ValueError("multiple general positions")
            found=next((i for i,o in enumerate(ops) if affine_specialization_holds(p,q,o)),None)
            if found is not None:
                reverse=next(i for i,o in enumerate(ops) if affine_specialization_holds(q,p,o))
                alias[w]=[q['letter'],found+1,reverse+1]
                break
        else:reps.append(p)
    return alias
def reconcile(real,ops,result):
    aliases=classes(real,ops)
    records=result['records']
    for w,(z,op,rev) in aliases.items():
        for a,b in [(w,z),(z,w)]:
            keys={r['site_coirrep']:(r['site_dimension'],r['status'],r['maximal_position']) for r in records if r['wyckoff_letter']==a}
            targets={r['site_coirrep']:(r['site_dimension'],r['status'],r['maximal_position']) for r in records if r['wyckoff_letter']==b}
            assert len(keys)==len(targets)>0
            edges=[r for r in result['relations'] if r['source'][0]==a and r['target_position']==b]
            assert {r['source'][1] for r in edges}==set(keys)
            assert {r['summands'][0][1] for r in edges}==set(targets)
            for r in edges:
                assert r['subgroup_index']==1 and len(r['summands'])==r['summands'][0][2]==1
                assert keys[r['source'][1]]==targets[r['summands'][0][1]]
    return aliases
def filling(real):
    vals=[p['multiplicity'] for p in real['wyckoff_positions']]
    assert vals and min(vals)>0
    return gcd(*vals)
