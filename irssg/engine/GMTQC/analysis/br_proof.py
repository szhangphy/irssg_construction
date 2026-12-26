"""Positive reduction of all real-space inducing sources via incidence edges."""
from collections import Counter

def reductions(graph, sources, original):
    root, sizes, solved, edges = {}, {}, {}, {}
    for item in graph['records']:
        node = (item['wyckoff_letter'], item['site_coirrep'])
        r = tuple(item['equivalence_root'])
        root[node] = r
        size = item['band_dimension']
        if sizes.setdefault(r,size)!=size:
            raise ValueError('inconsistent dimension in a site component')
    if set(root)!=set(original):
        raise ValueError('missing BR sources')
    for s in sources:
        node = (s['wyckoff_letter'],s['site_coirrep'])
        solved.setdefault(root[node],Counter({s['vector_index']:1}))
    for edge in graph['relations']:
        r = root[tuple(edge['source'])]
        if sum(c for _,_,c in edge['summands'])<=1:
            continue
        parts = [(root[w,t],c) for w,t,c in edge['summands']]
        if (r in solved or any(c<=0 or sizes[q]>=sizes[r] for q,c in parts)
                or sum(sizes[q]*c for q,c in parts)!=sizes[r]):
            raise ValueError('invalid reducible induction')
        edges.setdefault(r,parts)
    for r in sorted(sizes,key=sizes.get):
        if r not in solved:
            if r not in edges:
                raise ValueError('no real-space reduction to maximal sources: '+str(r))
            terms = Counter()
            for q,c in edges[r]:
                for idx,m in solved[q].items():
                    terms[idx] += c*m
            solved[r] = terms
    return [dict(source=list(node),ebr_sum=sorted(solved[r].items()),br_vector=original[node])
            for node,r in root.items()]
