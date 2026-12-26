"""Compatibility on connected affine subtori, without choosing band paths."""
from tqc import _compat
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import numpy as np

from exact_affine_core import (kvec_annihilator_rows, solve_integer_shift_from_annihilator,
                               integer_kernel_basis, primitive_row, PointGroupData, SymOpData)
from generate_c_from_exported_data import (KLabelData, apply_symop_to_kvec, transport_basis_by_op,
    projective_character_normalization, affine_kset_subset_mod_reciprocal)

def check(test, *info):
    if not test:
        raise ValueError(info)

def chars(b):
    check(b.character_mode == 'projective_only', 'unexpected Bloch convention')
    return np.array([r.characters_zero for r in b.irreps], dtype=complex)

def dot(x,y):
    return sum(a*b for a,b in _compat.strict_zip(x,y))

def restrict(b, target, shift):
    """b is at k+G; subtract G to express it in the target projective section."""
    i = {v:j for j,v in enumerate(b.little_group_operation_indices)}
    check(set(target.magnetic_little_group_operation_indices) <= set(b.magnetic_little_group_operation_indices),
          'missing magnetic subgroup')
    cols = [i[v] for v in target.little_group_operation_indices]
    check(all(b.little_group_ops[j].translation == op.translation
              for j,op in _compat.strict_zip(cols,target.little_group_ops)), 'section mismatch')
    phase = np.exp(-2j*np.pi*np.array([float(dot(shift,op.translation)%1) for op in target.little_group_ops]))
    X = chars(b)[:,cols] * phase
    Y = chars(target)
    norms = len(cols)*np.array([projective_character_normalization(r) for r in target.irreps])
    check(np.max(abs(Y@Y.conj().T-np.diag(norms))) < 1e-6, 'character Gram matrix')
    mult = (X@Y.conj().T)/norms
    A = np.rint(mult.real).astype(int)
    err = max(float(np.max(abs(mult-A))),float(np.max(abs(A@Y-X))))
    check(err < 1e-6 and np.min(A)>=0, 'invalid restriction',err,shift)
    check(np.array_equal(A@np.array([r.rep_degree for r in target.irreps]),
                         [r.rep_degree for r in b.irreps]), 'dimension mismatch')
    return A.T,err

def generate_c_from_exported_data(raw, *, msg_pkl=None, include_web_display=False):
    check(not include_web_display, 'path display is not part of the torus solver')
    pg = PointGroupData.from_json(raw['point_group_data'])
    ops = [SymOpData.from_json(op) for op in raw['primitive_spacegroup_ops']]
    labels = [KLabelData.from_json(a) for a in raw['k_labels']]
    starts, variables = {},[]
    for x in labels:
        check(x.label not in starts, 'duplicate label', x.label)
        starts[x.label]=len(variables)
        for ir in x.basis.irreps:
            variables.append(dict(label=x.label+':'+ir.label, manifold=x.label, k_label=x.label,
                                  nfree=x.nfree,cell=x.label,irrep=ir.label))
    nonmax = set()
    meta, rows, seen = [],[],set()
    counts=Counter()
    residual=0.
    def emit(x,y,b,G,kind,op_index):
        nonlocal residual
        try:
            coeff,err = restrict(b,y.basis,G)
        except Exception as exc:
            raise ValueError((x.label,y.label,op_index,G,kind)) from exc
        residual=max(err,residual)
        counts[kind]+=1
        if x.nfree == y.nfree:
            check(np.all(coeff.sum(axis=0)==1) and np.all(coeff.sum(axis=1)==1),
                  'nonbijective same-stratum map',x.label,y.label)
        for j,line in enumerate(coeff):
            eq=[0]*len(variables)
            for i,n in enumerate(line):
                eq[starts[x.label]+i] += int(n)
            eq[starts[y.label]+j]-=1
            if not any(eq):
                continue
            eq=primitive_row(eq)
            if tuple(eq) in seen:
                continue
            seen.add(tuple(eq))
            rows.append(eq)
            meta.append(dict(constraint=kind,source_cell=x.label,target_cell=y.label,
                             target_irrep=y.basis.irreps[j].label,operator=op_index,shift=list(G)))
    # All lifts differ by elements of the saturated tangent lattice.
    normals={y.label:kvec_annihilator_rows(y.basis.kv) for y in labels}
    for y in labels:
        N=normals[y.label]
        periods=integer_kernel_basis(N,3)
        check(len(periods)==y.nfree, 'tangent rank',y.label)
        for G in periods:
            emit(y,y,y.basis,G,'period',None)
    # Coincident pointwise actions differ by an element of the source
    # magnetic little group. Setwise actions are NOT equivalent in general.
    for x in labels:
        images={}
        for i,h in enumerate(ops):
            k=apply_symop_to_kvec(h,x.basis.kv,pg)
            images.setdefault(k,(i,h))
        check(len(images)*len(x.basis.magnetic_little_group_ops)==len(ops),
              'pointwise orbit-stabilizer',x.label,len(images),len(x.basis.magnetic_little_group_ops),len(ops))
        for k,(i,h) in images.items():
            b=transport_basis_by_op(x.basis,k,h,pg)
            for y in labels:
                t=y.basis.kv
                if x.nfree>y.nfree or not affine_kset_subset_mod_reciprocal(k,t):
                    continue
                N=normals[y.label]
                d=[a-z for a,z in _compat.strict_zip(k.constant_vector,t.constant_vector)]
                G=solve_integer_shift_from_annihilator(N,d)
                check(G is not None and all(dot(row,d)==dot(row,G) for row in N),'no exact lift',k,t)
                if x.nfree < y.nfree:
                    nonmax.add(y.label)
                emit(x,y,b,G,'restriction' if x.nfree<y.nfree else 'star',i)
    # Projection is only a coordinate choice: retain all variables in C,
    # including lower-symmetry strata, for lattice and positivity checks.
    for v in variables:
        v['is_maximal']=v['cell'] not in nonmax
    ids=[i for i,v in enumerate(variables) if v['is_maximal']]
    return dict(sgnum=raw['sgnum'],variables=variables,c_matrix=rows,row_meta=meta,
                variable_layer='exact_top_manifold',projected_variable_layer='paper_maximal',
                paper_maximal_variable_indices=ids,paper_projected_variables=[variables[i].copy() for i in ids],
                paper_maximal_manifolds=[x.label for x in labels if x.label not in nonmax],
                exact_nonmaximal_manifolds=sorted(nonmax),
                debug_summary=dict(method='all connected affine incidences',maps=dict(counts),
                                   max_residual=residual,rows=len(rows),width=len(variables)))
