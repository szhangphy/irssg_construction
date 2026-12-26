#!/usr/bin/env python3
"""Join archived site tables to named standard settings with readback witnesses."""
import argparse,fcntl,hashlib,json,sqlite3,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from standard_groups import ROOT,fingerprint,isomorphism,intertwiner,sign_gauge,match_character_rows,canonical_lifts

LIFT_CACHE={}


def identify(group,candidates):
    ops=group['operations'];family={'noncoplanar':'N'}.get(group['family'],group['family'])
    matches=[]
    for candidate in candidates.get((family,fingerprint(ops)),[]):
        bijection=isomorphism(ops,candidate['operations'],
          target_mul=(np.asarray(candidate['tables']['single']['multiplication']),0))
        if bijection is None:continue
        witnesses={key:intertwiner(ops,candidate['operations'],bijection,key) for key in ['U','R']}
        matches.append((candidate,bijection,witnesses))
    if not matches:raise ValueError('No verified standard-setting correspondence')
    # Retain aliases when the reference lists equivalent settings separately.
    candidate,bijection,witnesses=matches[0]
    return {'standard_number':candidate['number'],'symbol_mathml':candidate['symbol_mathml'],
      'symbol_plain':candidate['symbol_plain'],'operation_bijection':bijection,
      'basis_intertwiners':witnesses,'equivalent_reference_numbers':[c['number'] for c,_,_ in matches],
      'scope':candidate['L_scope'] or 'Full finite paired spin/spatial group'}


def physical_unitary_gauge(group,standard,bijection,spin_intertwiner):
    # The pinned SSG loader uses SU2(U) for EVERY unitary operation. Its
    # antiunitary coset section can vary; factor equations determine that part.
    from rep_utils import SU2
    if standard['number'] not in LIFT_CACHE:
        LIFT_CACHE[standard['number']]=canonical_lifts(standard['operations'],return_matrices=True)
    _,anti,frame,lifts=LIFT_CACHE[standard['number']]
    s=np.asarray(spin_intertwiner['matrix'])@np.linalg.inv(frame)
    left,_,right=np.linalg.svd(s);rotation=left@right
    if np.linalg.det(rotation)<0:rotation=-rotation
    v=SU2(rotation);fixed={};residual=0.
    for i,j in enumerate(bijection):
        if anti[j]:continue
        source=SU2(np.asarray(group['operations'][i]['U']))
        target=v@lifts[j]@v.conj().T
        phase=np.trace(source@target.conj().T)/2
        sign=int(round(phase.real))
        err=float(np.max(np.abs(source-sign*target)));residual=max(residual,err)
        if sign not in [-1,1] or err>1e-6:raise ValueError('Historical unitary spin lift does not match standard section')
        fixed[i]=sign
    return fixed,residual


def name_table(source,target,bijection,fixed_gauge=None):
    p=np.asarray(bijection);fs=np.asarray(source['factor']);ft=np.asarray(target['factor'])[p[:,None],p]
    if source['sector']=='double' and fixed_gauge is None:raise ValueError('Historical unitary spin gauge required')
    a=sign_gauge(fs,ft,source['multiplication'],fixed=fixed_gauge)
    if a is None:raise ValueError('Electronic cocycles not related by a sign cochain')
    rows=match_character_rows(source,target,bijection,a)
    labels=[]
    for old,j in enumerate(rows,1):
        row=target['irreps'][j-1]
        labels.append({'source_row':old,'standard_row':j,'label':row['label'],
          'published_name_mathml':row.get('published_name_mathml'),
          'name_status':('matched_published_single_valued_name' if row.get('published_name_mathml')
                         else 'defined_database_label_in_verified_standard_setting')})
    return {'source_to_standard_rows':rows,'source_to_standard_sign_cochain':a,'labels':labels}


