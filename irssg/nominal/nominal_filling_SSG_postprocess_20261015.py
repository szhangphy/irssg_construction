"""SSG or MSG classification at the OUTCAR electron count."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from irssg.electron_filling import state_count

from irssg import tqc_band_reps as bands
from irssg import tqc_results as topology


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def filling_requirements(material, kind='ssg'):
    operation = material['operations'][kind]
    points = {}
    for source in ('compatibility_requirements', 'required_k_representations'):
        branch = operation.get(source, {}).get('k_representations', {}).get('double', {})
        for point in branch.get('required_k', []):
            label = point['k_label']
            if label in points:
                old = {row['display_label']: int(row['rep_degree'])
                       for row in points[label]['available_irreps']}
                new = {row['display_label']: int(row['rep_degree'])
                       for row in point['available_irreps']}
                if old != new or points[label]['fortran_k_label'] != point['fortran_k_label']:
                    raise ValueError('Conflicting compatibility/indicator representation requirements')
            else:
                points[label] = point
    return list(points.values())


def filling_dimensions(material, counts, kind='ssg'):
    dimensions = []
    for point in filling_requirements(material, kind):
        irreps = point['available_irreps']
        missing = [row['display_label'] for row in irreps if row['display_label'] not in counts]
        if missing:
            raise ValueError('Missing reconstructed irreps, not implicit zero: ' + ', '.join(missing))
        dimension = sum(int(counts[row['display_label']]) * int(row['rep_degree']) for row in irreps)
        dimensions.append(dict(k_label=point['fortran_k_label'], dimension=dimension))
    return dimensions


def classify(case, output, filling=None, *, attempts=None, reviews=None):
    case, output = Path(case), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    info = bands._read_outcar_electron_info(case / 'OUTCAR')
    total = bands._integer_from_float(float(info['nelect']), label='OUTCAR NELECT')
    filling = total if filling is None else filling
    expected, dual = state_count(info)
    if type(filling) is not int or filling != total:
        raise ValueError('--filling is a check only: must equal OUTCAR NELECT')
    kind = 'msg' if info['has_soc'] else 'ssg'
    data_name = kind + '.data'
    before = {name: sha(case / name) for name in
              ('OUTCAR', 'EIGENVAL', 'fort.180', 'tqc.data', data_name)}

    packed = output / 'representations_at_filling.data'
    decomposition = bands.match_band_representations(
        attempts=attempts, reviews=reviews,
        fort180=case / 'fort.180', summary_path=case / 'tqc.data',
        operation_kind=kind, group_type='double', data_file=case / data_name,
        representation_data_output=packed, output=output / 'character_decomposition.json',
        multiplicities_output=output / 'multiplicities.json', write_detail_json=False,
        k_tolerance=1e-4, character_tolerance=0.01,
        energy_tolerance=1e-4, operation_tolerance=1e-4)
    material = topology._load_material_topology_data(case / 'tqc.data')
    reps = topology._load_tqc_representation_data(packed)
    counts = reps['groups']['double']['by_display_label']
    dimensions = filling_dimensions(material, counts, kind) if decomposition['status'] == 'ok' else []
    complete = bool(dimensions) and all(row['dimension'] == expected for row in dimensions)
    if decomposition['status'] == 'ok' and not complete:
        raise ValueError('The reconstructed representations do not cover the specified '
                         'filling at every required HSP; this is not a Fermi-occupation check')
    if decomposition['status'] == 'ok':
        result = topology.evaluate_results(
            operation_kind=kind, group_type='double', representation_data=packed,
            material_topology_data=case / 'tqc.data', band_reps=None,
            multiplicities=None, requirements=None, output=output / 'classification.json',
            write_output=True, missing_zero=False, allow_negative=False, check_fragile=True)
        status = result['status']
        indicators = {key: [entry['value'] for entry in value['expressions']]
                      for key, value in result.get('topology_indicator_values', {}).items()}
        atomic = {key: value['status'] for key, value in result.get('atomic_decomposition', {}).items()}
    else:
        # An incomplete irrep at the filling is Case-III/cutoff evidence, not a zero SI.
        result = dict(status=decomposition['status'], topology_indicator_values={},
                      semimetal_cutoffs=decomposition.get('semimetal_cutoffs', []))
        (output / 'classification.json').write_text(json.dumps(result, indent=2) + '\n')
        status, indicators, atomic = result['status'], {}, {}
    after = {name: sha(case / name) for name in before}
    assert before == after
    report = dict(
        checked_UTC=datetime.now(timezone.utc).isoformat(),
        filling_mode='OUTCAR_NELECT', operation_kind=kind,
        requested_filling=filling, OUTCAR_NELECT=total, occupied_band_count=expected,
        representation_dimensions=dimensions, complete_representation_at_filling=complete,
        dimension_requirement_scope='UNION_OF_FULL_COMPATIBILITY_AND_NONZERO_INDICATOR_SUPPORT',
        decomposition_status=decomposition['status'], new_classification_status=status,
        new_indicators=indicators, atomic_status=atomic,
        indicator_evaluation_attempted=decomposition['status'] == 'ok',
        source_file_sha256=before, original_outputs_unchanged=True,
        character_tolerance=0.01, energy_tolerance=1e-4, operation_tolerance=1e-4,
        full_BZ_gap_or_TI_claimed=False, VASP_calls=0, scheduler_controls=0)
    (output / 'filling_audit.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--filling', type=int)
    args = parser.parse_args()
    value = classify(args.case, args.output, args.filling)
    print(json.dumps({key: value[key] for key in
                      ('requested_filling', 'decomposition_status', 'new_classification_status',
                       'new_indicators', 'indicator_evaluation_attempted')}))
