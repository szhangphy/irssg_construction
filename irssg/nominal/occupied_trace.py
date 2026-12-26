import math

def occupied_prefix(bands, cutoff):
    if not isinstance(cutoff, int) or isinstance(cutoff, bool) or cutoff <= 0:
        raise ValueError('A positive, explicit occupied cutoff is required')
    occupied = []
    expected = 1
    for band in bands:
        start, dimension = (int(band['band']), int(band['ndg']))
        if dimension <= 0 or start != expected:
            raise ValueError('Missing, overlapping or invalid source band block')
        end = start + dimension - 1
        if start > cutoff:
            break
        if end > cutoff:
            raise ValueError('The occupied cutoff splits a source degeneracy block')
        occupied.append(band)
        expected = end + 1
        if end == cutoff:
            break
    if not occupied or expected != cutoff + 1:
        raise ValueError('Source blocks do not cover every occupied band')
    return occupied

def whole_trace(bands):
    if not bands:
        raise ValueError('An empty trace is not occupied-band evidence')
    nops = len(bands[0]['characters'])
    if not nops or any((len(b['characters']) != nops for b in bands)):
        raise ValueError('Character vectors have inconsistent operation counts')
    if not all((math.isfinite(z.real) and math.isfinite(z.imag) for b in bands for z in b['characters'])):
        raise ValueError('Nonfinite character')
    return [complex(math.fsum((b['characters'][i].real for b in bands)), math.fsum((b['characters'][i].imag for b in bands))) for i in range(nops)]

def with_fallback(original, solve, *, attempts, context, reviews=None, projector=None):

    def decompose(irrep_rows, bands, *, tolerance, energy_tolerance, occupied_band_max, window=None):
        result = original(irrep_rows, bands, tolerance=tolerance, energy_tolerance=energy_tolerance,
                          occupied_band_max=occupied_band_max, window=window)
        band_records, merged_records, multiplicities, unresolved = result
        if reviews is not None:
            used = [r for r in band_records if r.get('aggregation_status') == 'used_as_single_block']
            used += [r for r in merged_records if r.get('status') == 'matched']
            reviews.append(dict(context, character_tolerance=tolerance, local_unresolved=len([r for r in unresolved if not r.get('semimetal_cutoff')]), max_used_residual=max((r['residual'] for r in used if r.get('residual') is not None), default=None)))
        if not any((not row.get('semimetal_cutoff') for row in unresolved)):
            return result
        # A failure below a candidate multiplet must not include part of that multiplet.
        prefix = window is not None and all(r['band_end'] <= window[0] for r in unresolved)
        cutoff = window[0] if prefix else occupied_band_max
        audit = dict(context, cutoff=cutoff, character_tolerance=tolerance, energy_tolerance=energy_tolerance, original_unresolved=unresolved, original_multiplicities=multiplicities, original_status='LOCAL_MERGE_FAILED')
        attempts.append(audit)
        try:
            occupied = occupied_prefix(bands, cutoff)
            audit['covered_bands'] = sum((int(b['ndg']) for b in occupied))
            if not prefix and (context.get('boundary_gap_eV') is None or context['boundary_gap_eV'] <= energy_tolerance):
                raise ValueError('The filling boundary is not isolated at the original energy tolerance')
            target = whole_trace(occupied)
            solved = solve(irrep_rows, target, tolerance=tolerance)
            audit.update(whole_trace=[[z.real, z.imag] for z in target], decomposition=solved, occupied_source_blocks=len(occupied))
            if solved['status'] != 'matched' and projector is not None:
                try:
                    projected, binding = projector(cutoff, target)
                    solved = solve(irrep_rows, projected, tolerance=tolerance)
                    audit.update(projector=binding, dual_trace=[[z.real,z.imag] for z in projected],
                                 dual_decomposition=solved)
                except (ValueError, OSError, KeyError, AssertionError, ArithmeticError) as error:
                    audit.update(status='PROJECTOR_INPUT_REJECTED',reason=str(error))
                    return result
            if solved['status'] != 'matched':
                audit['status'] = 'WHOLE_OCCUPIED_STILL_UNRESOLVED'
                return result
            dimension = sum((int(row['dimension']) * solved['irrep_multiplicities'].get(row['label'], 0) for row in irrep_rows))
            if dimension != cutoff:
                raise ValueError('Whole-occupied representation dimension does not equal the cutoff')
        except ValueError as error:
            audit.update(status='WHOLE_OCCUPIED_GUARD_HOLD', reason=str(error))
            return result
        strategy = 'dual_basis_trace' if 'projector' in audit else 'whole_occupied_after_local_failure'
        audit.update(status='WHOLE_OCCUPIED_MATCHED', strategy=strategy, representation_dimension=dimension)
        if prefix:
            # Only replace the fully occupied prefix, not the boundary multiplet.
            verified = dict(bands[0], band=1, ndg=cutoff, first_rank=1, last_rank=cutoff,
                            characters=projected if 'projector' in audit else target,
                            irssg_labels=[], irssg_label='')
            tail = [r for r in bands if r['band'] > cutoff]
            return original(irrep_rows, [verified] + tail, tolerance=tolerance,
                            energy_tolerance=energy_tolerance, occupied_band_max=occupied_band_max, window=window)
        records = [dict(r, aggregation_status='used_in_whole_occupied_fallback') if int(r['band']) <= occupied_band_max else dict(r) for r in band_records]
        merged = [dict(r, aggregation_status='superseded_by_whole_occupied_fallback') for r in merged_records]
        merged.append(dict(solved, band_start=1, band_end=occupied_band_max, merge_strategy=strategy, aggregation_status='used_for_topology', source_bands=[b['band'] for b in occupied]))
        return (records, merged, dict(solved['irrep_multiplicities']), [])
    return decompose

def boundary_gap(electrons, block, eigenval, filling, cutoff):
    k = int(block['knum']) - 1
    up = list(eigenval.eigenvalues['up'][k, :, 0])
    collinear = int(electrons['ispin']) == 2 and (not electrons['is_noncollinear']) and (not electrons['has_soc'])
    if collinear:
        down = list(eigenval.eigenvalues['down'][k, :, 0])
        energies = sorted(up + down)
        index = filling
    else:
        energies, index = (up, cutoff)
    if not 0 < index < len(energies):
        return None
    return float(energies[index] - energies[index - 1])
