"""Electron counting for both SSG and MSG. No occupation or Fermi-energy input."""
from types import SimpleNamespace
import math
import numpy as np

POLICY = "NELECT_invariant_flag_v2"
# Existing numerical resolution of the material character workflow, never a filling rule.
RESOLUTION = 1e-4


def read_eigenval(path):
    lines = path.read_text().splitlines()
    if len(lines) < 6:
        raise ValueError('Truncated EIGENVAL header')
    nelect, nk, nb = map(int, lines[5].split())
    iterator = iter(lines[6:])
    channels = {'up': [], 'down': []}
    coordinates = []
    width = None
    try:
        for _ in range(nk):
            line = next(iterator)
            while not line.strip():
                line = next(iterator)
            coordinate = list(map(float, line.split()))
            if len(coordinate) != 4:
                raise ValueError('Invalid EIGENVAL k-point record')
            coordinates.append(coordinate)
            up, down = [], []
            for band in range(1, nb + 1):
                fields = next(iterator).split()
                if len(fields) not in (3, 5) or int(fields[0]) != band:
                    raise ValueError('Invalid EIGENVAL band record')
                if width is None:
                    width = len(fields)
                if width != len(fields):
                    raise ValueError('Inconsistent spin channels in EIGENVAL')
                up.append([float(fields[1].replace('D', 'E'))])
                if width == 5:
                    down.append([float(fields[2].replace('D', 'E'))])
            channels['up'].append(up)
            channels['down'].append(down)
    except StopIteration as error:
        raise ValueError('Truncated EIGENVAL spectrum') from error
    arrays = {key: np.asarray(value, dtype=float) for key, value in channels.items()}
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Non-finite EIGENVAL spectrum')
    if nk < 1 or nb < 1 or not np.isfinite(coordinates).all():
        raise ValueError('Invalid EIGENVAL grid')
    for value in arrays.values():
        if value.size and (np.diff(value[:, :, 0], axis=1) < 0).any():
            raise ValueError('Unordered EIGENVAL bands')
    return SimpleNamespace(nelect=nelect, nkpoints=nk, nbands=nb,
                           eigenvalues=arrays, coordinates=coordinates)


def state_count(info):
    n = info.get('nelect')
    if n is None or not math.isfinite(n) or n < 0 or int(n) != n:
        raise ValueError('Integral nonnegative OUTCAR NELECT required')
    if info.get('ispin') not in (1, 2) or any(
            type(info.get(k)) is not bool for k in ('has_soc', 'is_noncollinear')):
        raise ValueError('OUTCAR is missing ISPIN, LSORBIT or LNONCOLLINEAR')
    if info['has_soc'] or info['is_noncollinear']:
        return int(n), False
    if info['ispin'] == 2:
        return int(n), True
    if int(n) % 2:
        raise ValueError('Odd NELECT cannot be represented by spin-degenerate scalar bands')
    return int(n) // 2, False


def spectrum(info, block, eig):
    count, dual = state_count(info)
    k = int(block['knum']) - 1
    if not 0 <= k < eig.nkpoints or eig.nelect != info['nelect']:
        raise ValueError('K index or NELECT disagrees with EIGENVAL')
    if block.get('coordinate') is None:
        raise ValueError('Missing k coordinate')
    diff = np.asarray(block['coordinate']) - np.asarray(eig.coordinates[k][:3])
    if not np.isfinite(diff).all() or np.any(np.abs(diff - np.rint(diff)) > 1e-4):
        raise ValueError('fort.180 and EIGENVAL k coordinates disagree')
    if dual != bool(eig.eigenvalues['down'].size):
        raise ValueError('Spin layout differs between OUTCAR and EIGENVAL')
    up = eig.eigenvalues['up'][k, :, 0]
    if dual:
        energies = np.concatenate((up, eig.eigenvalues['down'][k, :, 0]))
    else:
        energies = up
    if count > len(energies):
        raise ValueError('Spectrum does not cover NELECT')
    return count, energies


def nominal_cutoff(electrons, block, eigenval, filling, tolerance=RESOLUTION):
    if type(filling) is not int or filling != electrons['nelect']:
        raise ValueError('Filling must equal OUTCAR NELECT')
    count, _ = spectrum(electrons, block, eigenval)
    if state_count(electrons)[1] and spin_key(block) != 'both':
        raise ValueError('Both spin channels must be counted jointly')
    return count


def spin_key(block):
    spin = (block.get('spin') or '').lower()
    if 'up' in spin and 'down' in spin:
        return 'both'
    if 'up' in spin or 'down' in spin:
        return 'up' if 'up' in spin else 'down'
    raise ValueError('Missing up/down label in a two-channel spectrum')


def indexed_bands(block, levels, offset=0):
    expected = 1
    for band in block['bands']:
        first, size = band['band'], band['ndg']
        if first != expected or size <= 0 or first + size - 1 > len(levels):
            raise ValueError('Incomplete or overlapping fort.180 bands')
        expected += size
        if not np.isfinite(band['characters']).all() or not math.isfinite(band['energy']):
            raise ValueError('Invalid fort.180 data')
        # Account for the last printed digit only for checking input provenance.
        if abs(band['energy'] - levels[first-1]) > RESOLUTION + band.get('printed_half_unit', 0.):
            raise ValueError('fort.180 energy not consistent with EIGENVAL band order')
        yield band, np.arange(offset + first - 1, offset + expected - 1)


def prepare_blocks(blocks, info, eig, signature, *, recover_from_wave=False):
    """Sort spin states jointly. Never split a measured trace or copy a missing spin."""
    _, dual = state_count(info)
    groups = {}
    for block in blocks:
        key = spin_key(block) if dual else 'scalar'
        channels = groups.setdefault(block['knum'], {})
        if key in channels and signature(channels[key]) != signature(block):
            raise ValueError('Conflicting duplicate character blocks')
        channels[key] = block
    if not groups:
        raise ValueError('No character blocks')
    for channels in groups.values():
        base = next(iter(channels.values()))
        cut, raw = spectrum(info, base, eig)
        order = np.argsort(raw, kind='stable')
        levels = raw[order]
        if dual and 'both' not in channels:
            if set(channels) != {'up', 'down'}:
                raise ValueError('One spin channel is missing')
            ranks = np.argsort(order)
            parts = []
            for key, offset in [('up', 0), ('down', eig.nbands)]:
                block = channels[key]
                spectrum(info, block, eig)
                ops = block['operation_indices']
                if sorted(ops) != sorted(base['operation_indices']):
                    raise ValueError('Incompatible operations for spin channels')
                perm = [ops.index(op) for op in base['operation_indices']]
                for band, indices in indexed_bands(block, raw[offset:offset+eig.nbands], offset):
                    parts.append((dict(band, characters=[band['characters'][i] for i in perm],
                                       source_spin=key, source_band=band['band']), ranks[indices]))
            parts.sort(key=lambda pair: int(pair[1].min()))
            base = dict(base, spin='up & down')
        else:
            if len(channels) != 1:
                raise ValueError('Cannot mix joint and separate spin traces')
            parts = list(indexed_bands(base, levels))

        # Only accumulate whole trace records. A saved sum straddling a resolved
        # boundary cannot be inverted into the band-resolved occupied trace.
        bands, seen, size = [], set(), 0
        left = right = cut
        if 0 < cut < len(levels) and levels[cut] == levels[cut-1]:
            left = int(np.searchsorted(levels, levels[cut], side='left'))
            right = int(np.searchsorted(levels, levels[cut-1], side='right'))
        for band, ranks in parts:
            low, high = int(ranks.min()), int(ranks.max())
            if not recover_from_wave and low < cut <= high and not (left <= low and high < right):
                raise ValueError('Need band-resolved characters across NELECT; re-extract from WAVECAR')
            seen.update(ranks.tolist())
            bands.append(dict(band, band=size+1, first_rank=low+1, last_rank=high+1))
            size += band['ndg']
        if not set(range(cut)).issubset(seen):
            raise ValueError('Missing occupied band characters')
        window = None
        if left < cut < right and not recover_from_wave:
            if not set(range(left, right)).issubset(seen):
                raise ValueError('Incomplete trace of candidate boundary multiplet')
            for b in bands:
                if any(b['first_rank'] <= edge < b['last_rank'] for edge in (left, right)):
                    raise ValueError('Need finer character blocks to isolate the boundary multiplet')
            window = (left, right, float(levels[cut]-levels[cut-1]))
        yield dict(base, bands=bands, window=window)


def proof(counts, dims, start, end, cutoff):
    """A factor (1 + x^d) for each actual copy, not an unbounded coin problem."""
    if not 1 <= start <= cutoff < end or not counts or set(counts) != set(dims):
        raise ValueError('Invalid boundary ranks or irrep labels')
    needed = cutoff - start + 1
    bits, size = 1, 0
    for label, multiplicity in counts.items():
        d = dims[label]
        if type(d) is not int or d < 1 or type(multiplicity) is not int or multiplicity < 1:
            raise ValueError('Invalid irrep dimension or multiplicity')
        size += d * multiplicity
        if size > end - start + 1:
            raise ValueError('Inconsistent multiplet size')
        for _ in range(multiplicity):
            bits |= bits << d
    if size != end - start + 1:
        raise ValueError('Incomplete representation dimension at NELECT')
    return dict(method=POLICY, start=start, end=end, cutoff=cutoff, required=needed,
                dimensions=dims, multiplicities=counts, attainable=bool(bits & (1 << needed)))


def verify_packed(payload):
    info = payload.get('electron_info', {})
    if info.get('filling_policy') != POLICY:
        raise ValueError('Legacy filling result: regenerate representations from NELECT')
    cutoff, _ = state_count(info)
    cuts = payload.get('semimetal_cutoffs', [])
    status = payload.get('status')
    if status not in ('ok', 'symmetry_enforced_semimetal') or bool(cuts) != (status != 'ok'):
        raise ValueError('Inconsistent filling status')
    for row in cuts:
        cert = row.get('filling_proof', {})
        if (not cert or cert.get('attainable') is not False or
                cert != proof(cert['multiplicities'], cert['dimensions'],
                              row['band_start'], row['band_end'], cutoff)):
            raise ValueError('Missing or invalid ESFD evidence')
