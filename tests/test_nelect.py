"""Independent tests for the occupied-subspace boundary."""
import itertools
import unittest
from types import SimpleNamespace
import numpy as np

from irssg import electron_filling as f, tqc_band_reps as b


def info(n, mode='soc'):
    return dict(nelect=n, ispin=2 if mode == 'collinear' else 1,
                has_soc=mode == 'soc', is_noncollinear=mode == 'noncollinear',
                filling_policy=f.POLICY)


def eig(n, energies, other=()):
    return SimpleNamespace(nelect=n, nkpoints=1, nbands=len(energies),
                           coordinates=[[0., 0., 0., 1.]],
                           eigenvalues={'up': np.array(energies, float).reshape(1, -1, 1),
                                        'down': np.array(other, float).reshape(1, -1, 1)})


def band(first, n, energy, chars):
    return dict(band=first, ndg=n, energy=energy, characters=chars,
                irssg_label='', irssg_labels=[])


def block(bands, spin=None):
    return dict(knum=1, coordinate=[0., 0., 0.], bands=bands, spin=spin,
                operation_indices=[1, 2])


def prepared(data, blocks, levels):
    return next(f.prepare_blocks(blocks, data, levels, b._block_signature))


def resolve(rows, ctx, cut):
    return b._decompose_bands_with_local_merge(
        rows, ctx['bands'], tolerance=.01, occupied_band_max=cut,
        energy_tolerance=.01, window=ctx['window'])


one = [dict(label='a', dimension=1, characters=[1, 1]),
       dict(label='b', dimension=1, characters=[1, -1])]
two = [dict(label='c', dimension=2, characters=[2, 0])]


class ElectronFilling(unittest.TestCase):
    def test_bounded_exact(self):
        tests = 0
        for length in range(1, 7):
            for ds in itertools.combinations_with_replacement(range(1, 7), length):
                counts = {str(i): ds.count(i) for i in set(ds)}
                dims = {k: int(k) for k in counts}
                expected = {sum(ds[i] for i in range(length) if mask >> i & 1)
                            for mask in range(1 << length)}
                for r in range(1, sum(ds)):
                    p = f.proof(counts, dims, 8, 7+sum(ds), 7+r)
                    self.assertEqual(p['attainable'], r in expected, (ds, r))
                    tests += 1
        print('independent brute-force comparisons:', tests)

    def test_bounds(self):
        self.assertFalse(f.proof({'a': 1, 'b': 1}, {'a': 1, 'b': 3}, 1, 4, 2)['attainable'])
        self.assertTrue(f.proof({'a': 2}, {'a': 2}, 1, 4, 2)['attainable'])
        for args in [({'a': 2}, {'a': 1}, 1, 3, 1), ({'a': 1}, {'a': 2}, 1, 2, 2),
                     ({'a': -1}, {'a': 2}, 1, 2, 1), ({'a': 2}, {'a': 1.5}, 1, 3, 2)]:
            self.assertRaises(ValueError, f.proof, *args)

    def test_common_entry(self):
        import inspect
        args = inspect.signature(b.match_band_representations).parameters
        for name in ('attempts', 'reviews'):
            self.assertIn(name, args)
    def test_counts(self):
        for mode in ['soc', 'noncollinear', 'collinear']:
            self.assertEqual(f.state_count(info(5, mode))[0], 5)
        self.assertEqual(f.state_count(info(4, 'scalar'))[0], 2)
        for data in [info(3, 'scalar'), info(1.01), info(-1), info(None), dict(ispin=1)]:
            self.assertRaises(ValueError, f.state_count, data)

    def test_two_channels_unequal(self):
        up = block([band(1, 1, -3, [1, 1]), band(2, 1, -2, [1, 1])], 'up')
        dn = block([band(1, 1, -1, [1, -1]), band(2, 1, 0, [1, -1])], 'down')
        data, levels = info(2, 'collinear'), eig(2, [-3, -2], [-1, 0])
        ctx = prepared(data, [dn, up, dn], levels)
        self.assertEqual(resolve(one, ctx, 2)[2], {'a': 2})
        self.assertRaises(ValueError, prepared, data, [up], levels)
        self.assertRaises(ValueError, f.nominal_cutoff, data, ctx, levels, 1)
        self.assertRaises(ValueError, prepared, data, [up, dn], eig(1, [-3, -2], [-1, 0]))

    def test_legacy_energy_printing(self):
        trace = dict(band(1, 1, -73.20, [1, 1]), printed_half_unit=.005)
        ctx = prepared(info(1), [block([trace])], eig(1, [-73.203, -73.201]))
        self.assertIsNone(ctx['window'])
    def test_wrong_spectrum(self):
        self.assertRaises(ValueError, prepared, info(1),
                          [block([band(1, 1, -1, [1, 1])])], eig(1, [0., 1.]))
    def test_spin_tie(self):
        up = block([band(1, 1, 0, [1, 1])], 'up')
        dn = block([band(1, 1, 0, [1, -1])], 'down')
        ctx = prepared(info(1, 'collinear'), [dn, up], eig(1, [0], [0]))
        with self.assertRaisesRegex(ValueError, 'not an ESFD certificate'):
            resolve(one, ctx, 1)
        self.assertTrue(resolve(two, ctx, 1)[3][0]['semimetal_cutoff'])

    def test_old_merged_split_levels(self):
        data = info(1)
        old = block([band(1, 2, 0., [2, 0])])
        with self.assertRaisesRegex(ValueError, 'band-resolved'):
            prepared(data, [old], eig(1, [0., .009]))
        for gap in (.009, .000001):
            fresh = block([band(1, 1, 0., [1, -1]), band(2, 1, gap, [1, 1])])
            ctx = prepared(data, [fresh], eig(1, [0., gap]))
            out = resolve(one, ctx, 1)
            self.assertEqual(out[2:], ({'b': 1}, []))

    def test_complete_not_first_partial_sum(self):
        data = info(1)
        ctx = prepared(data, [block([band(1, 1, 0, [1, .4]), band(2, 1, 0, [1, -.4]),
                                     band(3, 1, 0, [1, 1])])], eig(1, [0., 0., 0.]))
        with self.assertRaisesRegex(ValueError, 'not an ESFD certificate'):
            resolve(two + one[:1], ctx, 1)

    def test_no_false_positive_on_failed_match(self):
        ctx = prepared(info(1), [block([band(1, 2, 0, [2, .8])])], eig(1, [0, 0]))
        self.assertRaises(ValueError, resolve, two, ctx, 1)
        self.assertRaises(ValueError, prepared, info(1),
                          [block([band(1, 1, 0, [1, .4])])], eig(1, [0, 0]))

    def test_irreducible_and_reducible(self):
        for mode in ['soc', 'noncollinear']:
            data = info(1, mode)
            ctx = prepared(data, [block([band(1, 2, 0., [2, 0])])], eig(1, [0., 0.]))
            evidence = resolve(two, ctx, 1)[3]
            self.assertTrue(evidence[0]['semimetal_cutoff'])
            packed = dict(electron_info=data, status='symmetry_enforced_semimetal',
                          semimetal_cutoffs=evidence)
            f.verify_packed(packed)
            evidence[0]['filling_proof']['required'] = 0
            self.assertRaises(ValueError, f.verify_packed, packed)
            with self.assertRaisesRegex(ValueError, 'not an ESFD certificate'):
                resolve(one, ctx, 1)
        self.assertRaises(ValueError, f.verify_packed, dict(status='symmetry_enforced_semimetal'))

    def test_occupation_fields_unused(self):
        for record in ('1 -2 0', '1 -2 1', '1 -2 N/A', '1 -2 -1 0 0', '1 -2 -1 1 1'):
            obj = SimpleNamespace(read_text=lambda: '\n'*5+'1 1 1\n\n0 0 0 1\n'+record)
            levels = f.read_eigenval(obj)
            self.assertEqual(levels.eigenvalues['up'].item(), -2.)

    def test_reordered_character_dimension(self):
        self.assertEqual(b._irrep_dimension([0, 1j, 2]), 2)
        self.assertRaises(ValueError, b._irrep_dimension, [])

if __name__ == '__main__':
    unittest.main(verbosity=2)
