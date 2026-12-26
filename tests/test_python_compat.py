"""Parity checks for standard-library and SymPy adapters across CPython ABIs."""
from itertools import product
from pathlib import Path
from unittest import TestCase

from sympy import Matrix, ZZ, zeros
from sympy.matrices.normalforms import smith_normal_form
from sympy.polys.matrices import DomainMatrix
from tqc import _compat
from tqc._smith import smith_normal_decomp
from tqc._sympy114 import smith_normal_decomp as backport


class CompatibilityTests(TestCase):
    def test_canonical_spin_lifts(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from irssg.engine.matcher.standard_groups import canonical_lifts

        angles = np.arange(12) * (np.pi / 6)
        matrices = Rotation.from_euler("z", angles[:, None]).as_matrix()
        ops = [{"U": sign * r, "R": np.eye(3)} for sign in (1, -1) for r in matrices]
        signs, anti, _, lifts = canonical_lifts(ops, return_matrices=True)
        self.assertEqual(anti.tolist(), [False] * 12 + [True] * 12)
        self.assertEqual(signs[12, 12], -1)  # Spin-1/2 time reversal squares to -1.
        for i, angle in enumerate(angles):
            theta = angle if angle <= np.pi else angle - 2 * np.pi
            spinor = np.diag(np.exp(np.array([-1j, 1j]) * theta / 2))
            np.testing.assert_allclose(lifts[i], spinor, atol=1e-12, rtol=0)
            np.testing.assert_allclose(lifts[i + 12], spinor @ [[0, -1], [1, 0]], atol=1e-12, rtol=0)

    def test_strict_zip(self):
        for func in (_compat.strict_zip, _compat._strict_zip):
            self.assertEqual(list(func([], [])), [])
            self.assertEqual(list(func([None], iter([5]))), [(None, 5)])
            for args in (([], [1]), ([1], []), ([1], [2], [3, 4])):
                with self.assertRaises(ValueError):
                    list(func(*args))

    def test_integer_operations(self):
        self.assertEqual((_compat.gcd(), _compat.lcm()), (0, 1))
        for left, right in product(range(-6, 7), repeat=2):
            self.assertEqual(_compat.gcd(left, right, 0) * _compat.lcm(left, right), abs(left * right))
        self.assertEqual(_compat.lcm(-3, 12, 5), 60)
        self.assertEqual(_compat.gcd(-16, 32, 24), 8)

    def test_paths(self):
        root = Path("sample")
        self.assertTrue(_compat.is_relative_to(root, root))
        self.assertTrue(_compat.is_relative_to(root / "file", root))
        self.assertFalse(_compat.is_relative_to(Path("sample2"), root))

    def test_smith_transforms(self):
        matrices = [zeros(0, 3), zeros(3, 0), zeros(3, 2), Matrix([[2, 0], [0, 3]]),
                    Matrix([[0, 0, -7], [2, 4, 6]]), Matrix([[0, -2], [0, 4], [0, 0]])]
        matrices += [Matrix(2, 2, entries) for entries in product((-2, 0, 3), repeat=4)]
        for m in matrices:
            with self.subTest(matrix=m):
                d, u, v = smith_normal_decomp(m, domain=ZZ)
                self.assertEqual(d, u * m * v)
                self.assertEqual(abs(u.det()), 1)
                self.assertEqual(abs(v.det()), 1)
                reference = smith_normal_form(m, domain=ZZ)
                self.assertEqual(d.applyfunc(abs), reference.applyfunc(abs))
                data = DomainMatrix.from_Matrix(m).convert_to(ZZ)
                self.assertEqual((d, u, v), tuple(x.to_Matrix() for x in backport(data)))
