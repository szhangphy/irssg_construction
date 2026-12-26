"""Regression tests for point-group naming, using the installed module."""
import builtins
import math
import unittest
from unittest.mock import patch

from irssg.ssg import eqvpg2label as pg

# IUCr International Tables correspondence; IRSSG uses C3i as the S6 alias.
CRYSTAL_PAIRS = (
    ("1", "C1"), ("-1", "Ci"), ("2", "C2"), ("m", "Cs"),
    ("2/m", "C2h"), ("222", "D2"), ("mm2", "C2v"), ("mmm", "D2h"),
    ("4", "C4"), ("-4", "S4"), ("4/m", "C4h"), ("422", "D4"),
    ("4mm", "C4v"), ("-42m", "D2d"), ("4/mmm", "D4h"),
    ("3", "C3"), ("-3", "C3i"), ("32", "D3"), ("3m", "C3v"),
    ("-3m", "D3d"), ("6", "C6"), ("-6", "C3h"), ("6/m", "C6h"),
    ("622", "D6"), ("6mm", "C6v"), ("-6m2", "D3h"), ("6/mmm", "D6h"),
    ("23", "T"), ("m-3", "Th"), ("432", "O"), ("-43m", "Td"), ("m-3m", "Oh"),
)

def rz(angle):
    import numpy as np
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

def matrix_key(matrix):
    return tuple(matrix.round(8).reshape(-1))

def generated_powers(generator, bound):
    import numpy as np
    result = set()
    current = np.eye(3)
    for _ in range(bound):
        key = matrix_key(current)
        if key in result:
            return result
        result.add(key)
        current = current @ generator
    raise AssertionError("Generator did not return to identity")

class PointGroupConversionTests(unittest.TestCase):
    def test_all_32_crystal_groups_in_both_directions(self):
        for hm, sch in CRYSTAL_PAIRS:
            with self.subTest(hm=hm, sch=sch):
                self.assertEqual(pg.hm_to_schoenflies(hm), sch)
                self.assertEqual(pg.schoenflies_to_hm(sch), hm)
                self.assertEqual(pg.get_std_pg(hm), (hm, sch))
                self.assertEqual(pg.get_std_pg(sch), (hm, sch))

    def test_supported_names_are_independent_of_pymatgen(self):
        original_import = builtins.__import__
        def without_pymatgen(name, *args, **kwargs):
            if name.startswith("pymatgen"):
                raise ImportError("optional parser deliberately unavailable")
            return original_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=without_pymatgen):
            for hm, sch in CRYSTAL_PAIRS:
                self.assertEqual(pg.hm_to_schoenflies(hm), sch)
                self.assertEqual(pg.schoenflies_to_hm(sch), hm)

    def test_crystal_settings_and_bar_notation(self):
        aliases = {
            "-4m2": "D2d", "-62m": "D3h", "2mm": "C2v", "m2m": "C2v",
            "31m": "C3v", "3m1": "C3v", "312": "D3", "321": "D3",
            "-31m": "D3d", "-3m1": "D3d", "m3m": "Oh",
            "4bar2m": "D2d", "bar4m2": "D2d", "8bar": "S8", "bar8": "S8",
            "12bar": "S12", "14bar": "C7h", " 4 / m m m ": "D4h",
        }
        for hm, sch in aliases.items():
            with self.subTest(hm=hm):self.assertEqual(pg.hm_to_schoenflies(hm), sch)

    def test_noncrystal_improper_rotation_names(self):
        pairs = {
            "-5": "S10", "-7": "S14", "-9": "S18", "-11": "S22",
            "-8": "S8", "-12": "S12", "-16": "S16", "-20": "S20", "-24": "S24",
            "-10": "C5h", "-14": "C7h", "-18": "C9h", "-22": "C11h",
        }
        for hm, sch in pairs.items():
            with self.subTest(hm=hm, sch=sch):
                self.assertEqual(pg.hm_to_schoenflies(hm), sch)
                self.assertEqual(pg.schoenflies_to_hm(sch), hm)

    def test_improper_rotation_conversion_preserves_the_matrix_group(self):
        import numpy as np
        mirror = np.diag([1.0, 1.0, -1.0])
        for n in range(1, 65):
            with self.subTest(n=n):
                hm = pg.schoenflies_to_hm(f"S{n}")
                sch_generator = rz(2 * math.pi / n) @ mirror
                hm_generator = mirror if hm == "m" else -rz(2 * math.pi / int(hm[1:]))
                self.assertEqual(generated_powers(sch_generator, 2*n+1),
                                 generated_powers(hm_generator, 4*n+1))

    def test_dihedral_improper_axis_parity_and_settings(self):
        aliases = {
            "-82m": "D4d", "-8m2": "D4d", "-122m": "D6d", "-12m2": "D6d",
            "-102m": "D5h", "-10m2": "D5h", "-142m": "D7h", "-14m2": "D7h",
            "-5m": "D5d", "-7m": "D7d", "-9m": "D9d", "-11m": "D11d",
            "-5m2": "D5d", "-52m": "D5d", "-3m2": "D3d",
        }
        for hm, sch in aliases.items():
            with self.subTest(hm=hm):self.assertEqual(pg.hm_to_schoenflies(hm), sch)
        self.assertEqual(pg.schoenflies_to_hm("D4d"), "-82m")
        self.assertEqual(pg.schoenflies_to_hm("D5h"), "-10m2")

    def test_finite_axial_families_through_order_24(self):
        for n in range(2, 25):
            for family in ("C", "Cv", "Ch", "D", "Dh", "Dd"):
                sch = family[0]+str(n)+family[1:]
                with self.subTest(sch=sch):
                    hm = pg.schoenflies_to_hm(sch)
                    # HM 23 denotes tetrahedral T; explicit C23 stays cyclic.
                    if sch == "C23":
                        self.assertEqual(hm, "23")
                        self.assertEqual(pg.get_std_pg(sch), ("23", "C23"))
                    else:self.assertEqual(pg.hm_to_schoenflies(hm), sch)

    def test_cyclic_23_does_not_replace_tetrahedral_23(self):
        rotations = [rz(2 * math.pi * j / 23) for j in range(23)]
        self.assertEqual(pg.hm_to_schoenflies("23"), "T")
        self.assertEqual(pg.normalize_eqv_pg_label("23"), "23")
        self.assertEqual(pg.normalize_eqv_pg_label("23", rotations), "C23")
        self.assertEqual(pg.normalize_eqv_pg_label("C23"), "C23")

    def test_redundant_low_order_names(self):
        aliases = {"S2": "-1", "S6": "-3", "C1h": "m", "C1v": "m",
                   "D1": "2", "D1h": "mm2", "D1d": "2/m"}
        for sch, hm in aliases.items():
            with self.subTest(sch=sch):
                self.assertEqual(pg.schoenflies_to_hm(sch), hm)
                self.assertEqual(pg.normalize_eqv_pg_label(sch), hm)

    def test_icosahedral_groups(self):
        for hm, sch in (("532", "I"), ("-5-3m", "Ih"), ("m-3-5", "Ih"), ("m-35", "Ih")):
            self.assertEqual(pg.hm_to_schoenflies(hm), sch)
            self.assertEqual(pg.hm_to_schoenflies(pg.schoenflies_to_hm(sch)), sch)

    def test_invalid_group_orders_and_suffixes(self):
        for sch in ("C0", "C0v", "S0", "D0", "S4v", "S6h", "C4d", "D4i", "garbage"):
            with self.subTest(sch=sch), self.assertRaises(KeyError):
                pg.schoenflies_to_hm(sch)
        for hm in ("0", "-0", "0m", "0/m", "022", "garbage"):
            with self.subTest(hm=hm), self.assertRaises(KeyError):
                pg.hm_to_schoenflies(hm)

    def test_empty_and_non_string_inputs(self):
        for converter in (pg.hm_to_schoenflies, pg.schoenflies_to_hm):
            with self.assertRaises(ValueError):converter(None)
            for value in ("", "  ", 14, []):
                with self.subTest(value=value), self.assertRaises(KeyError):converter(value)

if __name__ == "__main__":
    unittest.main()
