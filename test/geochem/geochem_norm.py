import unittest
from pathlib import Path

import pandas as pd

from pyrolite.geochem.norm import (
    Composition,
    __dbfile__,
    all_reference_compositions,
    get_reference_composition,
    get_reference_files,
    update_database,
)


class TestComposition(unittest.TestCase):
    def setUp(self):
        self.filename = get_reference_files()[-1]

    def test_default(self):
        C = Composition(self.filename)
        self.assertTrue(hasattr(C, "comp"))
        self.assertTrue(hasattr(C, "units"))
        self.assertTrue(hasattr(C, "units"))

    def test_describe(self):
        C = Composition(self.filename)
        desc = C.describe()
        self.assertIsInstance(desc, str)
        self.assertIn(C.name, desc)
        if C.doi is not None:
            self.assertIn("doi", desc)

    def test_str(self):
        C = Composition(self.filename)
        s = str(C)
        self.assertIsInstance(s, str)
        self.assertIn("Model of", s)

    def test_repr(self):
        C = Composition(self.filename)
        s = repr(C)
        self.assertIn("Composition(", s)

    def test_reuse_reference_after_unit_conversion(self):
        reference = Composition(
            {"value": {"La": 2.0, "SiO2": 5.0}, "units": {"La": "ppm", "SiO2": "wt%"}}
        ).set_units("ppm")
        sample = pd.Series({"La": 6.0, "SiO2": 100_000.0})

        normalized = sample.pyrochem.normalize_to(reference, units="ppm")

        self.assertAlmostEqual(normalized["La"], 3.0)
        self.assertAlmostEqual(normalized["SiO2"], 2.0)
        self.assertAlmostEqual(reference.set_units("wt%")["La"], 0.0002)
        self.assertAlmostEqual(reference["SiO2"], 5.0)
        self.assertEqual(reference.units.to_dict(), {"La": "wt%", "SiO2": "wt%"})


class TestGetReferenceFiles(unittest.TestCase):
    def test_default(self):
        out = get_reference_files()
        self.assertIsInstance(out, list)
        self.assertTrue(len(out) > 5)
        self.assertIn("CH_PalmeONeill2014", [i.stem for i in out])


class TestGetAllReferenceCompositions(unittest.TestCase):
    def test_default(self):
        refs = all_reference_compositions()
        self.assertIsInstance(refs, dict)
        self.assertIn("Chondrite_PON", refs)


class TestGetReferenceComposition(unittest.TestCase):
    def test_default(self):
        rc = "Chondrite_PON"
        out = get_reference_composition(rc)
        self.assertIsInstance(out, Composition)


class TestUpdateReferenceDataBase(unittest.TestCase):
    def test_default(self):
        update_database()
        self.assertTrue(Path(__dbfile__).exists())


if __name__ == "__main__":
    unittest.main()
