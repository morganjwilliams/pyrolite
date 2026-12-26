import unittest
from pathlib import Path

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


    def test_published_values(self):
        """Check values which can be read directly from the cited tables."""
        for name, expected in {
            "GLOSS2_P2014": {"Zr": 128.5, "Ba": 786.2, "La": 29.1},
            "D-DMM_WH2005": {"Rb": 0.02, "Nd": 0.483, "Sr": 6.092},
            "E-DMM_WH2005": {"Rb": 0.108, "Nd": 0.703, "Sr": 9.718},
            "Chondrite_MS95": {"N": 3180, "P": 1080},
            "EMORB_Gale2013": {"Y": 26.6, "Zr": 110.1},
            "MCC_RG2014": {"B": 17, "Cr": 76, "Ta": 0.6},
            "BCC_RG2003": {"N": 56},
            "BCC_RG2014": {"N": 56},
            "LCC_RG2003": {"N": 34},
            "LCC_RG2014": {"N": 34},
            "UCC_RG2014": {"N": 83},
        }.items():
            composition = get_reference_composition(name)
            for var, value in expected.items():
                with self.subTest(name=name, var=var):
                    self.assertAlmostEqual(float(composition[var]), value)


class TestUpdateReferenceDataBase(unittest.TestCase):
    def test_default(self):
        update_database()
        self.assertTrue(Path(__dbfile__).exists())


if __name__ == "__main__":
    unittest.main()
