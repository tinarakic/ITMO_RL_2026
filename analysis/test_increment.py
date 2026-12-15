import unittest
from collections import Counter

from increment import JUDGES, compare, index, load, paired, slices


class TestIncrement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load()

    def test_coverage(self):
        self.assertEqual(len(self.rows), 140)
        self.assertEqual(len({r["instruction"] for r in self.rows}), 133)
        self.assertEqual(Counter(r["human"] for r in self.rows), {"A": 51, "B": 55, "TIE": 34})
        self.assertEqual(len(dict(slices(self.rows))["identical=False"]), 126)

    def test_bad_ids(self):
        for rows in ([{"id": "x"}] * 2, [], [{"id": "y"}]):
            with self.assertRaises(ValueError):
                index(rows, {"x"})

    def test_agreement(self):
        for judge, hits, kappa in zip(JUDGES, (90, 86, 82), (0.435211, 0.392381, 0.340374)):
            m = compare(self.rows, judge, "human", "all")
            self.assertEqual(m["differences"], 140 - hits)
            self.assertAlmostEqual(m["kappa"], kappa, places=6)
            self.assertEqual(m["instructions"], 133)

    def test_paired(self):
        result = paired(self.rows, "GPT4", "length")
        self.assertEqual((result["left_only"], result["right_only"]), (16, 8))
        self.assertAlmostEqual(result["agreement_delta"], 8 / 140)
        self.assertLess(result["low"], 0)
        self.assertGreater(result["high"], 0)
