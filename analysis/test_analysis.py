import csv
import unittest

import numpy as np
from increment import JUDGES, key, load
from run import ROOT, audit, check_predictions, compare, prepare, probes, scores


class TestAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = prepare()
        cls.sample, cls.human, cls.orders = audit(cls.rows)

    def test_kappa(self):
        matrices = np.array(
            [
                [3, 0, 0, 0, 5, 0, 0, 0, 2],
                [0, 0, 0, 0, 0, 2, 0, 2, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
        )
        np.testing.assert_allclose(scores(matrices), [[0, 1], [1, -1], [0, np.nan]])

    def test_cluster(self):
        rows = [
            {"instruction": "same", "x": "A", "y": "B"},
            {"instruction": "same", "x": "B", "y": "B"},
        ]
        m = compare(rows, "x", "y", "test")
        self.assertEqual(m["instructions"], 1)
        self.assertTrue(np.isnan(m["disagreement_low"]))

    def test_dataset(self):
        rows = self.rows
        self.assertEqual(len(rows), 10463)
        self.assertEqual(len({r["instruction"] for r in rows}), 805)
        self.assertEqual(sum(r["GPT4"] != r["Claude"] for r in rows), 2471)
        self.assertTrue(
            all((r["GPT4"] == r["Claude"] == "TIE") == r["identical"] for r in rows)
        )

    def test_predictions(self):
        data = {"one": {"length": "A"}}
        row = {"id": "one", "verdict": "A"}
        for invalid in ([], [row, row], [dict(row, verdict="B")]):
            with self.assertRaises(ValueError):
                check_predictions(data, invalid, "length")

    def test_human_votes(self):
        (pooled,) = [r for r in self.human if r["scope"] == "core_pooled"]
        self.assertIsNone(pooled["kappa"])
        self.assertEqual((pooled["differences"], pooled["pairs"]), (53, 120))
        self.assertEqual(sum(r["scope"] == "core" for r in self.human), 6)
        self.assertEqual(
            {
                r["left"]: (r["pairs"], r["differences"])
                for r in self.human
                if r["scope"] == "core_majority"
            },
            {"GPT4": (14, 1), "Claude": (14, 3), "length": (14, 5)},
        )
        self.assertEqual(
            [(r["first"], r["n"]) for r in self.orders], [(17, 46), (25, 66)]
        )

    def test_increment_source(self):
        source = {key(r): r for r in self.rows}
        audit_keys = {key(r) for r in self.sample}
        for row in load():
            self.assertNotIn(key(row), audit_keys)
            for field in (*JUDGES, "category"):
                self.assertEqual(row[field], source[key(row)][field], row["id"])

    def test_full_metrics(self):
        result = compare(self.rows, "GPT4", "Claude", "all")
        self.assertAlmostEqual(result["kappa"], 0.58594494)
        self.assertAlmostEqual(result["disagreement"], 2471 / 10463)
        self.assertEqual(result["kappa_valid"], 5000)
        self.assertEqual(sum(r["len_B"] == 0 for r in self.rows), 2)

    def test_reference_probes(self):
        actual = {
            (r["judge"].lower(), r["probe"]): r for r in probes(self.sample, "audit")
        }
        self.assertEqual(len(actual), 4)
        with (ROOT / "audit/probe_results.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                result = actual[
                    r["probe"].split("_")[-1],
                    "longer" if r["probe"].startswith("longer") else "output_1",
                ]
                self.assertEqual(r["n"], str(result["n"]))
                self.assertAlmostEqual(
                    float(result["share"]), float(r["value"]), delta=0.0005
                )


if __name__ == "__main__":
    unittest.main()
