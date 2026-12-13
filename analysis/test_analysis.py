import csv
import unittest

import numpy as np
from run import OUT, ROOT, compare, prepare, scores


class TestAnalysis(unittest.TestCase):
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
        rows = prepare()
        self.assertEqual(len(rows), 10463)
        self.assertEqual(len({r["instruction"] for r in rows}), 805)
        self.assertEqual(sum(r["GPT4"] != r["Claude"] for r in rows), 2471)
        self.assertTrue(
            all((r["GPT4"] == r["Claude"] == "TIE") == r["identical"] for r in rows)
        )

    def test_reference_probes(self):
        with (OUT / "probes.csv").open(encoding="utf-8-sig") as f:
            actual = {
                (r["judge"].lower(), r["probe"]): r
                for r in csv.DictReader(f)
                if r["scope"] == "audit"
            }
        with (ROOT / "audit/probe_results.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                result = actual[
                    r["probe"].split("_")[-1],
                    "longer" if r["probe"].startswith("longer") else "output_1",
                ]
                self.assertEqual(r["n"], result["n"])
                self.assertAlmostEqual(
                    float(result["share"]), float(r["value"]), delta=0.0005
                )


if __name__ == "__main__":
    unittest.main()
