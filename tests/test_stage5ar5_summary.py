"""Reconcile all 5A-R.5 comparisons, budgets and final pair counts using only Git tables."""

import csv
import unittest
from pathlib import Path

import numpy as np

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage4k8 import ORDER

BASE = Path(__file__).resolve().parents[1] / "summaries"
METHODS = ("fresh_cycle", "cycle", "fresh", "mixed")


def rows(name):
    with (BASE / f"stage-{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    def setUp(self):
        self.data = {(int(r["seed"]), r["arm"]): r for r in rows("5ar5-scores")}
        self.assertEqual(set(self.data), {(s, a) for s in DEV.seeds for a in METHODS})

    def test_shared_grids(self):
        base = {int(r["seed"]): r for r in rows("5a6-metrics") if r["arm"] == "hard"}
        first = {
            int(r["seed"]): r
            for r in rows("5a6-checkpoints")
            if r["arm"] == "cycle" and r["event"] == "first"
        }
        for (s, arm), r in self.data.items():
            g = {t: int(base[s][f"a{t}"]) for t in (0, 50, 100)}
            g.update({t: int(r[f"a{t}"]) for t in (150, 200)})
            self.assertEqual(g[200] + sum(int(r[x]) for x in ("collision", "emergency", "timeout")), 100)
            self.assertEqual(int(r["kept"]) + int(r["recovered"]), g[200])
            self.assertEqual(int(r["kept"]) + int(r["lost"]), int(r["a175"]))
            for grid in (5, 6, 7):
                if grid == 6:
                    g[175] = int(r["a175"])
                if grid == 7:
                    g[int(first[s]["step"]) / 1000] = int(first[s]["arrived"])
                ts = sorted(g)
                self.assertAlmostEqual(
                    sum((g[a] + g[b]) * (b - a) / 400 for a, b in zip(ts, ts[1:])), float(r[f"auc{grid}"])
                )

    def test_all_contrasts(self):
        draws = np.random.default_rng(46001).integers(8, size=(10000, 8))
        records = rows("5ar5-comparisons")
        self.assertEqual(len(set((r["comparison"], r["metric"]) for r in records)), 50)
        for row in records:
            values = []
            for s in ORDER:
                f, m, x, y = [float(self.data[s, a][row["metric"]]) for a in METHODS]
                v = {
                    "original": m - f,
                    "shuffled": y - x,
                    "interaction": (y - x) - (m - f),
                    "fresh_order": x - f,
                    "mixed_order": y - m,
                }[row["comparison"]]
                self.assertAlmostEqual(v, float(row[str(s)]))
                values.append(v)
            v = np.array(values)
            self.assertEqual(int(row["positive"]), int((v > 0).sum()))
            self.assertEqual(int(row["negative"]), int((v < 0).sum()))
            lo, hi = np.quantile(v[draws].mean(axis=1), [0.025, 0.975])
            np.testing.assert_allclose(
                [v.mean(), lo, hi], [float(row[k]) for k in ("mean", "low", "high")], atol=1e-10
            )

    def test_outcomes(self):
        pairs = rows("5ar5-pairs")
        self.assertEqual(len({(r["seed"], r["original"], r["event"]) for r in pairs}), 32)
        for r in pairs:
            left, right = [self.data[int(r["seed"]), r[k]] for k in ("original", "shuffled")]
            fields = (
                {"A": "a200", "C": "collision", "E": "emergency", "T": "timeout"}
                if r["event"] == "final"
                else {"A": "a175"}
            )
            for a, k in fields.items():
                self.assertEqual(sum(int(r[a + b]) for b in "ACET"), int(left[k]))
                self.assertEqual(sum(int(r[b + a]) for b in "ACET"), int(right[k]))
            self.assertEqual(sum(int(r[a + b]) for a in "ACET" for b in "ACET"), 100)

    def test_training_cost(self):
        resources = rows("5ar5-resources")
        self.assertEqual(len(resources), 16)
        doses = {(r["seed"], r["arm"]): r for r in rows("5ar5-doses")}
        self.assertEqual(len(doses), 32)
        for r in resources:
            dose = doses[r["seed"], r["arm"]]
            self.assertEqual(int(r["controls"]), 70000)
            self.assertEqual(int(r["simulation"]), 70000 + int(r["resets"]) + int(r["restore"]))
            self.assertEqual(int(r["H_steps"]), 7500 if r["arm"] == "mixed" else 0)
            self.assertEqual(int(r["B_steps"]) + int(r["H_steps"]), 15000)
            self.assertEqual(int(r["reads"]), int(r["B_reads"]) + int(r["H_reads"]))
            self.assertGreaterEqual(min(int(r["common_" + k]) for k in ("low", "middle", "high")), 8)
            for k in ("visits", "early", "B_steps", "B_reads"):
                self.assertEqual(dose[k], r[k])
        self.assertEqual(sum(int(r["simulation"]) for r in resources), 1817539)
