"""Recalculate the registered statistics with only Git tables, without SUMO or checkpoints."""

import csv
import unittest
from pathlib import Path

import numpy as np

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage4k8 import METHODS as OLD, ORDER

MIXED = ("cycle", "window", "continuous")
ROOT = Path(__file__).resolve().parents[1]/"summaries"


def table(name):
    with (ROOT/("stage-"+name+".csv")).open(encoding="utf8") as file:
        return list(csv.DictReader(file))


class DrivingEvidence(unittest.TestCase):
    def setUp(self):
        rows = table("5a6-metrics")
        self.m = {(int(r["seed"]), r["arm"]): r for r in rows}
        self.assertEqual(len(rows), 104)
        self.assertEqual(set(self.m), {(s, m) for s in DEV.seeds for m in (*OLD, *MIXED)})
        self.assertEqual([r for r in rows if r["arm"] in OLD], table("4k7-metrics"))

    def test_grid_and_transitions(self):
        def count(row, keys):
            return sum(int(row[k]) for k in keys)
        checks = table("5a6-checkpoints")
        self.assertEqual(len(checks), 96)
        self.assertEqual(sum(int(r["formal"]) for r in checks), 48)
        for row in checks:
            arm = self.m[int(row["seed"]), row["arm"]]
            self.assertEqual(count(row, ("arrived", "collision", "emergency", "timeout")), 100)
            self.assertEqual(row["formal"] == "1", row["step"] in ("150000", "200000"))
            if row["formal"] == "1":
                self.assertEqual(row["arrived"], arm["a"+row["step"][:-3]])
        trs = table("5a6-transitions")
        self.assertEqual([r for r in trs if r["arm"] in OLD], table("4k7-transitions"))
        self.assertEqual(len(trs), 312)
        for r in trs:
            arm = self.m[int(r["seed"]), r["arm"]]
            self.assertEqual(count(r, [i+j for i in "ACET" for j in "ACET"]), 100)
            self.assertEqual(count(r, ["A"+j for j in "ACET"]), int(arm["a"+r["start"][:-3]]))
            self.assertEqual(count(r, [j+"A" for j in "ACET"]), int(arm["a"+r["end"][:-3]]))
            if r["start"] == "100000" and r["end"] == "200000":
                self.assertEqual(r["AA"], arm["kept"])
                self.assertEqual(count(r, ["CA", "EA", "TA"]), int(arm["recovered"]))
        for (seed, name), row in self.m.items():
            self.assertEqual(count(row, ("a200", "collision", "emergency", "timeout")), 100)
            points = [int(row["a"+str(t//1000)]) for t in DEV.grid]
            self.assertEqual(sum(w*y for w, y in zip((1, 2, 2, 2, 1), points))/8, float(row["auc"]))
            if name in MIXED:
                self.assertEqual(points[:3], [int(self.m[seed, "hard"][k]) for k in ("a0", "a50", "a100")])

    def test_seed_bootstrap(self):
        contrasts = table("5a6-contrasts")
        self.assertEqual(len(contrasts), 33)
        self.assertEqual([r["comparison"] for r in contrasts if r["kind"] == "primary"], ["continuous-cycle"])
        idx = np.random.default_rng(46001).integers(8, size=(10000, 8))
        paired = table("5a6-differences")
        self.assertEqual(len(paired), 264)
        lookup = {(r["comparison"], int(r["seed"])): r for r in paired}
        for r in contrasts:
            a, b = r["comparison"].split("-")
            for col in ("auc", "a150", "a200", "collision", "emergency", "timeout"):
                diff = np.array([float(self.m[s, a][col])-float(self.m[s, b][col]) for s in ORDER])
                self.assertEqual(diff.tolist(), [float(lookup[r["comparison"], s][col]) for s in ORDER])
                self.assertEqual(diff.mean(), float(r[col]))
                lo, hi = np.quantile(diff[idx].mean(axis=1), [.025, .975])
                self.assertAlmostEqual(lo, float(r[col+"_lo"]))
                self.assertAlmostEqual(hi, float(r[col+"_hi"]))
                if col == "auc":
                    self.assertEqual(sum(diff > 0), int(r["wins"]))
                    self.assertEqual(sum(diff == 0), int(r["ties"]))
            if r["kind"] == "primary":
                passed = (float(r["auc"]) >= 1 and int(r["wins"]) >= 5 and float(r["auc_lo"]) > 0
                          and float(r["collision"]) <= 1)
                self.assertEqual(r["passed"], str(int(passed)))
            else:
                self.assertEqual(r["passed"], "")

    def test_same_traffic_and_observed_exposure(self):
        pairs = table("5a6-paired")
        self.assertEqual(len(pairs), 48)
        for row in pairs:
            s, t = int(row["seed"]), "a"+row["step"][:-3]
            a, b = row["comparison"].split("-")
            self.assertEqual((row["source"], row["destination"]), (b, a))
            self.assertEqual(sum(int(row[k+"A"]) for k in "ACET"), int(self.m[s, a][t]))
            self.assertEqual(sum(int(row["A"+k]) for k in "ACET"), int(self.m[s, b][t]))
        for r, raw in zip(table("5a6-exposure"), table("5a5"), strict=True):
            self.assertEqual((r["seed"], r["arm"], r["reads"]), (raw["seed"], raw["mode"], raw["reads"]))
            self.assertEqual(r["auc"], self.m[int(r["seed"]), r["arm"]]["auc"])
            self.assertEqual(float(r["reads_per_slot"]), int(raw["reads"])/15000)

    def test_collision_accounting_against_baselines(self):
        rows = table("5a6-failures")
        self.assertEqual(len(rows), 16)
        self.assertEqual({(int(r["seed"]), r["source"]) for r in rows},
                         {(s, a) for s in DEV.seeds for a in ("hard", "fresh_cycle")})
        for r in rows:
            self.assertEqual(r["destination"], "cycle")
            seed = int(r["seed"])
            for code, outcome in zip("ACET", ("a200", "collision", "emergency", "timeout")):
                self.assertEqual(sum(int(r[code+k]) for k in "ACET"),
                                 int(self.m[seed, r["source"]][outcome]))
                self.assertEqual(sum(int(r[k+code]) for k in "ACET"), int(self.m[seed, "cycle"][outcome]))
