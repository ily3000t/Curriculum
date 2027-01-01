"""Reproduce the First-Only decision from the published tables without local models or SUMO."""

import csv
from pathlib import Path
import unittest

import numpy as np

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage4k8 import ORDER

ROOT = Path(__file__).resolve().parents[1] / "summaries"
SECOND = ("fresh_cycle", "replay_cycle", "cycle")
PAIRS = [("first_only", "hard")] + [(a, b) for a in SECOND for b in ("first_only", "hard")]
PRIMARY = ("auc5", "a150", "a200", "collision", "emergency", "kept100", "recovered100")
EXTRA = ("auc6", "auc7", "a175", "lost", "recovered")


def rows(name):
    with (ROOT / f"stage-{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class FirstOnlyReport(unittest.TestCase):
    def setUp(self):
        scores = rows("5ar6-scores")
        self.data = {(int(r["seed"]), r["arm"]): r for r in scores}
        self.assertEqual(len(scores), 40)
        self.assertEqual(set(self.data), {(s, a) for s in DEV.seeds for a in ("hard", "first_only", *SECOND)})
        self.first = {
            int(r["seed"]): r
            for r in rows("5a6-checkpoints")
            if r["arm"] == "cycle" and r["event"] == "first"
        }

    def test_curves_and_outcomes(self):
        old = {(int(r["seed"]), r["arm"]): r for r in rows("5a6-metrics")}
        for (s, a), r in self.data.items():
            base = old[s, "hard"]
            grid = {t * 1000: int(base[f"a{t}"]) for t in (0, 50, 100)}
            self.assertEqual(int(r["a100"]), grid[100000])
            grid.update({t * 1000: int(r[f"a{t}"]) for t in (150, 200)})
            self.assertEqual(sum(int(r[k]) for k in ("a200", "collision", "emergency", "timeout")), 100)
            self.assertEqual(int(r["kept100"]) + int(r["recovered100"]), grid[200000])
            self.assertLessEqual(int(r["kept100"]), grid[100000])
            self.assertLessEqual(int(r["recovered100"]), 100 - grid[100000])
            if a != "first_only":
                for k, h in [
                    ("auc5", "auc"),
                    ("kept100", "kept"),
                    ("recovered100", "recovered"),
                    ("standalone", "sim"),
                ] + [(k, k) for k in ("a150", "a200", "collision", "emergency", "timeout")]:
                    self.assertEqual(float(r[k]), float(old[s, a][h]))
            if a == "hard":
                self.assertTrue(all(r[k] == "" for k in (*EXTRA, "kept")))
            else:
                self.assertEqual(int(r["kept"]) + int(r["lost"]), int(r["a175"]))
                self.assertEqual(int(r["kept"]) + int(r["recovered"]), grid[200000])
            for n in (5,) if a == "hard" else (5, 6, 7):
                if n == 6:
                    grid[175000] = int(r["a175"])
                if n == 7:
                    grid[int(self.first[s]["step"])] = int(self.first[s]["arrived"])
                points = sorted(grid)
                auc = sum((grid[x] + grid[y]) * (y - x) for x, y in zip(points, points[1:])) / 400000
                self.assertAlmostEqual(auc, float(r[f"auc{n}"]))

    def test_paired_intervals(self):
        draws = np.random.default_rng(46001).integers(8, size=(10000, 8))
        records = rows("5ar6-comparisons")
        expected = {(a, b, k) for a, b in PAIRS for k in (PRIMARY if b == "hard" else PRIMARY + EXTRA)}
        self.assertEqual(len(records), len(expected))
        self.assertEqual({(r["left"], r["right"], r["metric"]) for r in records}, expected)
        diff = {}
        for r in records:
            a, b, k = r["left"], r["right"], r["metric"]
            d = diff[a, b, k] = np.array(
                [float(self.data[s, a][k]) - float(self.data[s, b][k]) for s in ORDER]
            )
            np.testing.assert_allclose(d, [float(r[str(s)]) for s in ORDER], atol=1e-10)
            self.assertEqual(int(r["positive"]), int((d > 0).sum()))
            self.assertEqual(int(r["negative"]), int((d < 0).sum()))
            lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
            np.testing.assert_allclose(
                [d.mean(), lo, hi], [float(r[k]) for k in ("mean", "low", "high")], atol=1e-10
            )
        for a in SECOND:
            for k in PRIMARY:
                np.testing.assert_array_equal(
                    diff[a, "hard", k], diff[a, "first_only", k] + diff["first_only", "hard", k]
                )
        passed = set()
        for a, b in PAIRS:
            auc = diff[a, b, "auc5"]
            if (
                auc.mean() >= 1
                and (auc > 0).sum() >= 5
                and np.quantile(auc[draws].mean(axis=1), 0.025) > 0
                and diff[a, b, "collision"].mean() <= 1
            ):
                passed.add((a, b))
        self.assertEqual(passed, {("fresh_cycle", "hard"), ("cycle", "hard")})

    def test_paired_final_margins(self):
        matrices = rows("5ar6-transitions")
        self.assertEqual(len(matrices), 56)
        self.assertEqual(
            {(int(r["seed"]), r["after"], r["before"]) for r in matrices},
            {(s, a, b) for s in DEV.seeds for a, b in PAIRS},
        )
        for r in matrices:
            s = int(r["seed"])
            for x, k in zip("ACET", ("a200", "collision", "emergency", "timeout"), strict=True):
                self.assertTrue(all(int(r[x + y]) >= 0 for y in "ACET"))
                self.assertEqual(sum(int(r[x + y]) for y in "ACET"), int(self.data[s, r["before"]][k]))
                self.assertEqual(sum(int(r[y + x]) for y in "ACET"), int(self.data[s, r["after"]][k]))

    def test_shared_late_groups(self):
        groups = rows("5ar6-late")
        pairs = {
            (int(r["seed"]), r["after"]): r for r in rows("5ar6-transitions") if r["before"] == "first_only"
        }
        labels = {"neither", "first_only", "other_only", "both"}
        self.assertEqual(len(groups), 96)
        for (seed, arm), matrix in pairs.items():
            data = {r["at175"]: r for r in groups if int(r["seed"]) == seed and r["arm"] == arm}
            self.assertEqual(set(data), labels)
            self.assertEqual(sum(int(r[k]) for r in data.values() for k in labels), 100)
            self.assertEqual(sum(int(r["both"]) for r in data.values()), int(matrix["AA"]))
            for a, label in (("first_only", "first_only"), (arm, "other_only")):
                scores = self.data[seed, a]
                counts = dict(kept=0, recovered=0, lost=0)
                for late, r in data.items():
                    for final in labels:
                        had = late in ("both", label)
                        arrived = final in ("both", label)
                        if arrived:
                            counts["kept" if had else "recovered"] += int(r[final])
                        elif had:
                            counts["lost"] += int(r[final])
                for k, n in counts.items():
                    self.assertEqual(n, int(scores[k]))

    def test_training_and_sampling_totals(self):
        resources = rows("5ar6-resources")
        previous = {int(r["seed"]): r for r in rows("5ar5-resources") if r["arm"] == "fresh"}
        self.assertEqual(sorted(int(r["seed"]) for r in resources), sorted(DEV.seeds))
        for r in resources:
            s = int(r["seed"])
            self.assertEqual(int(r["controls"]), 70000)
            self.assertEqual(r["updates"], r["controls"])
            self.assertEqual(int(r["simulation"]), 70000 + int(r["resets"]) + int(r["restore"]))
            self.assertEqual(r["standalone"], self.data[s, "first_only"]["standalone"])
            self.assertEqual(r["first_end"], self.first[s]["step"])
            self.assertEqual(int(r["A_cases"]), 192)
            self.assertEqual(int(r["E_steps"]), 200000 - int(r["first_end"]))
            self.assertEqual(int(r["second_steps"]), 0)
            for now, old in (("prefix", "prefix"), ("carry", "carry"), ("A", "first")):
                for k in ("_steps", "_reads", "_age_sum"):
                    self.assertEqual(r[now + k], previous[s][old + k])
            for k, total in (("_steps", 200000), ("_reads", 51200000)):
                self.assertEqual(sum(int(r[f + k]) for f in ("prefix", "carry", "A", "E")), total)
