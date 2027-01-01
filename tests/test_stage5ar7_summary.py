"""Reproduce the delayed timing comparison from compact public tables."""

import csv
from pathlib import Path
import unittest

import numpy as np

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage4k8 import ORDER

DELAYED = "delayed_fresh"
BASES = ("fresh_cycle", "hard", "first_only", "cycle", "replay_cycle")
KEYS = ("auc5", "a150", "a200", "collision", "emergency", "kept100", "recovered100")
EXTRA = ("auc6", "auc7", "a175", "lost", "recovered")


def read(name):
    path = Path(__file__).resolve().parents[1] / "summaries" / f"stage-{name}.csv"
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class DelayedReport(unittest.TestCase):
    def setUp(self):
        data = read("5ar7-scores")
        self.assertEqual(len(data), 48)
        self.scores = {(int(r["seed"]), r["arm"]): r for r in data}
        self.assertEqual(set(self.scores), {(s, a) for s in DEV.seeds for a in (*BASES, DELAYED)})
        self.resources = {int(r["seed"]): r for r in read("5ar7-resources")}
        self.assertEqual(set(self.resources), set(DEV.seeds))

    def test_shared_state_and_curves(self):
        for r in read("5ar6-scores"):
            self.assertEqual(r, self.scores[int(r["seed"]), r["arm"]])
        base = {int(r["seed"]): r for r in read("5a6-metrics") if r["arm"] == "hard"}
        first = {
            int(r["seed"]): r
            for r in read("5a6-checkpoints")
            if r["arm"] == "cycle" and r["event"] == "first"
        }
        checkpoints = read("5ar7-checkpoints")
        self.assertEqual(len(checkpoints), 40)
        for s in DEV.seeds:
            r = self.scores[s, DELAYED]
            b = self.resources[s]
            grid = {i * 1000: int(base[s][f"a{i}"]) for i in (0, 50, 100)}
            self.assertEqual(r["a150"], self.scores[s, "first_only"]["a150"])
            events = [x for x in checkpoints if int(x["seed"]) == s]
            self.assertEqual([x["event"] for x in events], ["pivot", "block1", "late", "block2", "final"])
            self.assertEqual(
                [int(x["step"]) for x in events], [150000, int(b["block1"]), 175000, int(b["block2"]), 200000]
            )
            for i, x in enumerate(events):
                self.assertEqual(
                    sum(int(x[k]) for k in ("arrived", "collision", "emergency", "timeout")), 100
                )
                if i:
                    self.assertEqual(
                        int(events[i - 1]["arrived"]) - int(x["lost"]) + int(x["recovered"]),
                        int(x["arrived"]),
                    )
            for x, k in zip(events[::2], (150, 175, 200), strict=True):
                self.assertEqual(x["arrived"], r[f"a{k}"])
            for k in ("collision", "emergency", "timeout"):
                self.assertEqual(events[-1][k], r[k])
            self.assertEqual(int(r["kept100"]) + int(r["recovered100"]), int(r["a200"]))
            self.assertEqual(int(r["kept"]) + int(r["lost"]), int(r["a175"]))
            self.assertEqual(int(r["kept"]) + int(r["recovered"]), int(r["a200"]))
            grid.update({150000: int(r["a150"]), 200000: int(r["a200"])})
            for n in (5, 6, 7):
                if n == 6:
                    grid[175000] = int(r["a175"])
                if n == 7:
                    grid[int(first[s]["step"])] = int(first[s]["arrived"])
                ts = sorted(grid)
                area = sum((y - x) * (grid[x] + grid[y]) for x, y in zip(ts, ts[1:])) / 400000
                self.assertAlmostEqual(area, float(r[f"auc{n}"]))

    def test_differences(self):
        records = read("5ar7-comparisons")
        self.assertEqual(len(records), 55)
        self.assertEqual(
            {(r["right"], r["metric"]) for r in records},
            {(a, k) for a in BASES for k in (KEYS if a == "hard" else KEYS + EXTRA)},
        )
        draws = np.random.default_rng(46001).integers(8, size=(10000, 8))
        for r in records:
            self.assertEqual(r["left"], DELAYED)
            a, k = r["right"], r["metric"]
            d = np.array([float(self.scores[s, DELAYED][k]) - float(self.scores[s, a][k]) for s in ORDER])
            np.testing.assert_allclose(d, [float(r[str(s)]) for s in ORDER], atol=1e-10)
            self.assertEqual(int(r["positive"]), int((d > 0).sum()))
            self.assertEqual(int(r["negative"]), int((d < 0).sum()))
            lo, hi = np.quantile(d[draws].mean(axis=1), [0.025, 0.975])
            np.testing.assert_allclose(
                [d.mean(), lo, hi], [float(r[f]) for f in ("mean", "low", "high")], atol=1e-10
            )

    def test_frozen_decision(self):
        lookup = {(r["right"], r["metric"]): r for r in read("5ar7-comparisons")}
        passed = set()
        for arm in BASES:
            auc = lookup[arm, "auc5"]
            if (
                float(auc["mean"]) >= 1
                and int(auc["positive"]) >= 5
                and float(auc["low"]) > 0
                and float(lookup[arm, "collision"]["mean"]) <= 1
            ):
                passed.add(arm)
        self.assertEqual(passed, {"hard"})

    def test_transitions(self):
        rows = read("5ar7-transitions")
        self.assertEqual(len(rows), 40)
        self.assertEqual(
            {(int(r["seed"]), r["before"]) for r in rows}, {(s, a) for s in DEV.seeds for a in BASES}
        )
        for r in rows:
            s = int(r["seed"])
            self.assertEqual(r["after"], DELAYED)
            for x, k in zip("ACET", ("a200", "collision", "emergency", "timeout"), strict=True):
                self.assertEqual(sum(int(r[x + y]) for y in "ACET"), int(self.scores[s, r["before"]][k]))
                self.assertEqual(sum(int(r[y + x]) for y in "ACET"), int(self.scores[s, DELAYED][k]))

    def test_same_traffic_at_175k(self):
        matched = read("5ar7-late")
        self.assertEqual(len(matched), 32)
        pairs = [r for r in read("5ar7-transitions") if r["before"] == "fresh_cycle"]
        for row in pairs:
            group = {r["at175"]: r for r in matched if row["seed"] == r["seed"]}
            self.assertEqual(set(group), {"neither", "both", "original_only", "delayed_only"})
            for x in "ACET":
                for y in "ACET":
                    self.assertEqual(sum(int(r[x + y]) for r in group.values()), int(row[x + y]))
            for i, (arm, own) in enumerate((("fresh_cycle", "original_only"), (DELAYED, "delayed_only"))):
                r = self.scores[int(row["seed"]), arm]
                for col, groups in (("kept", ("both", own)), ("recovered", set(group) - {"both", own})):
                    n = sum(
                        int(group[g][x + y])
                        for g in groups
                        for x in "ACET"
                        for y in "ACET"
                        if (x, y)[i] == "A"
                    )
                    self.assertEqual(n, int(r[col]))

    def test_budget(self):
        old = {int(r["seed"]): r for r in read("5ar6-resources")}
        for s, r in self.resources.items():
            self.assertEqual(int(r["controls"]), 50000)
            self.assertEqual(r["updates"], r["controls"])
            self.assertEqual(int(r["simulation"]), 50000 + int(r["resets"]) + int(r["restore"]))
            self.assertEqual(r["standalone"], self.scores[s, DELAYED]["standalone"])
            self.assertTrue(
                150000
                <= int(r["begin1"])
                < int(r["block1"])
                < 175000
                <= int(r["begin2"])
                < int(r["block2"])
                < 200000
            )
            for i in ("1", "2"):
                self.assertEqual(int(r["block" + i]) - int(r["begin" + i]), int(r["B" + i + "_steps"]))
            for p in ("", "original_"):
                self.assertGreaterEqual(int(r[p + "B1_steps"]), 7500)
                self.assertEqual(int(r[p + "B1_steps"]) + int(r[p + "B2_steps"]), 15000)
                self.assertEqual(int(r[p + "B1_reads"]) + int(r[p + "B2_reads"]), int(r[p + "B_reads"]))
            bands = ("low", "middle", "high")
            self.assertEqual(sum(int(r["cases_" + k]) for k in bands), int(r["B_cases"]))
            for k in bands:
                self.assertTrue(8 <= int(r["common_" + k]) <= int(r["cases_" + k]))
                self.assertEqual(r[k + "_steps"], r["original_" + k + "_steps"])
            self.assertEqual(sum(int(r[k + "_steps"]) for k in bands), 15000)
            self.assertEqual(int(r["A_steps"]) + int(r["E_steps"]), 85000)
            for k in ("prefix_reads", "A_steps", "A_reads", "A_age_sum"):
                self.assertEqual(r[k], old[s][k])
            self.assertEqual(sum(int(r[k + "_reads"]) for k in ("prefix", "A", "E", "B")), 51200000)
