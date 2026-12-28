"""Recalculate the published 4I results from the small table alone, without SUMO."""

import csv
import unittest
from pathlib import Path

import numpy as np

from curriculum.development import DEVELOPMENT as DEV

TABLE = Path(__file__).resolve().parents[1] / "summaries" / "stage-4i5.csv"
ORDER = (392, 329, 361, 304, 309, 440, 426, 363)
ARMS = ("hard", "replay", "fresh", "natural", "sfl", "uniform", "staged")


class PublishedTableTests(unittest.TestCase):
    def test_panel_and_simulation_cap(self):
        with TABLE.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        by_key = {(int(r["seed"]), r["arm"]): r for r in rows}
        self.assertEqual(len(rows), len(by_key))
        self.assertEqual(set(by_key), {(s, a) for s in DEV.seeds for a in ARMS})
        result = {}
        for a in ARMS:
            costs = total = unused = arrivals = collisions = 0
            for s in ORDER:
                r = by_key[s, a]
                self.assertEqual(int(r["n"]), DEV.cases)
                for t in DEV.grid:
                    counts = [int(r[f"{k}_{t}"]) for k in ("arrived", "collision", "emergency", "timeout")]
                    self.assertTrue(min(counts) >= 0 and sum(counts) == DEV.cases)
                y = [int(r[f"arrived_{t}"]) for t in DEV.grid]
                self.assertEqual(sum((x+z)/8 for x, z in zip(y, y[1:])), float(r["auc_percent"]))
                limit = min(int(by_key[s, m]["sim_200000"]) for m in ARMS)
                timeline = [int(r[f"sim_{t}"]) for t in DEV.grid]
                self.assertTrue(timeline[0] == 0 and all(x < z for x, z in zip(timeline, timeline[1:])))
                step = max(t for t, v in zip(DEV.grid, timeline) if v <= limit)
                rest = limit - int(r[f"sim_{step}"])
                self.assertEqual([int(r[k]) for k in ("cap", "cap_step", "cap_unused")], [limit, step, rest])
                for key, target in (("arrived", "cap_arrivals"), ("collision", "cap_collisions")):
                    self.assertEqual(r[f"{key}_{step}"], r[target])
                costs += timeline[-1]
                total += int(r["cap_arrivals"])
                unused += rest
                arrivals += y[-1]
                collisions += int(r["collision_200000"])
            result[a] = (arrivals, collisions, costs, total, unused)
        self.assertEqual(result, {
            "hard": (587, 197, 2659086, 566, 378386),
            "replay": (601, 182, 3489811, 522, 1018867),
            "fresh": (610, 174, 3490821, 522, 1018867),
            "natural": (582, 184, 2654440, 594, 381719),
            "sfl": (529, 236, 2695749, 507, 383725),
            "uniform": (521, 233, 2456278, 507, 248076),
            "staged": (541, 217, 2405677, 539, 316352),
        })

    def test_paired_arrival_intervals(self):
        with TABLE.open(encoding="utf-8") as f:
            auc = {(int(r["seed"]), r["arm"]): float(r["auc_percent"]) for r in csv.DictReader(f)}
        samples = np.random.default_rng(46001).integers(8, size=(10000, 8))
        for arm, expected in {
            "hard": [0.828125, -0.28125, 1.90625, 5, 0],
            "replay": [0.140625, -0.640625, 0.84375, 5, 0],
            "natural": [0.03125, -1.125, 1.5, 3, 0],
            "sfl": [7.796875, 0.953125, 14.6875, 5, 0],
            "uniform": [8.890625, 1.046875, 16.546875, 6, 0],
            "staged": [9.453125, 3.484375, 15.796875, 7, 0],
        }.items():
            deltas = np.array([auc[s, "fresh"]-auc[s, arm] for s in ORDER])
            lo, hi = np.percentile(deltas[samples].mean(axis=1), [2.5, 97.5])
            np.testing.assert_allclose([deltas.mean(), lo, hi, (deltas > 0).sum(), (deltas == 0).sum()],
                                       expected, atol=1e-8)
