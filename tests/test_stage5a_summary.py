"""Recheck compact results on a checkout with no local runs."""
import csv
import unittest
from pathlib import Path
from statistics import mean

from curriculum.development import DEVELOPMENT as DEV

SUMMARIES = Path(__file__).resolve().parents[1]/"summaries"


def table(i):
    with (SUMMARIES/f"stage-5a{i}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class PublicAudit(unittest.TestCase):
    def test_published_agreement(self):
        budgets, pools, schedules = (table(i) for i in (1, 2, 3))
        self.assertEqual((len(budgets), len(pools), len(schedules)), (8, 8, 24))
        self.assertEqual(sum(int(r["checked_resets"]) for r in pools), 4616)
        modes = ("cycle", "window", "continuous")
        for i, seed in enumerate(DEV.seeds):
            cfg, pool = budgets[i], pools[i]
            self.assertEqual(int(cfg["seed"]), seed)
            self.assertEqual(int(pool["seed"]), seed)
            self.assertEqual(sum(int(pool[b]) for b in ("low", "middle", "high")), 192)
            self.assertLessEqual(float(pool["max_gap"]), .02)
            rows = [r for r in schedules if int(r["seed"]) == seed]
            self.assertEqual(tuple(r["mode"] for r in rows), modes)
            self.assertEqual(len({r["trace"] for r in rows}), 3)
            for r in rows:
                self.assertEqual(cfg["start"], r["first_end"])
                self.assertEqual(cfg["background"], r["E"])
                self.assertEqual(int(r["first_end"])+int(r["E"])+15000, 200000)
                self.assertEqual((int(r["H"]), int(r["B"])), (7500, 7500))
                self.assertEqual(sum(int(r[b]) for b in ("low", "middle", "high")), 7500)
                self.assertGreaterEqual(min(int(r["common_"+b]) for b in ("low", "middle", "high")), 8)
                self.assertEqual(int(r["special150"]), int(r["H150"])+int(r["B150"]))
                self.assertAlmostEqual((int(r["H_read_proxy"])+int(r["B_read_proxy"]))/15000,
                                       float(r["reads_per_slot_proxy"]), places=5)
        for mode, mid, reads in zip(modes, (7585, 7515.5, 3942.875), (166.18, 125.16, 99.34)):
            subset = [r for r in schedules if r["mode"] == mode]
            self.assertEqual(mean(int(r["special150"]) for r in subset), mid)
            self.assertAlmostEqual(mean(float(r["reads_per_slot_proxy"]) for r in subset), reads, places=2)
