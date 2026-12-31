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

    def test_pilot(self):
        reports = table(4)
        self.assertEqual([row["mode"] for row in reports], ["cycle", "window", "continuous"])
        for row in reports:
            def total(keys, suffix):
                return sum(int(row[k+"_"+suffix]) for k in keys)
            sources = ("prefix", "carry", "first", "E", "H", "B")
            self.assertEqual(total(sources, "steps"), 10000)
            self.assertEqual(total(sources, "reads"), 5000*512)
            self.assertEqual([int(row[k+"_steps"]) for k in ("E", "H", "B")], [3035, 375, 375])
            bands = ("low", "middle", "high")
            self.assertEqual([int(row[b+"_steps"]) for b in bands], [131, 122, 122])
            for suffix in ("reads", "steps", "age_sum"):
                self.assertEqual(total(bands, suffix), int(row["B_"+suffix]))
            self.assertEqual(sum(int(v) for k, v in row.items() if k.startswith("special_")), 750)
            self.assertEqual(sum(int(row[f"special_{i}_{i+250}"]) for i in range(6000, 7500, 250)),
                             int(row["pivot_H"])+int(row["pivot_B"]))
            reads = total(("H", "B"), "reads")
            estimate = total(("H", "B"), "estimate")
            self.assertEqual((reads, estimate), (int(row["reads"]), int(row["estimate"])))
            self.assertAlmostEqual(reads/750, float(row["reads_per_slot"]), places=5)
            self.assertAlmostEqual(100*(reads-estimate)/estimate, float(row["error_pct"]), places=4)
        for band in ("low", "middle", "high"):
            common = min(int(r[band+"_pairs"]) for r in reports)
            self.assertGreaterEqual(common, 1)
            self.assertEqual({int(r["common_"+band]) for r in reports}, {common})
        with (SUMMARIES/"stage-5a4-costs.csv").open(encoding="utf8") as f:
            costs = {r["job"]: r for r in csv.DictReader(f)}
        self.assertEqual(costs["continuous"]["policy"], costs["resumed"]["policy"])
        self.assertEqual(sum(int(r["controls"]) for r in costs.values()), 17500)
        for r in costs.values():
            self.assertEqual(int(r["simulation"]), sum(int(r[k]) for k in ("controls", "resets", "restore")))

    def test_formal_mixed_training(self):
        rows = table(5)
        modes = ("cycle", "window", "continuous")
        self.assertEqual([(int(r["seed"]), r["mode"]) for r in rows],
                         [(s, a) for s in DEV.seeds for a in modes])
        forecasts = {(r["seed"], r["mode"]): r for r in table(3)}
        bands = ("low", "middle", "high")
        for r in rows:
            forecast = forecasts[r["seed"], r["mode"]]
            self.assertEqual(r["first_end"], forecast["first_end"])
            self.assertEqual(r["E_steps"], forecast["E"])
            self.assertEqual([int(r[k+"_steps"]) for k in ("H", "B")], [7500, 7500])
            self.assertEqual([r[b+"_steps"] for b in bands], [forecast[b] for b in bands])
            for suffix in ("steps", "reads", "age_sum"):
                self.assertEqual(sum(int(r[b+"_"+suffix]) for b in bands), int(r["B_"+suffix]))
            labels = ("prefix", "carry", "first", "E", "H", "B")
            self.assertEqual(sum(int(r[k+"_steps"]) for k in labels), 200000)
            self.assertEqual(sum(int(r[k+"_reads"]) for k in labels), 512*100000)
            self.assertEqual(int(r["first_end"]), 100000+int(r["carry_steps"])+int(r["first_steps"]))
            times = [int(r[f"special_{t}_{t+5000}"]) for t in range(130000, 200000, 5000)]
            self.assertEqual(sum(times), 15000)
            self.assertEqual(sum(times[:4]), int(r["pivot_H"])+int(r["pivot_B"]))
            self.assertLessEqual(abs(sum(times[:4])-float(forecast["target150"])), 2000)
            actual = int(r["H_reads"])+int(r["B_reads"])
            expected = int(forecast["H_read_proxy"])+int(forecast["B_read_proxy"])
            self.assertEqual((int(r["reads"]), int(r["estimate"])), (actual, expected))
            self.assertAlmostEqual(actual/15000, float(r["reads_per_slot"]), places=5)
            self.assertAlmostEqual(100*(actual-expected)/expected, float(r["error_pct"]), places=4)
        with (SUMMARIES/"stage-5a5-costs.csv").open(encoding="utf8") as f:
            costs = list(csv.DictReader(f))
        self.assertEqual([(int(r["seed"]), r["phase"]) for r in costs],
                         [(s, a) for s in DEV.seeds for a in ("shared", *modes)])
        for seed in DEV.seeds:
            group = [r for r in rows if int(r["seed"]) == seed]
            for b in bands:
                overlap = min(int(r[b+"_pairs"]) for r in group)
                self.assertGreaterEqual(overlap, 8)
                self.assertEqual({int(r["common_"+b]) for r in group}, {overlap})
            self.assertEqual(len({r["chain"] for r in costs if int(r["seed"]) == seed
                                  and r["phase"] != "shared"}), 1)
        self.assertEqual(sum(int(r["controls"]) for r in costs), 1920000)
        for r in costs:
            self.assertEqual(int(r["controls"]), 30000 if r["phase"] == "shared" else 70000)
            self.assertEqual(int(r["draws"]), int(r["controls"])*512)
            self.assertEqual(int(r["physical"]), sum(int(r[k]) for k in ("controls", "resets", "restore")))
