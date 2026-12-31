"""Reproduce the substitution, identical-traffic partitions and signed effects from Git tables."""

import csv
import unittest
from pathlib import Path

import numpy as np

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage4k8 import ORDER

ROOT = Path(__file__).resolve().parents[1]/"summaries"
ARMS = ("fresh_cycle", "cycle")
CELLS = tuple(x+y for x in "ACET" for y in "ACET")


def table(name):
    with (ROOT/f"stage-{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class SourceEvidence(unittest.TestCase):
    def test_observed_and_projected_doses(self):
        checks, rows = table("5a7-checks"), table("5a7-schedules")
        self.assertEqual(tuple(int(r["seed"]) for r in checks), DEV.seeds)
        self.assertEqual(len(rows), 3*len(checks))
        replay = table("4k7-replay")
        mixed = {r["seed"]: r for r in table("5a5") if r["mode"] == "cycle"}
        for i, check in enumerate(checks):
            seed = check["seed"]
            start = int(check["common_end"])
            self.assertTrue(100000 <= int(check["natural_start"]) < 130000 < start)
            self.assertEqual(int(check["controls_if_trained"]), 70000)
            group = rows[3*i:3*i+3]
            for j, r in enumerate(group):
                self.assertEqual((r["seed"], r["schedule"]), (seed, (*ARMS, "history_projection")[j]))
                self.assertEqual(int(r["measured"]), int(j < 2))
                self.assertEqual(int(r["first_end"]), start)
                self.assertEqual(int(r["H"]), 7500*j)
                self.assertEqual(int(r["B"])+int(r["H"]), DEV.replay_steps)
                self.assertEqual(start+DEV.replay_steps+int(r["E"]), 200000)
                self.assertTrue(int(r["first_stop"]) < 150000 <= int(r["restart"]))
                self.assertEqual(int(r["first_stop"])-start, int(r["pivot"]))
                self.assertEqual(int(r["last"])-int(r["restart"]), 15000-int(r["pivot"]))
                self.assertAlmostEqual(float(r["reads_per_slot"]), int(r["reads"])/15000, places=5)
            b, m, h = group
            shared = [int(check["shared_"+k]) for k in ("low", "middle", "high")]
            self.assertGreaterEqual(min(shared), 8)
            self.assertEqual(sum(shared), int(m["B_cases"]))
            self.assertEqual(int(h["H_cases"])+int(check["unused_history"]), DEV.window)
            for field in ("reads", "H_cases", "B_cases", "first_end", "cuts"):
                self.assertEqual(m[field], mixed[seed][field])
            old = [r for r in replay if r["seed"] == seed and r["arm"] == ARMS[0]
                   and r["mode"] == "observed" and r["source"] in ("block1", "block2")]
            self.assertEqual(sum(int(r["draws"]) for r in old), int(b["reads"]))
            self.assertEqual(sum(int(r["written"]) for r in old), 15000)

    def test_seed_effects(self):
        driving = table("5a7-driving")
        self.assertEqual(tuple(int(r["seed"]) for r in driving), DEV.seeds)
        old = {(r["seed"], r["arm"]): r for r in table("5a6-metrics")}
        late = {(r["seed"], r["arm"]): r["arrived"] for n in ("4k7", "5a6")
                for r in table(n+"-checkpoints") if r["event"] == "late"}
        effects = {}
        for row in driving:
            seed = row["seed"]
            for arm in ARMS:
                for k in ("a150", "a200", "collision", "emergency", "timeout"):
                    self.assertEqual(row[arm+"_"+k], old[seed, arm][k])
                self.assertEqual(row[arm+"_a175"], late[seed, arm])
            for k in ("a150", "a175", "a200", "collision", "emergency", "timeout"):
                self.assertEqual(int(row["delta_"+k]), int(row["cycle_"+k])-int(row["fresh_cycle_"+k]))
            effects[int(seed)] = (2*int(row["delta_a150"])+int(row["delta_a200"]))/8
            self.assertEqual(effects[int(seed)], float(row["delta_auc"]))
        ref, = [r for r in table("5a6-contrasts") if r["comparison"] == "cycle-fresh_cycle"]
        diff = np.array([effects[s] for s in ORDER])
        idx = np.random.default_rng(46001).integers(8, size=(10000, 8))
        self.assertEqual(diff.mean(), float(ref["auc"]))
        self.assertEqual(sum(diff > 0), int(ref["wins"]))
        np.testing.assert_allclose(np.quantile(diff[idx].mean(axis=1), [.025, .975]),
                                   [float(ref["auc_lo"]), float(ref["auc_hi"])])

    def test_same_traffic_subgroups(self):
        traffic = table("5a7-traffic")
        final = {r["seed"]: r for r in table("5a6-failures") if r["source"] == ARMS[0]}
        self.assertEqual(len(traffic), 4*len(DEV.seeds))
        for r in table("5a7-driving"):
            seed = r["seed"]
            groups = [g for g in traffic if g["seed"] == seed]
            self.assertEqual([g["pivot"] for g in groups], ["both", "fresh_only", "mixed_only", "neither"])
            for g in groups:
                self.assertEqual(sum(int(g[k]) for k in CELLS), int(g["cases"]))
            for k in CELLS:
                self.assertEqual(sum(int(g[k]) for g in groups), int(final[seed][k]))
            for i, arm in enumerate(ARMS):
                mid = ("both", ("fresh_only", "mixed_only")[i])
                kept = gained = lost = 0
                for g in groups:
                    end = sum(int(g[k]) for k in CELLS if k[i] == "A")
                    if g["pivot"] in mid:
                        kept += end
                        lost += int(g["cases"])-end
                    else:
                        gained += end
                self.assertEqual((kept, gained, lost),
                                 tuple(int(r[arm+"_late_"+k]) for k in ("kept", "gained", "lost")))
                self.assertEqual(kept+gained, int(r[arm+"_a200"]))
                self.assertEqual(kept+lost, int(r[arm+"_a150"]))
