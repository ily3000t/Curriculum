"""Independently check selection, exposure, denominators and uncertainty from small Git tables."""

import csv
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from curriculum import priority_ranking as cr, stage5b1b as source
from curriculum.development import DEVELOPMENT as DEV

ROOT = Path(__file__).resolve().parents[1]/"summaries"


def read(name):
    with (ROOT/f"stage-{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def pair(row):
    return row["seed"], row["pair"]


def midranks(x):
    x = np.sort(x)
    return lambda v: (1+np.searchsorted(x, v)+np.searchsorted(x, v, "right"))/2


class RankingEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, cls.tables = source.public()
        cls.groups = defaultdict(list)
        for r in read("5b1-panel"):
            cls.groups[r["seed"], r["band"]].append(r)
        cls.signals = {pair(r):r for r in read("5b1b-signals")}
        cls.ranks = {(r["seed"], r["band"], r["scope"], r["method"]):r for r in read("5b1b-strata")}

    def test_slot_order_and_coverage(self):
        self.assertEqual(len(self.groups), 24)
        self.assertEqual(len(self.signals), 871)
        overlap = hit_overlap = 0
        for (s,b), pool in self.groups.items():
            ok = [r for r in pool if r["pivot"] == "A"]
            k = sum(int(r["later_steps"]) > 0 for r in ok)
            raw = {pair(r):[float(self.signals[pair(r)][col]) for col in ("absolute_jerk", "steps", "speed")]
                   for r in ok}
            rank = [midranks([v[i] for v in raw.values()]) for i in range(3)]
            def priority(r):
                j, t, v = raw[pair(r)]
                return 2*rank[0](j)+rank[1](t)-rank[2](v)
            orders = {"P0": ok, "P2": sorted(ok, key=lambda r: float(r["risk"]), reverse=True),
                      "P3": sorted(ok, key=lambda r: r["first"] == "A"),
                      "P4": sorted(ok, key=priority, reverse=True)}
            for name, order in orders.items():
                entry = self.ranks[s,b,"main",name]
                chosen = order[:k]
                self.assertEqual(int(entry["slots"]), len(chosen))
                self.assertEqual(float(entry["entered"]), sum(r["later_steps"] == "0" for r in chosen))
                for key, y in (("collision", "C"), ("stop", "E"), ("timeout", "T")):
                    self.assertEqual(float(entry[key]), sum(r["final"] == y for r in chosen))
            random = self.ranks[s,b,"main","P1"]
            self.assertAlmostEqual(float(random["hits"]), k*sum(r["final"] != "A" for r in ok)/len(ok))
            for name in ("P0", "P2"):
                order = pool if name == "P0" else sorted(pool, key=lambda r: -float(r["risk"]))
                selection = order[:sum(int(r["later_steps"]) > 0 for r in pool)]
                blind = self.ranks[s,b,"blind",name]
                self.assertEqual(float(blind["hits"]),
                                 sum(r["pivot"] == "A" and r["final"] != "A" for r in selection))
            common = set(map(pair, orders["P2"][:k])) & set(map(pair, orders["P3"][:k]))
            overlap += len(common)
            hit_overlap += sum(pair(r) in common and r["final"] != "A" for r in ok)
        self.assertEqual((overlap, hit_overlap), (98, 27))

    def test_outcome_changes_cannot_affect_inclusion(self):
        panel = source.numeric(source.table("panel"))
        signals = {cr.row_key(r): r for r in self.tables["signals"]}
        original = cr.inclusion
        def trace(rows):
            choices = []
            def track(items, k, method):
                probs = original(items, k, method)
                choices.append((method, k, [(a.pair, p) for a,p in zip(items, probs)]))
                return probs
            with patch.object(cr, "inclusion", track):
                for q in source.numeric(source.table("strata")):
                    cr.compare_pool([r for r in rows if r["seed"] == q["seed"] and r["band"] == q["band"]],
                                    signals, q)
            return choices
        self.assertEqual(trace(panel), trace([dict(r, final="A" if r["final"] != "A" else "C") for r in panel]))

    def test_aggregate_and_resampling(self):
        seeds = {(int(r["seed"]), r["scope"], r["method"]):r for r in read("5b1b-seeds")}
        self.assertEqual(len(seeds), 13*len(DEV.seeds))
        for (s, scope, method), row in seeds.items():
            for col in ("slots", "hits", "losses", "collision", "stop", "timeout", "entered"):
                self.assertAlmostEqual(float(row[col]), sum(float(self.ranks[str(s),b,scope,method][col])
                                                           for b in ("low", "middle", "high")))
            self.assertAlmostEqual(float(row["precision"]), 100*float(row["hits"])/int(row["slots"]))
            self.assertAlmostEqual(float(row["recall"]), 100*float(row["hits"])/int(row["losses"]))
        idx = np.random.default_rng(46001).integers(0, 8, size=(10000,8))
        for c in self.tables["contrasts"]:
            a,b = c["comparison"].split("-")
            for k in ("precision", "recall"):
                diff = np.array([float(seeds[s,c["scope"],a][k])-float(seeds[s,c["scope"],b][k])
                                 for s in (392,329,361,304,309,440,426,363)])
                self.assertEqual(sum(diff > 0), c[k+"_wins"])
                self.assertAlmostEqual(diff.mean(), c[k])
                lo, hi = np.percentile(diff[idx].mean(1), [2.5,97.5])
                self.assertAlmostEqual(lo, c[k+"_lo"])
                self.assertAlmostEqual(hi, c[k+"_hi"])
        self.assertEqual(self.result["decision"]["recommendation"], "stop")
        self.assertEqual(self.result["new_training_steps"] + self.result["new_simulation_steps"], 0)
