import itertools
import unittest

import numpy as np

from curriculum import priority_ranking as cr
from curriculum.development import DEVELOPMENT as DEV


class Ranking(unittest.TestCase):
    def test_midranks_and_stability_directions(self):
        features = [dict(absolute_jerk=j, steps=t, speed=v)
                    for j, t, v in [(2., 10, 5), (1., 12, 4), (1., 11, 4)]]
        self.assertEqual(cr.rank([2., 1., 1.]), [3., 1.5, 1.5])
        np.testing.assert_allclose(cr.instability(features), np.array([8., 8.5, 7.5])/12)
        self.assertEqual(cr.instability([]), [])
        with self.assertRaises(ValueError):
            cr.instability([dict(features[0], speed=float("nan"))])

    def test_equal_priority_retains_order(self):
        group = [cr.Candidate(2, .8, False, .5), cr.Candidate(4, .6, True, .5),
                 cr.Candidate(5, .9, True, .9)]
        for name, expected in zip(cr.RULES, ([1, 0, 0], [1/3]*3, [0, 0, 1], [0, 1, 0], [0, 0, 1])):
            self.assertEqual(cr.inclusion(group, 1, name), expected)
        for n in cr.SCOPE["main"]:
            self.assertEqual(cr.inclusion([], 0, n), [])
            self.assertEqual(cr.inclusion(group, 3, n), [1]*3)
        with self.assertRaises(ValueError):
            cr.inclusion(group, 4, "P2")
        with self.assertRaises(ValueError):
            cr.inclusion(group[::-1], 0, "P3")

    def test_shuffled_inclusion_against_exhaustive_subsets(self):
        for n in range(1, 8):
            for k in range(n+1):
                for m in range(n+1):
                    subsets = [sorted(range(n), key=lambda i: i not in selected)[:k]
                               for selected in itertools.combinations(range(n), m)]
                    p = [sum(i in s for s in subsets)/len(subsets) for i in range(n)]
                    np.testing.assert_allclose(cr.shuffled(n, k, m), p)

    def test_no_future_signal_and_no_probe_uses_all_candidates(self):
        rows = [dict(seed=304, band="low", pair=i, risk=risk, first=first, pivot=pivot, final="C",
                     later_steps=int(i < 2)) for i, (risk, first, pivot) in
                enumerate([(.1, "A", "A"), (.9, "A", "C"), (.8, "C", "A"), (.2, "C", "A")])]
        signals = {(304, i): dict(steps=10, speed=1., absolute_jerk=i) for i in (0, 2, 3)}
        q = dict(seed=304, band="low", cases=4, slots=2, success_slots=1, entered=1, random_expected=1/3)
        def compute(records):
            batch, _ = cr.compare_pool(records, signals, q)
            return {(r["scope"], r["method"]):r for r in batch}
        old = compute(rows)
        self.assertEqual(old["blind", "P2"]["pivot_fail"], 1)
        self.assertEqual(old["blind", "P2"]["hits"], 1)
        self.assertEqual(old["main", "P2"]["pivot_fail"], 0)
        self.assertEqual(old["main", "P3"]["entered"], 1)
        new = compute([dict(r, final="A") for r in rows])
        self.assertEqual([r["entered"] for r in old.values()], [r["entered"] for r in new.values()])
        self.assertEqual(sum(r["hits"] for r in new.values()), 0.)
        self.assertIsNone(new["main", "P4"]["recall"])

    def test_selection_gate_and_cost_tiebreak(self):
        def decision(main, blind):
            rows = []
            for s in DEV.seeds:
                for scope, methods in cr.SCOPE.items():
                    for m in methods:
                        val = (blind if scope == "blind" else main).get(m, 0)
                        rows.append(dict(seed=s, scope=scope, method=m, precision=val, recall=val))
            return cr.compare(rows)[1]["recommendation"]
        self.assertEqual(decision({}, {}), "stop")
        self.assertEqual(decision({"P2": 1}, {}), "stop")
        self.assertEqual(decision({"P2": 1}, {"P2": 1}), "P2")
        self.assertEqual(decision({"P3": 1, "shuffle": 1}, {}), "stop")
        self.assertEqual(decision({"P3": 2, "P4": 1}, {}), "P3")
        self.assertEqual(decision({"P3": 1, "P4": 1}, {}), "P4")
