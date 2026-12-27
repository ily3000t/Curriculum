import unittest

import numpy as np

from curriculum import stage4h6a_analysis as a
from curriculum.records import scenario


class NaturalAnalysisTests(unittest.TestCase):
    def test_recovered_and_persistent_failures_are_separate(self):
        def batch(events):
            return [dict(scenario("train", 392, "hard", i), outcome=a.q.EVENTS[e],
                         steps=50, absolute_jerk=.05) for i, e in enumerate(events)]

        base, mid, end = map(batch, ([0, 0, 0, 0, 1], [1, 2, 0, 0, 3], [2, 0, 0, 3, 0]))
        result = a.checkpoint_path([base, mid, end])
        self.assertEqual(result["base"], 4)
        self.assertEqual([result[k] for k in ("persistent", "restored", "always", "late_loss")], [1]*4)
        self.assertEqual(result["mid_lost"], 2)
        self.assertEqual(result["end_new"], 1)
        self.assertEqual(result["end_Max Steps"], 1)
        end[-1]["delay"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            a.checkpoint_path([base, mid, end])

    def test_reordering_sees_only_first_outcome_and_preserves_ties(self):
        initial = [False, True, False, True, True]
        result = a.orders(392, initial)
        self.assertEqual(result["uniform"].shape, (a.ORDERS, 5))
        self.assertTrue(np.array_equal(result["uniform"], a.orders(392, [False]*5)["arrival_first"]))
        expected = [sorted(row, key=lambda i: not initial[i]) for row in result["uniform"]]
        self.assertTrue(np.array_equal(result["arrival_first"], expected))

    def test_exact_budget_excludes_partial_case_and_never_packs_around_it(self):
        values = a.coverage(np.array([[0, 1, 2], [1, 0, 2]]), [2, 6, 1],
                            [True, False, True], [False, True, False], 6)
        self.assertEqual(values, dict(completed=2, persistent=1, initial_failure=1))

    def test_gate_needs_full_capacity_and_loss_in_all_seeds(self):
        def trial():
            counts = dict(persistent=1, mid_lost=1, end_lost=1, end_new=2)
            total = dict(completed=90000, persistent=0, initial_failure=5000)
            return dict(paths={k: counts.copy() for k in a.ARMS}, training_steps=15000, frozen_steps=18000,
                        totals=dict(uniform=total, arrival_first=dict(total, persistent=1000)))

        seeds = {str(s): trial() for s in a.SEEDS}
        result = a.aggregate(seeds)
        self.assertTrue(result["decision"]["consider_arrival_first"])
        self.assertEqual(result["deltas"]["persistent"]["ci95"], [1., 1.])
        seeds["392"]["frozen_steps"] = 14999
        self.assertFalse(a.aggregate(seeds)["decision"]["consider_random_pilot"])
        seeds["392"]["frozen_steps"] = 15000
        for seed in list(seeds)[:4]:
            seeds[seed]["totals"]["arrival_first"]["persistent"] = 0
        self.assertFalse(a.aggregate(seeds)["decision"]["consider_arrival_first"])
        seeds["392"]["paths"]["hard"]["persistent"] = 0
        self.assertFalse(a.aggregate(seeds)["decision"]["consider_random_pilot"])
        seeds.pop("392")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            a.aggregate(seeds)
