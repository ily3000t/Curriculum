import itertools
import unittest
from statistics import mean

import numpy as np

from curriculum.learning_state import adjusted, distribution, logistic, selections, state
from curriculum.development import DEVELOPMENT as DEV


class RetentionTests(unittest.TestCase):
    def test_emergency_collision_and_timeout_are_failures(self):
        for failure in "CET":
            self.assertEqual(state(failure, "A"), "FA")
            self.assertEqual(state("A", failure), "AF")
            self.assertEqual(state("C", failure), "FF")
        with self.assertRaises(ValueError):
            state("A", "Budget")

    def test_standardize_on_recent_successes_and_report_missing_support(self):
        rows = [dict(band=b, state=s, final=y) for b, s, y in (
            ("low", "FA", "A"), ("low", "AA", "A"), ("low", "AA", "C"),
            ("high", "FA", "C"), ("high", "FA", "E"), ("high", "AA", "A"),
            ("middle", "FA", "A"), ("middle", "AF", "A"))]
        self.assertEqual(adjusted(rows, ("band",)), (50., 1, 0))
        self.assertEqual(adjusted(rows[-2:], ("band",)), (None, 1, 0))

    def test_prefer_recent_only_at_success_positions(self):
        r = selections(list(range(6)), ["FF", "AA", "AF", "FA", "FA", "AA"], 4)
        self.assertEqual((r["success_slots"], r["entered"], r["before"], r["after"]), (2, 1, 1, 2))
        self.assertEqual(selections([1, 3], ["FF", "AF"], 1)["entered"], 0)
        self.assertEqual(selections([1, 3], ["AA", "FA"], 2)["moved"], 2)
        self.assertEqual(selections([1, 3], ["AA", "FA"], 2)["entered"], 0)

    def test_expected_entering_count_against_all_shuffles(self):
        for count in range(6):
            for slots in range(7):
                samples = []
                for flags in itertools.combinations((0, 1, 3, 4, 5), count):
                    states = ["FA" if i in flags else "AA" for i in range(6)]
                    states[2] = "AF"
                    r = selections(list(range(6)), states, slots)
                    samples.append(r["entered"])
                self.assertAlmostEqual(mean(samples), r["random_expected"])

    def test_logistic_constant_features_and_penalized_slope(self):
        y = np.array([1., 0., 0., 0.])
        x = np.ones((4, 3))
        np.testing.assert_allclose(logistic(x, y, x*7), [.25]*4)
        x[:, 0] = [1, 1, -1, -1]
        p = logistic(x, y, x)
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertAlmostEqual((x[:, 0]@(p-y)) + np.log(p[0]*(1-p[2])/(p[2]*(1-p[0])))/2, 0.)
        self.assertGreater(p[0], p[2])

    def test_unsupported_seed_does_not_get_pooled(self):
        rows = [dict(seed=s, value=1.) for s in DEV.seeds]
        self.assertEqual(distribution(rows, "value")["interval"], [1., 1.])
        rows[0]["value"] = None
        self.assertIsNone(distribution(rows, "value")["interval"])
