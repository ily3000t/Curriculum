"""Synthetic, simulator-free tests of paired mechanisms."""

import unittest
from itertools import product

import numpy as np

from curriculum import quota_diagnostics as q
from curriculum.records import scenario


def block(codes, steps=100):
    events = dict(zip("ACET", q.EVENTS))
    return [dict(**scenario("validation", 84, "hard", i), outcome=events[c],
                 steps=steps, absolute_jerk=steps / 100) for i, c in enumerate(codes)]


class Outcomes(unittest.TestCase):
    def test_direction_and_matched_arrivals(self):
        m = q.matrix(block("ACETACE"), block("CAAAEEC", 80))
        self.assertEqual(m["cells"], [[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
        self.assertEqual((m["gained"], m["lost"], m["net"]), (3, 2, 1))
        self.assertIsNone(m["paired_jerk"])
        m = q.matrix(block("AC"), block("AA", 80))
        self.assertEqual(m["paired_seconds"], -2)
        self.assertAlmostEqual(m["paired_jerk"], -.2)

    def test_panel_integrity(self):
        for bad in (block("A"), block("AC")[::-1],
                    [block("A")[0], dict(block("AC")[1], delay=1)],
                    [block("A")[0], dict(block("AC")[1], outcome="Probe Horizon")]):
            with self.assertRaises(ValueError):
                q.matrix(block("AC"), bad)

    def test_eight_paths_and_undefined_rates(self):
        grid = [block(column) for column in zip(*product("AC", repeat=3))]
        report = q.paths(grid)
        self.assertEqual(set(report["counts"].values()), {1})
        self.assertEqual(report["maintained"], .25)
        self.assertEqual(report["recovery"], .5)
        self.assertIsNone(q.paths([block("C")] * 3)["maintained"])
        self.assertIsNone(q.paths([block("A")] * 3)["recovery"])

    def test_identical_denominators(self):
        left = [block(code) for code in ("AAAC", "CCAC", "ACCA")]
        right = [block(code) for code in ("AAAC", "CECC", "CAAA")]
        shared = q.common_support(left, right)
        self.assertEqual(shared["previous_success"]["net"], 1)
        self.assertEqual(shared["both_dropped"]["n"], 2)
        self.assertEqual(shared["both_dropped"]["net"], 0)
        self.assertEqual(shared["neither_solved"]["n"], 1)
        with self.assertRaises(ValueError):
            q.common_support(right, [block("AAAA"), *left[1:]])

    def test_crossings_require_strict_inequalities(self):
        arrivals = dict(hard=[8, 6], d0=[7, 5], d1=[5, 7], d2=[6, 8])
        result = q.decompose(arrivals)
        self.assertEqual(result["parts"]["d2-d1"], [1, 1])
        self.assertEqual(result["gap"], [-2, 2])
        self.assertTrue(result["crossed"])
        self.assertFalse(q.decompose(dict(arrivals, d2=[6, 6]))["crossed"])


class Accounting(unittest.TestCase):
    def test_single_charge_and_straddling_episode(self):
        ledger = [dict(case={}), dict(steps=145000),
                  dict(case=dict(index=4, rehearsal=1, regression=True, cut=100000)),
                  dict(steps=1000, outcome="Collision"), dict(case={})]
        trace = q.repeated(ledger, 146500, 4600)
        bucket = q.resources(trace)
        self.assertEqual(bucket["last"], 150600)
        self.assertEqual(bucket["regression"]["early_steps"], 400)
        self.assertEqual(bucket["total"]["late_steps"], 600)
        self.assertEqual(bucket["total"]["early_completed"], 0)
        self.assertEqual(q.resources(trace, 150600)["total"]["early_completed"], 1)
        with self.assertRaises(ValueError):
            q.repeated(ledger[:3], 146500, 4600)

    def test_first_changed_action_and_placebo(self):
        left = [dict(index=3, start=4), dict(index=3, start=14)]
        right = [left[0], dict(index=2, start=14)]
        self.assertEqual(q.divergence(left, right, 1), dict(changed_slots=1, first_slot=2, first_budget=15))
        self.assertIsNone(q.divergence(left, left, 1)["first_budget"])
        with self.assertRaises(ValueError):
            q.divergence(left, right[::-1], 1)
        with self.assertRaises(ValueError):
            q.divergence(left, right[:1], 1)


class Resampling(unittest.TestCase):
    def test_trapezoids_and_final_events(self):
        grid = [block(code) for code in ("CA", "CC", "AA", "CA", "AE")]
        np.testing.assert_array_equal(q.case_metrics(grid), [[3/8, 1, 0, 0, 0], [5/8, 0, 0, 1, 0]])

    def test_crossed_resampling_agrees_with_explicit_cartesian_product(self):
        values = np.arange(30).reshape(2, 3, 5)
        rng = np.random.default_rng(q.SEED)
        seeds, cases = rng.integers(2, size=(60, 2)), rng.integers(3, size=(60, 3))
        sample = [values[s[:, None], i, 2].mean() for s, i in zip(seeds, cases)]
        estimate = q.crossed_intervals(values, draws=60)["collision"]
        np.testing.assert_allclose(estimate["ci95"], np.quantile(sample, [.025, .975]))
        self.assertEqual(estimate["delta"], values[:, :, 2].mean())
