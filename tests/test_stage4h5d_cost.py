import unittest

from curriculum.stage4h5d_cost import accounting, capacity


class CostDecisionTests(unittest.TestCase):
    def test_first_quota_coverage_and_empty_stratum(self):
        groups = {b: dict(candidates=128, coverage=1., pairs=64) for b in ("low", "middle", "high")}
        self.assertTrue(capacity(groups, 192)["feasible"])
        groups["high"].update(coverage=126/128, pairs=63)
        self.assertEqual(capacity(groups, 192)["spare"], -1)
        self.assertFalse(capacity(groups, 192)["feasible"])
        self.assertTrue(capacity(groups, 180)["feasible"])
        groups["high"].update(coverage=110/128, pairs=55)
        self.assertFalse(capacity(groups, 150)["feasible"])
        groups["high"].update(candidates=0, coverage=0., pairs=0)
        self.assertFalse(capacity(groups, 150)["feasible"])

    def test_shared_prefix_shared_pool_and_reset_differences(self):
        def arm(reset, pool):
            return dict(controls=200, reset_steps=reset, pool_steps=pool, unused_pool_steps=pool//2,
                        logical_sim_steps=200+reset+pool)

        arms = dict(hard=arm(100, 0), replay=arm(95, 50), fresh=arm(110, 50))
        report = dict(arms=arms, shared_prefix_sim_steps=150,
                      physical=dict(total_sim_steps=660, reconstruction=5))
        times = [dict(elapsed_seconds=100, pool_with_worker=1.5, matching_and_audit=.5)]
        out = accounting([report], times)
        self.assertEqual(out["arms"]["replay"]["reset_delta"], -5)
        self.assertEqual(out["arms"]["replay"]["extra"], 45)
        self.assertEqual(out["arms"]["fresh"]["extra_fraction"], .2)
        self.assertEqual(out["preparation_fraction"], .02)
        report["physical"]["total_sim_steps"] += 50
        with self.assertRaisesRegex(ValueError, "Shared cost"):
            accounting([report], times)
