import unittest

from curriculum.evaluate import summarize, wilson
from curriculum.model import checkpoint_info, policy_kwargs, BEST


class EvaluationTest(unittest.TestCase):
    def test_wilson_boundaries_are_exact_for_small_samples(self):
        self.assertEqual(wilson(0, 3)[0], 0)
        self.assertEqual(wilson(3, 3)[1], 1)

    def test_zero_events_has_nonzero_upper_bound(self):
        lo, hi = wilson(0, 1500)
        self.assertAlmostEqual(lo, 0)
        self.assertTrue(0.0025 < hi < 0.0026)

    def test_counts_and_intervention_denominator(self):
        rows = [dict(outcome=event, steps=n, interventions=1, reward=-1., speed=5.,
                     jerk=None, absolute_jerk=None)
                for event, n in [("Arrived", 10), ("Collision", 2), ("Max Steps", 3)]]
        result = summarize(rows)
        self.assertEqual(result["outcomes"]["Emergency Stopping"]["count"], 0)
        self.assertAlmostEqual(result["intervention_fraction"], 3/15)
        self.assertAlmostEqual(result["outcomes"]["Collision"]["fraction"], 1/3)
        rows[-1]["outcome"] = "invalid"
        with self.assertRaises(ValueError):
            summarize(rows)

    @unittest.skipUnless(BEST.is_file(), "requires pinned DAROM")
    def test_checkpoint_metadata(self):
        self.assertEqual(checkpoint_info()["num_timesteps"], 9_100_000)
        self.assertEqual(policy_kwargs()["features_extractor_class"].__name__, "DelayAwareGRUEncoder")
