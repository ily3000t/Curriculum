import unittest
from unittest.mock import patch

import numpy as np

from curriculum import stage4h4a as a


class PairingTests(unittest.TestCase):
    def test_offline_prefix_cannot_shorten_a_training_run_or_reorder_traffic(self):
        rows = [dict(case=c, observation="same", steps=101, features={"v": 1})
                for c in a.cases(613)[:4]]
        cfg = dict(model=dict(columns=["v"], scale=[1], constants=[]), threshold=[.2, .4])
        with patch.object(a.risk, "predict", return_value=np.ones(4)):
            self.assertEqual(a.analyze_prefix(rows, cfg, 613, 4)[1]["reset_steps"], 404)
            with self.assertRaisesRegex(ValueError, "training split"):
                a.analyze_pool(rows, cfg, 613)
            with self.assertRaisesRegex(ValueError, "training split"):
                a.analyze_prefix(rows[::-1], cfg, 613, 4)
            with self.assertRaisesRegex(ValueError, "training split"):
                a.analyze_prefix(rows, cfg, 613, 3)

    def test_split_is_disjoint_and_does_not_use_background_range(self):
        pool = [c for s in a.SEEDS for c in a.cases(s)]
        self.assertEqual(len(set(c["sumo"] for c in pool)), 2048)
        self.assertTrue(all(c["split"] == "train" and c["level"] == "hard" and
                            50000 <= c["index"] < 51024 for c in pool))

    def test_nearest_eligible_no_reuse_no_same_observation(self):
        scores = np.array([.10, .101, .102, .103, .15, .151, .302, .33])
        bands = np.array([0, 0, 0, 0, 0, 1, 2, 2])
        z = np.array([[0, 2, 0, 1, 3, 3, 3, 3]]).T
        ids = np.array(list("abacdefg"))
        pairs = a.match(scores, bands, z, ids, 613)
        self.assertEqual(pairs, a.match(scores, bands, z, ids, 613))
        self.assertEqual({tuple(sorted([p["a"], p["b"]])) for p in pairs}, {(0, 3), (1, 2)})

    def test_caliper_and_negative_scores(self):
        scores = np.array([-.02, 0., .4, .421])
        pairs = a.match(scores, np.array([0, 0, 2, 2]), scores[:, None], np.arange(4), 613)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["band"], "low")

    def test_no_match_is_a_negative_result_and_split_drift_fails(self):
        rows = [dict(case=c, observation="duplicate", steps=101, features={"v": 1})
                for c in a.cases(613)[:4]]
        cfg = dict(model=dict(columns=["v"], scale=[1], constants=[]), threshold=[.2, .4])
        with patch.object(a, "SIZE", 4), patch.object(a.risk, "predict", return_value=np.ones(4)):
            _, summary = a.analyze_pool(rows, cfg, 613)
            self.assertFalse(summary["passed"])
            self.assertEqual(summary["unused_reset_steps"], 404)
            rows[0]["case"]["split"] = "validation"
            with self.assertRaisesRegex(ValueError, "training split"):
                a.analyze_pool(rows, cfg, 613)
