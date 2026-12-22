import unittest

import numpy as np

from curriculum import initial_risk as risk
from curriculum.records import scenario
from curriculum.stage4h1 import completed


class InitialRiskTest(unittest.TestCase):
    def test_geometry_and_reset_boundary(self):
        obs = np.zeros(134)
        obs[:15] = [55, -30, 10, 20, 15.6, 1, -3, 15.6, -2, 6, 15.6, 3, 2, 18.8, 5]
        x = risk.features(obs)
        self.assertEqual((x["visible"], x["target_count"], x["inner_count"]), (4, 3, 1))
        self.assertEqual((x["target_front_dx"], x["target_rear_dv"]), (6, -2))
        self.assertEqual((x["inner_rear_seen"], x["inner_rear_dx"]), (0, 50))
        self.assertEqual(x["remaining_x"], 331)
        obs[-1] = 1
        with self.assertRaises(ValueError):
            risk.features(obs)

    def test_complete_training_episodes_only(self):
        ledger = []
        for i in range(102):
            ledger.extend([dict(case=scenario("train", 11, "hard", i)),
                           dict(steps=1999, index=i, outcome="Collision")])
        ledger.append(dict(case=scenario("train", 11, "hard", 102)))
        selected = list(completed(ledger, 11))
        self.assertEqual([case["index"] for case, _ in selected], list(range(51, 100)))
        self.assertEqual(set(y for _, y in selected), {1})

    def test_fit_ignores_constants_and_uses_only_training_scale(self):
        data = [dict(speed=10, visible=n) for n in range(4)]
        model = risk.fit(data, [0, 0, 1, 1])
        self.assertEqual(model["constants"], ["speed"])
        self.assertEqual(model["center"], [10, 1.5])
        self.assertEqual(model["weights"][0], 0)
        self.assertTrue(np.all(np.diff(risk.predict(model, data)) > 0))
        with self.assertRaises(ValueError):
            risk.fit(data, [0]*4)

    def test_rank_ties_and_bootstrap_multiplicities(self):
        y = np.array([False, True, False, True])
        weights = np.array([[1, 1, 1, 1], [2, 3, 1, 0], [1, 0, 1, 0]])
        auc = risk.weighted_auc([0, 1, 1, 2], y, weights)
        np.testing.assert_allclose(auc, [.875, 5/6, np.nan])
        ref = risk.evaluate([1, 1, 1, 1], {11: y, 23: ~y}, draws=100)
        self.assertEqual(ref["ci95"], [.5, .5])
        self.assertGreater(ref["excluded"], 0)
        self.assertEqual(ref, risk.evaluate([1]*4, {11: y, 23: ~y}, draws=100))
        perfect = risk.evaluate([0, 1, 0, 1], {i: y for i in range(8)}, draws=100)
        self.assertTrue(all(risk.decision(perfect, perfect).values()))
        self.assertFalse(all(risk.decision(ref, perfect).values()))
