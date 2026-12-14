import unittest

from curriculum.baseline import validate_config, probe_cases
from curriculum.rollout import rollout


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(steps=4000, interval=2000, validation_episodes=3, probe_episodes=2,
                        seed=11, method="sfl", probe_horizon=300)

    def test_probe_sets_are_separate(self):
        validate_config(self.cfg)
        first, second = [probe_cases(self.cfg, i) for i in range(2)]
        self.assertEqual(len(first), 6)
        self.assertTrue(all(r["split"] == "probe" for r in first))
        self.assertFalse({r["sumo"] for r in first} & {r["sumo"] for r in second})

    def test_cannot_exceed_training_budget(self):
        for field, value in [("interval", 0), ("steps", 4100), ("probe_episodes", 1),
                             ("probe_horizon", 400), ("validation_episodes", 0)]:
            with self.assertRaises(ValueError):
                validate_config(dict(self.cfg, **{field: value}))

    def test_validation_cannot_be_capped(self):
        with self.assertRaises(ValueError):
            rollout(None, {"split": "validation"}, None, probe_horizon=200)
