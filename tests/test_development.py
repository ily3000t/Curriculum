import unittest

from curriculum.development import DEVELOPMENT as dev
from curriculum.stage4h5a import EVALUATION, SEEDS


class DevelopmentTests(unittest.TestCase):
    def test_draw_and_display_order_are_the_same_cohort(self):
        dev.check_seeds(SEEDS)
        dev.check_seeds(dev.seeds)
        self.assertEqual(dev.seeds, (304, 309, 329, 361, 363, 392, 426, 440))
        for values in (SEEDS[:-1], SEEDS+SEEDS[:1], SEEDS[:-1]+(101,), SEEDS[:-1]+(363.,)):
            with self.assertRaises(ValueError):
                dev.check_seeds(values)

    def test_comparable_budgets_and_no_blind_tests(self):
        cfg = dict(seed=392, steps=200000, prefix=100000, grid=list(dev.grid), safety=False,
                   delay_mode="uniform", max_delay=20, evaluation=EVALUATION,
                   sac=dict(learning_starts=100, gradient_steps=1, train_freq=1))
        dev.check_trial(cfg)
        for change in (dict(seed=101), dict(prefix=50000), dict(steps=199999), dict(safety=True),
                       dict(evaluation=dict(EVALUATION, split="test")), dict(evaluation=dict(EVALUATION, seed=474)),
                       dict(sac=dict(cfg["sac"], gradient_steps=2))):
            with self.assertRaises(ValueError):
                dev.check_trial(dict(cfg, **change))
