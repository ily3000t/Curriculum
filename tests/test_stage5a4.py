import unittest

from curriculum.stage5a4 import budget


class PilotTests(unittest.TestCase):
    cfg = dict(pilot=True, seed=617, device="cuda", prefix=5000, pivot=7500, steps=10000,
               second_steps=750, sac=dict(train_freq=1, gradient_steps=1))

    def test_training_cap_includes_restored_control(self):
        jobs = budget(self.cfg)
        self.assertEqual(jobs, dict(cycle=5000, window=5000, continuous=5000, resumed=2500))
        self.assertEqual(sum(jobs.values()), 17500)

    def test_disallow_development_seed_longer_run_or_cpu(self):
        for change in (dict(pilot=False), dict(seed=304), dict(device="cpu"), dict(steps=200000),
                       dict(pivot=7100), dict(second_steps=751), dict(sac=dict(train_freq=1, gradient_steps=2))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                budget(dict(self.cfg, **change))
