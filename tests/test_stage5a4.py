import unittest

from curriculum.stage5a4 import budget


class PilotTests(unittest.TestCase):
    cfg = dict(pilot=True, seed=617, device="cuda", prefix=5000, pivot=7500, late=8750, steps=10000,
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

    def test_actual_sample_ages_exclude_other_slots(self):
        from collections import Counter
        import numpy as np
        from curriculum.stage4k2 import Draws
        from curriculum.stage5a4_audit import add_exposure

        meter = Draws(dict(self.cfg, prefix=0, steps=4, pivot=2, late=3, sac=dict(batch_size=3)))
        for t, slots in enumerate(([0]*3, [1, 0, 1], [1, 2, 2], [0, 1, 2]), start=1):
            meter.observe(np.array(slots), t)
        totals = Counter()
        add_exposure(totals, meter, "H", 1, 2)
        self.assertEqual(dict(totals), dict(H_steps=2, H_reads=7, H_age_sum=4))

    def test_same_weights_cannot_hide_replay_or_journal_drift(self):
        from curriculum.stage4k2 import Draws
        from curriculum.stage5a4_audit import equal

        cfg = dict(self.cfg, sac=dict(batch_size=3))
        first, other = Draws(cfg), Draws(cfg)
        point = ({"weights": [1]}, first, [{"role": "second"}])
        with self.assertRaises(ValueError):
            equal(point, (point[0], other, [{"role": "natural"}]))
        other.count[0, 1] = 1
        with self.assertRaises(ValueError):
            equal(point, (point[0], other, point[2]))
