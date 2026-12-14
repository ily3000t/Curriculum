import hashlib
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from curriculum.records import scenario
from curriculum.rollout import fixed_action, rollout


class ShortDrive:
    action_space = gym.spaces.Box(-5, 5, shape=(2,), dtype=np.float32)

    def __init__(self, end=3):
        self.end = end

    def reset(self, options):
        self.session = SimpleNamespace(steps=0, flows=[], departures=hashlib.sha256(), version="mock")
        return np.zeros(134, dtype=np.float32), {}

    def step(self, action):
        self.session.steps += 1
        done = self.session.steps == self.end
        info = dict(sampled_delay=2, intervened=False, message="Arrived" if done else None)
        return np.full(134, self.session.steps, dtype=np.float32), 1., done, False, info


class ProbeReplayTests(unittest.TestCase):
    def setUp(self):
        self.case = scenario("probe", 11, "easy", 0)
        self.reference = rollout(ShortDrive(), self.case, fixed_action, probe_horizon=2)

    def test_late_arrival_and_uncapped_trace(self):
        self.assertEqual(self.reference["outcome"], "Probe Horizon")
        full = rollout(ShortDrive(), self.case, fixed_action, reference_probe=self.reference)
        self.assertEqual(full["outcome"], "Arrived")
        self.assertEqual(full, rollout(ShortDrive(), self.case, fixed_action))
        self.assertEqual(full, rollout(ShortDrive(), self.case, fixed_action, reference_probe=full))

    def test_reject_drift(self):
        for field in ("trajectory", "delays", "outcome"):
            with self.assertRaisesRegex(RuntimeError, "prefix mismatch"):
                rollout(ShortDrive(), self.case, fixed_action, reference_probe=dict(self.reference, **{field: "x"}))
        with self.assertRaisesRegex(RuntimeError, "before reference"):
            rollout(ShortDrive(1), self.case, fixed_action, reference_probe=self.reference)
        with self.assertRaisesRegex(ValueError, "original scenario"):
            rollout(ShortDrive(), dict(self.case, seed=12), fixed_action, reference_probe=self.reference)
