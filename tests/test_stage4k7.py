import unittest

import numpy as np

from curriculum import stage4k7 as k
from curriculum.cycle_exposure import sources, attribute
from curriculum.stage4k2 import Draws


class ComparisonTests(unittest.TestCase):
    def test_interaction_subtracts_baseline_gap(self):
        def arm(x):
            return dict(counts={e: [0, 0, 0, 0, x] for e in k.events.EVENTS})
        arms = {i: arm(x) for i, x in enumerate([5, 2, 9, 1])}
        self.assertEqual(k.differences(arms, {0: 1, 1: -1, 2: -1, 3: 1})["units"], -5)

    def test_prefix_splits_inside_episode(self):
        cfg = dict(prefix=3, steps=5, pivot=4, late=5, sac=dict(batch_size=2))
        spans = sources(cfg, [dict(case=dict(role="background"))], 5, True)
        meter = Draws(cfg)
        meter.observe(np.array([1, 3]), 4)
        meter.observe(np.array([1, 3]), 5)
        before, after = attribute(1, "natural", spans, meter, "observed")
        self.assertEqual((before["written"], after["written"]), (3, 2))
        self.assertEqual((before["age_sum"], after["age_sum"]), (5, 1))
        self.assertEqual((before["never"], after["never"]), (2, 1))
