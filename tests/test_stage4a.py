import hashlib
import unittest

import numpy as np

from curriculum.records import scenario
from curriculum.stage4a import block, design, validate_block


def episode(case):
    rng = np.random.RandomState(case["delay"])
    samples = bytes(int(rng.randint(0, 21)) for _ in range(8))
    return dict(case, steps=8, sim_steps=109, outcome="Arrived", interventions=0,
                initial_observation="start", delays=hashlib.sha256(samples).hexdigest())


class PairedTrafficTest(unittest.TestCase):
    def test_design_is_balanced_and_disjoint(self):
        groups, rows = design()
        self.assertEqual((len(groups), len(rows)), (24, 1536))
        self.assertEqual(len({r["sumo"] for r in rows}), 128)
        self.assertEqual(len({r["delay"] for r in rows}), 384)
        self.assertTrue(all(1_800_000_000 < r["sumo"] < 2**31 for r in rows))
        self.assertEqual(scenario("validation", 84, "hard", 0)["sumo"], 808400001)
        first = [r for r in rows if r["sumo"] == rows[0]["sumo"]]
        self.assertEqual(len(first), 12)
        self.assertEqual(len({r["behavior"] for r in first}), 1)
        for stream in range(3):
            self.assertEqual(len({r["delay"] for r in first if r["stream"] == stream}), 1)

    def test_detect_broken_pairs_or_censoring(self):
        batch = block(11, 50000, 0)[:2]
        rows = list(map(episode, batch))
        initial = {}
        validate_block(batch, rows, initial)
        for bad in (rows[:1], rows[::-1]):
            with self.assertRaises(ValueError):
                validate_block(batch, bad, initial)
        for diff in (dict(delay=7), dict(initial_observation="drift"), dict(interventions=1),
                     dict(outcome="Probe Horizon"), dict(delays="wrong"), dict(checkpoint=100000)):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                validate_block(batch, [dict(rows[0], **diff), rows[1]], initial)
