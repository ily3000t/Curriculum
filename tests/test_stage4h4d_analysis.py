import unittest
from fractions import Fraction

from curriculum.stage4h4d_analysis import ARMS, GRID, SEEDS, analyze, area, decision, job_key
from curriculum.records import scenario


class TransferAnalysisTests(unittest.TestCase):
    def test_auc_and_exact_inclusive_gates(self):
        self.assertEqual(area([0, 0, 0, 3, 2], 100), Fraction(1, 100))
        self.assertEqual(area([0, 3, 2], 100), Fraction(2, 100))
        changes = [Fraction(1, 200), Fraction(3, 200)]
        self.assertTrue(decision(changes, [Fraction(2, 100), 0])["passed"])
        self.assertFalse(decision(changes, [Fraction(3, 100), 0])["passed"])
        self.assertFalse(decision([0, Fraction(1, 10)], [0, 0])["passed"])
        with self.assertRaises(ValueError):
            decision([Fraction(1, 10)], [0])

    def test_seen_advantage_cannot_pass_unseen_gate(self):
        rows = {}
        for seed in SEEDS:
            for group in ("unseen", f"seen-{seed}"):
                for arm in ARMS:
                    for t in GRID:
                        success = group != "unseen" and arm == "fresh" and t > 100000
                        rows[job_key(seed, group, arm, t)] = [dict(
                            scenario("train", seed, "hard", 0), steps=11, absolute_jerk=1,
                            outcome="Arrived" if success else "Collision")]
        result = analyze(rows)
        self.assertFalse(result["decisions"]["fresh-replay"]["passed"])
        self.assertEqual(result["seen"]["average"]["fresh"]["auc"], .375)
        self.assertEqual(result["seen"]["seeds"]["163"]["contrasts"]["fresh-replay"]["terminal"]["gained"], 1)
