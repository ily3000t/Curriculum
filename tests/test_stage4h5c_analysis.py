import unittest

import numpy as np

from curriculum import stage4h5c_analysis as analysis
from curriculum.records import scenario


class ReplicationAnalysisTests(unittest.TestCase):
    def test_inclusive_magnitude_and_collision_exact_interval(self):
        report = analysis.decision([3]*8, [2]*8, [1]*8, analysis.draws())
        self.assertTrue(report["passed"])
        self.assertEqual(report["auc"]["ci95"], [.01, .01])
        self.assertEqual(report["late_auc"]["mean"], .02)
        self.assertEqual(report["collision"]["upper95"], .01)
        self.assertEqual(report["contributions"], dict(at_150k=.0075, at_200k=.0025))
        self.assertFalse(analysis.decision([3]*8, [2]*8, [1]*7+[2], analysis.draws())["passed"])

    def test_ties_direction_and_lower_bound(self):
        draws = analysis.draws()
        self.assertTrue(np.array_equal(draws, np.random.default_rng(46001).integers(8, size=(10000, 8))))
        result = analysis.decision([8]*4+[3]*4, [0]*4+[-6]*4, [0]*8, draws)
        self.assertFalse(result["gates"]["direction"])
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (4, 4, 0))
        self.assertFalse(result["passed"])
        result = analysis.decision([12]*5+[-8]*3, [0]*8, [0]*8, draws)
        self.assertTrue(result["gates"]["direction"] and result["gates"]["magnitude"])
        self.assertFalse(result["gates"]["lower"])
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["leave_one_out"]["392"], (4*24-3*16)/5600)
        with self.assertRaisesRegex(ValueError, "eight"):
            analysis.decision([1]*7, [1]*8, [1]*8, draws)

    def test_decisions_ignore_seen_and_pair_failures_by_identity(self):
        rows = {}
        for seed in analysis.SEEDS:
            for group in ("unseen", f"seen-{seed}"):
                unseen = group == "unseen"
                panel = [scenario("diagnostic" if unseen else "train", 473 if unseen else seed,
                                  "hard", i) for i in range(100 if unseen else 5)]
                for t in analysis.GRID:
                    for arm in analysis.ARMS:
                        changed = arm == "fresh" and t > 100000
                        solved = (4 if unseen else 5) if changed else 0
                        rows[analysis.job_key(seed, group, arm, t)] = [
                            dict(c, steps=100, absolute_jerk=.1,
                                 outcome="Arrived" if i < solved else "Collision")
                            for i, c in enumerate(panel)]
        r = analysis.analyze(rows)
        stats = r["decisions"]["fresh-hard"]
        self.assertEqual(stats["auc"]["mean"], .015)
        self.assertTrue(stats["passed"])
        self.assertEqual(stats["transitions"]["terminal"]["gained"], 32)
        self.assertEqual(stats["transitions"]["terminal"]["cells"][1][0], 32)
        self.assertFalse(r["decisions"]["replay-hard"]["passed"])
        self.assertEqual(r["seen"]["average"]["fresh"]["auc"], .375)
        self.assertEqual(r["over_time"]["fresh"][0]["net"], 32)
        rows[analysis.job_key(392, "unseen", "replay", 150000)][0]["delay"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            analysis.analyze(rows)
