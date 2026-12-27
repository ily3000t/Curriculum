import unittest

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage4h6d import historical
from curriculum.stage4h6d_analysis import ARMS, analyze, job_key


class DevelopmentComparisonTests(unittest.TestCase):
    def setUp(self):
        self.rows = {}
        for seed in DEV.seeds:
            for step in DEV.grid:
                for arm in ARMS:
                    extra = 5 if arm == "natural" and step == 150000 else 0
                    self.rows[job_key(seed, "unseen", arm, step)] = [
                        dict(c, steps=50, absolute_jerk=1, outcome="Arrived" if i < 50+extra else "Collision")
                        for i, c in enumerate(historical.panel())]

    def test_middle_only_gain_is_preserved(self):
        result = analyze(self.rows)
        self.assertAlmostEqual(result["summary"]["natural"]["auc"], .5125)
        for decision in result["decisions"].values():
            self.assertEqual(decision["wins"], 8)
            self.assertEqual(decision["arrival_200k"]["mean"], 0)
            self.assertAlmostEqual(decision["auc"]["mean"], .0125)
            self.assertEqual(decision["transitions"]["middle"]["gained"], 40)
            self.assertTrue(decision["passed"])

    def test_reject_missing_case_or_changed_delay(self):
        batch = self.rows[job_key(304, "unseen", "natural", 200000)]
        batch[0]["delay"] += 1
        with self.assertRaises(ValueError):
            analyze(self.rows)
        batch.pop()
        with self.assertRaises(ValueError):
            analyze(self.rows)
