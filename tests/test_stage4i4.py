import unittest
from unittest.mock import patch

from curriculum import stage4i4 as evaluation
from curriculum.development import DEVELOPMENT as DEV


class PanelTests(unittest.TestCase):
    def test_only_zero_shared_by_independent_baselines(self):
        for arm in evaluation.plan.NEW:
            self.assertEqual(evaluation.block(304, arm, 0), "304-unseen-hard-0")
            for t in DEV.grid[1:]:
                self.assertEqual(evaluation.block(304, arm, t), f"304-unseen-{arm}-{t}")
        self.assertEqual(evaluation.block(304, "fresh", 100000), "304-unseen-hard-100000")
        self.assertEqual(evaluation.block(304, "natural", 150000), "304-unseen-natural-150000")

    def test_exact_grid(self):
        keys = [evaluation.block(s, a, t) for s in DEV.seeds for a in evaluation.plan.ARMS for t in DEV.grid]
        self.assertEqual(len(keys), 280)
        self.assertEqual(len(set(keys)), 184)
        self.assertEqual(len({evaluation.block(s, a, t) for s in DEV.seeds for a in evaluation.plan.NEW
                              for t in DEV.grid[1:]}), 96)

    def test_no_diagnostic_drift(self):
        with self.assertRaises(ValueError):
            evaluation.design("sfl", {}, None, [], None, None)
        with self.assertRaises(ValueError):
            evaluation.purpose("hard")

    @patch("curriculum.stage4i4.prepare", return_value=({}, {}))
    def test_exclude_incomplete_queue(self, _):
        with self.assertRaises(ValueError):
            evaluation.verify(None, None, None, [None, None])
