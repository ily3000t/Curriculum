import unittest

from curriculum.cycle_audit import reconcile
from curriculum.cycle_training import milestone


class PilotTests(unittest.TestCase):
    def test_milestones(self):
        cfg = dict(pivot=10)
        self.assertIsNone(milestone("background", 3, cfg, {}))
        self.assertEqual(milestone("second", 6, cfg, {}), "begin1")
        self.assertEqual(milestone("background", 8, cfg, {"begin1": 6}), "block1")
        self.assertEqual(milestone("natural", 10, cfg, {}), "begin2")
        self.assertEqual(milestone("background", 12, cfg, {"begin2": 10}), "block2")

    def test_pair_identity(self):
        report = dict(first={}, actions={}, events={"begin1": 8}, visited=[
            dict(pair=i, band=b) for i, b in enumerate(("low", "middle", "high"))])
        bad = dict(report, visited=[dict(v, pair=8) for v in report["visited"]])
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            reconcile(dict(min_common=1), dict(replay=report, fresh=bad))
