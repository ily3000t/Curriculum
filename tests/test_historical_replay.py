import unittest

from curriculum.natural_replay import HistoricalNaturalSchedule


class HistoricalTests(unittest.TestCase):
    def setUp(self):
        cfg = dict(seed=304, curriculum_seed=10304, steps=200000, prefix=100000,
                   replay_steps=15000, window=1, history=[dict(index=98, first_hash="obs")])
        self.s = HistoricalNaturalSchedule("natural", cfg)
        zero = dict(low=0, middle=0, high=0)
        self.original = dict(background=100, first=0, cursor=0, active=None, used=zero, finished=zero.copy())
        self.s.memory = self.original
        self.s.episodes["hard"] = 100
        self.s.control["hard"] = 100001

    def test_only_unused_counters_change_after_restore(self):
        self.assertEqual(self.s.next_case(304, 100)["index"], 98)
        self.assertEqual(self.s.memory["background"], 100)
        self.assertEqual(self.original["used"]["high"], 0)
        self.assertIsNone(self.original["active"])

    def test_used_quota_and_wrong_boundary_rejected(self):
        self.original["used"]["high"] = 1
        with self.assertRaisesRegex(ValueError, "pristine"):
            self.s.next_case(304, 100)
        self.original["used"]["high"] = 0
        self.s.control["hard"] = 100000
        with self.assertRaisesRegex(ValueError, "open episode"):
            self.s.next_case(304, 100)
