import unittest

from curriculum.calibrate import score_at
from curriculum.records import LEVELS, scenario


class ProbeCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(scenario("probe", 42, level, i), steps=300 + k,
                          outcome="Arrived" if i == 0 else "Collision")
                     for k, level in enumerate(LEVELS) for i in range(2)]

    def test_cutoff_keeps_terminal_event_and_recomputes_top(self):
        capped = score_at(self.rows, 2, 300)
        self.assertEqual(capped["top"], ("easy",))
        self.assertEqual(capped["probe_steps"], 1800)
        self.assertEqual(capped["outcomes"], {"Arrived": 1, "Collision": 1, "Probe Horizon": 4})
        full = score_at(self.rows, 2, None)
        self.assertEqual(full["probe_steps"], 1806)
        self.assertEqual(full["top"], LEVELS)
        self.assertEqual(full, score_at(self.rows, 2, 1500))

    def test_reject_bad_window_or_validation_data(self):
        with self.assertRaises(ValueError):
            score_at(self.rows, 2, 0)
        self.rows[0]["split"] = "validation"
        with self.assertRaises(ValueError):
            score_at(self.rows, 2, 300)
