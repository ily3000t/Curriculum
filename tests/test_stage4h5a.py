import unittest
from unittest.mock import patch

from curriculum import stage4h5a as reg, trial_protocol
from curriculum.records import scenario


class RegistrationTests(unittest.TestCase):
    def test_fixed_order_and_unused_seeds(self):
        self.assertEqual(reg.cohort(), [392, 329, 361, 304, 309, 440, 426, 363])
        self.assertTrue(set(reg.SEEDS).isdisjoint(reg.RESERVED + reg.PREVIOUS))
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            reg.configuration(None, 163)
        with patch.object(reg, "SEEDS", tuple(reversed(reg.SEEDS))):
            with self.assertRaisesRegex(ValueError, "order"):
                reg.cohort()

    @patch("curriculum.stage4h4a.configuration", return_value={})
    def test_only_cohort_and_analysis_change(self, _):
        old = trial_protocol.configuration(None, 163)
        cfg = reg.plan(None)
        self.assertEqual(len(cfg["trials"]), 8)
        for seed in reg.SEEDS:
            new = cfg["trials"][str(seed)]
            for key in old.keys() - {"evaluation", "protocol_sha256", "pilot_seed", "formal_seeds",
                                     "seed", "curriculum_seed", "matching"}:
                self.assertEqual(new[key], old[key], key)
            self.assertEqual(new["matching"]["seeds"], [seed])
            self.assertEqual(new["curriculum_seed"], 10000+seed)
            self.assertEqual(new["evaluation"]["seed"], 473)
            self.assertEqual(new["evaluation"]["positive_seeds_required"], 5)

    def test_protect_each_stream_and_split(self):
        cases = reg.panel()
        self.assertEqual(len(cases), 100)
        case = scenario("train", reg.SEEDS[0], "hard", 0)
        self.assertEqual(reg.check_streams([case], cases), 1)
        for key in ("sumo", "behavior", "delay", "split"):
            with self.assertRaisesRegex(ValueError, "traffic"):
                reg.check_streams([dict(case, **{key: cases[0][key]})], cases)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            reg.check_streams([case], [cases[0]]*2)
