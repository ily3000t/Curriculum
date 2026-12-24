import unittest
from unittest.mock import patch

from curriculum import stage4h4a, trial_protocol as protocol


class ProtocolTests(unittest.TestCase):
    @patch("curriculum.trial_protocol.stage4h4a.configuration", return_value={})
    def test_only_the_frozen_cohorts(self, _):
        self.assertEqual(protocol.SEEDS, (163, 113))
        for seed in (617, 163, 113):
            cfg = protocol.configuration(None, seed)
            self.assertEqual(cfg["arms"], ["hard", "replay", "fresh"])
            self.assertEqual(cfg["grid"], [x*(2500 if seed == 617 else 50000) for x in range(5)])
            self.assertEqual(cfg["second_steps"], 750 if seed == 617 else 15000)
            self.assertEqual(cfg["prefix"], cfg["steps"]//2)
            self.assertEqual(cfg["matching"]["seeds"], [seed])
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            protocol.configuration(None, 613)

    def test_evaluation_isolation(self):
        self.assertEqual(len(protocol.panel()), 100)
        for seed in (protocol.PILOT, *protocol.SEEDS):
            protocol.check_split(stage4h4a.cases(seed))
        case = stage4h4a.cases(617)[0]
        with self.assertRaisesRegex(ValueError, "Overlap"):
            protocol.check_split([dict(case, delay=protocol.panel()[1]["delay"])])
