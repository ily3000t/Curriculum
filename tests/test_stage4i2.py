import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from curriculum import stage4i1 as plan, stage4i2 as pilot
from curriculum.control_audit import probe_cost, replay
from curriculum.schedule import Schedule


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.cfg = plan.trial(631, "sfl", pilot=True)
        self.cases = plan.probes(self.cfg)[1000]
        self.rows = [dict(c, outcome="Collision", interventions=0, steps=5, sim_steps=106,
                          delays=hashlib.sha256(np.random.RandomState(c["delay"]).randint(
                              0, 21, 5).astype("u1").tobytes()).hexdigest()) for c in self.cases]

    def test_separate_probes(self):
        sched = Schedule("sfl", 10631, 4000)
        sched.control["easy"] = 1000
        sched.update(self.rows, 10)
        self.assertEqual(sum(sched.control.values()), 1000)
        self.assertEqual(sched.probe_steps, 150)
        self.assertEqual(probe_cost(self.cfg, self.cases, self.rows), 3180)

    def test_invalid_probe(self):
        for key, value in (("delay", 3), ("steps", 7), ("interventions", 1),
                           ("split", "validation"), ("delays", "changed")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                probe_cost(self.cfg, self.cases, [dict(self.rows[0], **{key: value}), *self.rows[1:]])

    def test_schedule_mismatch(self):
        case = plan.scenario("probe", 631, "hard", 0)
        with self.assertRaisesRegex(ValueError, "Wrong curriculum"):
            replay(self.cfg, [{"case": case}], dict(active_case=case), {})

    def test_no_unverified_or_incomplete_pilot(self):
        with self.assertRaises(ValueError):
            pilot.summarize({})
        results = {a: dict(initial="same", result=dict(training=4000, updates=3900,
                   reconstruction=101, probes=150 if a == "sfl" else 0)) for a in plan.NEW}
        self.assertTrue(pilot.summarize(results)["passed"])
        results["sfl"]["result"]["training"] -= 150
        with self.assertRaises(ValueError):
            pilot.summarize(results)

    @patch("curriculum.stage4i2.read", return_value={"purpose": pilot.PURPOSE, "status": "failed"})
    def test_no_pilot_prefix_for_formal_training(self, _):
        with self.assertRaisesRegex(ValueError, "Invalid pilot"):
            pilot.import_midpoint(Path("old"), Path("new"), plan.trial(304, "sfl"), {})

    @patch("curriculum.stage4i2.torch.cuda.is_available", return_value=False)
    def test_no_cpu_fallback(self, _):
        with self.assertRaises(ValueError):
            pilot.run(None)
