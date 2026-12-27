import unittest

import torch

from curriculum.natural_audit import trace
from curriculum.records import scenario
from curriculum.step_budget import LIMIT


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(seed=619, prefix=3, replay_steps=2, steps=8, reset_steps=101,
                        sac=dict(learning_starts=1))
        self.order = [dict(index=0, start=0, first_hash="abc")]
        self.rows = []
        for i, j in enumerate((0, 1, 0, 2)):
            case = dict(scenario("train", 619, "hard", j), role="background")
            if i == 2:
                case.update(role="natural", first_hash="abc", rehearsal=1, rehearsal_limit=2)
            self.rows.append(dict(case=case))
            if i < 3:
                self.rows.append(dict(index=i, steps=2, outcome=LIMIT if i == 2 else "Arrived"))
        self.end = dict(steps=8, control={"hard": 8}, updates=7, probes=0, episodes=4, starts={"hard": 4},
                        warmup=404, actions=[1, 1], active_case=case, outcomes={"Arrived": 2, LIMIT: 1},
                        memory=dict(background=3, used=2, active=None, finished=1),
                        buffer=dict(observations=torch.tensor([1, 2, 3, 4, 1, 7, 8, 9]),
                                    dones=torch.tensor([0, 1, 0, 1, 0, 1, 0, 0]),
                                    timeouts=torch.tensor([0, 0, 0, 0, 0, 1, 0, 0])))

    def audit(self):
        return trace(self.cfg, "natural", self.order, 1, self.rows, self.end)

    def test_budget_stop_is_not_a_natural_timeout(self):
        report = self.audit()
        self.assertEqual(report["logical_sim_steps"], 412)
        self.assertEqual(report["administrative_stops"], 1)
        self.assertEqual(report["natural_timeouts"], 0)
        self.assertEqual(report["events"][0]["start"], 4)
        self.end["buffer"]["timeouts"][5] = 0
        with self.assertRaisesRegex(ValueError, "terminal flags"):
            self.audit()

    def test_natural_terminal_at_exact_cap_needs_no_truncation(self):
        self.rows[5]["outcome"] = "Collision"
        self.end["outcomes"] = {"Arrived": 2, "Collision": 1}
        self.end["buffer"]["timeouts"][5] = 0
        self.assertEqual(self.audit()["administrative_stops"], 0)

    def test_early_stop_wrong_delay_and_different_observation_rejected(self):
        self.rows[5]["steps"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid terminal"):
            self.audit()
        self.rows[4]["case"]["delay"] += 1
        with self.assertRaisesRegex(ValueError, "order or seed"):
            self.audit()
        self.end["buffer"]["observations"][4] += 1
        with self.assertRaisesRegex(ValueError, "observations differ"):
            self.audit()
