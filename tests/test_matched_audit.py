import copy
import unittest

import torch

from curriculum.matched_audit import check_shared_transitions, trace
from curriculum.matched_traffic import ExposureSchedule
from curriculum.records import scenario
from curriculum.step_budget import LIMIT


class MatchedAuditTests(unittest.TestCase):
    def setUp(self):
        pair = dict(a=scenario("train", 613, "hard", 50000), b=scenario("train", 613, "hard", 50001),
                    band="low", gap=.01)
        self.cfg = dict(seed=613, curriculum_seed=10613, steps=10, prefix=3, second_steps=2,
                        sac=dict(learning_starts=1), first_cases=1, pairs=[pair], pool_reset_steps=202)
        schedule = ExposureSchedule("fresh", self.cfg, [pair])
        self.rows = []
        for i, length in enumerate([4, 3, 2, 1]):
            case = schedule.next_case(613, i)
            self.rows.append(dict(case=case))
            schedule.control["hard"] += length
            if i == 2:
                schedule.charge_rehearsal(case, length)
                schedule.finish_rehearsal(case, LIMIT)
            if i < 3:
                self.rows.append(dict(index=i, steps=length, outcome=LIMIT if i == 2 else "Collision"))
        flags = dict(dones=torch.zeros(10), timeouts=torch.zeros(10))
        flags["dones"][[3, 6, 8]] = 1
        flags["timeouts"][8] = 1
        self.end = dict(steps=10, updates=9, memory=schedule.memory, actions=[1], control={"hard": 10},
                        active_case=case, buffer=flags, probes=0, warmup=404, episodes=4)

    def test_cut_keeps_real_transition_and_bootstraps(self):
        result = trace(self.cfg, "fresh", self.rows, self.end)
        self.assertEqual(result["actions"], dict(background=5, first=3, second=2))
        self.assertEqual(result["first_second"], 7)
        self.assertEqual(result["administrative_stops"], 1)
        self.assertEqual(result["pool_reset_steps"], 202)
        self.end["buffer"]["timeouts"][8] = 0
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            trace(self.cfg, "fresh", self.rows, self.end)

    def test_changes_must_begin_on_the_first_changed_reset(self):
        before = dict(observations=torch.zeros(6, 1), rewards=torch.ones(6, 1))
        after = copy.deepcopy(before)
        with self.assertRaisesRegex(ValueError, "different first"):
            check_shared_transitions(before, after, 4)
        after["observations"][4] = 1
        check_shared_transitions(before, after, 4)
        after["rewards"][3] = 0
        with self.assertRaisesRegex(ValueError, "Premature change in rewards"):
            check_shared_transitions(before, after, 4)

    def test_wrong_case_or_unpaid_control_is_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[4]["case"]["delay"] += 1
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            trace(self.cfg, "fresh", rows, self.end)
        with self.assertRaisesRegex(ValueError, "Budget"):
            trace(self.cfg, "fresh", self.rows, dict(self.end, updates=10))
        rows = copy.deepcopy(self.rows)
        rows[1]["outcome"] = LIMIT
        with self.assertRaisesRegex(ValueError, "administrative"):
            trace(self.cfg, "fresh", rows, self.end)
