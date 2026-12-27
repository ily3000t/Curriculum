import copy
import hashlib
import unittest

import numpy as np
import torch

from curriculum.natural_replay import NaturalSchedule, plan
from curriculum.records import scenario


class NaturalScheduleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(seed=619, curriculum_seed=10619, order_seed=48601, window=3, steps=100,
                        prefix=21, replay_steps=7)
        self.rows = []
        for i in range(6):
            self.rows.append(dict(case=dict(scenario("train", 619, "hard", i), role="background")))
            if i < 5:
                self.rows.append(dict(index=i, outcome="Collision", steps=4))
        self.state = dict(active_case=self.rows[-1]["case"], steps=21, actions=[1],
                          buffer=dict(observations=torch.arange(42).reshape(21, 1, 2)))
        self.history = plan(self.cfg, self.rows, self.state)

    def test_selection_uses_only_order_and_preserves_identity(self):
        expected = np.random.default_rng([48601, 619]).permutation(3)+2
        self.assertEqual([p["index"] for p in self.history], expected.tolist())
        for p in self.history:
            x = self.state["buffer"]["observations"][p["index"]*4]
            self.assertEqual(p["first_hash"], hashlib.sha256(x.numpy().tobytes()).hexdigest())
        self.rows[5]["outcome"] = "Arrived"
        self.assertEqual(plan(self.cfg, self.rows, self.state), self.history)
        self.rows[0]["case"]["behavior"] += 1
        with self.assertRaisesRegex(ValueError, "background"):
            plan(self.cfg, self.rows, self.state)

    def test_active_excluded_and_background_resumes_without_skipping(self):
        schedule = NaturalSchedule("natural", dict(self.cfg, history=self.history))
        for i in range(6):
            case = schedule.next_case(619, i)
            self.assertEqual(case["index"], i)
            schedule.control["hard"] += 4
        for i, length in enumerate((3, 4)):
            case = schedule.next_case(619, i+6)
            self.assertEqual(case["rehearsal_limit"], (7, 4)[i])
            orig = self.rows[2*self.history[i]["index"]]["case"]
            for k in ("behavior", "sumo", "index", "delay"):
                self.assertEqual(case[k], orig[k])
            with self.assertRaisesRegex(ValueError, "unfinished"):
                schedule.next_case(619, i+7)
            schedule.charge_rehearsal(case, length)
            schedule.control["hard"] += length
            schedule.finish_rehearsal(case, "Arrived")
        self.assertEqual(schedule.next_case(619, 8)["index"], 6)
        self.assertEqual(schedule.memory["used"], 7)

    def test_out_of_window_exhaustion_and_overrun_fail_closed(self):
        history = copy.deepcopy(self.history)
        schedule = NaturalSchedule("natural", dict(self.cfg, history=history))
        schedule.control["hard"] = 24
        schedule.memory["background"] = 6
        history[0]["index"] = 5
        with self.assertRaisesRegex(ValueError, "outside"):
            schedule.next_case(619, 0)
        history[0]["index"] = self.history[0]["index"]
        for i in range(3):
            c = schedule.next_case(619, i+1)
            with self.assertRaisesRegex(ValueError, "remaining"):
                schedule.charge_rehearsal(c, 8)
            schedule.charge_rehearsal(c, 1)
            schedule.finish_rehearsal(c, "Collision")
        with self.assertRaisesRegex(ValueError, "available history"):
            schedule.next_case(619, 4)
