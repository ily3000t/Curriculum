import unittest

from curriculum import step_budget
from curriculum.retention import Retention, protocol


def setup_pool(k, r, method="e0"):
    sampler = Retention(dict(method=method, curriculum_seed=10037, steps=200000,
                             interval=50000, retention=protocol(method, 200000, 50000)))
    for i in range(k):
        sampler.next_case(37, i)
    pool = [dict(index=i, previous="Arrived" if i < r else "Collision") for i in range(k)]
    sampler.refresh(dict(cut=100000, steps=1234, pool=pool))
    return sampler


def spend(sampler, duration):
    start = sampler.memory["fresh"]
    for i in range(start, start + 3000):
        if not sampler.memory["remaining"]:
            break
        case = sampler.next_case(37, i)
        if "rehearsal" not in case:
            continue
        limit = case["rehearsal_limit"]
        sampler.charge_rehearsal(case, min(duration, limit))
        sampler.finish_rehearsal(case, step_budget.LIMIT if duration > limit else "Collision")
    return step_budget.report(sampler.memory)


class StepBudgetTests(unittest.TestCase):
    def test_equal_actual_steps_under_different_durations(self):
        for k, r, target in ((0, 0, 0), (1, 1, 256), (4, 0, 0), (15, 3, 1280), (14, 4, 1536),
                             (30, 30, 5000), (25, 1, 400)):
            for duration in (47, 600):
                s = setup_pool(k, r)
                result = spend(s, duration)
                self.assertEqual(s.probe_steps, 1234)
                self.assertEqual(result["regression"]["used"], target)
                self.assertEqual(s.memory["rehearsal_steps"], min(k*256, 5000))
                for bucket in result.values():
                    self.assertEqual(bucket["unspent"], 0)
                    self.assertLessEqual(bucket["max_steps"], 512)

    def test_partial_charge_limits_and_early_truncation(self):
        s = setup_pool(1, 1)
        for i in range(1, 11):
            case = s.next_case(37, i)
        self.assertEqual(case["rehearsal_limit"], 256)
        s.charge_rehearsal(case, 3)
        self.assertEqual(step_budget.report(s.memory)["regression"]["unspent"], 253)
        with self.assertRaisesRegex(ValueError, "Premature"):
            s.finish_rehearsal(case, step_budget.LIMIT)
        for invalid in (254, -1):
            with self.assertRaises(ValueError):
                s.charge_rehearsal(case, invalid)
        s.charge_rehearsal(case, 253)
        s.finish_rehearsal(case, "Arrived")
        self.assertEqual(step_budget.report(s.memory)["regression"]["truncated"], 0)
