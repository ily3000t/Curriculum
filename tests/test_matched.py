import unittest
from collections import Counter

from curriculum.records import scenario
from curriculum.retention import MATCHED, Retention, protocol, regression_quota


def schedule(method, k=4, r=2):
    spec = protocol(method, 200000, 50000)
    sampler = Retention(dict(method=method, steps=200000, interval=50000,
                             curriculum_seed=10037, retention=spec))
    pool = []
    for i in range(k):
        sampler.next_case(37, i)
        pool.append(dict(index=i, previous="Arrived" if i < r else "Collision"))
    sampler.refresh(dict(cut=100000, steps=411, pool=pool))
    return sampler


def run_slots(sampler, outcome=lambda case: "Arrived"):
    attempts = []
    k = len(sampler.memory["pool"])
    for ep in range(k, k + 20*k + 10):
        case = sampler.next_case(37, ep)
        if "rehearsal" in case:
            attempts.append(case)
            sampler.finish_rehearsal(case, outcome(case))
    return attempts


class MatchedTests(unittest.TestCase):
    def test_control_pays_for_one_screen_but_never_rehearses(self):
        control = schedule("d0")
        self.assertEqual(control.spent, 411)
        for ep in range(4, 104):
            self.assertEqual(control.next_case(37, ep), scenario("train", 37, "hard", ep))
        self.assertEqual(control.exposure()["rehearsals"], 0)
        with self.assertRaises(ValueError):
            control.refresh(dict(cut=150000, steps=0, pool=[]))

    def test_quota_rounds_and_reserves_coverage(self):
        spec = protocol("d2", 200000, 50000)
        self.assertEqual(regression_quota(spec, 0, 0), 0)
        self.assertEqual(regression_quota(spec, 5, 2), 6)
        self.assertEqual(regression_quota(spec, 7, 3), 8)
        with self.assertRaises(ValueError):
            regression_quota(spec, 2, 3)
        for k in range(1, 100):
            for r in range(k+1):
                q = regression_quota(spec, k, r)
                self.assertTrue(2*r <= q <= min(r+k, 4*r))
                self.assertTrue(k-r <= 2*k-q <= 4*(k-r))

    def test_common_coverage_caps_counts_and_class_order(self):
        for k, r in ((0, 0), (1, 0), (4, 4), (5, 2), (7, 3), (12, 1), (10, 9)):
            results = {}
            for method in MATCHED[1:]:
                sampler = schedule(method, k, r)
                cases = run_slots(sampler, lambda c: "Collision" if c["index"] == 0 else "Arrived")
                results[method] = cases
                self.assertEqual([c["rehearsal"] for c in cases], list(range(k+9, k+20*k, 10)))
                self.assertEqual({c["index"] for c in cases[:k]}, set(range(k)))
                counts = Counter(c["index"] for c in cases)
                self.assertTrue(all(n <= 4 for n in counts.values()))
                if method == "d1":
                    self.assertEqual(counts, Counter({i: 2 for i in range(k)}))
                self.assertEqual(sampler.exposure()["regressions"], regression_quota(sampler.spec, k, r))
                self.assertEqual(sampler.memory["remaining"], 0)
            self.assertEqual(results["d1"][:k], results["d2"][:k])
            self.assertEqual(results["d2"][:k], results["d3"][:k])
            self.assertEqual([c["regression"] for c in results["d2"]],
                             [c["regression"] for c in results["d3"]])

    def test_feedback_only_affects_unrecovered_regressions_and_respects_cap(self):
        fixed = run_slots(schedule("d2", 6, 3))
        self.assertEqual(run_slots(schedule("d3", 6, 3)), fixed)
        events = ["Collision", "Max Steps", "Arrived", "Collision", "Arrived", "Arrived"]
        adaptive = schedule("d3", 6, 3)
        actual = run_slots(adaptive, lambda c: events[c["index"]])
        self.assertEqual([c["index"] for c in actual[6:] if c["regression"]], [0, 0, 0, 1, 1])
        self.assertEqual([c for c in fixed if not c["regression"]],
                         [c for c in actual if not c["regression"]])
        with self.assertRaises(ValueError):
            adaptive.finish_rehearsal(actual[-1], "Arrived")
