import unittest
from pathlib import Path
import os
from unittest.mock import patch

from curriculum import step_budget
from curriculum.records import simulation_args
from curriculum.retention import CONFIRMED, Retention, protocol, screen


def fixture(method, count=4, steps=200000):
    cfg = dict(method=method, seed=37, curriculum_seed=10037, steps=steps, interval=steps//4,
               retention=protocol(method, steps, steps//4))
    sampler = Retention(cfg)
    return cfg, sampler, [sampler.next_case(37, i) for i in range(count)]


def result(outcome, steps=10):
    return dict(outcome=outcome, steps=steps, sim_steps=steps+3)


class PriorityTests(unittest.TestCase):
    @patch("os.environ", dict(os.environ, SUMO_HOME="SUMO"))
    def test_identical_evidence_only_on_original_regressions(self):
        def evaluate(case):
            calls.append(case)
            i, stream = case["index"], case.get("confirmation_stream", 0)
            if case["checkpoint"] == 50000:
                return result("Collision" if i == 2 else "Arrived")
            return result("Collision" if not stream or i == 0 or (i == 3 and stream == 1)
                          else "Arrived")

        traces = []
        for method in CONFIRMED:
            cfg, sampler, cases = fixture(method)
            calls = []
            report = screen(cfg, 100000, cases, evaluate)
            traces.append(calls)
            sampler.refresh(report)
            self.assertEqual((sampler.probe_steps, report["episodes"], report["simulation_steps"]),
                             (170, 17, 221))
            extra = report["confirmation"]
            self.assertTrue(extra["complete"])
            self.assertEqual(extra["steps"], 90)
            self.assertEqual([(r["index"], r["trials"], r["hits"]) for r in extra["evidence"]],
                             [(0, 2, 2), (1, 2, 0), (3, 2, 1)])
            weights = {e["index"]: e["confidence"] for e in sampler.memory["pool"]}
            self.assertEqual(weights, {0: 2, 1: 1, 2: 1, 3: 1.5} if method != "e1"
                             else dict.fromkeys(range(4), 1))
            self.assertEqual(len({simulation_args(c, Path("."))[-2] for c in calls}), len(calls))
            for i, original in enumerate(cases):
                rows = [c for c in calls if c["index"] == i]
                for key in ("behavior", "sumo"):
                    self.assertEqual({c[key] for c in rows}, {original[key]})
                self.assertEqual(len({c["delay"] for c in rows}), 1 if i == 2 else 3)
        self.assertEqual(traces, [traces[0]] * 3)

    def test_incomplete_pair_neither_negative_nor_upweighted(self):
        cfg, sampler, cases = fixture("e3", 1, 800)

        def evaluate(case):
            if case.get("confirmation_stream") == 2:
                return result("Probe Horizon", case["limit"])
            return result("Collision" if case["checkpoint"] == 400 else "Arrived", 5)

        report = screen(cfg, 400, cases, evaluate)
        extra = report["confirmation"]
        self.assertEqual(extra["evidence"], [dict(index=0, trials=1, hits=1)])
        self.assertEqual(extra["steps"], 20)
        self.assertFalse(extra["complete"])
        sampler.refresh(report)
        entry = sampler.memory["pool"][0]
        self.assertEqual(entry["confidence"], 1)
        for i in range(1, 11):
            case = sampler.next_case(37, i)
        sampler.charge_rehearsal(case, 20)
        sampler.finish_rehearsal(case, step_budget.LIMIT)
        self.assertEqual((entry["natural"], entry["arrivals"]), (0, 0))
        for field, value in (("steps", 21), ("complete", True), ("evidence", [])):
            with self.assertRaisesRegex(ValueError, "evidence"):
                step_budget.assign_confidence(sampler.spec, [entry],
                                              dict(report, confirmation=dict(extra, **{field: value})))

    def test_no_confirmation_for_ordinary_cases(self):
        cfg, sampler, cases = fixture("e3", 1)
        report = screen(cfg, 100000, cases, lambda case: result("Collision"))
        sampler.refresh(report)
        self.assertEqual((sampler.probe_steps, report["episodes"]), (20, 2))
        self.assertEqual(report["confirmation"]["evidence"], [])
        self.assertTrue(report["confirmation"]["complete"])

    def test_priority_only_changes_choices_within_class(self):
        a = dict(previous="Arrived", used=60, confidence=1, arrivals=0, natural=7)
        b = dict(a, used=90, confidence=2, arrivals=4)
        ordinary = dict(a, previous="Collision", used=100)
        budget = dict(target=[200, 300], used=[100, 150])
        memory = dict(pool=[a, b, ordinary], step_budget=budget)
        spec = protocol("e3", 200000, 50000)
        self.assertIs(step_budget.choose(spec, memory), b)
        self.assertEqual(step_budget.priority(spec, b), 2)
        self.assertLess(step_budget.priority(spec, dict(b, arrivals=7)), 2)
        b["confidence"] = 1
        self.assertIs(step_budget.choose(spec, memory), b)
        self.assertIs(step_budget.choose(protocol("e2", 200000, 50000), memory), a)
        memory["pool"] = [ordinary, a, b]
        self.assertIs(step_budget.choose(spec, memory), ordinary)
        b["used"] = 0
        budget["used"][1] = 60
        self.assertIs(step_budget.choose(spec, memory), b)
