import csv
import unittest

from curriculum import stage4i5 as report
from curriculum.development import DEVELOPMENT as DEV


class DecisionTests(unittest.TestCase):
    def test_common_cap(self):
        costs = {a: [0, 100, 200, 300, 400] for a in report.plan.ARMS}
        costs["fresh"] = [0, 100, 200, 410, 520]
        cap, choices = report.at_cap(costs)
        self.assertEqual((cap, choices["hard"], choices["fresh"]), (400, 4, 2))
        costs["sfl"][-1] = 210
        with self.assertRaises(ValueError):
            report.at_cap(costs)

    def test_include_early_differences(self):
        def curve(a):
            return dict(n=100, counts={"Arrived": a, "Collision": [100-x for x in a],
                                      "Max Steps": [0]*5, "Emergency Stopping": [0]*5})
        values = report.contrast({"fresh": curve([0, 36, 63, 71, 75]),
                                  "sfl": curve([0, 31, 56, 71, 75])}, "sfl")
        self.assertEqual(values["units"], 24)
        decision = report.decision([values]*8, report.plan.configuration()["rules"], report.old_stats.draws())
        self.assertAlmostEqual(decision["auc"]["mean"], .03)
        self.assertEqual(decision["final"]["Arrived"]["mean"], 0)
        self.assertTrue(decision["passed"])
        with self.assertRaises(ValueError):
            report.decision([values]*7, report.plan.configuration()["rules"], report.old_stats.draws())

    def test_safety_gate_and_distinct_arms(self):
        rows, costs = {}, {}
        for seed in DEV.seeds:
            costs[str(seed)] = {}
            for a in report.plan.ARMS:
                costs[str(seed)][a] = [0, 50, 100, 200, 300]
                for t in DEV.grid:
                    key = report.evaluation.block(seed, a, t)
                    improved = a == "fresh" and t > DEV.fork
                    rows[key] = [dict(c, outcome=("Arrived" if i < (60 if improved else 40) else
                                 ("Collision" if improved else "Emergency Stopping")),
                                 steps=50, absolute_jerk=0.) for i, c in enumerate(report.plan.panel.panel())]
        table = report.analyze(rows, costs)
        self.assertEqual(len(table["summary"]), 7)
        self.assertEqual(len(table["decisions"]), 6)
        self.assertEqual(table["primary"], "fresh-sfl")
        records = list(csv.DictReader(report.csv_table(table).splitlines()))
        self.assertEqual(len(records), 56)
        fresh = next(r for r in records if r["arm"] == "fresh")
        self.assertEqual([fresh[k] for k in ("arrived_100000", "arrived_150000", "auc_percent",
                                             "sim_200000", "cap_step", "cap_unused", "cap_arrivals")],
                         ["40", "60", "47.500", "300", "200000", "0", "60"])
        primary = table["decisions"]["fresh-sfl"]
        self.assertEqual(primary["wins"], 8)
        self.assertFalse(primary["gates"]["collision"])
        self.assertFalse(primary["passed"])

    def test_exact_threshold_and_lower_bound(self):
        def assess(units, collision):
            samples = [dict(units=v, delta={k: [0]*4 + [collision if k == "Collision" else v]
                                           for k in report.events.EVENTS}) for v in units]
            return report.decision(samples, report.plan.configuration()["rules"], report.old_stats.draws())
        self.assertTrue(assess([8]*8, 1)["passed"])
        self.assertFalse(assess([7] + [8]*7, 1)["gates"]["magnitude"])
        self.assertFalse(assess([8]*8, 2)["gates"]["collision"])
        self.assertFalse(assess([0]*8, 0)["gates"]["lower"])
