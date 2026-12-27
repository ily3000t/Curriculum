import unittest

from curriculum import stage4i1 as plan


class RegistrationTests(unittest.TestCase):
    def test_locked_grid(self):
        cfg = plan.configuration()
        self.assertEqual(len(cfg["arms"]), 7)
        self.assertEqual(len({(j["seed"], j["method"]) for j in cfg["jobs"]}), 24)
        self.assertEqual(sum(j["steps"] for j in cfg["jobs"]), 4800000)
        self.assertEqual(len(plan.inputs()), 820)
        self.assertEqual(len({x["sumo"] for x in plan.inputs()}), 820)
        self.assertTrue(all(j["updates"] == 199900 for j in cfg["jobs"]))
        self.assertFalse(any("evaluation" in j for j in cfg["jobs"]))

    def test_disallow_development_pilot_and_old_methods(self):
        for seed, method, flag in [(304, "sfl", True), (631, "uniform", False),
                                   (101, "staged", False), (304, "fresh", False)]:
            with self.assertRaises(ValueError):
                plan.trial(seed, method, pilot=flag)

    def test_stream_overlap(self):
        sample = plan.scenario("train", 304, "hard", 0)
        reserved = plan.inputs()[0]
        for key in plan.GROUPS:
            with self.assertRaises(ValueError):
                plan.check_streams([dict(sample, **{key: reserved[key]})], [reserved])

    def test_charge_cutpoints_and_reset(self):
        rows = [dict(case={}), dict(steps=10), dict(case={})]
        self.assertEqual(plan.costs(rows, [0, 10, 20, 30, 40], 2, pool=8, probe={10: 7, 30: 5}),
                         [0, 14, 31, 49, 64])
        with self.assertRaises(ValueError):
            plan.costs(rows[:2], [0, 10, 20, 30, 40], 2)

    def test_reject_imbalanced_plan_before_historical_io(self):
        cfg = plan.configuration()
        cfg["jobs"][-1]["steps"] -= 1
        with self.assertRaisesRegex(ValueError, "Changed benchmark"):
            plan.inspect(cfg, plan.inputs())
