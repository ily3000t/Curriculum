import unittest

from curriculum import stage5a1 as plan


class ProtocolTests(unittest.TestCase):
    def test_grid_and_cost(self):
        cfg, out = plan.protocol(), plan.estimates()
        self.assertEqual((len(set(cfg["jobs"])), out["planned_from_fork"], out["planned_if_shared"]),
                         (24, 2400000, 1920000))
        self.assertEqual(cfg["evaluation"]["primary"], ["continuous-cycle"])
        self.assertEqual(cfg["evaluation"]["weights"], [1, 2, 2, 2, 1])
        self.assertEqual(out["actual_training"], 0)
        plan.DEV.check_seeds(r["seed"] for r in out["rows"])
        for r in out["rows"]:
            self.assertEqual(r["start"]+r["background"]+r["history"]+r["transfer"], 200000)
            self.assertLess(r["continuous_at_pivot"], r["half"])
            self.assertLess(r["continuous_reads"], r["window_reads"])
            self.assertLess(r["window_reads"], r["cycle_reads"])

    def test_unusable_split(self):
        for t in (130000, 145000, 200000):
            with self.assertRaises((ValueError, AssertionError)):
                plan.targets(t)
