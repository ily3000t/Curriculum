import unittest

from curriculum import stage4j2 as natural
from curriculum.j_panel import public, validate


class NaturalTests(unittest.TestCase):
    def test_subsets_are_not_resamples(self):
        sets = natural.sensitivity({s: s for s in range(8)})
        self.assertEqual(len({r["seeds"] for r in sets}), 56)
        self.assertEqual(min(r["auc_pp"] for r in sets), 2.)

    def test_losses_and_common_control(self):
        rows = public()
        result, _ = natural.compute(rows, None)
        for r in result["diagnosis"]:
            self.assertEqual(r["natural20"]-r["natural15"], r["CA"]+r["EA"]-r["AC"]-r["AE"])
            for e in "CE":
                self.assertLessEqual(r["both_stable_"+e], r["both_arrive_"+e])
        rows[1]["case"] = 0
        with self.assertRaises(ValueError):
            validate(rows)
