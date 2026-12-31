import unittest
from curriculum.stage5ar5_analysis import DEV, score, contrasts, LABELS, FIELDS


class Evaluation(unittest.TestCase):
    def test_paired_interaction(self):
        scores = {
            (s, a): dict.fromkeys(FIELDS, level + s)
            for s in DEV.seeds
            for a, level in zip(LABELS, [2, 4, 3, 8])
        }
        cells = {(r["comparison"], r["metric"]): r for r in contrasts(scores)}
        self.assertEqual(cells["interaction", "auc5"]["mean"], 3)
        self.assertEqual(cells["interaction", "auc5"]["low"], 3)
        self.assertEqual(cells["shuffled", "auc5"]["mean"], 5)
        self.assertEqual(cells["fresh_order", "auc5"]["mean"], 1)

    def test_late_transitions(self):
        panel = {
            (304, "mixed", k): s
            for k, s in dict(first="C" * 100, pivot="A" * 100, late="AC" * 50, final="AAEE" * 25).items()
        }
        r = score(304, "mixed", dict(a0=0, a50=0, a100=0), 130800, panel)
        self.assertEqual((r["lost"], r["recovered"], r["kept"]), (25, 25, 25))
        self.assertEqual(r["auc5"], 31.25)
        self.assertEqual(r["auc6"], 28.125)
