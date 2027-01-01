import unittest

from curriculum.stage5ar6_analysis import ARM, DEV, EXTRA, METHODS, PRIMARY, contrasts


class Decomposition(unittest.TestCase):
    def test_separate_initial_and_later_effects(self):
        data = {
            (s, a): dict.fromkeys(PRIMARY + EXTRA, s + v)
            for s in DEV.seeds
            for a, v in zip(METHODS, (3, 4, 6, 1, 4), strict=True)
        }
        rows, _ = contrasts(data)
        self.assertFalse(any(r["right"] == "hard" and r["metric"] in EXTRA for r in rows))
        auc = {(r["left"], r["right"]): r["mean"] for r in rows if r["metric"] == "auc5"}
        self.assertEqual(auc[ARM, "hard"], 1)
        self.assertEqual(auc["fresh_cycle", ARM], 2)
        self.assertEqual(auc["replay_cycle", ARM], -3)
        self.assertEqual(auc["cycle", ARM], 0)
        self.assertEqual(auc["fresh_cycle", "hard"], 3)

    def test_safety_gate(self):
        data = {(s, a): dict.fromkeys(PRIMARY + EXTRA, 0) for s in DEV.seeds for a in METHODS}
        for s in DEV.seeds:
            data[s, ARM].update(auc5=1, collision=1)
        self.assertTrue(contrasts(data)[1]["first_only-hard"])
        data[304, ARM]["collision"] = 2
        self.assertFalse(contrasts(data)[1]["first_only-hard"])
