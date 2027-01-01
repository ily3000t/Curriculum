import unittest

from curriculum.stage5ar7_analysis import DEV, PAIRS, ARM, base


class PairedComparisons(unittest.TestCase):
    def test_weight_and_collision_gate(self):
        data = {
            (s, a): dict.fromkeys(base.PRIMARY + base.EXTRA, 0)
            for s in DEV.seeds
            for a in (ARM, *base.METHODS)
        }
        for s in DEV.seeds:
            data[s, ARM].update(auc5=1.25, collision=1)
        rows, passed = base.paired(data, PAIRS)
        self.assertEqual(len(rows), 55)
        self.assertTrue(all(passed.values()))
        self.assertFalse(any(r["metric"] in base.EXTRA and r["right"] == "hard" for r in rows))
        data[304, ARM]["collision"] = 2
        self.assertFalse(any(base.paired(data, PAIRS)[1].values()))
