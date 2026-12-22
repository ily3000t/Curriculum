import unittest

import numpy as np

from curriculum import stage4g3, stage4h2


class TransferTest(unittest.TestCase):
    def test_fresh_panel(self):
        old = stage4g3.panel()
        new = stage4h2.panel()
        self.assertEqual(len(new), 100)
        for key in ("sumo", "behavior", "delay"):
            self.assertEqual(len({r[key] for r in old + new}), 200)
        self.assertEqual(stage4h2.BUDGETS, (100000, 150000, 200000))

    def test_progress_is_net_gain(self):
        sample = [[1, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1], [0, 0, 0]]
        grid = np.tile(np.repeat([sample], 5, axis=1), (8, 1, 1))
        bands = np.repeat([0, 1, 2], 10)
        result = stage4h2.progress(grid, bands, draws=200)
        self.assertTrue(result["sufficient"])
        low, mid, high = result["groups"].values()
        self.assertEqual([low[k] for k in ("gained", "lost", "net")], [40, 40, 0])
        self.assertIsNone(mid["recovered"])
        self.assertEqual(high["recovered"], .5)
        self.assertEqual(high["sustained_gain"], 40)
        self.assertEqual(high["persistent_failure"], 40)
        self.assertEqual(result["contrast"]["mean"], .5)
        self.assertEqual(result["contrast"]["positive"], 8)
        self.assertEqual(result, stage4h2.progress(grid, bands, draws=200))

    def test_paired_seed_resampling_and_empty_strata(self):
        x = np.zeros((8, 30, 3), dtype=int)
        x[:4, :, 2] = 1
        x[4:, :, 0] = 1
        result = stage4h2.progress(x, np.repeat([0, 1, 2], 10), draws=100)
        self.assertEqual(result["contrast"]["ci95"], [0, 0])
        self.assertFalse(stage4h2.progress(x, [0]*30, draws=100)["sufficient"])
        with self.assertRaises(ValueError):
            stage4h2.progress(x[:, :, :2], [0]*30)
