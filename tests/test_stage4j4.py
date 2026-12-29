import unittest

import numpy as np

from curriculum import stage4j4 as scene
from curriculum.j_panel import public


class SceneTests(unittest.TestCase):
    def test_relative_speed_bands_do_not_turn_absence_into_zero(self):
        from curriculum.stage4j4_speed import speed_labels
        data = [dict(front_dv=v, rear_dv=v) for v in ("", "3", "7")]
        bins, cuts = speed_labels([{"case": i} for i in range(3)], data)
        self.assertEqual(cuts["front"], 5)
        self.assertEqual([r["front_dv"] for r in bins], ["absent", "lower", "upper"])

    def test_age_overwrite_stale_and_missing(self):
        self.assertEqual(scene.received_age([2, 1, 2, 0, 3]), [1, 2, 1, 0, 1])
        self.assertEqual(scene.received_age([0, 0, 0]), [0, 0, 0])

    def test_exclude_seed_and_traffic(self):
        values = np.zeros((8, 100, 4), int)
        mask = np.ones((8, 100), bool)
        values[1, :, 2] = 3
        values[:, 3, 2] = 3
        values[4, 7, 1] = 1
        picks, enough = scene.select(mask, values)
        self.assertTrue(enough.all())
        self.assertEqual(picks[1, 3], 1)
        self.assertEqual(picks[1, 4], 2)
        mask[5:] = False
        self.assertFalse(scene.select(mask, values)[1][1, 3])

    def test_categories_exclude_future(self):
        rows = public()
        statuses = [scene.state(r) for r in rows]
        self.assertEqual(set(statuses), {"new", "stable", "lost", "missed"})
        for r in rows:
            r["fresh20"] = r["natural15"] = "T"
        self.assertEqual(statuses, [scene.state(r) for r in rows])

    def test_pairing(self):
        mask = np.ones((8, 100), bool)
        x = np.ones((8, 100))
        out = scene.compare(x, mask, np.ones((3, 8)), np.ones((3, 100)))
        self.assertEqual((out["wins"], out["low"], out["high"]), (8, 12.5, 12.5))
