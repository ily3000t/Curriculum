import unittest

from curriculum.stage4k6 import points


class PanelTests(unittest.TestCase):
    def test_diagnostics_are_separate(self):
        job = dict(events=dict(begin1=132000, block1=139600, block2=157489),
                   checkpoints=dict.fromkeys(map(str, [132000, 139600, 150000, 157489, 175000, 200000])))
        self.assertEqual(points("fresh", job)["first"], 132000)
        self.assertEqual(points("replay", job)["pivot"], 150000)
        with self.assertRaises((AssertionError, RuntimeError, ValueError)):
            points("natural", job)
        del job["checkpoints"]["132000"]
        self.assertEqual(len(points("natural", job)), 5)
