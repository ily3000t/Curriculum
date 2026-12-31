import unittest
from curriculum.stage5ar1 import area, order
from curriculum.development import DEVELOPMENT


class Grids(unittest.TestCase):
    def test_uneven_intervals(self):
        d = {0: 0, 50000: 0, 100000: 0, 150000: 0.625, 200000: -2.375}
        self.assertEqual(area(d), -0.140625)
        d[175000] = 1
        self.assertEqual(area(d), 0.09375)
        d[132000] = 0
        self.assertAlmostEqual(area(d), 0.04375)

    def test_pairs(self):
        self.assertCountEqual(order, DEVELOPMENT.seeds)
        self.assertEqual(len(order), 8)
