import unittest
import numpy as np
from curriculum.stage5ar3 import independent, compare_visits, BANDS


class Order(unittest.TestCase):
    def test_private_stream_and_membership(self):
        origin = {b: tuple(range(i, 192, 3)) for i, b in enumerate(BANDS)}
        state = np.random.get_state()
        a = independent(origin, 304)
        self.assertEqual(a, independent(origin, 304))
        self.assertNotEqual(a, independent(origin, 309))
        self.assertEqual(np.random.get_state()[2:], state[2:])
        np.testing.assert_array_equal(np.random.get_state()[1], state[1])
        for b in BANDS:
            self.assertCountEqual(a[b], origin[b])
            self.assertNotEqual(a[b], origin[b])
        with self.assertRaises(ValueError):
            independent(dict(origin, high=origin["low"]), 304)

    def test_common_partners_are_ordered(self):
        a = {b: list(range(12)) for b in BANDS}
        self.assertEqual(compare_visits(a, a, 8), dict.fromkeys(BANDS, 12))
        for x in (list(range(7)), list(range(1, 10))):
            with self.assertRaises(ValueError):
                compare_visits(a, dict(a, high=x), 8)
