from unittest import TestCase
from curriculum.stage5ar2 import rollup


class Exposure(TestCase):
    def test_measured_zero_is_distinct_from_absent_in_4h(self):
        rows = [
            dict(arm="new", seed=1, steps=23, reads=0),
            dict(arm="old", seed=1, steps=5, reads=""),
            dict(arm="new", seed=2, steps=2, reads=6),
        ]
        self.assertEqual(rollup(rows, "arm"), {"new": {"steps": 25, "reads": 6}, "old": {"steps": 5}})
