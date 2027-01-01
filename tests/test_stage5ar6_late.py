import unittest

from curriculum.stage5ar6_late import split


class LateGroups(unittest.TestCase):
    def test_directions_and_disjoint_groups(self):
        groups = split("AACC" * 25, "ACAC" * 25, "ACCA" * 25, "AACC" * 25)
        self.assertEqual(sum(sum(n for key, n in g.items() if key != "at175") for g in groups), 100)
        for row in groups:
            outcome = {
                "both": "both",
                "first_only": "other_only",
                "other_only": "neither",
                "neither": "first_only",
            }[row["at175"]]
            self.assertEqual(row[outcome], 25)
