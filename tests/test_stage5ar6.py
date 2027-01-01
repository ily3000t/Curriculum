import unittest
from curriculum.stage5ar6 import allocation, settings
from curriculum.development import DEVELOPMENT


class Budget(unittest.TestCase):
    def test_formal(self):
        self.assertEqual(list(allocation()), list(map(str, DEVELOPMENT.seeds)))
        self.assertEqual(set(allocation().values()), {70000})
        self.assertEqual(sum(allocation().values()), 560000)

    def test_no_active_secondary_quota(self):
        source = dict(
            config=dict(second_steps=15000, second_by_band=dict(low=5000, middle=5000, high=5000)),
            fork="original",
            manifest="data",
        )
        task = settings(
            dict(work=allocation(), shared={"304": "x"}, historical={"304": "y"}, protocol="v"), source, "304"
        )
        self.assertEqual(task["second_steps"], 0)
        self.assertEqual(
            task["history_steps"] + task["replay_steps"] + sum(task["second_by_band"].values()), 0
        )
        self.assertEqual(task["reference_second_steps"], source["config"]["second_steps"])
        self.assertEqual(sum(source["config"]["second_by_band"].values()), 15000)
