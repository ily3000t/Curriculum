import unittest
from curriculum.stage5ar4 import allocation


class PilotBudget(unittest.TestCase):
    def test_continuations_and_exact_repeat_budget(self):
        self.assertEqual(allocation(), dict(fresh=4000, fresh_resume=2500, mixed=4000, mixed_resume=2500))
        self.assertEqual(sum(allocation().values()), 13000)
