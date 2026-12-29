import unittest

from curriculum import stage4k1 as k


class RegistrationTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(k.DEV.seeds)*len(k.ARMS)*(k.DEV.grid[-1]-k.DEV.fork), 2400000)
        self.assertNotIn(k.PILOT, k.DEV.seeds)
        self.assertEqual(k.ARMS, ("natural", "replay", "fresh"))

    def test_precommitted_rules(self):
        self.assertEqual(k.DEV.grid, (0, 50000, 100000, 150000, 200000))
        self.assertEqual(k.DEV.replay_steps, 15000)
        self.assertEqual(k.DEV.panel, 473)
