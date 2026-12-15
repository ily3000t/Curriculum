import unittest

import numpy as np

from curriculum.replication import (arrays, budget_study, budget_trial, contrast,
                                    transition_table)


class ReplicationTest(unittest.TestCase):
    def setUp(self):
        a, c, e = "Arrived", "Collision", "Emergency Stopping"
        self.panel = np.array([
            [[a, a, a], [c, c, a]],  # candidate: one replicate
            [[a, a, a], [c, c, c]],  # candidate: two replicates
            [[c, c, a], [c, c, c]],  # control: persistent collision is not a regression
            [[e, a, c], [c, e, a]],  # control: no replicate
            [[c, a, a], [a, c, c]],  # neither group: current outcome must be a collision
        ])
        self.draws = np.tile(np.arange(5), (4, 1))

    def test_screening_does_not_leak(self):
        result = contrast(self.panel, self.draws)
        self.assertEqual(result["candidate"]["replications"], 3)
        self.assertEqual(result["candidate"]["any"], 2)
        self.assertEqual(result["candidate"]["both"], 1)
        self.assertEqual(result["control"]["replications"], 1)
        self.assertEqual(result["control"]["new_collisions"], 2)
        self.assertEqual(result["difference"], .5)
        self.assertEqual(result["interval95"], [.5, .5])
        self.assertEqual(result["leave_one_valid"], 5)
        transitions = transition_table(self.panel[:, 0, 0], self.panel[:, 1, 0])
        self.assertEqual(transitions["Arrived"]["Collision"], 2)
        self.assertEqual(transitions["Collision"]["Arrived"], 1)

    def test_missing_denominator_and_grouped_resampling(self):
        result = contrast(self.panel[:2], np.array([[0, 1]]))
        self.assertIsNone(result["difference"])
        self.assertIsNone(result["interval95"])
        self.assertEqual(result["bootstrap_valid"], 0)
        draws = np.array([[0, 1, 0, 1, 1], [0, 0, 2, 2, 2]])
        result = contrast(self.panel, draws)
        self.assertEqual(result["bootstrap_valid"], 1)
        self.assertEqual(result["interval95"], [0, 0])

    def test_cost_includes_incomplete_followup(self):
        cost = np.full(self.panel.shape, 10)
        short = budget_trial(self.panel, cost, [0], (10, 49))
        self.assertEqual(short, (59, 1, 0, 0, 1))
        full = budget_trial(self.panel, cost, [0], (10, 50))
        self.assertEqual(full, (60, 1, 1, 1, 0))

    def test_no_use_of_final_checkpoint(self):
        panel = np.tile(self.panel, (1, 2, 1))
        cost = np.full(panel.shape, 800)
        first = budget_study(panel, cost, 11)
        panel[:, -1] = "Max Steps"
        cost[:, -1] = 1
        self.assertEqual(first, budget_study(panel, cost, 11))
        self.assertLessEqual(first["max_steps"], 20000)

    def test_duplicate_or_missing_cells(self):
        row = dict(index=0, stream=0, checkpoint=50000, outcome="Arrived", steps=100)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            arrays([row, row])
        with self.assertRaisesRegex(ValueError, "Missing"):
            arrays([row])

    def test_windows_within_one_flow_are_resampled_together(self):
        # A single flow can be screened into opposite groups in adjacent windows.
        a, c = "Arrived", "Collision"
        panel = np.array([[[a, a, a], [c, c, c], [c, c, c]],
                          [[a, a, a], [c, a, a], [c, c, c]]])
        result = contrast(panel, np.array([[0, 0], [1, 1]]))
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["leave_one_range"], [-1., 1.])
        np.testing.assert_allclose(result["interval95"], [-.95, .95])

    def test_stopped_screen_does_not_create_future_case(self):
        # Two flows, budget fits the first screening episode but not the second.
        panel = np.tile(self.panel[:2], (1, 2, 1))
        cost = np.full(panel.shape, 10)
        outcome = budget_trial(panel, cost, [0, 1], (15, 100, 100))
        self.assertEqual(outcome, (75, 1, 1, 1, 0))
