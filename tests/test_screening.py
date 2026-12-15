import unittest

from curriculum.screening import analyze, capped, compare, observations


def replay(traffic, train="Collision", previous="Arrived", repeats=1, cut=100000, seed=11):
    rows = []
    for stream in range(3 if previous else 1):
        common = dict(sumo=traffic, cut=cut, end=traffic, seed=seed, train_outcome=train, stream=stream)
        rows.append(dict(common, checkpoint=cut, steps=7, sim_steps=108,
                         outcome="Collision" if previous else "Arrived"))
        if previous:
            old = previous if not stream else ("Arrived" if repeats >= stream else "Collision")
            rows.append(dict(common, checkpoint=cut - 50000, steps=13, sim_steps=114, outcome=old))
    return rows


class ScreeningTest(unittest.TestCase):
    def test_selection_replication_and_cost_partition(self):
        rows = (replay(1) + replay(2, previous="Emergency Stopping", repeats=2)
                + replay(3, previous=None) + replay(4, train="Arrived", repeats=0))
        result = analyze(rows)
        subset = result["pooled"]["training_collisions"]
        self.assertEqual(subset["steps"], 47)
        self.assertEqual(subset["previous"], {"Arrived": 1, "Emergency Stopping": 1})
        self.assertEqual(subset["candidates"], dict(records=1, trials=2, events=1, any=1, both=0))
        self.assertEqual(subset["controls"]["both"], 1)
        self.assertEqual(result["pooled"]["recall"], 0.5)
        self.assertEqual(result["costs"]["screening"]["control_steps"], 47)
        self.assertEqual(result["costs"]["other_d0"]["control_steps"], 20)
        self.assertEqual(result["costs"]["extra_delays"]["control_steps"], 120)
        self.assertEqual(result["costs"]["total"]["control_steps"], 187)
        self.assertFalse(result["preliminary_advantage"])

    def test_uniform_expectation_uses_each_window_sampling_fraction(self):
        rows = (replay(1) + replay(2, train="Arrived", previous=None)
                + replay(3, cut=150000) + replay(4, cut=150000, previous=None)
                + replay(5, train="Arrived", previous=None, cut=150000))
        result = compare(observations(rows))
        uniform = result["uniform_expectation"]
        self.assertAlmostEqual(uniform["candidates"], 1/2 + 2/3)
        self.assertAlmostEqual(uniform["steps"], 27/2 + 34*2/3)
        self.assertAlmostEqual(uniform["steps_per_candidate"], (27/2 + 34*2/3) / (1/2 + 2/3))
        self.assertEqual(result["training_collisions"]["steps_per_candidate"], 47/2)

    def test_budget_charges_partial_prior_and_resets_per_window(self):
        items = observations(replay(2) + replay(1, previous=None) + replay(3, cut=150000))
        self.assertEqual(capped(items, 20), dict(steps=40, completed=2, candidates=1))
        self.assertEqual(capped(items, 27), dict(steps=47, completed=3, candidates=2))
        self.assertEqual(capped(items, 4), dict(steps=8, completed=0, candidates=0))

    def test_no_discovery_is_not_zero_cost(self):
        result = compare(observations(replay(1, previous=None)))
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["training_collisions"]["steps_per_candidate"])
        self.assertIsNone(result["uniform_expectation"]["steps_per_repeated"])

    def test_reject_incomplete_or_repeated_rows(self):
        rows = replay(1)
        for invalid in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                observations(invalid)

    def test_all_windows_required_and_replication_does_not_gate_selection(self):
        rows = []
        for seed in (11, 23):
            for cut in (100000, 150000):
                rows += replay(len(rows), seed=seed, cut=cut, repeats=0)
                rows += replay(len(rows), train="Arrived", seed=seed, cut=cut, previous=None)
        self.assertTrue(analyze(rows)["preliminary_advantage"])
        self.assertFalse(analyze(rows[:-7])["preliminary_advantage"])
