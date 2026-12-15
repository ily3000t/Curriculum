import unittest
from collections import Counter
from unittest.mock import Mock

from curriculum.records import scenario
from curriculum.retention import Retention, collisions, protocol, screen


def config(method="m2"):
    return dict(method=method, steps=200_000, interval=50_000, seed=11, curriculum_seed=10011,
                retention=protocol(method, 200_000, 50_000))


def fresh(i):
    return scenario("train", 11, "hard", i)


def sampler(method="m2", count=2):
    schedule = Retention(config(method))
    for i in range(count):
        schedule.next_case(11, i)
    pool = [dict(index=i, previous="Arrived" if i == 0 else "Collision") for i in range(count)]
    schedule.refresh(dict(cut=100000, steps=500, pool=pool))
    return schedule


class RetentionTests(unittest.TestCase):
    def test_complete_recent_fresh_training_collisions_only(self):
        ledger = []
        for i in range(6):
            case = dict(fresh(0), rehearsal=i) if i == 2 else fresh(i)
            ledger.extend([dict(case=case), dict(index=i, steps=10,
                           outcome="Arrived" if i == 3 else "Collision")])
        self.assertEqual(collisions(ledger, 11, 50, 40), [fresh(1), fresh(4)])
        self.assertEqual(collisions(ledger[:-1], 11, 60, 50), [fresh(1), fresh(4)])
        ledger[2]["case"]["split"] = "validation"
        with self.assertRaises(ValueError):
            collisions(ledger, 11, 50, 40)

    def test_screen_pairs_only_current_collisions(self):
        events = iter(["Arrived", "Collision", "Arrived", "Collision", "Max Steps",
                       "Emergency Stopping"])
        calls = []

        def evaluate(case):
            calls.append((case["index"], case["checkpoint"], case["limit"]))
            return dict(steps=50, sim_steps=151, outcome=next(events))

        result = screen(config(), 100000, [fresh(i) for i in range(4)], evaluate)
        self.assertEqual(result["pool"], [dict(index=1, previous="Arrived"),
                                          dict(index=2, previous="Max Steps")])
        self.assertEqual(calls[2], (1, 50000, 9900))
        self.assertEqual((result["steps"], result["simulation_steps"]), (300, 906))
        self.assertEqual(result["incomplete"], 0)

    def test_charge_truncated_current_or_prior_and_exact_boundary(self):
        cfg = dict(config(), interval=200, steps=800, retention=protocol("m2", 800, 200))
        self.assertEqual(cfg["retention"]["window"], 160)
        for sequence, size, incomplete in [
            ([(40, "Probe Horizon")], 0, 1), ([(40, "Collision")], 0, 1),
            ([(30, "Collision"), (10, "Probe Horizon")], 0, 1),
            ([(30, "Collision"), (10, "Arrived")], 1, 0)
        ]:
            events = iter(sequence)

            def evaluate(_):
                steps, event = next(events)
                return dict(steps=steps, sim_steps=steps+101, outcome=event)

            result = screen(cfg, 400, [fresh(0), fresh(1)], evaluate)
            self.assertEqual((len(result["pool"]), result["incomplete"], result["steps"]),
                             (size, incomplete, 40))
        with self.assertRaises(ValueError):
            screen(cfg, 400, [fresh(0)], lambda _: dict(steps=41, sim_steps=142, outcome="Collision"))

    def test_weights_caps_fresh_sequence_and_expiry(self):
        self.assertEqual(sampler("m1").distribution()[1], [0.5, 0.5])
        self.assertEqual(sampler().distribution()[1], [2/3, 1/3])
        schedule = sampler(count=10)
        cases = [schedule.next_case(11, i) for i in range(10, 310)]
        repeats = [c for c in cases if "rehearsal" in c]
        self.assertEqual([c["rehearsal"] for c in repeats], list(range(19, 210, 10)))
        self.assertLessEqual(max(Counter(c["index"] for c in repeats).values()), 4)
        self.assertEqual([c for c in cases if "rehearsal" not in c], [fresh(i) for i in range(10, 290)])
        schedule.refresh(dict(cut=150000, steps=0, pool=[]))
        self.assertEqual(schedule.memory["pool"], [])
        self.assertEqual([schedule.next_case(11, i) for i in range(310, 330)],
                         [fresh(i) for i in range(290, 310)])
        self.assertEqual(schedule.probe_steps, 500)

    def test_actual_draw_uses_weights_and_saturated_cases_leave_pool(self):
        for method, probabilities in (("m1", [0.5, 0.5]), ("m2", [2/3, 1/3])):
            schedule = sampler(method)
            schedule.rng = Mock()
            schedule.rng.choice.return_value = 0
            for episode in range(2, 12):
                case = schedule.next_case(11, episode)
            schedule.rng.choice.assert_called_once_with(2, p=probabilities)
            self.assertTrue(case["regression"])
            self.assertEqual(schedule.memory["regressions"], 1)
        schedule = sampler(count=3)
        schedule.rng = Mock()
        schedule.rng.choice.return_value = 0
        choices = [schedule.next_case(11, i) for i in range(3, 63)]
        self.assertEqual([c["index"] for c in choices if "rehearsal" in c], [0, 0, 0, 0, 1, 1])
        self.assertEqual(schedule.memory["remaining"], 0)

    def test_no_unknown_sources_or_repeated_rounds(self):
        schedule = sampler()
        for changes in (dict(cut=100000), dict(steps=10001),
                        dict(pool=[dict(index=2, previous="Arrived")])):
            with self.assertRaises(ValueError):
                schedule.refresh(dict({"cut": 150000, "steps": 1, "pool": []}, **changes))
        self.assertEqual(schedule.probe_steps, 500)
        with self.assertRaises(ValueError):
            protocol("m1", 100000, 50000)
