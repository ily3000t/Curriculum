import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum.stage4c import ARMS, aggregate, compare, paired_change, regressions, transitions


class Stage4CTest(unittest.TestCase):
    def test_at_risk_denominators_and_shared_successes(self):
        a, c, e = "Arrived", "Collision", "Emergency Stopping"
        data = {m: [[a, a, c], [a, c, c], [e, c, a]] for m in ARMS}
        data["m2"] = [[a, a, c], [a, a, a], [a, c, c]]
        stats = regressions(data)
        self.assertEqual(stats["hard"]["combined"], dict(eligible=3, collisions=1, lost=2,
                                                        fr=1/3, loss_rate=2/3))
        self.assertEqual(stats["m2"]["combined"]["fr"], 2/5)
        self.assertEqual(stats["m2"]["common"]["eligible"], 3)
        self.assertEqual(stats["m2"]["common"]["fr"], 0)
        self.assertEqual(stats["m1"]["windows"][1]["loss_rate"], 1)
        self.assertIsNone(transitions([(e, c)])["fr"])
        with self.assertRaises(ValueError):
            regressions(dict(data, m2=[[a]]*3))

    def test_event_gains_and_losses_use_the_same_positions(self):
        self.assertEqual(paired_change("ACCAA", "CAAAA", "C"), dict(gained=2, lost=1))
        with self.assertRaises(ValueError):
            paired_change("AA", "A", "A")

    def test_equal_seed_weight_and_undefined_rates(self):
        results = {}
        for seed, auc, fr in [(11, 0.75, 0.25), (23, 0.5, None)]:
            metrics = dict(auc=auc, fr=fr)
            results[str(seed)] = dict(seed=seed, arms={m: dict(metrics=metrics) for m in ARMS},
                                      contrasts={"m2-hard": dict(delta=metrics)})
        total = aggregate(results)
        self.assertEqual(total["means"]["m1"], dict(auc=0.625, fr=None))
        self.assertEqual(total["differences"]["m2-hard"], dict(auc=0.625, fr=None))

    def test_reject_invalid_arms_and_mismatched_initialization(self):
        with self.assertRaisesRegex(ValueError, "one run"):
            compare([])
        with patch("curriculum.stage4c.audit", return_value=({}, {"method": "sfl"})):
            with self.assertRaisesRegex(ValueError, "arm"):
                compare([Path("sfl")])
        from curriculum.retention import protocol
        settings = dict(steps=800, interval=200, safety=False, validation_seed=84, delay_mode="uniform",
                        max_delay=20, seed=11)
        info = dict(steps_per_level={"hard": 800}, training_steps=800, validation_curve=[],
                    probe_steps=0, updates=700, simulation_steps={}, validation_auc=0,
                    final_validation=dict(outcomes={k: dict(count=0, fraction=0) for k in
                                          ("Arrived", "Collision", "Max Steps", "Emergency Stopping")}))
        trials = [(dict(settings=settings, initial_policy="a"), dict(info, method="hard")),
                  (dict(settings=dict(settings, retention=protocol("m2", 800, 200)),
                        initial_policy="b"), dict(info, method="m2"))]
        with patch("curriculum.stage4c.audit", side_effect=trials), \
                patch("curriculum.stage4c.read", return_value=[]), \
                patch("curriculum.stage4c.rehearsal", return_value=([], [])):
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                compare([Path("hard"), Path("m2")])
