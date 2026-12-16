import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum.stage4c import aggregate, regressions
from curriculum.stage4d import ARMS, PAIRS, diagnose, exposure, origin


class MatchedAnalysisTests(unittest.TestCase):
    def test_aggregate_uses_all_matched_methods_and_only_planned_contrasts(self):
        records = {}
        for seed in (37, 59):
            records[str(seed)] = dict(seed=seed, arms={m: dict(metrics=dict(auc=seed/100)) for m in ARMS},
                                      contrasts={f"{a}-{b}": dict(delta=dict(fr=None)) for a, b in PAIRS})
        result = aggregate(records)
        self.assertEqual(list(result["means"]), list(ARMS))
        self.assertEqual(result["means"]["d3"]["auc"], .48)
        self.assertEqual(len(result["differences"]), 6)
        self.assertIsNone(result["differences"]["d3-d2"]["fr"])
        del records["59"]["arms"]["d0"]
        with self.assertRaisesRegex(ValueError, "Different methods"):
            aggregate(records)

    def test_prefix_identity_survives_child_restart_at_same_training_step(self):
        prefix = dict(kind="hard_prefix", steps=400, budget=400, source="prefix", sha256="hash")
        child = dict(steps=400, budget=411, source="first")
        parent = dict(purpose="baseline-d1", resume=prefix)
        current = dict(purpose="baseline-d1", resume=child)
        with patch("curriculum.stage4d.read", side_effect=[current, parent]):
            self.assertEqual(origin(Path("runs/new"), 400, "d1"), (Path("runs/prefix"), "hash"))
        with patch("curriculum.stage4d.read", return_value=current):
            with self.assertRaisesRegex(ValueError, "Cycle"):
                origin(Path("runs/new"), 400, "d1")

    def test_common_denominator_requires_success_in_all_five_arms(self):
        rows = {m: [["Arrived"], ["Arrived"], ["Collision"]] for m in ARMS}
        rows["d0"][1] = ["Collision"]
        stats = regressions(rows, ARMS)
        self.assertEqual(stats["hard"]["combined"]["fr"], 0.5)
        self.assertEqual(stats["hard"]["common"]["fr"], 0)
        self.assertEqual(stats["d0"]["common"]["fr"], 1)

    def test_open_rehearsal_is_not_completed(self):
        arm = dict(training_steps=790, probe_steps=10,
                   rounds=[dict(candidates=1, regressions=1, starts=2, regression_starts=2)])
        start = dict(case=dict(index=1, regression=True, rehearsal=3))
        self.assertEqual(exposure([start, dict(outcome="Collision"), start], arm, "d3"),
                         [(1, True), (1, True)])
        self.assertEqual(arm["allocation"]["completed_regressions"], 1)
        self.assertEqual(arm["allocation"]["outcomes"], {"Collision": 1})

    def test_require_matched_charges_and_realized_feedback(self):
        arms = {m: dict(probe_steps=30, rounds=[dict(candidates=2, charge=30)],
                        allocation=dict(completed=4, regression_slots=4)) for m in ARMS[1:]}
        choices = {m: [(0, True), (1, True)] * 2 for m in ARMS[2:]}
        choices["d0"] = []
        self.assertFalse(diagnose(arms, choices)["feedback_identifiable"])
        choices["d3"][2] = (1, True)
        result = diagnose(arms, choices)
        self.assertEqual(result["changed_regression_slots"], [3])
        self.assertTrue(result["feedback_identifiable"])
        arms["d3"]["allocation"]["completed"] = 3
        self.assertFalse(diagnose(arms, choices)["feedback_identifiable"])
        choices["d3"][2] = (1, False)
        with self.assertRaisesRegex(ValueError, "category"):
            diagnose(arms, choices)
        arms["d3"]["probe_steps"] = 31
        with self.assertRaisesRegex(ValueError, "charges"):
            diagnose(arms, choices)
