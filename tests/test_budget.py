import json
import tempfile
import unittest
from pathlib import Path
import os
from unittest.mock import patch

from curriculum.baseline import validate_config, probe_cases, simulation_plan
from curriculum.records import scenario
from curriculum.rollout import rollout
from curriculum.retention import protocol


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(steps=4000, interval=2000, validation_episodes=3, probe_episodes=2,
                        seed=11, method="sfl", probe_horizon=300)

    @patch("os.environ", dict(os.environ, SUMO_HOME="SUMO"))
    def test_resume_keeps_executed_commands_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            common = ([0, 500, 1000], [scenario("validation", 84, "hard", 0)],
                      {500: [scenario("probe", 11, "hard", 0)]})
            original = simulation_plan(root, *common, [], None)
            (root / "run.json").write_text(json.dumps(dict(command=dict(simulation_argv=original))))
            history = [dict(budget=0), dict(budget=500)]
            actual = simulation_plan(root / "resumed", *common, history, root)
            self.assertEqual(actual[:3], original[:3])
            self.assertNotEqual(actual[-1], original[-1])

    def test_probe_sets_are_separate(self):
        validate_config(self.cfg)
        first, second = [probe_cases(self.cfg, i) for i in range(2)]
        self.assertEqual(len(first), 6)
        self.assertTrue(all(r["split"] == "probe" for r in first))
        self.assertFalse({r["sumo"] for r in first} & {r["sumo"] for r in second})

    def test_cannot_exceed_training_budget(self):
        for field, value in [("interval", 0), ("steps", 4100), ("probe_episodes", 1),
                             ("probe_horizon", 400), ("validation_episodes", 0)]:
            with self.assertRaises(ValueError):
                validate_config(dict(self.cfg, **{field: value}))

    def test_validation_cannot_be_capped(self):
        with self.assertRaises(ValueError):
            rollout(None, {"split": "validation"}, None, probe_horizon=200)
        for split in ("validation", "test"):
            with self.assertRaises(ValueError):
                rollout(None, {"split": split, "phase": "stage4b"}, None, probe_horizon=1)

    def test_retention_configuration_is_bound_to_budget_and_method(self):
        cfg = dict(self.cfg, method="m2", interval=1000, safety=False,
                   max_delay=20, delay_mode="uniform", retention=protocol("m2", 4000, 1000))
        validate_config(cfg)
        for change in (dict(method="m1"), dict(safety=True), dict(max_delay=10),
                       dict(retention=dict(cfg["retention"], allowance=201))):
            with self.assertRaises(ValueError):
                validate_config(dict(cfg, **change))
