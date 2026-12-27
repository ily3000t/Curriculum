import unittest
from pathlib import Path
import os
from unittest.mock import patch

from curriculum.records import LEVELS, SPLITS, installed_versions, scenario, simulation_args
from curriculum.darom import TERMINALS, VehicleAPI
from curriculum.rollout import fixed_action, rollout
import gymnasium as gym
import numpy as np


class ProtocolTest(unittest.TestCase):
    def test_dependency_snapshot_respects_venv_precedence(self):
        from types import SimpleNamespace
        packages = [SimpleNamespace(name=name) for name in ("Foo_BAR", "foo-bar", "foo.bar")]
        with patch("curriculum.records.distributions", return_value=packages), \
                patch("curriculum.records.version", return_value="2.1"):
            self.assertEqual(installed_versions(), "foo-bar==2.1\n")

    def test_libsumo_receives_native_acceleration(self):
        from unittest.mock import Mock
        api = Mock()
        a = np.float32(-1.29)
        VehicleAPI(api).setAcceleration("ego", a, 1)
        received = api.setAcceleration.call_args.args[1]
        self.assertIs(type(received), float)
        self.assertEqual(received, a)

    def test_splits_and_levels(self):
        seen = set()
        for split in SPLITS:
            for level in LEVELS:
                for seed in (0, 11, 999):
                    for index in (0, 1, 99999):
                        case = scenario(split, seed, level, index)
                        self.assertEqual(case, scenario(split, seed, level, index))
                        self.assertNotIn(case["sumo"], seen)
                        self.assertTrue(0 < case["sumo"] < 2**31)
                        self.assertNotEqual(case["delay"], case["behavior"])
                        seen.add(case["sumo"])

    def test_invalid_seeds(self):
        for seed, index in [(-1, 0), (1000, 0), (0, -1), (0, 100000)]:
            with self.assertRaises(ValueError):
                scenario("train", seed, "hard", index)

    @patch("os.environ", dict(os.environ, SUMO_HOME="SUMO"))
    def test_route_and_seed(self):
        for level in LEVELS:
            case = scenario("smoke", 11, level, 0)
            args = simulation_args(case, Path("sandbox"))
            self.assertNotIn("--random", args)
            self.assertEqual(args[args.index("--seed")+1], str(case["sumo"]))
            self.assertEqual(Path(args[args.index("--route-files")+1]).name, f"mergingP_{level}.rou.xml")

    def test_terminals(self):
        class Env:
            action_space = gym.spaces.Box(-5, 5, (2,), np.float32)

            def reset(self, **kwargs):
                import hashlib
                from types import SimpleNamespace
                self.session = SimpleNamespace(steps=1, flows=[], departures=hashlib.sha256(),
                                               version="test")
                return np.zeros(134), {}

            def step(self, action):
                info = dict(message=message, sampled_delay=20, intervened=True)
                return np.zeros(134), 1., message != "Max Steps", message == "Max Steps", info

        for message in TERMINALS:
            row = rollout(Env(), {}, fixed_action)
            self.assertEqual(row["outcome"], message)
            self.assertEqual(row["interventions"], 1)
        message = "unknown"
        with self.assertRaises(ValueError):
            rollout(Env(), {}, fixed_action)
