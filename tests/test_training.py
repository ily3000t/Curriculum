import io
import json
from pathlib import Path
import unittest
from types import SimpleNamespace
import os
from unittest.mock import patch

import gymnasium as gym

from curriculum.records import scenario
from curriculum.train import TrainingEpisodes, SAC_PARAMS


class Stub(gym.Env):
    def reset(self, **kwargs):
        self.session = SimpleNamespace(steps=101)
        return kwargs["options"]["case"], {}

    def step(self, action):
        return [0], 1.0, True, False, {"message": "Arrived"}


class TrainingTest(unittest.TestCase):
    @patch("os.environ", dict(os.environ, SUMO_HOME="SUMO"))
    def test_training_assigns_new_cases_after_autoreset(self):
        journal = io.StringIO()
        env = TrainingEpisodes(Stub(), Path("runs"), 42, journal)
        first, _ = env.reset(seed=42)
        env.step([0, 0])
        second, _ = env.reset()
        log = [json.loads(line) for line in journal.getvalue().splitlines()]
        self.assertEqual([first, second], [log[0]["case"], log[2]["case"]])
        self.assertEqual(log[1]["outcome"], "Arrived")
        self.assertEqual(first["split"], "train")
        self.assertEqual(env.warmup_steps, 202)
        self.assertNotEqual(first["sumo"], second["sumo"])
        self.assertNotEqual(first["sumo"], scenario("validation", 42, "hard", 0)["sumo"])

    def test_paper_training_constants(self):
        self.assertEqual(SAC_PARAMS["learning_rate"], 3e-5)
        self.assertEqual(SAC_PARAMS["batch_size"], 512)
        self.assertEqual(SAC_PARAMS["gradient_steps"], 1)
