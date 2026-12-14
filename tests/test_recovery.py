import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from curriculum.recovery import load, restore, save
from curriculum.schedule import Schedule
from curriculum.train import TrainingEpisodes


class Drive(gym.Env):
    observation_space = gym.spaces.Box(-10, 10, shape=(1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, **kwargs):
        self.session = type("Session", (), {"steps": 101})()
        self.t = 0
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        self.t += 1
        return action.copy(), float(action[0]), self.t == 4, False, {"message": "Arrived"}


def agent(directory):
    env = TrainingEpisodes(Drive(), directory, 11, io.StringIO(), schedule=Schedule("staged", 19, 18))
    model = SAC("MlpPolicy", env, seed=11, device="cpu", learning_starts=3,
                buffer_size=7, batch_size=4, policy_kwargs={"net_arch": [8]})
    return model, env


@patch.dict("os.environ", SUMO_HOME="SUMO")
class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "new"
        self.dest.mkdir()
        for path in (self.root, self.dest):
            (path / "requirements.txt").write_text("test")
        (self.root / "training.jsonl").write_bytes(b"first\n")
        self.meta = dict(git="abc", environment={}, config=dict(
            resolved={}, scenario_file_hashes={}, split_manifest_sha256="ok"))
        self.progress = dict(history=[])

    def test_resume_at_warmup_autoreset_and_wrapped_buffer(self):
        for step in (2, 4, 11):
            with self.subTest(step=step):
                model, env = agent(self.root)
                model.learn(step)
                save(self.root, self.meta, model, env, self.progress)
                model.learn(7, reset_num_timesteps=False)
                expected = (random.random(), np.random.random(), torch.rand(1).item())
                new, other = agent(self.dest)
                state, _ = load(self.root, self.dest, self.meta)
                restore(state, new, other)
                self.assertEqual(other.journal.getvalue(), "")
                new.learn(7, reset_num_timesteps=False)
                self.assertEqual(expected, (random.random(), np.random.random(), torch.rand(1).item()))
                self.assertEqual(env.schedule.control, other.schedule.control)
                self.assertEqual(env.outcomes, other.outcomes)
                self.assertTrue(torch.equal(new.log_ent_coef, model.log_ent_coef))
                for a, b in zip(model.policy.parameters(), new.policy.parameters()):
                    self.assertTrue(torch.equal(a, b))
                np.testing.assert_array_equal(model.replay_buffer.actions, new.replay_buffer.actions)

    def test_identity_prefix_and_corrupt_snapshot(self):
        model, env = agent(self.root)
        model.learn(5)
        save(self.root, self.meta, model, env, self.progress)
        (self.root / "training.jsonl").write_bytes(b"changed\n")
        with self.assertRaisesRegex(ValueError, "Git revision"):
            load(self.root, self.dest, dict(self.meta, git="another"))
        state, _ = load(self.root, self.dest, self.meta)
        self.assertEqual((self.dest / "training.jsonl").read_bytes(), b"first\n")
        state["last_obs"].add_(1)
        with self.assertRaisesRegex(RuntimeError, "Reconstructed"):
            restore(state, *agent(self.dest))
        slot = json.loads((self.root / "resume.json").read_text())["slot"]
        (self.root / f"resume-{slot}.pt").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load(self.root, self.dest, self.meta)
