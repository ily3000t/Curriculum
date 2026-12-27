import io
import json
import random
import tempfile
import unittest
from pathlib import Path
import os
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC

from curriculum.recovery import load, restore, save
from curriculum.baseline import fork_hard
from curriculum.retention import Retention, protocol
from curriculum.records import simulation_args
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


@patch("os.environ", dict(os.environ, SUMO_HOME="SUMO"))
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

    def test_resume_inside_rehearsal_preserves_source_rng_and_remaining_slots(self):
        def build():
            model, env = agent(self.root)
            env.schedule = Retention(dict(method="m2", steps=800, interval=200,
                                          curriculum_seed=19, retention=protocol("m2", 800, 200)))
            return model, env

        model, env = build()
        model.learn(4)
        original = json.loads(env.journal.getvalue().splitlines()[0])["case"]
        env.schedule.refresh(dict(cut=400, steps=23, pool=[dict(index=0, previous="Arrived")]))
        model.learn(42, reset_num_timesteps=False)
        self.assertEqual(env.case["rehearsal"], 11)
        self.assertEqual(env.case["sumo"], original["sumo"])
        self.assertNotEqual(simulation_args(original, self.root), simulation_args(env.case, self.root))
        save(self.root, self.meta, model, env, self.progress)
        new, other = build()
        state, _ = load(self.root, self.dest, self.meta)
        restore(state, new, other)
        self.assertEqual(other.journal.getvalue(), "")
        self.assertEqual(other.case, env.case)
        self.assertEqual(other.schedule.memory, env.schedule.memory)
        self.assertEqual(other.schedule.memory["rehearsal_steps"], 2)
        for schedule in (env.schedule, other.schedule):
            self.assertEqual(schedule.next_case(11, 12)["index"], 11)
        self.assertEqual(env.schedule.rng.bit_generator.state, other.schedule.rng.bit_generator.state)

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

    def test_matched_rehearsal_resumes_with_feedback_and_quota(self):
        def build():
            model, env = agent(self.root)
            env.schedule = Retention(dict(method="d3", steps=800, interval=200,
                                          curriculum_seed=19, retention=protocol("d3", 800, 200)))
            return model, env

        model, env = build()
        model.learn(8)
        env.schedule.refresh(dict(cut=400, steps=23, pool=[
            dict(index=0, previous="Arrived"), dict(index=1, previous="Arrived")]))
        model.learn(82, reset_num_timesteps=False)
        self.assertEqual(env.schedule.exposure()["rehearsals"], 2)
        self.assertEqual(sum(p["completed"] for p in env.schedule.memory["pool"]), 1)
        save(self.root, self.meta, model, env, self.progress)
        model.learn(84, reset_num_timesteps=False)
        other, wrapper = build()
        state, _ = load(self.root, self.dest, self.meta)
        restore(state, other, wrapper)
        other.learn(84, reset_num_timesteps=False)
        self.assertEqual(wrapper.schedule.memory, env.schedule.memory)
        self.assertEqual(wrapper.schedule.memory["remaining"], 0)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.policy.parameters(), other.policy.parameters())))

    def test_hard_prefix_only_accepts_the_same_configuration_and_midpoint(self):
        hard = dict(seed=37, steps=800, interval=200, method="hard")
        cfg = dict(hard, method="d3", retention=protocol("d3", 800, 200))
        self.meta["config"]["resolved"] = cfg
        (self.root / "run.json").write_text(json.dumps(dict(
            purpose="baseline-hard", config=dict(resolved=hard))))
        state = dict(steps=400, probes=0, memory=None, episodes=4, starts=dict(hard=4))
        progress = dict(history=[dict(budget=i*200, starts_per_level=dict(hard=i*2)) for i in range(3)])

        def load_hard(source, destination, manifest):
            self.assertEqual(manifest["config"]["resolved"], hard)
            manifest["resume"] = dict(source=source.name)
            return state, progress

        with patch("curriculum.baseline.recovery.load", side_effect=load_hard):
            fork_hard(self.root, self.dest, self.meta)
            self.assertEqual(progress["history"][2]["exposure"]["fresh"], 4)
            self.assertEqual(self.meta["resume"]["kind"], "hard_prefix")
            state["steps"] = 401
            with self.assertRaisesRegex(ValueError, "midpoint"):
                fork_hard(self.root, self.dest, self.meta)
            cfg["seed"] = 59
            with self.assertRaisesRegex(ValueError, "matching Hard"):
                fork_hard(self.root, self.dest, self.meta)

    def test_rehearsal_step_cap_preserves_reward_timeout_mask_and_restart(self):
        def build(steps):
            model, env = agent(self.root)
            env.schedule = Retention(dict(method="e0", steps=steps, interval=steps//4,
                                          curriculum_seed=19, retention=protocol("e0", steps, steps//4)))
            return model, env

        for steps, expected, truncated in ((480, "Arrived", 0), (440, "Rehearsal Budget", 1)):
            model, env = build(steps)
            model.learn(4)
            env.schedule.refresh(dict(cut=steps//2, steps=1, pool=[dict(index=0, previous="Arrived")]))
            # Every tenth reset after the screen is a rehearsal; the third starts at step 124.
            model.learn(122, reset_num_timesteps=False)
            self.assertEqual(env.case["rehearsal_limit"], steps//40 - 8)
            self.assertEqual(env.schedule.memory["rehearsal_steps"], 10)
            save(self.root, self.meta, model, env, self.progress)
            advance = steps//40 - 10
            model.learn(advance, reset_num_timesteps=False)
            self.assertEqual(json.loads(env.journal.getvalue().splitlines()[-2])["outcome"], expected)
            replay = model.replay_buffer
            self.assertEqual(replay.timeouts[replay.pos-1, 0], truncated)
            self.assertAlmostEqual(replay.rewards[replay.pos-1, 0], replay.actions[replay.pos-1, 0, 0], places=6)
            restored, wrapper = build(steps)
            state, _ = load(self.root, self.dest, self.meta)
            restore(state, restored, wrapper)
            restored.learn(advance, reset_num_timesteps=False)
            self.assertEqual(wrapper.schedule.memory, env.schedule.memory)
            self.assertEqual(wrapper.schedule.memory["remaining"], 0)
            self.assertEqual(wrapper.outcomes, env.outcomes)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.policy.parameters(),
                                                                   restored.policy.parameters())))
