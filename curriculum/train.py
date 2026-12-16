"""Independent SAC-GRU training with out-of-process validation on fixed Hard cases."""

import argparse
import json
import multiprocessing as mp
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout

import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from . import step_budget
from .darom import open_env, TERMINALS
from .evaluate import evaluate_group, summarize
from .model import GRU, policy_kwargs
from .records import digest, experiment, scenario, simulation_args, write_json

SAC_PARAMS = dict(learning_rate=3e-5, batch_size=512, buffer_size=1_000_000, learning_starts=100,
                  gamma=0.99, tau=0.005, train_freq=1, gradient_steps=1, ent_coef="auto")


def record(stream, data):
    stream.write(json.dumps(data, allow_nan=False) + "\n")
    stream.flush()


class TrainingEpisodes(gym.Wrapper):
    """SB3 automatically resets after terminal events. Assign a new case at each reset."""

    def __init__(self, env, directory, seed, journal, *, schedule=None):
        super().__init__(env)
        self.schedule = schedule
        self.restoring = False
        self.directory, self.train_seed, self.journal = directory, seed, journal
        self.episodes = 0
        self.replay_level = None
        self.case = None
        self.warmup_steps = 0
        self.outcomes = Counter()

    def reset(self, *, seed=None, options=None):
        if self.replay_level is not None:
            case = self.case or scenario("train", self.train_seed, self.replay_level, self.episodes)
        else:
            case = (self.schedule.next_case(self.train_seed, self.episodes) if self.schedule else
                    scenario("train", self.train_seed, "hard", self.episodes))
            record(self.journal, {"case": case, "argv": simulation_args(case, self.directory)})
        self.case, self.level = case, case["level"]
        self.replay_level = None
        self.actions = []
        self.episodes += 1
        self.episode_return, self.length = 0., 0
        result = self.env.reset(options={"case": case})
        if self.schedule is not None:
            # Keep SAC warm-up action seeding independent of the chosen traffic level.
            self.action_space.seed(scenario("train", self.train_seed, "hard", self.episodes-1)["sumo"])
        self.warmup_steps += self.env.session.steps
        return result

    def step(self, action):
        if self.schedule is not None:
            self.actions.append(action.copy())
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_return += reward
        self.length += 1
        if self.schedule is not None and not self.restoring:
            self.schedule.control[self.level] += 1
            if "rehearsal" in self.case:
                self.schedule.charge_rehearsal(self.case, 1)
        budget_stop = not (terminated or truncated) and self.case.get("rehearsal_limit") == self.length
        if budget_stop:
            truncated = True
            info = dict(info, message=step_budget.LIMIT)
        if terminated or truncated:
            outcome = info["message"]
            if not budget_stop and outcome not in TERMINALS:
                raise ValueError(outcome)
            if "rehearsal" in self.case:
                self.schedule.finish_rehearsal(self.case, outcome)
            self.outcomes[outcome] += 1
            record(self.journal, dict(index=self.episodes-1, outcome=outcome,
                                      steps=self.length, reward=self.episode_return))
        return obs, reward, terminated, truncated, info


class Validation(BaseCallback):
    """Keep the training simulator active while another process evaluates the weights."""

    def __init__(self, directory, cfg, cases, pool):
        super().__init__()
        self.directory, self.cfg, self.cases, self.pool = directory, cfg, cases, pool
        self.best, self.best_step, self.seconds = (-1, float("-inf")), None, 0.
        self.history = []

    def validate(self, checkpoint):
        started = time.perf_counter()
        target = self.directory / f"validation-{self.num_timesteps}"
        target.mkdir()
        rows = self.pool.submit(evaluate_group, target, self.cfg, self.cases, checkpoint).result()
        metrics = summarize(rows)
        entry = dict(steps=self.num_timesteps, checkpoint_sha256=digest(checkpoint), metrics=metrics,
                     simulation_steps=sum(row["sim_steps"] for row in rows))
        self.history.append(entry)
        write_json(self.directory / "validation.json", self.history)
        score = metrics["outcomes"]["Arrived"]["fraction"], metrics["reward"]
        if score > self.best:
            shutil.copyfile(checkpoint, self.directory / "best.zip")
            self.best, self.best_step = score, self.num_timesteps
        self.seconds += time.perf_counter() - started

    def _on_step(self):
        if self.num_timesteps % 100 == 0:
            write_json(self.directory / "progress.json", dict(steps=self.num_timesteps,
                                                             updates=self.model._n_updates))
        if self.num_timesteps % self.cfg["validate_every"] == 0 and self.num_timesteps < self.cfg["steps"]:
            path = self.directory / f"step-{self.num_timesteps}.zip"
            self.model.save(path)
            self.validate(path)
        return True


def run(cfg):
    cfg_start = time.perf_counter()
    cases = [scenario("validation", cfg["validation_seed"], "hard", i)
             for i in range(cfg["validation_episodes"])]
    notes = ["Independent training, fixed validation cases in a separate process",
             "Local logs, no W&B; best by validation arrival fraction then mean return",
             "Final checkpoint validated after final optimizer update"]
    if cfg["steps"] != 7_000_000:
        notes.append("Short or modified budget; not a paper-budget replication")
    with experiment("darom-train", cfg, cases, deviations=notes) as (directory, manifest):
        ledger = directory / "training.jsonl"
        manifest["seeds"].update(train=cfg["seed"], validation=cfg["validation_seed"],
                                 training_ledger=ledger.name)
        manifest["command"]["training_argv_ledger"] = ledger.name
        manifest["command"]["simulation_argv"] = []
        for step in [*range(cfg["validate_every"], cfg["steps"], cfg["validate_every"]), cfg["steps"]]:
            for case in cases:
                manifest["command"]["simulation_argv"].append(
                    simulation_args(case, directory / f"validation-{step}"))
        write_json(directory / "run.json", manifest)
        with ledger.open("x", encoding="utf-8") as journal, \
                (directory / "training.log").open("w") as log, redirect_stdout(log), \
                open_env(directory, cfg["backend"], False, cfg["delay_mode"]) as raw, \
                ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            env = TrainingEpisodes(raw, directory, cfg["seed"], journal)
            callback = Validation(directory, cfg, cases, pool)
            model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=cfg["seed"],
                        device=cfg["device"], **cfg["sac"])
            if cfg["device"] == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model.learn(total_timesteps=cfg["steps"], callback=callback)
            if cfg["device"] == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started - callback.seconds
            write_json(directory / "progress.json", dict(steps=model.num_timesteps, updates=model._n_updates))
            path = directory / "final.zip"
            model.save(path)
            callback.validate(path)
            if model.num_timesteps != cfg["steps"] or model._n_updates != cfg["steps"] - cfg["sac"]["learning_starts"]:
                raise RuntimeError("Unexpected SAC step or optimizer update count")
            if not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
                raise RuntimeError("Non-finite model parameters")
            result = dict(steps=model.num_timesteps, updates=model._n_updates,
                          training_simulation_steps=model.num_timesteps + env.warmup_steps,
                          validation_simulation_steps=sum(item["simulation_steps"] for item in callback.history),
                          validation_control_steps=sum(item["metrics"]["steps"] for item in callback.history),
                          validation_runs=len(callback.history),
                          training_episodes_started=env.episodes,
                          setup_seconds=started-cfg_start,
                          peak_gpu_allocated_bytes=(torch.cuda.max_memory_allocated()
                                                    if cfg["device"] == "cuda" else None),
                          learn_seconds_excluding_validation=elapsed, steps_per_second=model.num_timesteps/elapsed,
                          validation_seconds=callback.seconds, best_step=callback.best_step,
                          completed_training_episodes=sum(env.outcomes.values()), outcomes=env.outcomes,
                          final_sha256=digest(path), best_sha256=digest(directory / "best.zip"),
                          validation=callback.history[-1]["metrics"])
        manifest["config"]["training_ledger_sha256"] = digest(ledger)
        write_json(directory / "summary.json", result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--validate-every", type=int, default=100_000)
    parser.add_argument("--validation-episodes", type=int, default=51)
    args = parser.parse_args()
    if args.steps <= SAC_PARAMS["learning_starts"] or min(args.validate_every, args.validation_episodes) < 1:
        parser.error("steps must exceed warm-up; validation settings must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    cfg = dict(vars(args), validation_seed=args.seed+42, level="hard", delay_mode="uniform",
               backend="libsumo", safety=False, max_delay=20, gru=GRU, sac=SAC_PARAMS)
    run(cfg)


if __name__ == "__main__":
    main()
