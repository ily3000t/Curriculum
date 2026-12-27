"""Train an independent curriculum on a control-step clock. Probes run in their own process."""

import time
from contextlib import redirect_stdout

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from . import recovery
from .audit import read, require
from .baseline import parameter_hash
from .darom import open_env
from .evaluate import evaluate_group
from .matched_audit import load_state
from .model import policy_kwargs
from .records import digest, initialize_rng, write_json
from .schedule import Schedule
from .stage4h4b import snapshot
from .stage4h4c import isolated
from .stage4i1 import probes
from .train import TrainingEpisodes
from .verify_resume import compare_state


class ControlProgress(BaseCallback):
    def __init__(self, folder, schedule):
        super().__init__()
        self.path = folder / "progress.json"
        self.schedule = schedule

    def _on_step(self):
        if self.num_timesteps % 250 == 0:
            write_json(self.path, dict(training=self.num_timesteps, probes=self.schedule.probe_steps))
        return True


def checkpoint(folder, model, expected):
    path = folder / f"budget-{expected}.zip"
    require(model.num_timesteps == expected and all(torch.isfinite(p).all().item()
            for p in model.policy.parameters()), "Wrong checkpoint or non-finite parameters")
    policy = parameter_hash(model)
    model.save(path)
    return dict(policy=policy, sha256=digest(path))


def train(folder, cfg, initial, pause, restart=False):
    """Stop a pilot midway and restore the open SUMO episode in a fresh process."""
    seed = cfg["seed"]
    initialize_rng(seed)
    schedule = Schedule(cfg["method"], cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])
    batches = probes(cfg)
    if not restart:
        folder.mkdir()
    with (folder/"training.jsonl").open("a" if restart else "x", encoding="utf8") as journal, \
            (folder/"training.log").open("a", encoding="utf8") as log, redirect_stdout(log), \
            open_env(folder, cfg["backend"], cfg["safety"], cfg["delay_mode"]) as raw:
        env = TrainingEpisodes(raw, folder, seed, journal, schedule=schedule)
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=seed,
                    device=cfg["device"], **cfg["sac"])
        require(model.device.type == "cuda", "CUDA required")
        start_hash = parameter_hash(model)
        require(start_hash == initial or (initial is None and cfg["pilot"]), "Different initial network")
        if restart:
            job = read(folder/"job.json")
            key = job["key"]
            require(job["initial"] == start_hash and job["pointer"]["ledger"] == digest(folder/"training.jsonl"),
                    "Unexpected resume ledger")
            state = load_state(folder, key, job["pointer"])
            cost = recovery.restore(state, model, env)
            restored = snapshot(folder, "restored", model, env)
            compare_state(state, load_state(folder, "restored", restored))
            job["restored"] = restored
            job["restores"].append(dict(step=model.num_timesteps, steps=cost, argv=raw.session.args,
                                        active=len(state["actions"]), case=env.case))
            del state
        else:
            job = dict(initial=start_hash, checkpoints={"0": checkpoint(folder, model, 0)},
                       restores=[], probes={}, training_seconds=0., probe_seconds=0.)
        callback = ControlProgress(folder, schedule)
        period = cfg["save_every"]
        for t in range(model.num_timesteps+period, cfg["steps"]+1, period):
            start = time.perf_counter()
            model.learn(period, reset_num_timesteps=False, callback=callback)
            job["training_seconds"] += time.perf_counter()-start
            require(sum(schedule.control.values()) == model.num_timesteps == t and
                    model._n_updates == t-cfg["sac"]["learning_starts"], "Training budget or updates drifted")
            if t in cfg["grid"]:
                job["checkpoints"][str(t)] = checkpoint(folder, model, t)
            if t in batches:
                start = time.perf_counter()
                target = folder/f"probe-{t}"
                target.mkdir()
                rows = isolated(evaluate_group, target, cfg, batches[t], folder/f"budget-{t}.zip")
                result = schedule.update(rows, cfg["probe_episodes"])
                result["top"] = list(result["top"])
                job["probes"][str(t)] = dict(selection=result, sha256=digest(target/f"episodes-{seed}.jsonl"))
                job["probe_seconds"] += time.perf_counter()-start
            key = "end" if t == cfg["steps"] else f"rolling-{(t//period)%2}"
            if cfg["pilot"] and t == cfg["steps"]//2:
                key = "midpoint"
            job.update(key=key, pointer=snapshot(folder, key, model, env))
            write_json(folder/"job.json", job)
            write_json(folder/"progress.json", dict(training=t, probes=schedule.probe_steps))
            if t < cfg["steps"] and (pause.exists() or (cfg["pilot"] and t == cfg["steps"]//2)):
                return False
        return True
