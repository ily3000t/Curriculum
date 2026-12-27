"""One isolated GPU learner for the pre-registered 4H.4C trial."""

import time
from contextlib import redirect_stdout

import torch
from stable_baselines3 import SAC

from . import recovery
from .audit import require
from .baseline import parameter_hash
from .darom import open_env
from .matched_audit import load_state
from .model import policy_kwargs
from .records import digest, initialize_rng, write_json
from .stage4h4b import Monitor, snapshot
from .stratified_traffic import MeteredEpisodes, StratifiedSchedule
from .verify_resume import compare_state


def train_arm(directory, cfg, arm, fork, pause, schedule_type=StratifiedSchedule, fork_folder=None):
    folder = directory / arm
    folder.mkdir()
    initialize_rng(cfg["seed"])
    schedule = schedule_type(arm, cfg)
    ledger = folder / "training.jsonl"
    require((arm == "hard") == (fork is None), "Wrong fork source")
    if fork:
        source = fork_folder if fork_folder is not None else directory / "hard"
        state = load_state(source, "fork", fork)
        ledger.write_bytes((source / "fork.jsonl").read_bytes())
    with ledger.open("a", encoding="utf-8") as journal, (folder / "training.log").open("x") as log, \
            redirect_stdout(log), open_env(folder) as raw:
        env = MeteredEpisodes(raw, folder, cfg["seed"], journal, schedule=schedule)
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=cfg["seed"],
                    device=cfg["device"], **cfg["sac"])
        require(model.device.type == "cuda", "No CPU fallback")
        monitor = Monitor(folder, env, continuous=False)
        job = dict(initial=parameter_hash(model), reconstruction=0, checkpoints={}, learn_seconds=0.)
        if fork:
            start = time.perf_counter()
            job["reconstruction"] = recovery.restore(state, model, env)
            job["restore_seconds"] = time.perf_counter() - start
            job["restore_argv"] = raw.session.args
            job["restored"] = snapshot(folder, "restored", model, env)
            compare_state(state, load_state(folder, "restored", job["restored"]))
            del state
        interval = cfg["save_every"]
        begin = cfg["prefix"] + interval if fork else 0
        for t in range(begin, cfg["steps"]+1, interval):
            if t:
                start = time.perf_counter()
                model.learn(t-model.num_timesteps, reset_num_timesteps=False, callback=monitor)
                job["learn_seconds"] += time.perf_counter() - start
            require(model.num_timesteps == schedule.spent == t and not schedule.probe_steps
                    and model._n_updates == max(0, t-cfg["sac"]["learning_starts"]),
                    "Control or update budget mismatch")
            require(all(torch.isfinite(p).all().item() for p in model.policy.parameters()),
                    "Nonfinite policy")
            if t in cfg["grid"]:
                file = folder / f"budget-{t}.zip"
                model.save(file)
                job["checkpoints"][str(t)] = dict(sha256=digest(file), policy=parameter_hash(model))
            if t in (cfg["prefix"], cfg["steps"]):
                key = "fork" if t == cfg["prefix"] else "end"
                job[key] = snapshot(folder, key, model, env)
            elif t:
                key = f"rolling-{(t//interval)%2}"
                pointer = snapshot(folder, key, model, env)
                write_json(folder / "latest.json", dict(key=key, **pointer))
            write_json(folder / "job.json", job)
            if pause.exists() and t < cfg["steps"]:
                job["paused"] = True
                break
        return job
