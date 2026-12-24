"""Short SAC-GRU fork and restart check for the matched traffic intervention."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from . import recovery, stage4h4a
from .audit import read, require
from .baseline import parameter_hash
from .darom import open_env
from .matched_audit import audit
from .matched_traffic import CheckedEpisodes, ExposureSchedule, select_pairs
from .model import GRU, policy_kwargs
from .records import REVISION, digest, experiment, initialize_rng, write_json
from .train import SAC_PARAMS

PURPOSE = "stage4h4b-fork"
SEED = 613
# (output directory, traffic rule, source snapshot). The two controls only test recovery.
JOBS = (("continuous", "replay", None), ("hard", "hard", "fork"),
        ("replay", "replay", "fork"), ("fresh", "fresh", "fork"),
        ("restart", "replay", "inside"))


def configuration(ranking, pairing):
    pools, rows, summary = stage4h4a.verify(ranking, pairing)
    require(summary["passed"], "Failed traffic matching gate")
    records = [r for r in rows if r["case"]["seed"] == SEED]
    pairs = select_pairs(pools[str(SEED)], records, 10)
    return dict(seed=SEED, curriculum_seed=10000+SEED, prefix=4000, steps=8000,
                first_cases=len(pairs), second_steps=512, pairs=pairs, safety=False,
                delay_mode="uniform", max_delay=20, device="cuda", backend="libsumo",
                gru=GRU, sac=SAC_PARAMS, jobs=[list(j) for j in JOBS],
                pairing=pairing.name, pairing_sha256=digest(pairing / "run.json"),
                pool_reset_steps=summary["pools"][str(SEED)]["reset_steps"],
                scenarios=read(pairing / "run.json")["config"]["scenario_file_hashes"])


def snapshot(folder, name, model, env):
    file = folder / (name+".pt")
    torch.save(recovery.capture(model, env), file)
    ledger = folder / (name+".jsonl")
    ledger.write_bytes((folder / "training.jsonl").read_bytes())
    pointer = dict(sha256=digest(file), ledger=digest(ledger), policy=parameter_hash(model),
                   steps=model.num_timesteps, updates=model._n_updates, active=env.length)
    write_json(folder / (name+".json"), pointer)
    return pointer


class Monitor(BaseCallback):
    def __init__(self, folder, env, continuous):
        super().__init__()
        self.folder = folder
        self.env = env
        self.capture_inside = continuous

    def _on_rollout_start(self):
        # With one transition per rollout, the preceding SAC update has completed.
        if self.capture_inside and self.env.case["role"] == "second" and self.env.length == 7:
            snapshot(self.folder, "inside", self.model, self.env)
            self.capture_inside = False

    def _on_step(self):
        if self.num_timesteps % 250 == 0:
            write_json(self.folder / "progress.json", dict(steps=self.num_timesteps,
                       exposure=self.env.schedule.memory))
        return True


def train_arm(directory, cfg, job, pointer):
    name, arm, source = job
    folder = directory / name
    folder.mkdir()
    initialize_rng(cfg["seed"])
    schedule = ExposureSchedule(arm, cfg, cfg["pairs"])
    ledger = folder / "training.jsonl"
    saved = directory / "continuous"
    if source:
        require(digest(saved / (source+".pt")) == pointer["sha256"] and
                digest(saved / (source+".jsonl")) == pointer["ledger"], "Changed restart snapshot")
        ledger.write_bytes((saved / (source+".jsonl")).read_bytes())
    with ledger.open("a", encoding="utf-8") as journal, (folder / "training.log").open("x") as log, \
            redirect_stdout(log), open_env(folder) as raw:
        env = CheckedEpisodes(raw, folder, cfg["seed"], journal, schedule=schedule)
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=cfg["seed"],
                    device=cfg["device"], **cfg["sac"])
        require(model.device.type == cfg["device"], "Unexpected training device")
        monitor = Monitor(folder, env, source is None)
        report = dict(initial=parameter_hash(model), reconstruction=0)
        if source:
            start = time.perf_counter()
            state = torch.load(saved / (source+".pt"), weights_only=True, map_location="cpu")
            report["reconstruction"] = recovery.restore(state, model, env)
            report["restore_seconds"] = time.perf_counter()-start
            report["restore_argv"] = raw.session.args
            report["restored"] = snapshot(folder, "restored", model, env)
            require(report["restored"]["policy"] == pointer["policy"], "Changed restored weights")
            del state
        else:
            start = time.perf_counter()
            model.learn(cfg["prefix"], reset_num_timesteps=False, callback=monitor)
            report["prefix_seconds"] = time.perf_counter()-start
            report["fork"] = snapshot(folder, "fork", model, env)
        start = time.perf_counter()
        model.learn(cfg["steps"] - model.num_timesteps, reset_num_timesteps=False, callback=monitor)
        report["learn_seconds"] = time.perf_counter()-start
        if not source:
            report["inside"] = read(folder / "inside.json")
        require(all(torch.isfinite(p).all().item() for p in model.policy.parameters()), "Nonfinite weights")
        report["end"] = snapshot(folder, "end", model, env)
        model.save(folder / "final.zip")
        report["zip_sha256"] = digest(folder / "final.zip")
        return report


def run(ranking, pairing, output=None):
    cfg = configuration(ranking, pairing)
    cases = [p[k] for p in cfg["pairs"] for k in ("a", "b")]
    if output:
        meta = read(output / "run.json")
        require(meta["status"] == "completed" and meta["purpose"] == PURPOSE
                and meta["git"]["upstream_sha"] == REVISION and not meta["git"]["dirty"]
                and meta["environment"]["device"] == cfg["device"] and meta["config"]["resolved"] == cfg
                and meta["config"]["scenario_file_hashes"] == cfg["scenarios"]
                and meta["config"]["split_manifest_sha256"] == digest(output / "scenarios.json")
                and read(output / "scenarios.json") == cases, "Changed fork experiment")
        require(audit(output, cfg, meta["jobs"]) == read(output / "summary.json"), "Changed audit report")
        print("Verified budgets, full snapshots, recovery and traffic schedules.")
        return
    require(torch.cuda.is_available(), "CUDA required for this short pilot")
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Short engineering pilot only. No validation, testing or performance selection.",
            "Pool reset cost reported separately. Actual training resets and commands in per-arm ledgers.",
            "Replay and Fresh share A's delay on the second exposure. Administrative stops bootstrap."
    ]) as (directory, meta):
        require(meta["config"]["scenario_file_hashes"] == cfg["scenarios"], "Changed SUMO inputs")
        meta["seeds"].update(train=SEED, curriculum=cfg["curriculum_seed"], matching=stage4h4a.MATCH_SEED)
        meta["command"].update(simulation_argv=[], training_argv_ledgers=[
            name+"/training.jsonl" for name, _, _ in JOBS])
        jobs = meta["jobs"] = {}
        write_json(directory / "run.json", meta)
        for job in JOBS:
            name, _, source = job
            pointer = jobs["continuous"][source] if source else None
            start = time.perf_counter()
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
                jobs[name] = pool.submit(train_arm, directory, cfg, job, pointer).result()
            jobs[name]["wall_seconds"] = time.perf_counter() - start
            write_json(directory / "run.json", meta)
            print("Completed", name, jobs[name]["end"]["steps"], flush=True)
        write_json(directory / "summary.json", audit(directory, cfg, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("pairing", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.ranking, args.pairing, args.verify)
