"""Run one curriculum arm with a fixed budget including adaptive sampling probes."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout

import torch
from stable_baselines3 import SAC

from .darom import open_env
from .evaluate import evaluate_group, summarize
from .model import GRU, policy_kwargs
from .records import LEVELS, digest, experiment, scenario, simulation_args, write_json
from .schedule import METHODS, Schedule, normalized_area
from .train import SAC_PARAMS, TrainingEpisodes


def parameter_hash(model):
    data = hashlib.sha256()
    for name, tensor in model.policy.state_dict().items():
        data.update(name.encode())
        data.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return data.hexdigest()


def validate_config(cfg):
    total, interval = cfg["steps"], cfg["interval"]
    if not 0 < interval <= total or total % interval:
        raise ValueError("Use equal checkpoint intervals that divide the budget")
    if interval <= SAC_PARAMS["learning_starts"] or cfg["validation_episodes"] < 1:
        raise ValueError("Interval must cover SAC warmup; validation needs at least one episode")
    if not 0 <= cfg["seed"] <= 999:
        raise ValueError("Expected a seed in [0, 999]")
    if cfg["method"] == "sfl":
        if total == interval or min(cfg["probe_episodes"], cfg["probe_horizon"]) < 2:
            raise ValueError("SFL needs multiple intervals and repeated probes")
        if len(LEVELS)*cfg["probe_episodes"]*cfg["probe_horizon"] >= interval:
            raise ValueError("Reserve at least one training step per interval after the worst-case probe cost")


def probe_cases(cfg, round_index):
    n = cfg["probe_episodes"]
    return [scenario("probe", cfg["seed"], level, n*round_index+j)
            for level in LEVELS for j in range(n)]


def run(cfg):
    validate_config(cfg)
    schedule = Schedule(cfg["method"], cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])
    valid = [scenario("validation", cfg["validation_seed"], "hard", i)
             for i in range(cfg["validation_episodes"])]
    points = range(0, cfg["steps"]+1, cfg["interval"])
    probes = {t: probe_cases(cfg, i) for i, t in enumerate(points[1:-1])} if cfg["method"] == "sfl" else {}
    cases = valid + [row for block in probes.values() for row in block]
    notes = ["SUMO transfer; no claim to original SFL task results",
             "Unassisted Hard validation; development runs only",
             "Probe scoring counts an arrival within the configured horizon; all probe steps charged"]
    with experiment("baseline-"+cfg["method"], cfg, cases, deviations=notes) as (directory, manifest):
        ledger = directory / "training.jsonl"
        manifest["seeds"].update(train=cfg["seed"], validation=cfg["validation_seed"],
                                 curriculum=cfg["curriculum_seed"], training_ledger=ledger.name)
        manifest["command"]["training_argv_ledger"] = ledger.name
        manifest["command"]["simulation_argv"] = [
            simulation_args(case, directory / f"{split}-{t}") for t in points
            for split, block in (("validation", valid), ("probe", probes.get(t, []))) for case in block]
        write_json(directory / "run.json", manifest)

        with ledger.open("x", encoding="utf-8") as journal, \
                (directory / "training.log").open("w") as log, redirect_stdout(log), \
                open_env(directory, cfg["backend"], False, cfg["delay_mode"]) as raw, \
                ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            env = TrainingEpisodes(raw, directory, cfg["seed"], journal, schedule=schedule)
            model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=cfg["seed"],
                        device=cfg["device"], **cfg["sac"])
            initial = parameter_hash(model)
            history = []
            probe_sim = validation_sim = 0
            durations = Counter()

            def evaluate(kind, t, block, path):
                start = time.perf_counter()
                folder = directory / f"{kind}-{t}"
                folder.mkdir()
                rows = pool.submit(evaluate_group, folder, cfg, block, path).result()
                durations[kind] += time.perf_counter()-start
                return rows

            for t in points:
                if t:
                    remaining = t - schedule.spent
                    if remaining < 1:
                        raise RuntimeError("Probe budget exhausted the interval")
                    start = time.perf_counter()
                    # Keep replay buffer, optimizers, current episode and global SAC timestep.
                    model.learn(remaining, reset_num_timesteps=False)
                    durations["learning"] += time.perf_counter()-start
                if schedule.spent != t or sum(schedule.control.values()) != model.num_timesteps:
                    raise RuntimeError("Control and probe step accounting mismatch")
                if model._n_updates != max(0, model.num_timesteps - cfg["sac"]["learning_starts"]):
                    raise RuntimeError("Optimizer update count mismatch")
                if not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
                    raise RuntimeError("Non-finite model parameters")
                path = directory / f"budget-{t}.zip"
                model.save(path)
                rows = evaluate("validation", t, valid, path)
                validation_sim += sum(row["sim_steps"] for row in rows)
                item = dict(budget=t, training_steps=model.num_timesteps, updates=model._n_updates,
                            probe_steps=schedule.probe_steps, validation=summarize(rows),
                            steps_per_level=dict(schedule.control), starts_per_level=dict(schedule.episodes),
                            checkpoint_sha256=digest(path))
                if t in probes:
                    batch = evaluate("probe", t, probes[t], path)
                    probe_sim += sum(row["sim_steps"] for row in batch)
                    item["next_selection"] = schedule.update(batch, cfg["probe_episodes"])
                    item["next_selection"]["outcomes"] = Counter(row["outcome"] for row in batch)
                history.append(item)
                write_json(directory / "curve.json", history)

            curve = [(x["budget"], x["validation"]["outcomes"]["Arrived"]["fraction"]) for x in history]
            result = dict(method=cfg["method"], initial_policy_sha256=initial, budget=schedule.spent,
                          training_steps=model.num_timesteps, probe_steps=schedule.probe_steps,
                          validation_steps=sum(item["validation"]["steps"] for item in history),
                          simulation_steps=dict(train=env.warmup_steps+model.num_timesteps,
                                                validation=validation_sim, probe=probe_sim),
                          steps_per_level=schedule.control, training_outcomes=env.outcomes,
                          updates=model._n_updates, validation_curve=curve, validation_auc=normalized_area(curve),
                          final_validation=history[-1]["validation"], seconds=durations)
        manifest["config"]["training_ledger_sha256"] = digest(ledger)
        write_json(directory / "summary.json", result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--interval", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--validation-episodes", type=int, default=51)
    parser.add_argument("--probe-episodes", type=int, default=10)
    parser.add_argument("--probe-horizon", type=int, default=1500)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    cfg = dict(vars(args), validation_seed=84, curriculum_seed=10_000+args.seed,
               random_fraction=0.2, delay_mode="uniform", backend="libsumo", safety=False,
               max_delay=20, gru=GRU, sac=SAC_PARAMS)
    run(cfg)


if __name__ == "__main__":
    main()
