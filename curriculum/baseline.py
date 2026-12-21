"""Run one curriculum arm with a fixed budget including adaptive sampling probes."""

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from . import recovery, step_budget
from .darom import open_env
from .evaluate import evaluate_group, summarize
from .model import GRU, policy_kwargs
from .online import evaluate_screen
from .records import LEVELS, digest, experiment, scenario, simulation_args, write_json
from .retention import BRANCHABLE, SCREENED, STEP_METHODS, Retention, protocol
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
    if cfg.get("save_every", 1) < 1:
        raise ValueError("Snapshot period must be positive")
    if not 0 < interval <= total or total % interval:
        raise ValueError("Use equal checkpoint intervals that divide the budget")
    if interval <= SAC_PARAMS["learning_starts"] or cfg["validation_episodes"] < 1:
        raise ValueError("Interval must cover SAC warmup; validation needs at least one episode")
    if not 0 <= cfg["seed"] <= 999:
        raise ValueError("Expected a seed in [0, 999]")
    if cfg["method"] in SCREENED:
        if cfg.get("retention") != protocol(cfg["method"], total, interval):
            raise ValueError("Missing or changed retention settings")
        if cfg["safety"] or cfg["delay_mode"] != "uniform" or cfg["max_delay"] != 20:
            raise ValueError("Retention requires unassisted uniform delays")
    if cfg["method"] == "sfl":
        if total == interval or min(cfg["probe_episodes"], cfg["probe_horizon"]) < 2:
            raise ValueError("SFL needs multiple intervals and repeated probes")
        if len(LEVELS)*cfg["probe_episodes"]*cfg["probe_horizon"] >= interval:
            raise ValueError("Reserve at least one training step per interval after the worst-case probe cost")


def probe_cases(cfg, round_index):
    n = cfg["probe_episodes"]
    return [scenario("probe", cfg["seed"], level, n*round_index+j)
            for level in LEVELS for j in range(n)]


def simulation_plan(directory, points, valid, probes, history, resume):
    """Preserve the executed command prefix, including paths from earlier restarts."""
    commands = [simulation_args(case, directory / f"{split}-{t}") for t in points
                for split, block in (("validation", valid), ("probe", probes.get(t, []))) for case in block]
    if resume:
        prior = json.loads((resume / "run.json").read_text(encoding="utf-8"))["command"]["simulation_argv"]
        count = sum(len(valid) + len(probes.get(item["budget"], [])) for item in history)
        if len(prior) < count or any(a[:-2] != b[:-2] or a[-1] != b[-1]
                                     for a, b in zip(prior[:count], commands)):
            raise ValueError("Prior simulation commands do not match this experiment")
        commands[:count] = prior[:count]
    return commands


class Progress(BaseCallback):
    def __init__(self, directory, schedule):
        super().__init__()
        self.path = directory / "progress.json"
        self.schedule = schedule

    def publish(self):
        write_json(self.path, dict(training_steps=self.model.num_timesteps,
                                   probe_steps=self.schedule.probe_steps, budget=self.schedule.spent,
                                   updates=self.model._n_updates))

    def _on_step(self):
        if self.num_timesteps % 500 == 0:
            self.publish()
        return True


def fork_hard(source, directory, manifest):
    """Restore an exact Hard midpoint, changing only the future sampling policy."""
    cfg = manifest["config"]["resolved"]
    if cfg["method"] not in BRANCHABLE:
        raise ValueError("Only matched arms may share a Hard prefix")
    hard = dict(cfg, method="hard")
    del hard["retention"]
    source_meta = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if source_meta["purpose"] != "baseline-hard" or source_meta["config"]["resolved"] != hard:
        raise ValueError("Expected a matching Hard training run")
    original = dict(manifest, config=dict(manifest["config"], resolved=hard))
    state, progress = recovery.load(source, directory, original)
    grid = [0, cfg["interval"], 2 * cfg["interval"]]
    if (state["steps"] != grid[-1] or state["probes"] or state["memory"] is not None
            or [item["budget"] for item in progress["history"]] != grid
            or state["episodes"] != state["starts"].get("hard")):
        raise ValueError("Expected the unscreened Hard midpoint")
    manifest["resume"] = dict(original["resume"], kind="hard_prefix")
    for item in progress["history"]:
        item["exposure"] = dict(fresh=item["starts_per_level"].get("hard", 0),
                                rehearsals=0, regressions=0, rehearsal_steps=0)
    return state, progress


def run(cfg, *, resume=None, pause_after=None, pause_file=None, fork=None):
    validate_config(cfg)
    adaptive = cfg["method"] in SCREENED
    schedule = (Retention(cfg) if adaptive else
                Schedule(cfg["method"], cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"]))
    valid = [scenario("validation", cfg["validation_seed"], "hard", i)
             for i in range(cfg["validation_episodes"])]
    points = range(0, cfg["steps"]+1, cfg["interval"])
    probes = {t: probe_cases(cfg, i) for i, t in enumerate(points[1:-1])} if cfg["method"] == "sfl" else {}
    cases = valid + [row for block in probes.values() for row in block]
    notes = ["SUMO transfer; no claim to original SFL task results",
             "Unassisted Hard validation; development runs only",
             "Probe scoring counts an arrival within the configured horizon; all probe steps charged"]
    if adaptive:
        notes = ["Hard only. Screen completed fresh training collisions on CPU.",
                 "All screening actions charged. No screening transitions in the training buffer.",
                 "One rehearsal opportunity per ten starts after each refresh, no forced termination."]
        if cfg["method"] == "d0":
            notes[-1] = "Screening cost control. Only fresh Hard cases are trained."
        elif cfg["method"] in STEP_METHODS:
            notes[-1] = "Per-class step caps. Administrative truncation retains the real transition."
    with experiment("baseline-"+cfg["method"], cfg, cases, deviations=notes) as (directory, manifest):
        ledger = directory / "training.jsonl"
        state = None
        if resume or fork:
            if fork:
                state, progress = fork_hard(fork, directory, manifest)
            else:
                state, progress = recovery.load(resume, directory, manifest)
            if pause_after is not None and pause_after <= state["steps"]:
                raise ValueError("Pause target already reached")
        else:
            progress = dict(history=[], probe_sim=0, validation_sim=0, durations={})
        manifest["seeds"].update(train=cfg["seed"], validation=cfg["validation_seed"],
                                 curriculum=cfg["curriculum_seed"], training_ledger=ledger.name)
        manifest["command"]["training_argv_ledger"] = ledger.name
        if adaptive:
            manifest["command"]["screening_argv_ledgers"] = [
                f"screen-{t}/commands.jsonl" for t in cfg["retention"]["cuts"]]
            manifest["seeds"]["screening"] = cfg["seed"]
            if "confirm_root" in cfg["retention"]:
                manifest["seeds"]["confirmation_root"] = cfg["retention"]["confirm_root"]
        manifest["command"]["simulation_argv"] = simulation_plan(
            directory, points, valid, probes, progress["history"], resume or fork)
        write_json(directory / "run.json", manifest)

        with ledger.open("a" if state is not None else "x", encoding="utf-8") as journal, \
                (directory / "training.log").open("w") as log, redirect_stdout(log), \
                open_env(directory, cfg["backend"], False, cfg["delay_mode"]) as raw, \
                ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
            env = TrainingEpisodes(raw, directory, cfg["seed"], journal, schedule=schedule)
            model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs(), seed=cfg["seed"],
                        device=cfg["device"], **cfg["sac"])
            initial = parameter_hash(model)
            if state is not None:
                if progress["initial"] != initial:
                    raise ValueError("Initial policy mismatch")
                manifest["resume"]["replayed_simulation_steps"] = recovery.restore(state, model, env)
                if fork:
                    schedule.memory["fresh"] = env.episodes
                    if parameter_hash(model) != progress["history"][-1]["policy_sha256"]:
                        raise ValueError("Hard midpoint policy changed")
                manifest["resume"]["simulation_argv"] = raw.session.args
                write_json(directory / "run.json", manifest)
                del state
            progress["initial"] = initial
            history = progress["history"]
            durations = Counter(progress["durations"])
            monitor = Progress(directory, schedule)

            def snapshot():
                progress["durations"] = dict(durations)
                recovery.save(directory, manifest, model, env, progress)
                if (model.num_timesteps == pause_after or (directory / "PAUSE").exists()
                        or (pause_file is not None and pause_file.exists())):
                    manifest["status"] = "paused"
                    return True
                return False

            def evaluate(kind, t, block, path):
                start = time.perf_counter()
                folder = directory / f"{kind}-{t}"
                folder.mkdir()
                rows = pool.submit(evaluate_group, folder, cfg, block, path).result()
                durations[kind] += time.perf_counter()-start
                return rows

            def refresh(previous, item):
                start = time.perf_counter()
                weights = {x["budget"]: x["checkpoint_sha256"] for x in (previous, item)}
                report = pool.submit(evaluate_screen, directory, cfg, item["budget"],
                                     model.num_timesteps, weights).result()
                durations["screening"] += time.perf_counter()-start
                schedule.refresh(report)
                progress["probe_sim"] += report["simulation_steps"]
                item["screen"] = report

            if fork:
                refresh(history[-2], history[-1])
                write_json(directory / "curve.json", history)
                monitor.init_callback(model)
                monitor.publish()
                if snapshot():
                    return

            for t in points[len(history):]:
                if t and schedule.spent >= t:
                    raise RuntimeError("Probe budget exhausted the interval")
                while schedule.spent < t:
                    remaining = min(t - schedule.spent,
                                    cfg["save_every"] - model.num_timesteps % cfg["save_every"])
                    if pause_after is not None:
                        remaining = min(remaining, pause_after - model.num_timesteps)
                    start = time.perf_counter()
                    # Keep replay buffer, optimizers, current episode and global SAC timestep.
                    model.learn(remaining, reset_num_timesteps=False, callback=monitor)
                    durations["learning"] += time.perf_counter()-start
                    monitor.publish()
                    n = model.num_timesteps
                    if (cfg.get("diagnostic_grid") and cfg["steps"] // 2 < n < cfg["steps"]
                            and n % cfg["save_every"] == 0):
                        # Only observe an existing learn boundary. No new rollouts or schedule cuts.
                        grid_path = directory / f"train-{n}.zip"
                        model.save(grid_path)
                        progress.setdefault("train_grid", []).append(dict(
                            run_id=directory.name, training_steps=n, updates=model._n_updates,
                            budget=schedule.spent, sha256=digest(grid_path), policy=parameter_hash(model)))
                    if schedule.spent < t and snapshot():
                        return
                if schedule.spent != t or sum(schedule.control.values()) != model.num_timesteps:
                    raise RuntimeError("Control and probe step accounting mismatch")
                if model._n_updates != max(0, model.num_timesteps - cfg["sac"]["learning_starts"]):
                    raise RuntimeError("Optimizer update count mismatch")
                if not all(torch.isfinite(p).all().item() for p in model.policy.parameters()):
                    raise RuntimeError("Non-finite model parameters")
                path = directory / f"budget-{t}.zip"
                model.save(path)
                rows = evaluate("validation", t, valid, path)
                progress["validation_sim"] += sum(row["sim_steps"] for row in rows)
                item = dict(budget=t, training_steps=model.num_timesteps, updates=model._n_updates,
                            probe_steps=schedule.probe_steps, validation=summarize(rows),
                            steps_per_level=dict(schedule.control), starts_per_level=dict(schedule.episodes),
                            checkpoint_sha256=digest(path), policy_sha256=parameter_hash(model))
                if t in probes:
                    batch = evaluate("probe", t, probes[t], path)
                    progress["probe_sim"] += sum(row["sim_steps"] for row in batch)
                    item["next_selection"] = schedule.update(batch, cfg["probe_episodes"])
                    item["next_selection"]["outcomes"] = Counter(row["outcome"] for row in batch)
                if adaptive:
                    item["exposure"] = schedule.exposure()
                    if t in cfg["retention"]["cuts"]:
                        refresh(history[-1], item)
                history.append(item)
                write_json(directory / "curve.json", history)
                if 0 < t < cfg["steps"]:
                    monitor.publish()
                    if snapshot():
                        return

            curve = [(x["budget"], x["validation"]["outcomes"]["Arrived"]["fraction"]) for x in history]
            result = dict(method=cfg["method"], initial_policy_sha256=initial, budget=schedule.spent,
                          training_steps=model.num_timesteps, probe_steps=schedule.probe_steps,
                          validation_steps=sum(item["validation"]["steps"] for item in history),
                          simulation_steps=dict(train=env.warmup_steps+model.num_timesteps,
                                                validation=progress["validation_sim"], probe=progress["probe_sim"]),
                          steps_per_level=schedule.control, training_outcomes=env.outcomes,
                          updates=model._n_updates, validation_curve=curve, validation_auc=normalized_area(curve),
                          final_validation=history[-1]["validation"], seconds=durations,
                          final_policy_sha256=history[-1]["policy_sha256"])
            if cfg.get("diagnostic_grid"):
                result["train_grid"] = progress.get("train_grid", [])
            if adaptive:
                result["exposure"] = schedule.exposure()
                if schedule.by_step:
                    result["step_budget"] = step_budget.report(schedule.memory)
                manifest["config"]["screening_commands_sha256"] = {
                    name: digest(directory / name) for name in manifest["command"]["screening_argv_ledgers"]}
        manifest["config"]["training_ledger_sha256"] = digest(ledger)
        write_json(directory / "summary.json", result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--resume", type=Path, help="source run with a verified resume.json")
    sources.add_argument("--fork-hard", type=Path, help="matched arm from the verified Hard midpoint")
    parser.add_argument("--pause-after", type=int, help="pause at this absolute training step")
    parser.add_argument("--pause-file", type=Path, help="additional pause signal for a batch")
    parser.add_argument("--method", choices=METHODS + SCREENED)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--interval", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validation-episodes", type=int)
    parser.add_argument("--probe-episodes", type=int)
    parser.add_argument("--probe-horizon", type=int)
    parser.add_argument("--save-every", type=int, help="training steps per snapshot, default 10000")
    parser.add_argument("--diagnostic-grid", action="store_true", default=None,
                        help="also save post-midpoint policies at existing snapshot intervals")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    options = vars(parser.parse_args())
    resume = options.pop("resume")
    fork = options.pop("fork_hard")
    pause_after = options.pop("pause_after")
    pause_file = options.pop("pause_file")
    options = {k: v for k, v in options.items() if v is not None}
    if resume:
        if options:
            parser.error("Resume inherits all settings from the original run")
        source = json.loads((resume / "run.json").read_text(encoding="utf-8"))
        cfg = source["config"]["resolved"]
        if source["purpose"] != "baseline-" + cfg["method"]:
            parser.error("Resume requires a curriculum baseline run")
    else:
        if "steps" not in options or "method" not in options:
            parser.error("New runs require --method and --steps")
        cfg = dict(interval=50_000, seed=11, validation_episodes=51, probe_episodes=10,
                   probe_horizon=1500, save_every=10_000, device="cpu", validation_seed=84,
                   random_fraction=0.2, delay_mode="uniform", backend="libsumo", safety=False,
                   max_delay=20, gru=GRU, sac=SAC_PARAMS)
        cfg.update(options)
        cfg["curriculum_seed"] = 10_000 + cfg["seed"]
        if cfg["method"] in SCREENED:
            if {"probe_episodes", "probe_horizon"} & options.keys():
                parser.error("Screened methods derive the allowance from the total budget")
            cfg["retention"] = protocol(cfg["method"], cfg["steps"], cfg["interval"])
    if pause_after is not None and not 0 < pause_after < cfg["steps"]:
        parser.error("Pause at a positive training step before the end of the budget")
    if cfg["device"] == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    run(cfg, resume=resume, pause_after=pause_after, pause_file=pause_file, fork=fork)


if __name__ == "__main__":
    main()
