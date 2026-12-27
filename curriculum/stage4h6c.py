"""Extend the fixed 4H.5 cohort with Natural Replay. Historical sources are read-only."""

import argparse
import time
from pathlib import Path

import torch

from . import stage4h4c, stage4h5c_analysis, stage4h6b
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .matched_audit import check_shared_transitions, load_state
from .model import checkpoint_info
from .natural_audit import trace
from .natural_replay import HistoricalNaturalSchedule, check_unused_strata, plan
from .records import REVISION, digest, experiment, scenario, write_json
from .trial_training import train_arm
from .verify_resume import compare_state

PURPOSE = "stage4h6c-natural"
QUEUE = PURPOSE+"-queue"
SOURCE_NAMES = ("ranking", "registration", "queue", "evaluation", "analysis", "pilot")
PROTOCOL = dict(kind="development", arms=["hard", "replay", "fresh", "natural"],
                primary="natural-hard", comparisons=["natural-replay", "natural-fresh"],
                order=["arrival_auc", "terminal_arrival", "terminal_collision"],
                evaluation=stage4h5c_analysis.EVALUATION, historical_order=list(stage4h5c_analysis.SEEDS),
                seeds=list(DEV.seeds), grid=list(DEV.grid), prefix=DEV.fork, window=DEV.window,
                replay_steps=DEV.replay_steps, order_seed=DEV.order_seed, new_training_steps=800000)


def settings(seed, old):
    """Only training settings and the fork are passed to the optimizer."""
    DEV.check_trial(old)
    require(seed == old["seed"] and old["first_cases"] == DEV.window and old["second_steps"] == DEV.replay_steps,
            "Changed cohort or exposure budget")
    fields = ("seed", "steps", "prefix", "curriculum_seed", "grid", "save_every", "reset_steps",
              "sac", "gru", "delay_mode", "max_delay", "device", "backend", "safety")
    return dict({k: old[k] for k in fields}, window=DEV.window, order_seed=DEV.order_seed,
                replay_steps=DEV.replay_steps)


def sources(ranking, registration, queue, evaluation, analysis, pilot):
    """Recompute historical evidence before any GPU updates, without selecting on performance."""
    stage4h6b.verify(pilot)
    stage4h5c_analysis.run(ranking, registration, queue, evaluation, output=analysis)
    state = read(queue / "queue.json")
    DEV.check_seeds(state["verified"])
    entries = {}
    for seed in DEV.seeds:
        key = str(seed)
        src = queue.parent / state["runs"][key]
        manifest = read(src / "run.json")
        sha = digest(src / "run.json")
        require(sha == state["evidence"][key]["manifest_sha256"], "Changed training source")
        cfg = settings(seed, manifest["config"]["resolved"])
        ptr = manifest["jobs"]["hard"]["fork"]
        fork = load_state(src / "hard", "fork", ptr)
        journal = lines(src / "hard" / "fork.jsonl")
        check_unused_strata(fork["memory"], len(journal)//2+1)
        order = plan(cfg, journal, fork)
        require(sum(x["steps"] for x in journal[1::2][-DEV.window:]) >= DEV.replay_steps,
                "Insufficient completed history")
        entries[key] = dict(run=src.name, source_sha256=sha, fork=ptr, config=cfg, history=order,
                            environment=manifest["environment"], packages=digest(src / "requirements.txt"),
                            scenarios=manifest["config"]["scenario_file_hashes"])
    origins = (ranking, registration, queue, evaluation, analysis, pilot)
    return dict(protocol=PROTOCOL, trials=entries,
                sources={name: dict(run=path.name, sha256=digest(path/("queue.json" if name == "queue" else "run.json")))
                         for name, path in zip(SOURCE_NAMES, origins)})


def check_environment(directory, meta, source):
    require(meta["environment"] == source["environment"] and
            digest(directory / "requirements.txt") == source["packages"] and
            meta["config"]["scenario_file_hashes"] == source["scenarios"], "Different training environment")


def inspect_training(src, folder, source, job):
    """Check all restored tensors before changing the idle schedule, and every charged transition."""
    cfg, ptr = source["config"], source["fork"]
    old = read(src / "run.json")
    require(digest(src / "run.json") == source["source_sha256"] and
            job["initial"] == old["jobs"]["hard"]["initial"], "Changed training source or initialization")
    fork = load_state(src / "hard", "fork", ptr)
    journal = lines(src / "hard" / "fork.jsonl")
    require(source["history"] == plan(cfg, journal, fork), "History window or order changed")
    compare_state(fork, load_state(folder, "restored", job["restored"]))
    require(job["restored"]["ledger"] == ptr["ledger"] and
            job["reconstruction"] == cfg["reset_steps"] + ptr["active"], "Invalid restoration cost")
    ledger = lines(folder / "training.jsonl")
    require(ledger[:len(journal)] == journal and digest(folder / "training.jsonl") == job["end"]["ledger"]
            and read(folder / "end.json") == job["end"]
            and read(folder / "job.json") == {k: v for k, v in job.items() if k != "wall_seconds"},
            "Changed natural replay ledger")
    end = load_state(folder, "end", job["end"])
    report = trace(cfg, "natural", source["history"], len(journal)//2, ledger, end)
    control = load_state(src / "hard", "end", old["jobs"]["hard"]["end"])
    switch = report["events"][0]["start"]
    check_shared_transitions(control["buffer"], end["buffer"], switch)
    for t in DEV.grid:
        base, owner = (src/"hard", old["jobs"]["hard"]) if t <= DEV.fork else (folder, job)
        path = base / f"budget-{t}.zip"
        item, header = owner["checkpoints"][str(t)], checkpoint_info(path)
        require(header["seed"] == cfg["seed"] and header["num_timesteps"] == t and
                digest(path) == item["sha256"], "Changed checkpoint")
    require(job["checkpoints"][str(cfg["steps"])]["policy"] == job["end"]["policy"], "Wrong end policy")
    actual = [dict(case=journal[-1]["case"], argv=job["restore_argv"])] + ledger[len(journal)+1::2]
    require(all(s["argv"][s["argv"].index("--seed")+1] == str(s["case"]["sumo"]) for s in actual),
            "Changed scenario commands")
    resets = report["reset_steps"] - fork["warmup"]
    require(resets == (len(actual)-1)*cfg["reset_steps"], "Simulation count mismatch")
    controls = report["controls"]-DEV.fork
    physical = dict(controls=controls, training_resets=resets, reconstruction=job["reconstruction"],
                    candidate_resets=0, total_sim_steps=controls+resets+job["reconstruction"])
    return dict(passed=True, natural=report, first_replay=switch, physical=physical), actual

def run_trial(queue, source, parent, progress, pause):
    cfg = source["config"]
    seed = cfg["seed"]
    src = queue.parent / source["run"]
    start = scenario("train", seed, "hard", 0)
    with experiment(PURPOSE, dict(cfg, source=source["run"], order=source["history"]), [start], deviations=[
            "Fixed development cohort. Only the second half is newly trained.",
            "The active episode is reconstructed once. Training journal includes the shared prefix."
    ]) as (directory, meta):
        check_environment(directory, meta, source)
        require(meta["git"]["commit_sha"] == progress["commit_sha"], "Changed code")
        meta["queue"] = parent.name
        meta["seeds"].update(train=seed, curriculum=cfg["curriculum_seed"], ordering=cfg["order_seed"])
        meta["command"].update(simulation_argv=[], training_argv_ledgers=["natural/training.jsonl"])
        progress["active_run"] = directory.name
        write_json(parent/"queue.json", progress)
        write_json(directory/"run.json", meta)
        started = time.perf_counter()
        job = stage4h4c.isolated(train_arm, directory, dict(cfg, history=source["history"]), "natural",
                                source["fork"], pause, HistoricalNaturalSchedule, src/"hard")
        job["wall_seconds"] = time.perf_counter()-started
        meta["job"] = job
        if job.get("paused"):
            meta["status"] = "paused"
            return None
        summary, actual = inspect_training(src, directory/"natural", source, job)
        write_json(directory/"scenarios.json", [s["case"] for s in actual])
        meta["command"]["simulation_argv"] = [s["argv"] for s in actual]
        meta["config"]["split_manifest_sha256"] = digest(directory/"scenarios.json")
        write_json(directory/"summary.json", summary)
        meta["config"]["summary_sha256"] = digest(directory/"summary.json")
    return directory


def verify_trial(queue, source, parent, name, sha):
    directory = parent.parent / name
    meta = read(directory/"run.json")
    cfg = source["config"]
    check_environment(directory, meta, source)
    require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and meta["run_id"] == name
            and meta["queue"] == parent.name and meta["git"]["commit_sha"] == sha and not meta["git"]["dirty"]
            and meta["git"]["upstream_sha"] == REVISION and
            meta["config"]["resolved"] == dict(cfg, source=source["run"], order=source["history"])
            and all(meta["seeds"][k] == cfg["seed"] for k in ("train", "python", "numpy", "torch"))
            and meta["seeds"]["ordering"] == cfg["order_seed"]
            and meta["seeds"]["curriculum"] == cfg["curriculum_seed"], "Changed trial or seed")
    result, actual = inspect_training(queue.parent/source["run"], directory/"natural", source, meta["job"])
    require(read(directory/"summary.json") == result
            and digest(directory/"summary.json") == meta["config"]["summary_sha256"]
            and digest(directory/"scenarios.json") == meta["config"]["split_manifest_sha256"]
            and read(directory/"scenarios.json") == [s["case"] for s in actual]
            and meta["command"]["simulation_argv"] == [s["argv"] for s in actual], "Changed trial outputs")
    return dict(run=name, sha256=digest(directory/"run.json"), physical=result["physical"],
                logical=result["natural"]["logical_sim_steps"], cases=result["natural"]["replay_starts"])


def totals(evidence):
    require(list(evidence) == list(map(str, DEV.seeds)), "Incomplete or reordered cohort")
    physical = {k: sum(t["physical"][k] for t in evidence.values()) for k in
                ("controls", "training_resets", "candidate_resets", "reconstruction", "total_sim_steps")}
    require(physical["controls"] == PROTOCOL["new_training_steps"] and physical["candidate_resets"] == 0,
            "Unexpected added budget")
    return dict(physical=physical, logical=sum(t["logical"] for t in evidence.values()),
                seeds=list(DEV.seeds), cases=sum(t["cases"] for t in evidence.values()))


def verify(inputs, directory):
    meta, progress = read(directory/"run.json"), read(directory/"queue.json")
    design = sources(*inputs)
    require(meta["purpose"] == QUEUE and meta["status"] == progress["status"] == "completed"
            and meta["git"]["commit_sha"] == progress["commit_sha"] and not meta["git"]["dirty"]
            and meta["git"]["upstream_sha"] == REVISION and meta["config"]["resolved"] == dict(
                seed=DEV.order_seed, device="cuda", **design)
            and digest(directory/"queue.json") == meta["config"]["queue_sha256"]
            and progress["active_seed"] is None and progress["active_run"] is None,
            "Incomplete queue or changed source")
    evidence = {key: verify_trial(inputs[2], trial, directory, progress["verified"][key]["run"],
                                  progress["commit_sha"]) for key, trial in design["trials"].items()}
    report = totals(evidence)
    require(progress["verified"] == evidence and read(directory/"summary.json") == report,
            "Changed cohort evidence")
    return report


def run(inputs):
    require(torch.cuda.is_available(), "GPU required, no CPU fallback")
    design = sources(*inputs)
    cfg = dict(seed=DEV.order_seed, device="cuda", **design)
    inputs_manifest = [scenario("train", s, "hard", 0) for s in DEV.seeds]
    with experiment(QUEUE, cfg, inputs_manifest, deviations=[
            "Queue only. Actual episode manifests, command lines and controls are in the per-seed trials.",
            "This is a development extension of 4H.5, not an independent replication."
    ]) as (parent, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(DEV.seeds), ordering=DEV.order_seed)
        write_json(parent/"run.json", meta)
        progress = dict(commit_sha=meta["git"]["commit_sha"], verified={}, status="running",
                        active_seed=None, active_run=None)
        pause = parent/"PAUSE"
        try:
            for key, source in design["trials"].items():
                if pause.exists():
                    meta["status"] = progress["status"] = "paused"
                    return
                stage4h4c.check_source(progress["commit_sha"])
                check_environment(parent, meta, source)
                progress.update(active_seed=int(key), active_run=None)
                write_json(parent/"queue.json", progress)
                print("Starting", key, flush=True)
                trial = run_trial(inputs[2], source, parent, progress, pause)
                if trial is None:
                    meta["status"] = progress["status"] = "paused"
                    return
                evidence = verify_trial(inputs[2], source, parent, trial.name, progress["commit_sha"])
                progress["verified"][key] = evidence
                progress.update(active_seed=None, active_run=None)
                write_json(parent/"queue.json", progress)
                print("Verified", key, evidence, flush=True)
            summary = totals(progress["verified"])
            write_json(parent/"summary.json", summary)
            progress["status"] = "completed"
            print(summary, flush=True)
        except BaseException:
            progress["status"] = "failed"
            raise
        finally:
            write_json(parent/"queue.json", progress)
            meta["config"]["queue_sha256"] = digest(parent/"queue.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCE_NAMES:
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    inputs = tuple(getattr(args, name) for name in SOURCE_NAMES)
    if args.verify:
        print(verify(inputs, args.verify))
    else:
        run(inputs)
