"""Run or verify the single-seed natural replay engineering pilot. No performance test."""

import argparse
import time
from pathlib import Path

import torch

from . import stage4h4c
from .audit import lines, read, require
from .matched_audit import load_state
from .model import GRU
from .natural_audit import audit
from .natural_replay import ARMS, NaturalSchedule, plan
from .records import DAROM, REVISION, ROOT, digest, experiment, scenario, write_json
from .train import SAC_PARAMS
from .trial_training import train_arm

PURPOSE = "stage4h6b-natural-pilot"
SEED = 619


def configuration():
    return dict(seed=SEED, curriculum_seed=10000+SEED, order_seed=48601, arms=list(ARMS),
                window=18, steps=10000, prefix=5000, replay_steps=750, reset_steps=101,
                grid=[0, 2500, 5000, 7500, 10000], save_every=1250, device="cuda",
                safety=False, backend="libsumo", delay_mode="uniform", max_delay=20,
                gru=GRU, sac=SAC_PARAMS, protocol_sha256=digest(ROOT / "docs" / "stage-4h6b.md"))


def physical_inputs(directory, jobs):
    """Each real SUMO reset exactly once, including reconstruction of the open episode."""
    shared = lines(directory / "hard" / "fork.jsonl")
    hard, natural = [lines(directory / arm / "training.jsonl") for arm in ARMS]
    require(hard[:len(shared)] == natural[:len(shared)] == shared, "Changed shared history")
    restored = dict(case=shared[-1]["case"], argv=jobs["natural"]["restore_argv"])
    starts = hard[::2] + [restored] + natural[len(shared)+1::2]
    cases, commands = [r["case"] for r in starts], [r["argv"] for r in starts]
    require(all(c["split"] == "train" and c["seed"] == SEED and c["level"] == "hard"
                and argv[argv.index("--seed")+1] == str(c["sumo"]) for c, argv in zip(cases, commands)),
            "Unexpected simulation command or traffic partition")
    return cases, commands


def verify(directory):
    meta = read(directory / "run.json")
    cfg = configuration()
    details = meta["config"]
    require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
            and meta["git"]["upstream_sha"] == REVISION and meta["environment"]["device"] == "cuda"
            and details["resolved"] == cfg and meta["run_id"] == directory.name
            and all(meta["seeds"][k] == SEED for k in ("python", "torch", "numpy", "train"))
            and meta["seeds"]["ordering"] == cfg["order_seed"]
            and meta["seeds"]["curriculum"] == cfg["curriculum_seed"], "Changed pilot provenance")
    for name, value in details["scenario_file_hashes"].items():
        require(digest(DAROM / "sumo_files" / name) == value, "Changed SUMO inputs")
    for path, key in (("requirements.txt", "requirements"), ("scenarios.json", "split_manifest"),
                      ("order.json", "order"), ("summary.json", "summary")):
        require(digest(directory / path) == details[key+"_sha256"], "Changed "+path)
    cases, commands = physical_inputs(directory, meta["jobs"])
    require(cases == read(directory / "scenarios.json") and commands == meta["command"]["simulation_argv"],
            "Changed physical simulation inputs")
    result = audit(directory, cfg, meta["jobs"], read(directory / "order.json"))
    require(result == read(directory / "summary.json") and result["passed"], "Failed pilot verification")
    return result


def run():
    require(torch.cuda.is_available(), "GPU required, no CPU fallback")
    cfg = configuration()
    first = scenario("train", SEED, "hard", 0)
    with experiment(PURPOSE, cfg, [first], deviations=[
            "Engineering only. No evaluation or model selection. No extra candidate simulations.",
            "One shared prefix. The simulation manifest counts actual starts including the restored episode."
    ]) as (directory, meta):
        meta["seeds"].update(train=SEED, ordering=cfg["order_seed"], curriculum=cfg["curriculum_seed"])
        meta["command"]["training_argv_ledgers"] = [a+"/training.jsonl" for a in ARMS]
        meta["command"]["simulation_argv"] = []
        meta["config"]["requirements_sha256"] = digest(directory / "requirements.txt")
        jobs = meta["jobs"] = {}
        pause, fork = directory / "PAUSE", None
        for arm in ARMS:
            stage4h4c.check_source(meta["git"]["commit_sha"])
            if pause.exists():
                meta["status"] = "paused"
                return
            settings = cfg
            if arm == "natural":
                fork = jobs["hard"]["fork"]
                base = directory / "hard"
                order = plan(cfg, lines(base / "fork.jsonl"), load_state(base, "fork", fork))
                write_json(directory / "order.json", order)
                meta["config"]["order_sha256"] = digest(directory / "order.json")
                settings = dict(cfg, history=order)
            meta["active_arm"] = arm
            write_json(directory / "run.json", meta)
            print("Starting", arm, flush=True)
            start = time.perf_counter()
            job = jobs[arm] = stage4h4c.isolated(train_arm, directory, settings, arm, fork, pause, NaturalSchedule)
            job["wall_seconds"] = time.perf_counter()-start
            if job.get("paused"):
                meta["status"] = "paused"
                return
            print("Completed", arm, job["end"]["steps"], flush=True)
        meta["active_arm"] = None
        cases, commands = physical_inputs(directory, jobs)
        write_json(directory / "scenarios.json", cases)
        meta["config"]["split_manifest_sha256"] = digest(directory / "scenarios.json")
        meta["command"]["simulation_argv"] = commands
        result = audit(directory, cfg, jobs, order)
        write_json(directory / "summary.json", result)
        meta["config"]["summary_sha256"] = digest(directory / "summary.json")
        print("Verified", result["physical"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified", verify(args.verify))
    else:
        run()
