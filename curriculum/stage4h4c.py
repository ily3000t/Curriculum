"""Run the 4H.4C resource gate and optionally queue both formal seeds on success."""

import argparse
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import initial_risk, stage4h1, stage4h4a
from .audit import lines, read, require
from .matched_traffic import ARMS
from .records import DAROM, REVISION, ROOT, checkout, digest, experiment, write_json
from .stratified_audit import audit
from .stratified_traffic import design
from .trial_protocol import PILOT, SEEDS, check_split, configuration
from .trial_training import train_arm

PURPOSE = "stage4h4c-trial"


def isolated(function, *args):
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
        return pool.submit(function, *args).result()


def prepare(cfg, rows):
    check_split([row["case"] for row in rows])
    require(all(r["steps"] == cfg["reset_steps"] for r in rows), "Invalid preparation costs")
    return dict(cfg, **design(cfg, rows))


def verify(ranking, directory, expected_seed=None, sha=None):
    seed = read(directory / "run.json")["seeds"]["train"]
    require(expected_seed is None or expected_seed == seed, "Unexpected trial seed")
    return verify_trial(directory, configuration(ranking, seed), PURPOSE, sha)


def verify_trial(directory, registered, purpose, sha):
    meta = read(directory / "run.json")
    seed = meta["seeds"]["train"]
    config = meta["config"]
    require(meta["status"] == "completed" and meta["purpose"] == purpose and not meta["git"]["dirty"]
            and meta["git"]["upstream_sha"] == REVISION and meta["environment"]["device"] == "cuda"
            and registered["seed"] == seed
            and (sha is None or meta["git"]["commit_sha"] == sha), "Invalid trial provenance")
    for name, key in (("scenarios", "split_manifest"), ("resets", "resets"), ("summary", "summary")):
        require(digest(directory / (name+".json")) == config[key+"_sha256"], "Changed "+name)
    cfg = prepare(registered, read(directory / "resets.json"))
    require(cfg == config["resolved"] and cfg["matching"]["scenarios"] == config["scenario_file_hashes"]
            and read(directory / "scenarios.json") == stage4h4a.cases(seed), "Changed protocol or bank")
    for arm in ARMS:
        check_split([r["case"] for r in lines(directory / arm / "training.jsonl")[::2]])
    report = audit(directory, cfg, meta["jobs"])
    require(report["passed"] and report == read(directory / "summary.json"), "Failed ledger verification")
    return report


def check_source(sha):
    require(checkout(ROOT) == sha and checkout(DAROM) == REVISION, "Changed trial checkout")


def run_seed(ranking, seed, queue, state):
    cfg = configuration(ranking, seed)
    note = "Engineering gate only." if cfg["pilot"] else "Two historical development seeds, exploratory."
    return run_trial(cfg, queue, state, PURPOSE, note)


def run_trial(cfg, queue, state, purpose, note):
    """Use exactly the same training, metering and recovery path across matched cohorts."""
    sha, seed = state["commit_sha"], cfg["seed"]
    cases = stage4h4a.cases(seed)
    with experiment(purpose, cfg, cases, deviations=[
            note,
            "Shared Hard prefix and single reset bank per seed. No evaluation feedback.",
            "Candidate simulation argv in manifest, training argv in arm journals. Restore reported separately."
    ]) as (directory, meta):
        state.update(active_seed=seed, active_arm="pool")
        state["runs"][str(seed)] = directory.name
        write_json(queue / "queue.json", state)
        require(meta["git"]["commit_sha"] == sha and
                meta["config"]["scenario_file_hashes"] == cfg["matching"]["scenarios"], "Source changed")
        meta["seeds"].update(train=seed, curriculum=cfg["curriculum_seed"], matching=stage4h4a.MATCH_SEED,
                             reset=initial_risk.SEED, held_out=cfg["evaluation"]["seed"])
        meta["command"]["training_argv_ledgers"] = [a+"/training.jsonl" for a in ARMS]
        meta["queue"] = queue.name
        if "registration" in state:
            meta["registration"] = state["registration"]
        else:
            meta["pilot_evidence"] = state.get("gate")
        jobs = meta["jobs"] = {}
        write_json(directory / "run.json", meta)
        start = time.perf_counter()
        rows = isolated(stage4h1.reset_batch, directory, cases)
        boundary = time.perf_counter()
        write_json(directory / "resets.json", rows)
        meta["config"]["resets_sha256"] = digest(directory / "resets.json")
        scoring = time.perf_counter()
        cfg = prepare(cfg, rows)
        meta["seconds"] = dict(pool_with_worker=boundary-start, matching_and_audit=time.perf_counter()-scoring)
        meta["config"]["resolved"] = cfg
        write_json(directory / "run.json", meta)
        print(seed, "first", cfg["first_by_band"], "second", cfg["second_by_band"], flush=True)
        pause = queue / "PAUSE"
        for arm in ARMS:
            if pause.exists():
                meta["status"] = "paused"
                return None
            check_source(sha)
            state["active_arm"] = arm
            write_json(queue / "queue.json", state)
            fork = None if arm == "hard" else jobs["hard"]["fork"]
            start = time.perf_counter()
            job = jobs[arm] = isolated(train_arm, directory, cfg, arm, fork, pause)
            job["wall_seconds"] = time.perf_counter() - start
            write_json(directory / "run.json", meta)
            if job.get("paused"):
                meta["status"] = "paused"
                return None
            print(seed, arm, "completed", job["end"]["steps"], flush=True)
        state["active_arm"] = "audit"
        write_json(queue / "queue.json", state)
        write_json(directory / "summary.json", audit(directory, cfg, jobs))
        meta["config"]["summary_sha256"] = digest(directory / "summary.json")
    return directory


def run_queue(ranking, auto):
    require(torch.cuda.is_available(), "CUDA required")
    sha = checkout(ROOT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    queue = ROOT / "runs" / (stamp+"-stage4h4c-queue")
    queue.mkdir(parents=True)
    seeds = [PILOT, *SEEDS] if auto else [PILOT]
    state = dict(status="pilot", commit_sha=sha, seeds=seeds, arms=list(ARMS), runs={},
                 argv=[sys.executable, *sys.orig_argv[1:]], verified=[])
    print("Queue:", queue, flush=True)
    try:
        for seed in seeds:
            if (queue / "PAUSE").exists():
                state["status"] = "paused"
                return
            check_source(sha)
            if seed != PILOT:
                require(state.get("gate", {}).get("passed") and PILOT in state["verified"],
                        "Formal training requires a verified short trial")
                state["status"] = "formal"
            write_json(queue / "queue.json", state)
            directory = run_seed(ranking, seed, queue, state)
            if directory is None:
                state["status"] = "paused"
                return
            report = verify(ranking, directory, seed, sha)
            require(report["passed"], "Trial audit failed")
            state["verified"].append(seed)
            if seed == PILOT:
                state["gate"] = dict(passed=True, run=directory.name, sha256=digest(directory / "run.json"),
                                     summary_sha256=digest(directory / "summary.json"))
            print(seed, "verified", report["physical"], flush=True)
            write_json(queue / "queue.json", state)
        state.update(status="completed", active_seed=None, active_arm=None)
    except BaseException:
        state["status"] = "failed"
        (queue / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        write_json(queue / "queue.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified", verify(args.ranking, args.verify)["physical"])
    else:
        run_queue(args.ranking, args.auto)
