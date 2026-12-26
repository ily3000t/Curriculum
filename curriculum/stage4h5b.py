"""Train the fixed eight-seed 4H.5 cohort, checking every completed triplet before advancing."""

import argparse
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from . import stage4h4c as engine, stage4h5a as protocol
from .audit import read, require
from .matched_traffic import ARMS
from .records import ROOT, checkout, digest, write_json

PURPOSE = "stage4h5b-trial"
NOTE = "Independent development replication. No historical weights or validation feedback."


def registration(path):
    return dict(run=path.name, sha256=digest(path / "run.json"),
                panel_sha256=digest(path / "scenarios.json"), audit_sha256=digest(path / "summary.json"))


def verify_seed(queue, state, cfg):
    key = str(cfg["seed"])
    directory = queue.parent / state["runs"][key]
    meta = read(directory / "run.json")
    require(meta["registration"] == state["registration"] and meta["queue"] == queue.name
            and meta["run_id"] == directory.name and meta["seeds"]["held_out"] == protocol.EVALUATION["seed"]
            and all(meta["seeds"][k] == cfg["seed"] for k in ("python", "numpy", "torch", "train"))
            and meta["seeds"]["curriculum"] == cfg["curriculum_seed"], "Unregistered training source")
    report = engine.verify_trial(directory, cfg, PURPOSE, state["commit_sha"])
    require(report["passed"] and report["physical"]["controls"] == 3*cfg["steps"] - 2*cfg["prefix"],
            "Triplet failed resource checks")
    return dict(manifest_sha256=digest(directory / "run.json"), physical=report["physical"],
                environment=meta["environment"], packages=digest(directory / "requirements.txt"))


def totals(evidence):
    require(list(evidence) == list(map(str, protocol.SEEDS)), "Incomplete or reordered cohort")
    first = next(iter(evidence.values()))
    require(all(all(v[k] == first[k] for k in ("environment", "packages")) for v in evidence.values()),
            "Different training environments")
    return dict(physical={k: sum(r["physical"][k] for r in evidence.values()) for k in first["physical"]},
                seeds=list(protocol.SEEDS), arms=list(ARMS), jobs=len(evidence)*len(ARMS))


def verify(ranking, registration_dir, queue):
    state = read(queue / "queue.json")
    plan = protocol.verify(ranking, registration_dir)
    require(state["status"] == "completed" and state["purpose"] == PURPOSE
            and state["registration"] == registration(registration_dir)
            and state["verified"] == state["seeds"] == protocol.cohort()
            and list(state["runs"]) == list(plan["trials"]) and state["arms"] == list(ARMS)
            and state["active_seed"] is None and state["active_arm"] is None,
            "Unexpected queue or unfinished replication")
    evidence = {k: verify_seed(queue, state, cfg) for k, cfg in plan["trials"].items()}
    report = totals(evidence)
    require(evidence == state["evidence"] and report == read(queue / "summary.json"),
            "Changed replication records")
    return report


def execute(queue, state, plan):
    file = queue / "queue.json"
    try:
        write_json(file, state)
        require(list(plan["trials"]) == list(map(str, protocol.SEEDS)), "Incomplete or reordered registration")
        for seed in protocol.SEEDS:
            if (queue / "PAUSE").exists():
                state["status"] = "paused"
                return
            engine.check_source(state["commit_sha"])
            key = str(seed)
            cfg = plan["trials"][key]
            require(cfg["seed"] == seed and not cfg["pilot"] and cfg["arms"] == list(ARMS),
                    "Unregistered training configuration")
            state.update(active_seed=seed, active_arm="pool")
            write_json(file, state)
            directory = engine.run_trial(cfg, queue, state, PURPOSE, NOTE)
            if directory is None:
                state["status"] = "paused"
                return
            result = verify_seed(queue, state, cfg)
            if state["verified"]:
                first = state["evidence"][str(protocol.SEEDS[0])]
                require(all(first[k] == result[k] for k in ("environment", "packages")),
                        "Changed GPU environment")
            state["evidence"][key] = result
            state["verified"].append(seed)
            write_json(file, state)
            print("Verified", seed, result["physical"], flush=True)
        summary = totals(state["evidence"])
        write_json(queue / "summary.json", summary)
        state.update(status="completed", active_seed=None, active_arm=None)
        print("Completed", summary, flush=True)
    except BaseException:
        state["status"] = "failed"
        (queue / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        write_json(file, state)


def run(ranking, registration_dir):
    sha = checkout(ROOT)
    require(torch.cuda.is_available(), "GPU training required, no CPU fallback")
    binding = registration(registration_dir)
    plan = protocol.verify(ranking, registration_dir)
    require(registration(registration_dir) == binding, "Registration changed while verifying")
    engine.check_source(sha)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    queue = ROOT / "runs" / (stamp+"-stage4h5b-queue")
    queue.mkdir(parents=True)
    state = dict(purpose=PURPOSE, status="running", commit_sha=sha,
                 argv=[sys.executable, *sys.orig_argv[1:]], registration=binding,
                 seeds=protocol.cohort(), arms=list(ARMS), active_seed=None, active_arm=None,
                 runs={}, verified=[], evidence={}, planned=read(registration_dir / "summary.json"))
    print("Queue:", queue, flush=True)
    execute(queue, state, plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("registration", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.ranking, args.registration, args.verify))
    else:
        run(args.ranking, args.registration)
