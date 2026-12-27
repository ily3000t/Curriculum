"""Pilot and audit the training path shared by the three independent curricula."""

import argparse
import shutil
from pathlib import Path

import torch

from . import stage4i1 as plan
from .audit import read, require
from .control_audit import verify_arm
from .control_training import train
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h4c import isolated

PILOT = "stage4i2-pilot"
PURPOSE = "stage4i-control"


def check_env(folder, meta, profile):
    require(meta["environment"] == profile["environment"] and
            digest(folder/"requirements.txt") == profile["lock"] and
            meta["config"]["scenario_file_hashes"] == profile["scenarios"], "Training environment drift")


def import_midpoint(source, folder, cfg, profile):
    old = read(source/"run.json")
    require(cfg["pilot"] and cfg["method"] == "sfl" and old["purpose"] == PURPOSE and
            old["status"] == "failed" and old["config"]["resolved"] == cfg and
            source.resolve().parent == folder.resolve().parent.parent, "Invalid pilot restart source")
    check_env(source, old, profile)
    prior = source/cfg["method"]
    job = read(prior/"job.json")
    t = cfg["steps"]//2
    require(job["pointer"]["steps"] == t and not job["restores"] and
            digest(prior/"training.jsonl") == job["pointer"]["ledger"] and
            set(job["probes"]) == set(map(str, cfg["grid"][1:3])), "Incomplete pilot midpoint")
    folder.mkdir()
    for suffix in (".pt", ".jsonl", ".json"):
        shutil.copyfile(prior/(job["key"]+suffix), folder/("midpoint"+suffix))
    shutil.copyfile(prior/"training.jsonl", folder/"training.jsonl")
    for step in cfg["grid"][:3]:
        name = f"budget-{step}.zip"
        require(digest(prior/name) == job["checkpoints"][str(step)]["sha256"], "Changed pilot weights")
        shutil.copyfile(prior/name, folder/name)
        if step:
            target = folder/f"probe-{step}"
            target.mkdir()
            ledger = f"episodes-{cfg['seed']}.jsonl"
            path = prior/target.name/ledger
            require(digest(path) == job["probes"][str(step)]["sha256"], "Changed pilot probes")
            shutil.copyfile(path, target/ledger)
    job.update(key="midpoint", prefix=dict(run=source.name, sha=old["git"]["commit_sha"],
               manifest=digest(source/"run.json"), job=digest(prior/"job.json")))
    write_json(folder/"job.json", job)


def start_trial(parent, cfg, profile, initial, state, midpoint=None):
    seed, method = cfg["seed"], cfg["method"]
    preview = [scenario("train", seed, level, 0) for level in plan.LEVELS]
    preview.extend(c for batch in plan.probes(cfg).values() for c in batch)
    with experiment(PURPOSE, cfg, preview, deviations=[
            "Probes inform future difficulty only. Charged separately from training and resets.",
            "Pilot restarts once at the midpoint." if cfg["pilot"] else "Fixed development cohort."
    ]) as (directory, meta):
        check_env(directory, meta, profile)
        require(meta["git"]["commit_sha"] == state["commit_sha"], "Checkout changed")
        meta["queue"] = parent.name
        meta["seeds"].update(train=seed, curriculum=cfg["curriculum_seed"])
        meta["command"].update(simulation_argv=[], training_argv_ledger=f"{method}/training.jsonl")
        state.update(active_run=directory.name, active_seed=seed, active_method=method)
        write_json(parent/"queue.json", state)
        write_json(directory/"run.json", meta)
        folder = directory / method
        pause = parent/"PAUSE"
        if midpoint:
            import_midpoint(midpoint, folder, cfg, profile)
        complete = isolated(train, folder, cfg, initial, pause, bool(midpoint))
        if cfg["pilot"] and not complete and not pause.exists():
            complete = isolated(train, folder, cfg, initial, pause, True)
        if not complete:
            meta["status"] = "paused"
            return None
        job = read(folder/"job.json")
        meta["job"] = job
        report, cases, commands = verify_arm(folder, cfg, job, initial or job["initial"])
        write_json(directory/"scenarios.json", cases)
        meta["config"]["split_manifest_sha256"] = digest(directory/"scenarios.json")
        meta["command"]["simulation_argv"] = commands
        write_json(directory/"summary.json", report)
    return directory


def verify_trial(parent, cfg, profile, initial, name, commit):
    directory = parent.parent / name
    meta = read(directory/"run.json")
    check_env(directory, meta, profile)
    require(meta["purpose"] == PURPOSE and meta["queue"] == parent.name and
            meta["git"]["commit_sha"] == commit and meta["config"]["resolved"] == cfg and
            meta["seeds"]["train"] == cfg["seed"] and meta["seeds"]["curriculum"] == cfg["curriculum_seed"],
            "Changed training job")
    job = meta["job"]
    result, cases, commands = verify_arm(directory/cfg["method"], cfg, job, initial or job["initial"])
    require(audit(directory) == len(cases) and read(directory/"scenarios.json") == cases and
            read(directory/"summary.json") == result and meta["command"]["simulation_argv"] == commands,
            "Changed training evidence")
    return dict(run=name, sha256=digest(directory/"run.json"), result=result, initial=job["initial"])


def settings(registration, cfg):
    return dict(seed=plan.PILOT, device="cuda", registration=registration.name,
                source=digest(registration/"run.json"), jobs=cfg["pilot_jobs"])


def summarize(evidence):
    require(list(evidence) == list(plan.NEW) and len({e["initial"] for e in evidence.values()}) == 1,
            "Missing pilot or different initial policies")
    results = {a: item["result"] for a, item in evidence.items()}
    require(all(r["training"] == 4000 and r["updates"] == 3900 and r["reconstruction"] > 0
                and ((a == "sfl") == (r["probes"] > 0)) for a, r in results.items()),
            "Unequal training budget or missing restoration")
    return dict(passed=True, arms=results)


def verify(registration, directory):
    cfg, data = plan.registered(registration)
    meta, state = read(directory/"run.json"), read(directory/"queue.json")
    check_env(directory, meta, data["profile"])
    require(audit(directory) == 3 and meta["purpose"] == PILOT and state["status"] == "completed"
            and meta["config"]["resolved"] == settings(registration, cfg)
            and meta["git"]["commit_sha"] == state["commit_sha"]
            and digest(directory/"queue.json") == meta["config"]["queue_sha256"], "Wrong pilot")
    evidence = {j["method"]: verify_trial(directory, j, data["profile"], None,
                state["verified"][j["method"]]["run"], state["commit_sha"]) for j in cfg["pilot_jobs"]}
    report = summarize(evidence)
    require(state["verified"] == evidence and read(directory/"summary.json") == report, "Pilot evidence changed")
    return report


def run(registration, midpoint=None):
    require(torch.cuda.is_available(), "GPU required")
    cfg, data = plan.registered(registration)
    cases = [scenario("train", plan.PILOT, level, 0) for level in plan.LEVELS]
    with experiment(PILOT, settings(registration, cfg), cases, deviations=[
            "Engineering pilot only. No diagnostic or final traffic. Actual manifests in child runs."
    ]) as (parent, meta):
        check_env(parent, meta, data["profile"])
        meta["command"]["simulation_argv"] = []
        meta["seeds"]["training"] = [plan.PILOT]
        write_json(parent/"run.json", meta)
        state = dict(commit_sha=meta["git"]["commit_sha"], verified={}, status="running")
        initial = None
        try:
            for job in cfg["pilot_jobs"]:
                directory = start_trial(parent, job, data["profile"], initial, state,
                                        midpoint if job["method"] == "sfl" else None)
                if directory is None:
                    state["status"] = meta["status"] = "paused"
                    return
                evidence = verify_trial(parent, job, data["profile"], initial, directory.name, state["commit_sha"])
                initial = evidence["initial"]
                state["verified"][job["method"]] = evidence
                state.update(active_seed=None, active_method=None, active_run=None)
                print(job["method"], evidence["result"], flush=True)
            report = summarize(state["verified"])
            write_json(parent/"summary.json", report)
            state["status"] = "completed"
        except BaseException:
            state["status"] = "failed"
            raise
        finally:
            write_json(parent/"queue.json", state)
            meta["config"]["queue_sha256"] = digest(parent/"queue.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("--sfl-midpoint", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.registration, args.verify))
    else:
        run(args.registration, args.sfl_midpoint)
