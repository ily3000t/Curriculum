"""Run the fixed 24-job queue. Verify every trial before starting the next one."""

import argparse
from pathlib import Path

import torch

from . import stage4i1 as plan, stage4i2 as pilot
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h4c import check_source

PURPOSE = "stage4i3-queue"


def key(job):
    return f"{job['seed']}-{job['method']}"


def prepare(registration, gate):
    cfg, evidence = plan.registered(registration)
    pilot.verify(registration, gate)
    plan.sources()
    return dict(seed=cfg["seed"], device="cuda", jobs=cfg["jobs"], registration=registration.name,
                registration_sha256=digest(registration/"run.json"), pilot=gate.name,
                pilot_sha256=digest(gate/"run.json"), steps=cfg["training_steps"]), evidence


def totals(items):
    keys = [f"{s}-{a}" for s in DEV.seeds for a in plan.NEW]
    require(list(items) == keys and len({e["run"] for e in items.values()}) == 24, "Missing or repeated trial")
    summary = {}
    for arm in plan.NEW:
        trials = [items[f"{s}-{arm}"]["result"] for s in DEV.seeds]
        for r in trials:
            require(r["training"] == DEV.grid[-1] and r["updates"] == DEV.updates and
                    0 <= r["probes"] <= 90*1500 and ((r["probes"] > 0) == (arm == "sfl")) and
                    r["probe_resets"] == (9090 if arm == "sfl" else 0) and
                    r["costs"][-1] == r["training"]+r["training_resets"]+r["probes"]+r["probe_resets"],
                    "Unbalanced baseline budget")
        summary[arm] = {k: sum(x[k] for x in trials) for k in
                        ("training", "updates", "training_resets", "probes", "probe_resets", "reconstruction")}
        summary[arm]["standalone"] = sum(x["costs"][-1] for x in trials)
    total = sum(x["training"] for x in summary.values())
    require(total == 4800000, "Unexpected total training budget")
    return dict(training=total, arms=summary, jobs=len(items),
                actual=sum(x["standalone"]+x["reconstruction"] for x in summary.values()))


def check_trial(parent, job, data, name, state):
    seed = str(job["seed"])
    evidence = pilot.verify_trial(parent, job, data["profile"], data["initial"][seed], name, state["commit_sha"])
    if job["method"] == "uniform":
        other = state["verified"][f"{seed}-sfl"]["run"]
        def first(run):
            return read(parent.parent/run/"run.json")["job"]["checkpoints"]["50000"]["policy"]
        require(first(other) == first(name), "Different policies before first SFL probe")
    return evidence


def inputs():
    return [scenario("train", s, "hard", 0) for s in DEV.seeds]


def verify(registration, gate, folder):
    cfg, data = prepare(registration, gate)
    meta, state = read(folder/"run.json"), read(folder/"queue.json")
    pilot.check_env(folder, meta, data["profile"])
    require(audit(folder) == len(DEV.seeds) and meta["purpose"] == PURPOSE and
            meta["config"]["resolved"] == cfg and read(folder/"scenarios.json") == inputs() and
            digest(folder/"queue.json") == meta["config"]["queue_sha256"] and
            state["commit_sha"] == meta["git"]["commit_sha"] and state["status"] == "completed" and
            all(state[k] is None for k in ("active_seed", "active_method", "active_run")) and
            meta["command"]["simulation_argv"] == [] and meta["seeds"]["training"] == list(DEV.seeds),
            "Unverified queue")
    expected = {}
    for job in cfg["jobs"]:
        k = key(job)
        expected[k] = check_trial(folder, job, data, state["verified"][k]["run"], state)
    result = totals(expected)
    require(state["verified"] == expected and read(folder/"summary.json") == result,
            "Changed queue results")
    return result


def run(registration, gate):
    require(torch.cuda.is_available(), "No CPU fallback")
    cfg, data = prepare(registration, gate)
    with experiment(PURPOSE, cfg, inputs(), deviations=[
            "Queue only. Actual simulation commands, training ledgers and probes are in child runs.",
            "No validation traffic during optimization. Extra SFL probe cost separately metered."
    ]) as (parent, meta):
        pilot.check_env(parent, meta, data["profile"])
        meta["seeds"]["training"] = list(DEV.seeds)
        meta["command"]["simulation_argv"] = []
        write_json(parent/"run.json", meta)
        state = dict(commit_sha=meta["git"]["commit_sha"], status="running", verified={},
                     active_seed=None, active_method=None, active_run=None)
        try:
            for job in cfg["jobs"]:
                if (parent/"PAUSE").exists():
                    state["status"] = meta["status"] = "paused"
                    return
                check_source(state["commit_sha"])
                initial = data["initial"][str(job["seed"])]
                print("Starting", key(job), flush=True)
                child = pilot.start_trial(parent, job, data["profile"], initial, state)
                if child is None:
                    state["status"] = meta["status"] = "paused"
                    return
                entry = check_trial(parent, job, data, child.name, state)
                state["verified"][key(job)] = entry
                state.update(active_run=None, active_seed=None, active_method=None)
                write_json(parent/"queue.json", state)
                print("Verified", key(job), entry["result"], flush=True)
            report = totals(state["verified"])
            write_json(parent/"summary.json", report)
            state["status"] = "completed"
            print(report, flush=True)
        except BaseException:
            state["status"] = "failed"
            raise
        finally:
            write_json(parent/"queue.json", state)
            meta["config"]["queue_sha256"] = digest(parent/"queue.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("pilot", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.registration, args.pilot, args.verify))
    else:
        run(args.registration, args.pilot)
