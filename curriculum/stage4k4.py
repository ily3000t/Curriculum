"""Run a disjoint SUMO pilot and repeat its final segment from a rolling snapshot."""

import argparse
from pathlib import Path

from . import stage4k1 as k1
from .audit import lines, read, require
from .cycle_audit import inspect, reconcile
from .cycle_training import train
from .matched_audit import load_state
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h6c import check_environment
from .stage4k2 import Draws
from .verify_resume import compare_state

PURPOSE = "stage4k4-pilot"


def check_restore(directory, cfg, jobs):
    states, meters, logs = [], [], []
    for name in ("replay", "resumed"):
        folder, job = directory/name, jobs[name]
        states.append(load_state(folder, "end", job["end"]))
        meters.append(Draws(cfg).load(folder/"end.npz", job["draws"]))
        logs.append([{k: v for k, v in row.items() if k != "argv"}
                     for row in lines(folder/"training.jsonl")])
    compare_state(*states)
    compare_state(*logs)
    meters[0].check(meters[1])
    require(jobs["resumed"]["restores"][-1]["at"] == cfg["pivot"]
            and jobs["resumed"]["events"] == jobs["replay"]["events"]
            and {k: v["policy"] for k, v in jobs["resumed"]["checkpoints"].items()}
            == {k: v["policy"] for k, v in jobs["replay"]["checkpoints"].items()}, "Resume mismatch")


def configuration(reg, source):
    return dict(source["config"], registration=digest(reg/"run.json"), arms=list(k1.ARMS),
                source_sha256=source["manifest"], repeat_from_pivot="replay")


def results(d, src, jobs):
    reports = {a: inspect(d/a, src, a, jobs[a]) for a in k1.ARMS}
    check_restore(d, src["config"], jobs)
    return dict(reports=reports, common=reconcile(src["config"], reports), resume=True, passed=True)


def verify(reg, pilot):
    src = k1.registered(reg)[str(k1.PILOT)]
    m = read(pilot/"run.json")
    check_environment(pilot, m, src)
    require(audit(pilot) > 0 and m["purpose"] == PURPOSE and
            m["config"]["resolved"] == configuration(reg, src)
            and results(pilot, src, m["jobs"]) == read(pilot/"summary.json"), "Pilot changed")
    return digest(pilot/"run.json")


def run(reg):
    src = k1.registered(reg)[str(k1.PILOT)]
    cfg = src["config"]
    with experiment(PURPOSE, configuration(reg, src), [scenario("train", k1.PILOT, "hard", 0)],
                    deviations=["Engineering only. Replay repeated from pivot to verify recovery."]) as (d, m):
        check_environment(d, m, src)
        m["jobs"] = jobs = {}
        m["command"].update(simulation_argv=[], training_argv_ledgers=[])
        m["seeds"].update(train=k1.PILOT, curriculum=cfg["curriculum_seed"], ordering=cfg["order_seed"])
        for name in (*k1.ARMS, "resumed"):
            resume = name == "resumed"
            arm = "replay" if resume else name
            m["command"]["training_argv_ledgers"].append(name+"/training.jsonl")
            write_json(d/"run.json", m)
            jobs[name] = train(d/name, src, arm, d/"pause", d/"replay" if resume else None)
            write_json(d/"run.json", m)
            require(not jobs[name].get("paused"), "Interrupted pilot")
            print(name, jobs[name]["events"], flush=True)
        result = results(d, src, jobs)
        write_json(d/"summary.json", result)
        print("Passed", result["common"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(verify(args.registration, args.verify))
    else:
        run(args.registration)
