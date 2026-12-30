"""Run all three timing variants for every fixed development seed without performance gates."""

import argparse
import time
from pathlib import Path

import torch

from . import stage4h4c as process, stage4k1 as k1, stage4k4 as gate
from .audit import lines, read, require
from .cycle_audit import inspect, reconcile
from .cycle_training import train
from .provenance import audit
from .records import ROOT, digest, experiment, scenario, write_json
from .stage4h6c import check_environment

QUEUE = "stage4k5-training"
TRIAL = "stage4k5-trial"
RUNS = ROOT/"runs"


def design(reg, pilot):
    return dict(k1.plan(), device="cuda", registration=digest(reg/"run.json"),
                registration_data=digest(reg/"summary.json"), gate=gate.verify(reg, pilot))


def settings(src, arm):
    return dict(src["config"], arm=arm, source_sha256=src["manifest"], fork=src["fork"])


def trial(parent, q, src, arm, prior=None):
    cfg = settings(src, arm)
    seed = cfg["seed"]
    label = arm+"_cycle"
    pause = parent/"PAUSE"
    resume = None
    if prior:
        old = RUNS/prior
        meta = read(old/"run.json")
        require(meta["status"] == "paused" and meta["config"]["resolved"] == cfg and
                meta["git"]["commit_sha"] == q["commit_sha"], "Unexpected resume source")
        check_environment(old, meta, src)
        resume = old/label
    with experiment(TRIAL, cfg, [scenario("train", seed, "hard", 0)], deviations=[
            "Shared Hard fork. Pairing and history reused. Only post-fork controls are new.",
            "Training journal includes the prefix. Diagnostics never used to select an arm."
    ]) as (d, m):
        check_environment(d, m, src)
        require(m["git"]["commit_sha"] == q["commit_sha"], "Changed training revision")
        q["active_run"] = d.name
        write_json(parent/"queue.json", q)
        m.update(queue=parent.name, resumed_from=prior)
        m["seeds"].update(train=seed, curriculum=cfg["curriculum_seed"], ordering=cfg["order_seed"])
        m["command"].update(simulation_argv=[], training_argv_ledgers=[label+"/training.jsonl"])
        write_json(d/"run.json", m)
        start = time.perf_counter()
        job = m["job"] = process.isolated(train, d/label, src, arm, pause, resume)
        m["train_wall_seconds"] = time.perf_counter()-start
        if job.get("paused"):
            m["status"] = "paused"
            return None
        report = inspect(d/label, src, arm, job)
        rows = lines(d/label/"training.jsonl")
        cases = rows[2*cfg["background_start"]::2]
        write_json(d/"scenarios.json", [r["case"] for r in cases])
        m["config"]["split_manifest_sha256"] = digest(d/"scenarios.json")
        m["command"]["simulation_argv"] = [r["argv"] for r in job["restores"]+cases]
        write_json(d/"summary.json", report)
    return dict(run=d.name, sha256=digest(d/"run.json"))


def evidence(entry, src, arm, sha, deep):
    d = RUNS/entry["run"]
    m = read(d/"run.json")
    cfg = settings(src, arm)
    require(digest(d/"run.json") == entry["sha256"] and audit(d) > 0 and m["purpose"] == TRIAL
            and m["git"]["commit_sha"] == sha and m["config"]["resolved"] == cfg, "Changed trial")
    check_environment(d, m, src)
    report = read(d/"summary.json")
    folder = d/(arm+"_cycle")
    if deep:
        require(inspect(folder, src, arm, m["job"]) == report, "Changed trial evidence")
        cases = lines(folder/"training.jsonl")[2*cfg["background_start"]::2]
        require(read(d/"scenarios.json") == [r["case"] for r in cases] and
                m["command"]["simulation_argv"] == [r["argv"] for r in m["job"]["restores"]+cases],
                "Changed simulator record")
    return report


def totals(q, bank, deep=False):
    require(list(q["verified"]) == k1.plan()["jobs"], "Incomplete or reordered trials")
    result, common = {}, {}
    for s in k1.DEV.seeds:
        src = bank[str(s)]
        reports = {}
        for a in k1.ARMS:
            key = f"{s}-{a}"
            result[key] = reports[a] = evidence(q["verified"][key], src, a, q["commit_sha"], deep)
        common[str(s)] = reconcile(src["config"], reports)
    controls = sum(v["costs"]["controls"] for v in result.values())
    require(controls == k1.plan()["new_controls"], "Incorrect formal budget")
    return dict(trials=len(result), controls=controls, draws=sum(v["draws"] for v in result.values()),
                physical=sum(v["costs"]["physical"] for v in result.values()), common=common)


def verify(reg, pilot, parent, deep=True):
    m, q = read(parent/"run.json"), read(parent/"queue.json")
    require(audit(parent) == len(k1.DEV.seeds) and m["purpose"] == QUEUE and
            q["status"] == "completed" and q["commit_sha"] == m["git"]["commit_sha"] and
            digest(parent/"queue.json") == m["config"]["queue_sha256"] and
            m["config"]["resolved"] == design(reg, pilot), "Changed queue")
    bank = k1.registered(reg, full=deep)
    require(totals(q, bank, deep) == read(parent/"summary.json"), "Changed totals")
    return q


def run(reg, pilot, previous):
    require(torch.cuda.is_available(), "CUDA required")
    bank = k1.registered(reg, full=True)
    cfg = design(reg, pilot)
    cases = [scenario("train", s, "hard", 0) for s in k1.DEV.seeds]
    with experiment(QUEUE, cfg, cases, deviations=[
            "Full 24-job development queue. Each trial records actual episode seeds and commands."
    ]) as (d, m):
        q = dict(commit_sha=m["git"]["commit_sha"], verified={}, active_run=None,
                 active=None, status="running", previous=previous.name if previous else None)
        if previous:
            old, source = read(previous/"queue.json"), read(previous/"run.json")
            require(old["status"] == source["status"] == "paused" and
                    old["commit_sha"] == q["commit_sha"] and source["config"]["resolved"] == cfg
                    and digest(previous/"queue.json") == source["config"]["queue_sha256"]
                    and list(old["verified"]) == cfg["jobs"][:len(old["verified"])], "Unsafe restart")
            q.update(verified=old["verified"], active=old["active"], active_run=old["active_run"])
        m["command"]["simulation_argv"] = []
        m["seeds"].update(training=list(k1.DEV.seeds), ordering=k1.DEV.order_seed)
        write_json(d/"run.json", m)
        write_json(d/"queue.json", q)
        try:
            for key in cfg["jobs"]:
                s, arm = key.split("-")
                src = bank[s]
                if key in q["verified"]:
                    evidence(q["verified"][key], src, arm, q["commit_sha"], True)
                    continue
                if (d/"PAUSE").exists():
                    m["status"] = q["status"] = "paused"
                    return
                process.check_source(q["commit_sha"])
                check_environment(d, m, src)
                require(q["active"] in (None, key), "Changed sequence")
                q["active"] = key
                print("Starting", key, flush=True)
                entry = trial(d, q, src, arm, q["active_run"])
                if not entry:
                    m["status"] = q["status"] = "paused"
                    return
                q["verified"][key] = entry
                q.update(active=None, active_run=None)
                write_json(d/"queue.json", q)
                print("Verified", key, flush=True)
                if arm == "fresh":
                    reconcile(src["config"], {a: read(RUNS/q["verified"][f"{s}-{a}"]["run"]/"summary.json")
                                              for a in k1.ARMS})
            result = totals(q, bank)
            write_json(d/"summary.json", result)
            q["status"] = "completed"
            print(result, flush=True)
        except BaseException:
            q["status"] = "failed"
            raise
        finally:
            write_json(d/"queue.json", q)
            m["config"]["queue_sha256"] = digest(d/"queue.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration", type=Path)
    parser.add_argument("pilot", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified", len(verify(args.registration, args.pilot, args.verify)["verified"]))
    else:
        run(args.registration, args.pilot, args.resume)
