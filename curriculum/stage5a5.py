"""5A.5. Train eight common prefixes and three fixed-dose schedules per development seed."""

import argparse
import shutil
import time
from pathlib import Path

import torch

from . import mixed_training as engine, stage4h4c as process, stage4k1 as k1
from . import stage5a1 as plan, stage5a2 as pools, stage5a3 as offline, stage5a4_audit as gate
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h4a import BANDS
from .stage4h6c import check_environment
from .stage5a2 import RUNS

QUEUE = "stage5a5-training"
TRIAL = "stage5a5-trial"
PILOT_SHA = "b245b8430407f08c47f649a827eb85f682b6fa7ee77d6474b1964fafe3a4d18b"


def design(schedules, pilot):
    require(digest(pilot/"run.json") == PILOT_SHA, "Unregistered pilot")
    gate.verify(schedules, pilot)
    bank = k1.registered(pools.REG, full=True)
    report = read(schedules/"summary.json")
    forecasts = {}
    for row in report["rows"]:
        forecasts[f"{row['seed']}-{row['mode']}"] = dict(first_end=row["first_end"], at_pivot=row["special150"],
                                                          H=row["H_read_proxy"], B=row["B_read_proxy"])
    protocol = plan.protocol()
    work = engine.allocation()
    require(list(forecasts) == protocol["jobs"] and list(forecasts) == [k for k in work if not k.endswith("-shared")]
            and protocol["optional_shared_at"] == engine.SHARED, "Changed queue order")
    q = read(offline.QUEUE/"queue.json")
    require(digest(offline.QUEUE/"run.json") == offline.QUEUE_SHA and q["status"] == "completed" and
            digest(offline.QUEUE/"queue.json") == read(offline.QUEUE/"run.json")["config"]["queue_sha256"],
            "Changed source queue")
    refs = {}
    for seed in DEV.seeds:
        s = str(seed)
        cfg = bank[s]["config"]
        require(not cfg["pilot"] and cfg["seed"] == seed and cfg["device"] == "cuda"
                and (cfg["prefix"], cfg["pivot"], cfg["steps"], cfg["late"]) == (100000, 150000, 200000, 175000)
                and cfg["save_every"] == engine.INTERVAL and cfg["min_common"] == 8
                and cfg["second_steps"] == DEV.replay_steps and cfg["sac"]["batch_size"] == 512,
                "Wrong job settings")
        refs[s] = q["verified"][s+"-fresh"]
        folder, job = engine.reference(refs[s])
        first = job["events"]["begin1"]
        require(first > engine.SHARED and all(forecasts[f"{s}-{a}"]["first_end"] == first for a in plan.MODES)
                and digest(folder/"end.pt") == job["end"]["sha256"]
                and digest(folder/"training.jsonl") == job["end"]["ledger"], "Changed first round")
    return bank, dict(protocol, device="cuda", pilot=PILOT_SHA, schedules=digest(schedules/"run.json"),
                      registration=pools.REG_SHA, historical=refs, forecasts=forecasts, work=work,
                      new_training_controls=engine.CAP, shared=engine.SHARED)


def settings(cfg, bank, q, key):
    s, phase = key.split("-")
    src = bank[s]
    shared = None if phase == "shared" else q["verified"][s+"-shared"]
    return dict(src["config"], phase=phase, new_controls=cfg["work"][key], shared=shared,
                fork=src["fork"], source_sha256=src["manifest"], reference=cfg["historical"][s],
                forecast=cfg["forecasts"].get(key))


def owner(record, sha, seed):
    if not record:
        return None
    d = RUNS/record["run"]
    m = read(d/"run.json")
    require(digest(d/"run.json") == record["sha256"] and m["git"]["commit_sha"] == sha
            and m["config"]["resolved"]["seed"] == seed and m["config"]["resolved"]["phase"] == "shared"
            and read(d/"shared/job.json") == m["job"] and audit(d) > 0, "Changed shared source")
    return d/"shared"


def trial(parent, q, src, cfg):
    seed, phase = cfg["seed"], cfg["phase"]
    previous = None
    if q["active_run"]:
        old = RUNS/q["active_run"]
        meta = read(old/"run.json")
        require(meta["status"] == "paused" and meta["git"]["commit_sha"] == q["commit_sha"]
                and meta["config"]["resolved"] == cfg and digest(old/"run.json") == q["paused_sha"],
                "Unsafe trial restart")
        check_environment(old, meta, src)
        previous = old/phase
    shared = owner(cfg["shared"], q["commit_sha"], seed)
    with experiment(TRIAL, cfg, [scenario("train", seed, "hard", 0)], deviations=[
        "Common fork charged once. Training journal includes inherited cases. No evaluation feedback."
    ]) as (d, m):
        require(m["git"]["commit_sha"] == q["commit_sha"], "Changed training revision")
        check_environment(d, m, src)
        q["active_run"] = d.name
        write_json(parent/"queue.json", q)
        m.update(queue=parent.name, resumed_from=previous.parent.name if previous else None)
        m["seeds"].update(train=seed, curriculum=cfg["curriculum_seed"], ordering=cfg["order_seed"], matching=48401)
        m["command"].update(simulation_argv=[], training_argv_ledgers=[phase+"/training.jsonl"])
        write_json(d/"run.json", m)
        t = time.perf_counter()
        job = m["job"] = process.isolated(engine.train, d/phase, src, phase, shared, parent/"PAUSE", previous)
        m["train_wall_seconds"] = time.perf_counter()-t
        write_json(d/"run.json", m)
        if job["remaining"]:
            m["status"] = "paused"
            return None
        report, cases = engine.inspect(d/phase, src, phase, job, cfg["reference"], cfg["forecast"], shared)
        write_json(d/"scenarios.json", [r["case"] for r in cases])
        m["config"]["split_manifest_sha256"] = digest(d/"scenarios.json")
        m["command"]["simulation_argv"] = [r["argv"] for r in job["restores"]+cases]
        write_json(d/"summary.json", report)
    return dict(run=d.name, sha256=digest(d/"run.json"))


def evidence(entry, cfg, src, sha, deep):
    d = RUNS/entry["run"]
    m = read(d/"run.json")
    require(digest(d/"run.json") == entry["sha256"] and audit(d) > 0 and m["purpose"] == TRIAL
            and m["git"]["commit_sha"] == sha and m["config"]["resolved"] == cfg, "Changed trial")
    check_environment(d, m, src)
    report = read(d/"summary.json")
    if deep:
        shared = owner(cfg["shared"], sha, cfg["seed"])
        phase, job = cfg["phase"], m["job"]
        actual, cases = engine.inspect(d/phase, src, phase, job, cfg["reference"], cfg["forecast"], shared)
        require(report == actual and read(d/"scenarios.json") == [r["case"] for r in cases]
                and m["command"]["simulation_argv"] == [r["argv"] for r in job["restores"]+cases],
                "Changed simulator ledger or summary")
    return report


def totals(q, cfg, bank, deep=False):
    require(list(q["verified"]) == list(cfg["work"]), "Missing or reordered jobs")
    jobs, rows, physical = {}, [], []
    for seed in DEV.seeds:
        group = {}
        for phase in engine.PHASES:
            key = f"{seed}-{phase}"
            trial_cfg = settings(cfg, bank, q, key)
            r = jobs[key] = evidence(q["verified"][key], trial_cfg, bank[str(seed)], q["commit_sha"], deep)
            require(r["controls"] == cfg["work"][key], "Budget mismatch")
            physical.append({k: v for k, v in r.items() if k not in ("first_cases_started", "exposure",
                                                                     "visits", "first_policy")})
            if phase != "shared":
                group[phase] = r
        common = engine.reconcile(group)
        for name in plan.MODES:
            rows.append(dict(seed=seed, **group[name]["exposure"], **{"common_"+b: common[b] for b in BANDS}))
    controls = sum(r["controls"] for r in jobs.values())
    draws = sum(r["draws"] for r in jobs.values())
    require(controls == engine.CAP and draws == controls*512 and len(rows) == 24, "Incomplete panel")
    return dict(controls=controls, draws=draws, simulation=sum(r["physical"] for r in jobs.values()),
                trials=len(rows), rows=rows, costs=physical)


def tables(result):
    return {"stage-5a5.csv": plan.csv_text(result["rows"]),
            "stage-5a5-costs.csv": plan.csv_text(result["costs"])}


def verify(schedules, pilot, directory, deep=True):
    m = read(directory/"run.json")
    q = read(directory/"queue.json")
    bank, cfg = design(schedules, pilot)
    require(audit(directory) == len(DEV.seeds) and m["purpose"] == QUEUE and
            m["config"]["resolved"] == cfg and digest(directory/"queue.json") == m["config"]["queue_sha256"]
            and q["commit_sha"] == m["git"]["commit_sha"] and q["status"] == "completed"
            and read(directory/"scenarios.json") == plan.cases(), "Wrong training queue")
    result = totals(q, cfg, bank, deep)
    require(result == read(directory/"summary.json") and all(
        (directory/name).read_text(encoding="utf8") == data for name, data in tables(result).items()),
        "Changed training tables")
    return q


def restart(previous, q, cfg):
    old = read(previous/"queue.json")
    m = read(previous/"run.json")
    require(old["status"] == m["status"] == "paused" and m["purpose"] == QUEUE
            and old["commit_sha"] == q["commit_sha"] == m["git"]["commit_sha"]
            and m["config"]["resolved"] == cfg and digest(previous/"queue.json") == m["config"]["queue_sha256"]
            and list(old["verified"]) == list(cfg["work"])[:len(old["verified"])], "Unsafe queue restart")
    q.update(verified=old["verified"], active=old["active"], active_run=old["active_run"],
             paused_sha=old.get("paused_sha"))


def run(schedules, pilot, previous):
    require(torch.cuda.is_available(), "CUDA required")
    bank, cfg = design(schedules, pilot)
    existing = sorted(RUNS.glob("*-"+QUEUE))
    require((previous is None and not existing) or (previous is not None and existing
            and existing[-1].resolve() == previous.resolve()), "Existing queue. Inspect its status first.")
    require(shutil.disk_usage(RUNS).free > 28*1024**3, "Insufficient storage for snapshot set")
    with experiment(QUEUE, cfg, plan.cases(), deviations=[
        "Eight shared prefixes plus 24 continuations. Reuse 4K pairs, history and Hard forks. No new probes."
    ]) as (d, m):
        q = dict(commit_sha=m["git"]["commit_sha"], verified={}, active=None, active_run=None,
                 status="running", previous=previous.name if previous else None)
        if previous:
            restart(previous, q, cfg)
        m["seeds"].update(training=list(DEV.seeds), ordering=DEV.order_seed, matching=48401)
        m["command"]["simulation_argv"] = []
        write_json(d/"run.json", m)
        write_json(d/"queue.json", q)
        try:
            for key in cfg["work"]:
                seed, phase = key.split("-")
                src = bank[seed]
                job_cfg = settings(cfg, bank, q, key)
                if key in q["verified"]:
                    evidence(q["verified"][key], job_cfg, src, q["commit_sha"], True)
                    continue
                if (d/"PAUSE").exists():
                    m["status"] = q["status"] = "paused"
                    return
                process.check_source(q["commit_sha"])
                check_environment(d, m, src)
                require(q["active"] in (None, key), "Wrong restart key")
                q["active"] = key
                print("Starting", key, flush=True)
                record = trial(d, q, src, job_cfg)
                if not record:
                    q["paused_sha"] = digest(RUNS/q["active_run"]/"run.json")
                    m["status"] = q["status"] = "paused"
                    return
                q["verified"][key] = record
                q.update(active=None, active_run=None)
                write_json(d/"queue.json", q)
                print("Verified", key, flush=True)
                if phase == plan.MODES[-1]:
                    engine.reconcile({a: read(RUNS/q["verified"][seed+"-"+a]["run"]/"summary.json")
                                      for a in plan.MODES})
            result = totals(q, cfg, bank)
            write_json(d/"summary.json", result)
            for name, data in tables(result).items():
                (d/name).write_text(data, encoding="utf8", newline="")
            q["status"] = "completed"
            print("Verified", result["trials"], "schedules,", result["controls"], "new controls", flush=True)
        except BaseException:
            q["status"] = "failed"
            raise
        finally:
            write_json(d/"queue.json", q)
            m["config"]["queue_sha256"] = digest(d/"queue.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedules", type=Path)
    parser.add_argument("pilot", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified", len(verify(args.schedules, args.pilot, args.verify)["verified"]), "physical jobs")
    elif args.preflight:
        _, cfg = design(args.schedules, args.pilot)
        print("Planned controls", sum(cfg["work"].values()), "jobs", list(cfg["work"]))
    else:
        run(args.schedules, args.pilot, args.resume)
