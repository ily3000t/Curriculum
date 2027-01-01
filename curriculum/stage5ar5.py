"""5A-R.5. Guarded two-arm order comparison, using the verified historical 130k states."""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import torch

from . import mixed_training as engine, stage4h4c as process, stage5ar3 as design, stage5ar4 as gate
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h6c import check_environment
from .stage5a2 import RUNS

PILOT = RUNS / "20261231T155614.910011Z-stage5ar4-pilot"
PILOT_SHA = "ca4946045f8654c076d2c9590c6bfdfb420e14431fdfb4e5bb9ab478ff201679"
QUEUE = "stage5ar5-training"
TRIAL = "stage5ar5-trial"
CAP = 1120000


def allocation():
    work = {f"{s}-{arm}": 70000 for s in DEV.seeds for arm in design.ARMS}
    require(len(work) == 16 and sum(work.values()) == CAP and engine.SHARED == 130000, "wrong formal budget")
    return work


def parent(item, src):
    d = RUNS / item["run"]
    m = design.checked(d, item["sha256"])
    task = m["config"]["resolved"]
    cfg = src["config"]
    shared = m["job"]["states"]["shared"]
    require(
        task["phase"] == "shared"
        and all(task[k] == v for k, v in cfg.items())
        and task["source_sha256"] == src["manifest"]
        and task["fork"] == src["fork"]
        and shared["pointer"]["steps"] == engine.SHARED
        and shared["pointer"]["updates"] == 129900
        and m["job"] == read(d / "shared/job.json")
        and shared == read(d / "shared/shared-state.json"),
        "invalid shared fork",
    )
    check_environment(d, m, src)
    return d / "shared"


def prepare(*, full=False):
    design.checked(PILOT, PILOT_SHA)
    gate.verify(PILOT)
    bank, past, current = design.inputs()
    projection = design.verify_run(gate.ORDER) if full else read(gate.ORDER / "summary.json")
    forecasts = {f"{r['seed']}-{r['arm']}": r for r in projection["rows"]}
    require(list(forecasts) == list(allocation()), "missing projections")
    shared, refs = {}, {}
    for s in map(str, DEV.seeds):
        src = bank[s]
        cfg = src["config"]
        require(
            not cfg["pilot"]
            and cfg["device"] == "cuda"
            and cfg["steps"] == 200000
            and cfg["seed"] == int(s)
            and cfg["second_steps"] == 15000
            and cfg["sac"]["batch_size"] == 512
            and cfg["save_every"] == engine.INTERVAL
            and cfg["min_common"] == 8,
            "protocol drift",
        )
        shared[s] = current[s + "-shared"]
        refs[s] = past[s + "-fresh"]
        folder = parent(shared[s], src)
        if full:
            state, _, _ = gate.pilot.saved(folder, "shared", cfg)
            require(
                "mix" not in state["memory"] and state["active_case"]["role"] == "first",
                "already assigned mix",
            )
            base, job = engine.reference(refs[s])
            require(
                digest(base / "end.pt") == job["end"]["sha256"]
                and job["events"]["begin1"] == forecasts[s + "-fresh"]["first_end"],
                "historical reference changed",
            )
    cfg = dict(
        seed=design.SHUFFLE,
        device="cuda",
        protocol=digest(design.PLAN),
        pilot=PILOT_SHA,
        registration=gate.ORDER_SHA,
        queues=[design.offline.QUEUE_SHA, design.panel.QUEUE_SHA],
        forecasts=forecasts,
        shared=shared,
        historical=refs,
        work=allocation(),
        new_training_controls=CAP,
    )
    return bank, cfg


def settings(cfg, bank, key):
    s, arm = key.split("-")
    src = bank[s]
    sch = design.schedule(src["config"], arm)
    return dict(
        src["config"],
        phase=arm,
        history_steps=sch.h_limit,
        new_controls=cfg["work"][key],
        shared=cfg["shared"][s],
        fork=src["fork"],
        source_sha256=src["manifest"],
        order_seed_second=design.SHUFFLE,
        second_queues={b: list(ids) for b, ids in sch.queues.items()},
        protocol=cfg["protocol"],
        reference=cfg["historical"][s],
        forecast=cfg["forecasts"][key],
    )


def inspect(d, src, task, job):
    arm = task["phase"]
    ref = parent(task["shared"], src)
    report, cases = engine.inspect(
        d / arm,
        src,
        "cycle",
        job,
        task["reference"],
        task["forecast"],
        ref,
        schedule=design.schedule(src["config"], arm),
    )
    report["phase"] = arm
    ids = [i for seq in report["visits"].values() for i in seq]
    report["early"] = sum(i < 96 for i in ids)
    report["count"] = len(ids)
    require(
        report["exposure"]["H_steps"] == task["history_steps"]
        and report["exposure"]["B_steps"] == 15000 - task["history_steps"]
        and report["controls"] == 70000
        and all(seq == task["second_queues"][band][: len(seq)] for band, seq in report["visits"].items()),
        "actual exposure",
    )
    return report, cases


def trial(d, q, src, task):
    arm, seed = task["phase"], task["seed"]
    previous = None
    if q["active_run"]:
        old = RUNS / q["active_run"]
        pause = read(old / "run.json")
        require(
            pause["status"] == "paused"
            and pause["git"]["commit_sha"] == q["commit_sha"]
            and pause["config"]["resolved"] == task
            and digest(old / "run.json") == q["paused_sha"],
            "restart mismatch",
        )
        check_environment(old, pause, src)
        previous = old / arm
    shared = parent(task["shared"], src)
    with experiment(
        TRIAL,
        task,
        [scenario("train", seed, "hard", 0)],
        deviations=["Reused the 5A 130k training state. No new probes or evaluation feedback."],
    ) as (folder, m):
        require(m["git"]["commit_sha"] == q["commit_sha"], "wrong checkout")
        check_environment(folder, m, src)
        q["active_run"] = folder.name
        write_json(d / "queue.json", q)
        m.update(queue=d.name, resumed_from=previous.parent.name if previous else None)
        m["seeds"].update(
            train=seed,
            curriculum=task["curriculum_seed"],
            ordering=task["order_seed"],
            matching=48401,
            second_order=design.SHUFFLE,
        )
        m["command"].update(simulation_argv=[], training_argv_ledgers=[arm + "/training.jsonl"])
        write_json(folder / "run.json", m)
        start = time.perf_counter()
        job = m["job"] = process.isolated(
            engine.train,
            folder / arm,
            src,
            "cycle",
            shared,
            d / "PAUSE",
            previous,
            design.schedule(src["config"], arm),
        )
        m["train_wall_seconds"] = time.perf_counter() - start
        write_json(folder / "run.json", m)
        if job["remaining"]:
            m["status"] = "paused"
            return None
        result, cases = inspect(folder, src, task, job)
        write_json(folder / "scenarios.json", [r["case"] for r in cases])
        m["config"]["split_manifest_sha256"] = digest(folder / "scenarios.json")
        m["command"]["simulation_argv"] = [r["argv"] for r in job["restores"] + cases]
        write_json(folder / "summary.json", result)
    return dict(run=folder.name, sha256=digest(folder / "run.json"))


def evidence(q, cfg, bank, key, deep):
    s = key.split("-")[0]
    item = q["verified"][key]
    folder = RUNS / item["run"]
    m = design.checked(folder, item["sha256"])
    src = bank[s]
    task = settings(cfg, bank, key)
    require(
        m["purpose"] == TRIAL
        and m["git"]["commit_sha"] == q["commit_sha"]
        and m["config"]["resolved"] == task
        and m["job"] == read(folder / task["phase"] / "job.json"),
        "trial identity",
    )
    check_environment(folder, m, src)
    result = read(folder / "summary.json")
    if deep:
        report, cases = inspect(folder, src, task, m["job"])
        require(
            report == result
            and read(folder / "scenarios.json") == [r["case"] for r in cases]
            and m["command"]["simulation_argv"] == [r["argv"] for r in m["job"]["restores"] + cases],
            "tampered trial",
        )
    return result


def pair(fresh, mixed):
    require(
        fresh["first_policy"] == mixed["first_policy"]
        and fresh["chain"] == mixed["chain"]
        and fresh["exposure"]["E_steps"] == mixed["exposure"]["E_steps"],
        "divergent prefixes, draws or budgets",
    )
    return design.compare_visits(fresh["visits"], mixed["visits"], 8)


def totals(q, cfg, bank, deep=False):
    require(list(q["verified"]) == list(allocation()), "incomplete jobs")
    jobs = {k: evidence(q, cfg, bank, k, deep) for k in q["verified"]}
    common = {s: pair(jobs[f"{s}-fresh"], jobs[f"{s}-mixed"]) for s in DEV.seeds}
    rows = [
        dict(
            seed=j["seed"],
            arm=j["phase"],
            controls=j["controls"],
            simulation=j["physical"],
            resets=j["resets"],
            restore=j["restore"],
            seconds=j["learn_seconds"],
            early=j["early"],
            visits=j["count"],
            **{"common_" + b: n for b, n in common[j["seed"]].items()},
            **j["exposure"],
        )
        for j in jobs.values()
    ]
    require(
        sum(r["controls"] for r in rows) == CAP and sum(j["draws"] for j in jobs.values()) == CAP * 512,
        "budget",
    )
    return dict(controls=CAP, simulation=sum(r["simulation"] for r in rows), rows=rows)


def verify(d, deep=True):
    bank, cfg = prepare()
    m = read(d / "run.json")
    q = read(d / "queue.json")
    require(
        audit(d) == len(DEV.seeds)
        and m["purpose"] == QUEUE
        and m["config"]["resolved"] == cfg
        and q["status"] == "completed"
        and q["commit_sha"] == m["git"]["commit_sha"]
        and digest(d / "queue.json") == m["config"]["queue_sha256"]
        and read(d / "scenarios.json") == design.plan.cases(),
        "queue provenance",
    )
    result = totals(q, cfg, bank, deep)
    require(
        read(d / "summary.json") == result
        and (d / "resources.csv").read_text(encoding="utf8") == design.plan.csv_text(result["rows"]),
        "wrong totals",
    )
    return q


def restart(old, q, cfg):
    m = read(old / "run.json")
    prior = read(old / "queue.json")
    require(
        m["purpose"] == QUEUE
        and m["status"] == prior["status"] == "paused"
        and m["git"]["commit_sha"] == prior["commit_sha"] == q["commit_sha"]
        and m["config"]["resolved"] == cfg
        and digest(old / "queue.json") == m["config"]["queue_sha256"]
        and list(prior["verified"]) == list(cfg["work"])[: len(prior["verified"])],
        "invalid pause",
    )
    q.update(
        verified=prior["verified"],
        active=prior["active"],
        active_run=prior["active_run"],
        paused_sha=prior.get("paused_sha"),
    )


def run(previous):
    require(torch.cuda.is_available(), "GPU required")
    bank, cfg = prepare(full=True)
    existing = sorted(RUNS.glob("*-" + QUEUE))
    require(
        (not previous and not existing)
        or (previous and existing and previous.resolve() == existing[-1].resolve()),
        "inspect existing queue",
    )
    remaining = 16 if previous is None else 16 - len(read(previous / "queue.json")["verified"])
    require(shutil.disk_usage(RUNS).free > (2 + remaining) * 1024**3, "insufficient space")
    with experiment(
        QUEUE,
        cfg,
        design.plan.cases(),
        deviations=[
            "Two new second-round orders from a 130k shared state per seed. No independent replication."
        ],
    ) as (d, m):
        q = dict(
            commit_sha=m["git"]["commit_sha"],
            verified={},
            active=None,
            active_run=None,
            status="running",
            previous=previous.name if previous else None,
        )
        if previous:
            restart(previous, q, cfg)
        m["seeds"].update(
            training=list(DEV.seeds), ordering=DEV.order_seed, matching=48401, second_order=design.SHUFFLE
        )
        m["command"]["simulation_argv"] = []
        write_json(d / "run.json", m)
        write_json(d / "queue.json", q)
        try:
            for key in cfg["work"]:
                seed, arm = key.split("-")
                if key in q["verified"]:
                    evidence(q, cfg, bank, key, True)
                    continue
                if (d / "PAUSE").exists():
                    m["status"] = q["status"] = "paused"
                    return
                process.check_source(q["commit_sha"])
                src = bank[seed]
                check_environment(d, m, src)
                require(q["active"] in (None, key), "wrong next trial")
                q["active"] = key
                print("Starting", key, flush=True)
                rec = trial(d, q, src, settings(cfg, bank, key))
                if not rec:
                    q["paused_sha"] = digest(RUNS / q["active_run"] / "run.json")
                    m["status"] = q["status"] = "paused"
                    return
                q["verified"][key] = rec
                q.update(active=None, active_run=None)
                write_json(d / "queue.json", q)
                if arm == "mixed":
                    pair(*(evidence(q, cfg, bank, f"{seed}-{a}", False) for a in design.ARMS))
                print("Verified", key, flush=True)
            result = totals(q, cfg, bank)
            write_json(d / "summary.json", result)
            (d / "resources.csv").write_text(
                design.plan.csv_text(result["rows"]), encoding="utf8", newline=""
            )
            q["status"] = "completed"
            print("Completed", d, CAP, flush=True)
        except BaseException:
            q["status"] = "failed"
            raise
        finally:
            write_json(d / "queue.json", q)
            m["config"]["queue_sha256"] = digest(d / "queue.json")
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--start", action="store_true")
    group.add_argument("--resume", type=Path)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--verify", type=Path)
    p.add_argument("--evaluate-after", action="store_true", help="Evaluate completed trials with the historical CPU runtime")
    args = p.parse_args()
    if args.verify:
        print("Verified", len(verify(args.verify)["verified"]))
    elif args.preflight:
        print(prepare(full=True)[1]["work"])
    else:
        cpu = RUNS.parent / ".venv/Scripts/python.exe"
        if args.evaluate_after:
            require(cpu.is_file(), "Missing CPU evaluation environment")
        finished = run(args.resume)
        if finished and args.evaluate_after:
            process.check_source(read(finished / "run.json")["git"]["commit_sha"])
            subprocess.run(
                [str(cpu), "-u", "-m", "curriculum.stage5ar5_analysis", str(finished), "--evaluate"],
                check=True,
            )
