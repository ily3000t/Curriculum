"""5A-R.6. Run a single no-rehearsal continuation per development seed."""

import argparse
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import stage5ar5 as prior, stage5ar6_gate as gate
from .audit import lines, read, require
from .cycle_audit import episodes
from .development import DEVELOPMENT as DEV
from .matched_audit import check_shared_transitions, load_state
from .mixed_training import SHARED, END, targets, copy_paused, reference
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h6c import check_environment
from .stage4k2 import Draws
from .stage5a1 import cases, csv_text, MAX_EPISODE
from .stage5a2 import RUNS
from .stage5a4 import saved, segment
from .stage5a4_audit import add_exposure, clean_log
from .stage5ar4 import validate_policy
from .stage5ar6_gate import ARM, FirstOnly

PILOT = RUNS / "20270101T022909.713204Z-stage5ar6-replay"
PILOT_SHA = "3d90c21b0f03df210a91719317caed101ef2a59e6e6500221943ea07ba5addaf"
QUEUE = "stage5ar6-training"
TRIAL = "stage5ar6-trial"
CAP = 560000


def allocation():
    work = {str(s): END - SHARED for s in DEV.seeds}
    require(len(work) == 8 and sum(work.values()) == CAP and SHARED == 130000, "continuation budget")
    return work


def prepare(full=False):
    require(digest(PILOT / "run.json") == PILOT_SHA, "different gate")
    gate.verify(PILOT)
    bank, base = prior.prepare(full=full)
    cfg = dict(
        seed=46001,
        device="cuda",
        work=allocation(),
        pilot=PILOT_SHA,
        shared=base["shared"],
        historical=base["historical"],
        protocol=digest(gate.PLAN),
        new_training_controls=CAP,
        active_second_steps=0,
    )
    return bank, cfg


def settings(cfg, src, s):
    base = src["config"]
    return dict(
        base,
        phase=ARM,
        second_steps=0,
        history_steps=0,
        replay_steps=0,
        second_by_band=dict.fromkeys(base["second_by_band"], 0),
        reference_second_steps=base["second_steps"],
        new_controls=cfg["work"][s],
        shared=cfg["shared"][s],
        reference=cfg["historical"][s],
        protocol=cfg["protocol"],
        source_sha256=src["manifest"],
        fork=src["fork"],
        pilot=PILOT_SHA,
    )


def train(folder, src, parent, pause, previous):
    cfg = src["config"]
    if previous:
        job, start = copy_paused(folder, previous, cfg)
    else:
        start = saved(parent, "shared", cfg)
        require(
            start[0]["active_case"]["role"] == "first" and "mix" not in start[0]["memory"],
            "not inside round one",
        )
        job = dict(
            remaining=END - SHARED, events={}, checkpoints={}, restores=[], states={}, learn_seconds=0.0
        )
    t = start[0]["steps"]
    require(t == END - job["remaining"], "restart budget")
    # Use the existing 10k cadence and checkpoint names, independent of scenario dispatch.
    segment(folder, cfg, ARM, job, start, targets("cycle", t, pause), schedule=FirstOnly(cfg))
    require(not job["remaining"] or pause.exists(), "partial continuation")
    return job


def trace(cfg, rows, end, meter, first):
    s = FirstOnly(cfg)
    require(
        len(rows) % 2
        and rows[-1]["case"] == end["active_case"]
        and end["active_case"]["role"] == "background",
        "invalid open episode",
    )
    totals, outcomes = Counter(), Counter()
    done, timeouts = [], []
    add_exposure(totals, meter, "prefix", 0, cfg["prefix"])
    for i, c, t, n, outcome in episodes(rows, len(end["actions"])):
        require(
            t == s.spent
            and c == s.next_case(cfg["seed"], i)
            and 0 <= n <= MAX_EPISODE
            and not c.get("rehearsal"),
            "incorrect dispatch or action count",
        )
        if outcome:
            outcomes[outcome] += 1
            done.append(t + n - 1)
            if outcome == "Max Steps":
                timeouts.append(t + n - 1)
        if t >= first:
            index = cfg["background_start"] + totals["new_cases"]
            require(
                c == dict(scenario("train", cfg["seed"], "hard", index), role="background"),
                "natural stream skipped",
            )
            totals["new_cases"] += 1
            add_exposure(totals, meter, "E", t, n)
        elif c["role"] == "first":
            require(c["pair"] == totals["A_cases"] and t + n <= first, "A order")
            totals["A_cases"] += 1
            add_exposure(totals, meter, "A", t, n)
        elif t + n > cfg["prefix"]:
            require(t <= cfg["prefix"], "unexpected background episode during A")
            add_exposure(totals, meter, "carry", cfg["prefix"], t + n - cfg["prefix"])
        s.control["hard"] += n
    buf = end["buffer"]
    require(
        s.memory == end["memory"]
        and s.memory["mix"]["start"] == first
        and not end["probes"]
        and s.spent == end["steps"] == END
        and end["updates"] == 199900
        and end["episodes"] == len(rows[::2])
        and end["outcomes"] == dict(outcomes)
        and end["control"] == dict(s.control)
        and end["starts"] == dict(s.episodes)
        and end["warmup"] == cfg["reset_steps"] * end["episodes"],
        "training counters",
    )
    require(
        np.flatnonzero(buf["dones"].numpy()).tolist() == done
        and np.flatnonzero(buf["timeouts"].numpy()).tolist() == timeouts,
        "changed terminal flags",
    )
    roles = ("prefix", "carry", "A", "E")
    require(
        totals["A_cases"] == 192
        and totals["E_steps"] == END - first
        and sum(totals[k + "_steps"] for k in roles) == END
        and sum(totals[k + "_reads"] for k in roles) == meter.width * 100000 == int(meter.count.sum()),
        "dose",
    )
    return dict(totals)


def inspect(folder, src, task, job):
    cfg = src["config"]
    require(
        job == read(folder / "job.json")
        and job["remaining"] == 0
        and set(job["states"]) == {"pivot", "end", "rolling-0", "rolling-1"},
        "incomplete state",
    )
    for k, entry in job["states"].items():
        require(entry == read(folder / (k + "-state.json")), "different state pointer")
    end, meter, ledger = saved(folder, "end", cfg)
    require(digest(ledger) == digest(folder / "training.jsonl"), "incomplete journal")
    old, original = reference(task["reference"])
    first = original["events"]["begin1"]
    validate_policy(folder, job, cfg, first, original["checkpoints"][str(first)]["policy"])
    old_state = load_state(old, "end", original["end"])
    check_shared_transitions(old_state["buffer"], end["buffer"], first)
    Draws(cfg).load(old / "end.npz", original["draws"]).check(meter)
    shared = prior.parent(task["shared"], src)
    before, _, prefix = saved(shared, "shared", cfg)
    rows = lines(ledger)
    n = 2 * (cfg["background_start"] + cfg["first_cases"])
    require(
        rows[: 2 * before["episodes"] - 1] == lines(prefix)
        and clean_log(ledger)[:n] == clean_log(old / "training.jsonl")[:n],
        "shared experience changed",
    )
    totals = trace(cfg, rows, end, meter, first)
    mid, _, midlog = saved(folder, "pivot", cfg)
    require(
        mid["steps"] == 150000
        and lines(midlog) == rows[: 2 * mid["episodes"] - 1]
        and mid["memory"]["mix"] == end["memory"]["mix"],
        "pivot",
    )
    new = rows[2 * before["episodes"] :: 2]
    resets = end["warmup"] - before["warmup"]
    restore = sum(x["steps"] for x in job["restores"])
    require(
        resets == len(new) * cfg["reset_steps"]
        and end["updates"] - before["updates"] == task["new_controls"]
        and job["restores"][0]["at"] == SHARED
        and job["restores"][0]["steps"] == cfg["reset_steps"] + len(before["actions"])
        and all(x["argv"][x["argv"].index("--seed") + 1] == str(x["case"]["sumo"]) for x in new),
        "simulation budget",
    )
    pool = read(RUNS / cfg["source"] / "run.json")["config"]["resolved"]["pool"]["reset_steps"]
    return (
        dict(
            seed=cfg["seed"],
            controls=END - SHARED,
            updates=END - SHARED,
            first_end=first,
            second_steps=0,
            resets=resets,
            restore=restore,
            simulation=END - SHARED + resets + restore,
            standalone=END + end["warmup"] + pool,
            pool=pool,
            seconds=round(job["learn_seconds"], 3),
            **totals
        ),
        new,
    )


def trial(d, q, src, task):
    previous = None
    if q["active_run"]:
        old = RUNS / q["active_run"]
        paused = read(old / "run.json")
        require(
            paused["status"] == "paused"
            and digest(old / "run.json") == q["paused_sha"]
            and paused["git"]["commit_sha"] == q["commit_sha"]
            and paused["config"]["resolved"] == task,
            "invalid restart",
        )
        previous = old / ARM
    seed = task["seed"]
    parent = prior.parent(task["shared"], src)
    with experiment(
        TRIAL,
        task,
        [scenario("train", seed, "hard", 0)],
        deviations=["Complete the shared round of A then use only the uninterrupted natural stream."],
    ) as (folder, m):
        check_environment(folder, m, src)
        require(m["git"]["commit_sha"] == q["commit_sha"], "training checkout")
        q["active_run"] = folder.name
        write_json(d / "queue.json", q)
        m.update(queue=d.name, resumed_from=previous.parent.name if previous else None)
        m["seeds"].update(train=seed, curriculum=task["curriculum_seed"], matching=48401)
        m["command"].update(simulation_argv=[], training_argv_ledgers=[ARM + "/training.jsonl"])
        write_json(folder / "run.json", m)
        job = m["job"] = prior.process.isolated(train, folder / ARM, src, parent, d / "PAUSE", previous)
        write_json(folder / "run.json", m)
        if job["remaining"]:
            m["status"] = "paused"
            return None
        result, records = inspect(folder / ARM, src, task, job)
        write_json(folder / "scenarios.json", [r["case"] for r in records])
        m["config"]["split_manifest_sha256"] = digest(folder / "scenarios.json")
        m["command"]["simulation_argv"] = [r["argv"] for r in job["restores"] + records]
        write_json(folder / "summary.json", result)
    return dict(run=folder.name, sha256=digest(folder / "run.json"))


def evidence(q, cfg, bank, s, deep):
    item = q["verified"][s]
    d = RUNS / item["run"]
    m = prior.design.checked(d, item["sha256"])
    src = bank[s]
    task = settings(cfg, src, s)
    require(
        m["purpose"] == TRIAL
        and m["git"]["commit_sha"] == q["commit_sha"]
        and m["config"]["resolved"] == task
        and m["job"] == read(d / ARM / "job.json"),
        "trial identity",
    )
    check_environment(d, m, src)
    result = read(d / "summary.json")
    if deep:
        report, records = inspect(d / ARM, src, task, m["job"])
        require(
            report == result
            and read(d / "scenarios.json") == [r["case"] for r in records]
            and m["command"]["simulation_argv"] == [r["argv"] for r in m["job"]["restores"] + records],
            "trial integrity",
        )
    return result


def totals(q, cfg, bank, deep=False):
    require(list(q["verified"]) == list(allocation()), "missing training seed")
    rows = [evidence(q, cfg, bank, s, deep) for s in q["verified"]]
    require(sum(x["controls"] for x in rows) == CAP, "formal training budget")
    return dict(controls=CAP, simulation=sum(x["simulation"] for x in rows), rows=rows)


def verify(d, deep=True):
    bank, cfg = prepare()
    m = read(d / "run.json")
    q = read(d / "queue.json")
    require(
        audit(d) == 8
        and m["purpose"] == QUEUE
        and m["config"]["resolved"] == cfg
        and digest(d / "queue.json") == m["config"]["queue_sha256"]
        and q["status"] == "completed"
        and q["commit_sha"] == m["git"]["commit_sha"]
        and read(d / "scenarios.json") == cases(),
        "training queue",
    )
    result = totals(q, cfg, bank, deep)
    require(
        read(d / "summary.json") == result
        and (d / "resources.csv").read_text(encoding="utf8") == csv_text(result["rows"]),
        "resource mismatch",
    )
    return q


def run(previous=None):
    require(torch.cuda.is_available(), "GPU required")
    bank, cfg = prepare(full=True)
    existing = sorted(RUNS.glob("*-" + QUEUE))
    require(
        (not previous and not existing)
        or (previous and existing and previous.resolve() == existing[-1].resolve()),
        "inspect existing queue",
    )
    remaining = 8 if previous is None else 8 - len(read(previous / "queue.json")["verified"])
    require(shutil.disk_usage(RUNS).free > (2 + remaining) * 1024**3, "insufficient storage")
    with experiment(
        QUEUE, cfg, cases(), deviations=["Reuse eight full 130k states. No secondary practice or probes."]
    ) as (d, m):
        q = dict(
            commit_sha=m["git"]["commit_sha"],
            verified={},
            active=None,
            active_run=None,
            status="running",
            previous=None,
        )
        if previous:
            old = read(previous / "queue.json")
            manifest = read(previous / "run.json")
            require(
                manifest["purpose"] == QUEUE
                and old["status"] == manifest["status"] == "paused"
                and manifest["git"]["commit_sha"] == old["commit_sha"] == q["commit_sha"]
                and manifest["config"]["resolved"] == cfg
                and digest(previous / "queue.json") == manifest["config"]["queue_sha256"]
                and list(old["verified"]) == list(cfg["work"])[: len(old["verified"])],
                "invalid pause",
            )
            q.update(old, previous=previous.name, status="running")
        m["seeds"].update(training=list(DEV.seeds), matching=48401)
        m["command"]["simulation_argv"] = []
        write_json(d / "run.json", m)
        write_json(d / "queue.json", q)
        try:
            for s in cfg["work"]:
                if s in q["verified"]:
                    evidence(q, cfg, bank, s, True)
                    continue
                if (d / "PAUSE").exists():
                    m["status"] = q["status"] = "paused"
                    return
                prior.process.check_source(q["commit_sha"])
                check_environment(d, m, bank[s])
                require(q["active"] in (None, s), "wrong active trial")
                q["active"] = s
                print("Starting", s, flush=True)
                rec = trial(d, q, bank[s], settings(cfg, bank[s], s))
                if not rec:
                    q["paused_sha"] = digest(RUNS / q["active_run"] / "run.json")
                    m["status"] = q["status"] = "paused"
                    return
                q["verified"][s] = rec
                q.update(active=None, active_run=None)
                write_json(d / "queue.json", q)
                print("Verified", s, flush=True)
            result = totals(q, cfg, bank)
            write_json(d / "summary.json", result)
            (d / "resources.csv").write_text(csv_text(result["rows"]), encoding="utf8", newline="")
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
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--start", action="store_true")
    g.add_argument("--resume", type=Path)
    g.add_argument("--preflight", action="store_true")
    g.add_argument("--verify", type=Path)
    p.add_argument("--evaluate-after", action="store_true")
    args = p.parse_args()
    if args.verify:
        print("Verified", len(verify(args.verify)["verified"]))
    elif args.preflight:
        print(prepare(full=True)[1]["work"])
    else:
        cpu = RUNS.parent / ".venv/Scripts/python.exe"
        if args.evaluate_after:
            require(cpu.is_file(), "missing CPU runtime")
        d = run(args.resume)
        if d and args.evaluate_after:
            prior.process.check_source(read(d / "run.json")["git"]["commit_sha"])
            subprocess.run(
                [str(cpu), "-u", "-m", "curriculum.stage5ar6_analysis", str(d), "--evaluate"], check=True
            )
