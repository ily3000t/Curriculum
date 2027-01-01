"""5A-R.6. Run a single no-rehearsal continuation per development seed."""

from collections import Counter

import numpy as np

from . import stage5ar5 as prior, stage5ar6_gate as gate
from .audit import lines, read, require
from .cycle_audit import episodes
from .development import DEVELOPMENT as DEV
from .matched_audit import check_shared_transitions, load_state
from .mixed_training import SHARED, END, targets, copy_paused, reference
from .continuation import Continuation
from .records import digest, scenario
from .stage4k2 import Draws
from .stage5a1 import MAX_EPISODE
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


runner = Continuation(
    ARM,
    QUEUE,
    TRIAL,
    CAP,
    prepare,
    allocation,
    settings,
    prior.parent,
    train,
    inspect,
    "Complete the shared round of A then use only the uninterrupted natural stream.",
    "Reuse eight full 130k states. No secondary practice or probes.",
    "curriculum.stage5ar6_analysis",
)
verify = runner.verify
run = runner.run


if __name__ == "__main__":
    runner.cli()
