"""5A-R.3. Change the within-band partner order, leaving the first round and SAC RNG untouched."""

import argparse
from pathlib import Path

import numpy as np

from .audit import lines, read, require
from .mixed_schedule import MixedSchedule
from .records import ROOT, digest
from .stage5a7 import BANDS, Draws, journal, k1, offline, panel, plan, pools, queue
from .stage5ar1 import checked, dev, offline_report, runs

SHUFFLE = 55103
ARMS = ("fresh", "mixed")
PLAN = ROOT / "docs/stage-5ar.md"
R1 = runs / "20261231T154446.257723Z-stage5ar1-evaluation"
R2 = runs / "20261231T154609.086485Z-stage5ar2-exposure"
INPUTS = {
    R1.name: "3363d3368459c0c45c26b8d7209fc96fcc9df4c6695fb819b030cfc51da5cbd5",
    R2.name: "6f70b25c1d1f4e15321aeef08da2bbcdf52a72f34ae57d297fc8315164df4aa6",
}


def independent(queues, seed):
    result = {}
    for j, b in enumerate(BANDS):
        src = queues[b]
        require(src and len(set(src)) == len(src), "invalid partner IDs")
        result[b] = tuple(np.random.default_rng([SHUFFLE, seed, j]).permutation(src).tolist())
        require(sorted(result[b]) == sorted(src), "changed band")
    require(len(set().union(*result.values())) == sum(map(len, result.values())), "overlapping bands")
    return result


def schedule(cfg, arm, reorder=True):
    require(arm in ARMS, "unregistered arm")
    s = MixedSchedule("cycle", cfg, history_steps=0 if arm == "fresh" else cfg["second_steps"] // 2)
    if reorder:
        s.queues = independent(s.queues, cfg["seed"])
    return s


def compare_visits(a, b, minimum):
    result = {}
    for band in BANDS:
        n = min(len(a[band]), len(b[band]))
        require(n >= minimum and a[band][:n] == b[band][:n], "insufficient common partners")
        result[band] = n
    return result


def inputs():
    for name, sha in INPUTS.items():
        checked(runs / name, sha)
    checked(pools.REG, pools.REG_SHA)
    return (
        k1.registered(pools.REG),
        queue(offline.QUEUE, offline.QUEUE_SHA),
        queue(panel.QUEUE, panel.QUEUE_SHA),
    )


def project(cfg, arm, entry):
    """Carry durations by dispatch rank. No outcome is reassigned to another vehicle."""
    s = cfg["seed"]
    d = runs / entry["run"]
    m = checked(d, entry["sha256"])
    job = m["job"]
    fresh = arm == "fresh"
    folder = d / ("fresh_cycle" if fresh else "cycle")
    end = job if fresh else job["states"]["end"]
    ptr = end["end" if fresh else "pointer"]
    log = folder / "training.jsonl"
    require(
        digest(log) == ptr["ledger"] and all(m["config"]["resolved"][k] == x for k, x in cfg.items()),
        "source mismatch",
    )
    meter = Draws(cfg).load(folder / "end.npz", end["draws"])
    actual, altered = schedule(cfg, arm, False), schedule(cfg, arm)
    visits = {b: [] for b in BANDS}
    reads = {"H": 0, "B": 0}
    q = [0] * 4
    pivot = early_steps = 0
    first = None
    for i, c, t, n, outcome in journal(lines(log), ptr):
        require(actual.next_case(s, i) == c and actual.spent == altered.spent == t, "historical trace")
        new = altered.next_case(s, i)
        if c["role"] == "second":
            p = new["pair"]
            partner = cfg["pairs"][p]
            band = partner["band"]
            require(
                cfg["pairs"][c["pair"]]["band"] == band
                and new
                == dict(
                    partner["b"],
                    delay=partner["a"]["delay"],
                    role="second",
                    pair=p,
                    rehearsal=1,
                    rehearsal_limit=c["rehearsal_limit"],
                ),
                "detached partner or budget",
            )
            visits[band].append(p)
            q[p // 48] += 1
            early_steps += n * int(p < 96)
        else:
            require(c == new, "changed first, history or background")
        if c.get("rehearsal"):
            if first is None:
                first = t
            reads["B" if c["role"] == "second" else "H"] += int(meter.count[:, t : t + n].sum())
            pivot += max(0, min(t + n, cfg["pivot"]) - t)
            for obj, case in ((actual, c), (altered, new)):
                obj.charge_rehearsal(case, n)
                obj.finish_rehearsal(case, outcome)
        for obj in (actual, altered):
            obj.control["hard"] += n
    require(
        130000 < first < 150000
        and actual.spent == altered.spent == 200000
        and actual.memory == altered.memory
        and altered.memory["used"] == altered.limits
        and altered.memory["mix"]["history_used"] == altered.h_limit
        and all(visits[b] == list(altered.queues[b][: len(visits[b])]) for b in BANDS),
        "projection drift",
    )
    row = dict(
        seed=s,
        arm=arm,
        first_end=first,
        at_pivot=pivot,
        H=reads["H"],
        B=reads["B"],
        H_steps=altered.h_limit,
        B_steps=altered.p_limit,
        early_steps=early_steps,
        visits=sum(q),
        early=q[0] + q[1],
        **{f"q{i+1}": v for i, v in enumerate(q)},
        **altered.limits,
    )
    return row, visits


def compute():
    bank, past, current = inputs()
    rows = []
    for s in dev.seeds:
        cfg = bank[str(s)]["config"]
        a, full = project(cfg, "fresh", past[f"{s}-fresh"])
        b, half = project(cfg, "mixed", current[f"{s}-cycle"])
        common = compare_visits(full, half, 8)
        require(a["first_end"] == b["first_end"], "different fork")
        for r in (a, b):
            r.update({"shared_" + k: v for k, v in common.items()})
            rows.append(r)
    stats = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        v = {
            k: sum(r[k] for r in group)
            for k in ("early", "visits", "q1", "q2", "q3", "q4", "early_steps", "B_steps")
        }
        require(
            len(group) == 8
            and 0.35 <= v["early"] / v["visits"] <= 0.65
            and min(v["q" + str(i)] for i in range(1, 5)) > 0,
            "order coverage",
        )
        stats[arm] = v
    return {"projection": rows}, dict(training_controls=0, simulation_steps=0, stats=stats, rows=rows)


def settings():
    return dict(
        seed=SHUFFLE,
        device="cpu",
        inputs=INPUTS,
        protocol=digest(PLAN),
        registration=pools.REG_SHA,
        history=[offline.QUEUE_SHA, panel.QUEUE_SHA],
        training_seeds=list(dev.seeds),
    )


def verify_run(path=None):
    return offline_report("stage5ar3-order", settings(), compute, path, cases=plan.cases())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    print(verify_run(parser.parse_args().verify)["stats"])
