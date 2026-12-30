"""5A.3: exercise the actual schedule on completed 4K episode lengths, without training."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import stage5a1 as plan, stage5a2 as pools
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .mixed_schedule import MixedSchedule
from .provenance import audit
from .records import digest
from .stage4h4a import BANDS
from .step_budget import LIMIT

QUEUE = pools.RUNS/"20261229T123551.706246Z-stage4k5-training"
QUEUE_SHA = "363313988251d729b4239c041013dcc42b12b88db0e4347c21ff3e64599479b1"
PURPOSE = "stage5a3-schedules"


def identity(case):
    """A replayed case has a new remaining budget but must retain its original traffic and delay."""
    return tuple(sorted((k, v) for k, v in case.items() if k != "rehearsal_limit"))


def references(cfg, queue, expected):
    seed = cfg["seed"]
    streams, jobs = {}, {}
    for arm in ("natural", "fresh", "replay"):
        rec = queue["verified"][f"{seed}-{arm}"]
        d = pools.RUNS/rec["run"]
        meta = read(d/"run.json")
        job = jobs[arm] = meta["job"]
        label = arm+"_cycle"
        ledger = d/label/"training.jsonl"
        require(audit(d) > 0 and digest(d/"run.json") == rec["sha256"]
                and meta["config"]["resolved"]["seed"] == seed and meta["config"]["resolved"]["arm"] == arm
                and digest(ledger) == job["end"]["ledger"], "Changed training reference")
        rows = lines(ledger)
        streams[arm] = [(a["case"], b["steps"], b["outcome"]) for a, b in
                        zip(rows[:-1:2], rows[1::2], strict=True)]
        if arm == "fresh":
            file = d/label/"end.npz"
            require(digest(file) == job["draws"], "Changed replay meter")
            with np.load(file, allow_pickle=False) as data:
                counts = data["count"].sum(axis=0)
            require(len(counts) == DEV.grid[-1] and counts.sum() == 512*DEV.fork, "Incorrect meter")
            cumulative = np.r_[0, np.cumsum(counts)]
    n = cfg["background_start"]+cfg["first_cases"]
    prefix = streams["fresh"][:n]
    require(prefix == streams["replay"][:n] and sum(t for _, t, _ in prefix) == expected
            and jobs["fresh"]["events"]["begin1"] == jobs["replay"]["events"]["begin1"] == expected
            and jobs["fresh"]["checkpoints"][str(expected)]["policy"]
            == jobs["replay"]["checkpoints"][str(expected)]["policy"], "Changed first round")
    supply = {}
    # Natural has the longest unbroken sequence of new background indices.
    selected = streams["natural"][cfg["background_start"]:]
    selected += [e for e in streams["fresh"][n:] if e[0]["role"] == "second"]
    for case, length, outcome in selected:
        require(identity(case) not in supply, "Repeated source case")
        supply[identity(case)] = length, outcome
    return prefix, supply, cumulative


def restored(schedule):
    """Check only the scheduler's serialized state. Full learner recovery belongs to 5A.4."""
    clone = MixedSchedule(schedule.mode, schedule.cfg)
    clone.memory = json.loads(json.dumps(schedule.memory))
    clone.control, clone.episodes = schedule.control.copy(), schedule.episodes.copy()
    return clone


def replay(cfg, mode, prefix, supply, cumulative, *, restart=False):
    s = MixedSchedule(mode, cfg)
    seed = cfg["seed"]
    for i, (case, n, _) in enumerate(prefix):
        require(case == s.next_case(seed, i), "Changed common prefix")
        s.control["hard"] += n
    start, pivot = s.spent, cfg["pivot"]
    counts, draws, stops, resets = Counter(), Counter(), Counter(), Counter()
    visits = {k: [] for k in BANDS}
    pivot_counts, checkpoints = Counter(), set()
    events = []
    while s.spent < cfg["steps"]:
        t = s.spent
        case = s.next_case(seed, s.episodes["hard"])
        source = {"natural": "H", "second": "B", "background": "E"}[case["role"]]
        key = identity(case)
        require(key in supply, "Missing identical train case")
        raw, outcome = supply[key]
        require(outcome != LIMIT and 0 < raw <= plan.MAX_EPISODE, "Censored historical duration")
        n = min(raw, case.get("rehearsal_limit", raw), cfg["steps"]-t)
        require(source == "E" or n == min(raw, case["rehearsal_limit"]), "Truncated by horizon")
        if source == "B":
            idx = case["pair"]
            visits[cfg["pairs"][idx]["band"]].append(idx)
        if n < raw and source != "E":
            stops[source] += 1
            outcome = LIMIT
        counts[source] += n
        resets[source] += 1
        pivot_counts[source] += max(0, min(t+n, pivot)-t)
        draws[source] += int(cumulative[t+n]-cumulative[t])
        events.append((t, n, source, case["sumo"], case["delay"], case.get("rehearsal_limit")))
        if restart and source not in checkpoints and n > 1:
            part = n//2
            if source != "E":
                s.charge_rehearsal(case, part)
            s.control["hard"] += part
            s = restored(s)
            checkpoints.add(source)
            n -= part
        if source != "E":
            s.charge_rehearsal(case, n)
            s.finish_rehearsal(case, outcome)
        s.control["hard"] += n
    if restart:
        require(checkpoints == {"E", "H", "B"}, "Missing scheduler restore exercise")
    state = s.memory
    require(counts == dict(H=s.h_limit, B=s.p_limit, E=cfg["steps"]-start-s.total)
            and s.spent == cfg["steps"] and state["active"] is None and state["used"] == s.limits
            and state["mix"]["history_used"] == s.h_limit and state["mix"]["history_count"] == resets["H"]
            and state["background"] == cfg["background_start"]+resets["E"]
            and sum(pivot_counts.values()) == pivot-start and stops["H"] <= 1 and stops["B"] <= 3
            and all(visits[k] == list(s.queues[k][:len(visits[k])]) for k in BANDS),
            "Unbalanced resources or changed queue")
    middle = pivot_counts["H"]+pivot_counts["B"]
    target = (s.total*(pivot-start)/(cfg["steps"]-start) if mode == "continuous" else s.total//2)
    require(abs(middle-target) <= plan.MAX_EPISODE, "Midpoint dose outside tolerance")
    result = dict(seed=seed, mode=mode, first_end=start, E=counts["E"], H=counts["H"], B=counts["B"],
                  **state["used"], H150=pivot_counts["H"], B150=pivot_counts["B"], special150=middle,
                  target150=round(target, 3), H_cases=resets["H"], B_cases=resets["B"], E_cases=resets["E"],
                  cuts=sum(stops.values()), first_special=next(t for t, _, a, *_ in events if a != "E"),
                  last_special=max(t+n for t, n, a, *_ in events if a != "E"),
                  H_read_proxy=draws["H"], B_read_proxy=draws["B"],
                  reads_per_slot_proxy=round((draws["H"]+draws["B"])/s.total, 5),
                  trace=hashlib.sha256(json.dumps(events).encode()).hexdigest())
    return result, visits, events


def compute(configs, targets, queue):
    rows, common = [], {}
    for seed in DEV.seeds:
        cfg = configs[seed]
        data = references(cfg, queue, targets[seed])
        branches = []
        for mode in plan.MODES:
            result = replay(cfg, mode, *data)
            require(result == replay(cfg, mode, *data, restart=True), "Restart drift")
            rows.append(result[0])
            branches.append(result)
        same = {b: min(len(x[1][b]) for x in branches) for b in BANDS}
        require(min(same.values()) >= cfg["min_common"] == 8 and len({x[0]["trace"] for x in branches}) == 3,
                "Insufficient common pairs or identical schedules")
        # With durations frozen, only the interleaving should differ, including partial episodes.
        for sources in ("E", "HB"):
            orders = {tuple(e[1:] for e in events if e[2] in sources) for _, _, events in branches}
            require(len(orders) == 1, "Changed source order, identity or duration across modes")
        for row, _, _ in branches:
            row.update({f"common_{k}": v for k, v in same.items()})
        common[str(seed)] = same
    return dict(rows=rows, common=common, actual_training=0, scheduler_restarts=3*len(rows))


def run(protocol, pools_run, verify=None):
    pools.execute(protocol, pools_run)
    _, configs = pools.prepare(protocol)
    targets = {r["seed"]: r["start"] for r in plan.verified(protocol)["rows"]}
    queue = read(QUEUE/"queue.json")
    require(audit(QUEUE) == len(DEV.seeds) and digest(QUEUE/"run.json") == QUEUE_SHA and
            digest(QUEUE/"queue.json") == read(QUEUE/"run.json")["config"]["queue_sha256"]
            and queue["status"] == "completed", "Changed 4K queue")
    cfg = dict(plan.protocol(), registration=digest(protocol/"run.json"), pools=digest(pools_run/"run.json"),
               training_queue=QUEUE_SHA, E_and_H="natural_cycle", B_and_slot_counts="fresh_cycle",
               measurement="offline fixed-duration proxy only")
    if verify:
        result = plan.validate(verify, PURPOSE, cfg, plan.cases(), compute(configs, targets, queue))
    else:
        result = plan.offline(PURPOSE, cfg, lambda: compute(configs, targets, queue))
    print("Verified schedules", len(result["rows"]), "training controls", result["actual_training"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", type=Path)
    parser.add_argument("pools", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.protocol, args.pools, args.verify)
