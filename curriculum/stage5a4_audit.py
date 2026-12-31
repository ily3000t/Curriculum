"""Verify the 5A.4 pilot from saved states, episode journals and measured sample indices."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import stage5a4 as pilot
from .stage5a2 import RUNS
from .audit import lines, read, require
from .cycle_audit import episodes
from .matched_audit import check_shared_transitions, load_state
from .mixed_schedule import MixedSchedule, needs_practice
from .model import checkpoint_info
from .provenance import audit
from .records import digest, scenario
from .stage4h4a import BANDS
from .stage4h6c import check_environment
from .stage4k2 import reconstruct
from .stage5a1 import MAX_EPISODE, MODES, csv_text
from .step_budget import LIMIT
from .verify_resume import compare_state


def clean_log(file):
    return [{k: v for k, v in row.items() if k != "argv"} for row in lines(file)]


def add_exposure(totals, meter, source, t, n):
    """Indices are zero-based, write and sampling times one-based. Same-step reads have age 0."""
    count = meter.count[:, t:t+n]
    when = meter.when[:, t:t+n]
    totals[source+"_steps"] += n
    totals[source+"_reads"] += int(count.sum())
    totals[source+"_age_sum"] += int((when-count*np.arange(t+1, t+n+1)).sum())


def trace(cfg, mode, rows, end, meter, forecast, *, boundaries=range(6000, 8251, 250), schedule=None):
    s = MixedSchedule(mode, cfg) if schedule is None else schedule
    require(s.mode == mode and s.cfg == cfg, "Incompatible audit schedule")
    start, pivot, total = forecast["first_end"], cfg["pivot"], cfg["steps"]
    require(len(rows) % 2 and rows[-1]["case"] == end["active_case"]
            and end["active_case"]["role"] == "background", "Incomplete schedule")
    totals, outcomes, middle, counts = Counter(), Counter(), Counter(), Counter()
    done, timeout, practice = [], [], []
    visits = {b: [] for b in BANDS}
    add_exposure(totals, meter, "prefix", 0, cfg["prefix"])
    for i, case, t, n, outcome in episodes(rows, len(end["actions"])):
        require(case == s.next_case(cfg["seed"], i) and t == s.spent and 0 <= n <= MAX_EPISODE,
                "Changed source, order, delay or episode length")
        if outcome:
            outcomes[outcome] += 1
            done.append(t+n-1)
            if outcome in (LIMIT, "Max Steps"):
                timeout.append(t+n-1)
        role = case["role"]
        if t+n > cfg["prefix"]:
            if t < cfg["prefix"]:
                add_exposure(totals, meter, "carry", cfg["prefix"], t+n-cfg["prefix"])
            else:
                label = dict(first="first", background="E", natural="H", second="B")[role]
                counts[label] += int(n > 0)
                add_exposure(totals, meter, label, t, n)
                if label == "B":
                    band = s.pairs[case["pair"]]["band"]
                    visits[band].append(case["pair"])
                    add_exposure(totals, meter, band, t, n)
        if case.get("rehearsal"):
            require(outcome and n <= case["rehearsal_limit"], "Unfinished or overlong rehearsal")
            # Count only decisions that would have chosen E without the conservative bound.
            if not needs_practice(mode, t, start, pivot, total, totals["prior"], s.total, bound=0):
                totals["guard_controls"] += n
                totals["guard_cases"] += 1
            totals["prior"] += n
            middle[role] += max(0, min(t+n, pivot)-t)
            practice.append((t, t+n))
            s.charge_rehearsal(case, n)
            s.finish_rehearsal(case, outcome)
        s.control["hard"] += n

    buf = end["buffer"]
    require(end["steps"] == s.spent == total and end["updates"] == total-cfg["sac"]["learning_starts"]
            and end["control"] == dict(s.control) and end["memory"] == s.memory and not end["probes"]
            and end["starts"] == dict(s.episodes) and end["episodes"] == (len(rows)+1)//2
            and end["warmup"] == cfg["reset_steps"]*end["episodes"] and end["outcomes"] == dict(outcomes)
            and all(len(v) == total for v in buf.values()), "Training counters disagree")
    require(np.flatnonzero(buf["dones"].numpy()).tolist() == done
            and np.flatnonzero(buf["timeouts"].numpy()).tolist() == timeout, "Incorrect bootstrap flags")
    require(s.memory["mix"]["start"] == start and s.memory["used"] == s.limits
            and s.memory["active"] is None and outcomes[LIMIT] <= 4 and counts["first"] == cfg["first_cases"]
            and totals["E_steps"] == total-start-s.total and totals["H_steps"] == s.h_limit
            and totals["B_steps"] == s.p_limit and totals["prior"] == s.total
            and all(totals[b+"_steps"] == s.limits[b] > 0 and visits[b] == list(s.queues[b][:len(visits[b])])
                    for b in BANDS), "Wrong budget, queue or coverage")
    target = (s.total*(pivot-start)/(total-start) if mode == "continuous" else s.total//2)
    require(abs(sum(middle.values())-target) <= MAX_EPISODE, "Unexpected midpoint")
    labels = ("prefix", "carry", "first", "E", "H", "B")
    require(sum(totals[k+"_steps"] for k in labels) == total
            and sum(totals[k+"_reads"] for k in labels) == int(meter.count.sum())
            == meter.width*(total-cfg["prefix"]), "Missing replay slots or draws")
    actual, estimated = totals["H_reads"]+totals["B_reads"], forecast["H"]+forecast["B"]
    result = dict(mode=mode, first_end=start, first_special=practice[0][0], last_special=practice[-1][1],
                  pivot_H=middle["natural"], pivot_B=middle["second"], pivot_estimate=forecast["at_pivot"],
                  H_estimate=forecast["H"], B_estimate=forecast["B"], reads=actual, estimate=estimated,
                  reads_per_slot=round(actual/s.total, 5), error_pct=round(100*(actual-estimated)/estimated, 4),
                  guard_cases=totals["guard_cases"], guard_controls=totals["guard_controls"], cuts=outcomes[LIMIT])
    require(boundaries[0] <= start and boundaries[-1] <= total, "Invalid reporting range")
    for lower, upper in zip(boundaries, boundaries[1:]):
        require(lower < upper, "Unordered reporting boundaries")
        result[f"special_{lower}_{upper}"] = sum(max(0, min(b, upper)-max(a, lower)) for a, b in practice)
    if boundaries[-1] < total:
        result[f"special_after_{boundaries[-1]}"] = sum(max(0, b-max(a, boundaries[-1])) for a, b in practice)
    for k in (*labels, *BANDS):
        if k in ("E", "H", "B"):
            result[k+"_cases"] = counts[k]
        if k in BANDS:
            result[k+"_pairs"] = len(visits[k])
        for suffix in ("_steps", "_reads", "_age_sum"):
            result[k+suffix] = totals[k+suffix]
    return result, visits


def inspect(folder, name, job, cfg, fork, previous, first_policy):
    resume = name == "resumed"
    mode = pilot.REPEAT if resume else name
    pivot, last = cfg["pivot"], cfg["steps"]
    expected = {"end": last} if resume else {"shared": pilot.SHARED, "pivot": pivot, "end": last}
    require(job == read(folder/"job.json") and not job["remaining"] and set(job["states"]) == set(expected),
            "Wrong job or snapshots")
    snapshots = {}
    for key, t in expected.items():
        entry = job["states"][key]
        require(entry == read(folder/(key+"-state.json")) and entry["pointer"] == read(folder/(key+".json"))
                and entry["pointer"]["steps"] == t, "Changed snapshot")
        state, meter, ledger = pilot.saved(folder, key, cfg)
        reconstruct(cfg, fork, state).check(meter)
        stream = clean_log(ledger)
        require(stream == clean_log(folder/"training.jsonl")[:len(stream)]
                and state["active_case"] == stream[-1]["case"],
                "Snapshot without corresponding journal")
        snapshots[key] = (state, meter, stream)
    end, meter, _ = snapshots["end"]
    rows = lines(folder/"training.jsonl")
    owner = RUNS/cfg["source"]/"hard"
    require(digest(folder/"training.jsonl") == job["states"]["end"]["pointer"]["ledger"]
            and rows[:2*cfg["background_start"]-1] == lines(owner/"fork.jsonl")
            and all(r["argv"][r["argv"].index("--seed")+1] == str(r["case"]["sumo"]) for r in rows[::2]),
            "Wrong simulation or training ledger")
    forecast = cfg["predictions"][mode]
    first = forecast["first_end"]
    report, visits = trace(cfg, mode, rows, end, meter, forecast)
    check_shared_transitions(previous["buffer"], end["buffer"], first)
    checks = job["checkpoints"]
    times = [cfg["late"], last]
    if not resume:
        times += [first, pivot]
        mid = snapshots["pivot"][0]["memory"]
        require(mid["mix"]["history_used"] == report["pivot_H"] and sum(mid["used"].values()) == report["pivot_B"],
                "Pivot doses differ from checkpoint")
        require(job["events"] == dict(first_end=first) and checks[str(first)]["policy"] == first_policy
                and checks[str(pivot)]["policy"] == job["states"]["pivot"]["pointer"]["policy"],
                "Wrong first or pivot policy")
    require(set(checks) == set(map(str, times))
            and checks[str(last)]["policy"] == job["states"]["end"]["pointer"]["policy"], "Wrong policies")
    for t in times:
        file = folder/f"budget-{t}.zip"
        header = checkpoint_info(file)
        require(header["num_timesteps"] == t and header["seed"] == cfg["seed"]
                and digest(file) == checks[str(t)]["sha256"], "Changed policy")
    return report, visits, snapshots


def equal(left, right):
    compare_state(left[0], right[0])
    left[1].check(right[1])
    compare_state(left[2], right[2])


def costs(cfg, job, name, fork, states):
    origins = [fork]
    if name == "resumed":
        origins = [states[pilot.REPEAT]["pivot"][0]]
    elif name != "cycle":
        origins.append(states["cycle"]["shared"][0])
    end = states[name]["end"][0]
    restores = job["restores"]
    require(len(restores) == len(origins) and all(
        r["at"] == s["steps"] and r["steps"] == cfg["reset_steps"]+len(s["actions"])
        and r["argv"][r["argv"].index("--seed")+1] == str(s["active_case"]["sumo"])
        for r, s in zip(restores, origins)), "Wrong restore ledger")
    controls = end["steps"]-origins[0]["steps"]
    resets = end["warmup"]-origins[0]["warmup"]
    restore = sum(r["steps"] for r in restores)
    require(controls == cfg["controls"][name] == end["updates"]-origins[0]["updates"]
            and resets == (end["episodes"]-origins[0]["episodes"])*cfg["reset_steps"],
            "Unexpected additional work")
    return dict(job=name, controls=controls, resets=resets, restore=restore, simulation=controls+resets+restore,
                learn_seconds=round(job["learn_seconds"], 3), policy=job["states"]["end"]["pointer"]["policy"])


def verify(schedules, directory):
    src, cfg = pilot.inputs(schedules)
    m = read(directory/"run.json")
    check_environment(directory, m, src)
    require(audit(directory) == 1 and m["purpose"] == pilot.PURPOSE and m["config"]["resolved"] == cfg
            and read(directory/"scenarios.json") == [scenario("train", cfg["seed"], "hard", 0)]
            and m["seeds"]["train"] == cfg["seed"] and m["seeds"]["curriculum"] == cfg["curriculum_seed"]
            and m["seeds"]["ordering"] == cfg["order_seed"]
            and list(m["jobs"]) == list(cfg["controls"])
            and m["command"]["training_argv_ledgers"] == [name+"/training.jsonl" for name in m["jobs"]],
            "Wrong pilot or budget")
    old = read(pilot.REFERENCE/"run.json")["jobs"]["fresh"]
    previous = load_state(pilot.REFERENCE/"fresh", "end", old["end"])
    first = cfg["predictions"]["cycle"]["first_end"]
    fork = load_state(RUNS/cfg["source"]/"hard", "fork", src["fork"])
    reports, visited, states = {}, {}, {}
    for name, job in m["jobs"].items():
        reports[name], visited[name], states[name] = inspect(
            directory/name, name, job, cfg, fork, previous, old["checkpoints"][str(first)]["policy"])
    for mode in MODES[1:]:
        equal(states["cycle"]["shared"], states[mode]["shared"])
    equal(states[pilot.REPEAT]["end"], states["resumed"]["end"])
    require(reports[pilot.REPEAT] == reports["resumed"] and all(
        m["jobs"][pilot.REPEAT]["checkpoints"][t]["policy"] == item["policy"]
        for t, item in m["jobs"]["resumed"]["checkpoints"].items()), "Different results after restart")
    for band in BANDS:
        n = min(len(visited[a][band]) for a in MODES)
        require(n >= cfg["min_common"] and len({tuple(visited[a][band][:n]) for a in MODES}) == 1,
                "Not enough identical pairs")
        for a in MODES:
            reports[a]["common_"+band] = n
    work = [costs(cfg, job, name, fork, states) for name, job in m["jobs"].items()]
    actual = sum(row["controls"] for row in work)
    require(actual == pilot.CAP and read(directory/"summary.json") == dict(
        controls=cfg["controls"], total=actual, policies={row["job"]: row["policy"] for row in work}),
        "Pilot summary mismatch")
    return csv_text([reports[a] for a in MODES]), csv_text(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedules", type=Path)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--check", type=Path, help="Compare both CSVs to published files in this directory")
    args = parser.parse_args()
    for name, data in zip(("stage-5a4.csv", "stage-5a4-costs.csv"), verify(args.schedules, args.pilot)):
        if args.check:
            require((args.check/name).read_text(encoding="utf8") == data, "Changed "+name)
            print("Verified", name)
        else:
            print(data, end="")
