"""Reconcile the episode journal, SAC transitions and physical simulation work for 4H.4C."""

from collections import Counter

import numpy as np

from .audit import lines, read, require
from .darom import TERMINALS
from .matched_audit import check_shared_transitions, load_state
from .matched_traffic import ARMS
from .model import checkpoint_info
from .records import digest
from .stage4h4a import BANDS
from .step_budget import LIMIT
from .stratified_traffic import StratifiedSchedule
from .verify_resume import compare_state


def trace(cfg, arm, rows, end):
    s = StratifiedSchedule(arm, cfg)
    require(len(rows) % 2 == 1 and rows[-1]["case"] == end["active_case"]
            and end["active_case"]["role"] == "background", "Incomplete intervention")
    actions = dict(background=0, first=0, second=0)
    starts, outcomes, seen = Counter(), Counter(), set()
    first, second, events = Counter(), Counter(), []
    done, timeout, boundaries = [], [], {}
    for i, row in enumerate(rows[::2]):
        case = s.next_case(cfg["seed"], i)
        require(row["case"] == case, "Changed traffic, delay or exposure order")
        role = case["role"]
        boundaries.setdefault(role, s.spent)
        starts[role] += 1
        seen.add(case["sumo"])
        length = len(end["actions"])
        if 2*i+1 < len(rows):
            terminal = rows[2*i+1]
            length, outcome = terminal["steps"], terminal["outcome"]
            require(terminal["index"] == i and length > 0 and outcome in (*TERMINALS, LIMIT)
                    and (outcome != LIMIT or (role == "second" and length == case["rehearsal_limit"])),
                    "Invalid natural or administrative end")
            outcomes[outcome] += 1
            done.append(s.spent + length - 1)
            if outcome in (LIMIT, "Max Steps"):
                timeout.append(done[-1])
            if role != "background":
                p = cfg["pairs"][case["pair"]]
                band = p["band"]
                if role == "first":
                    first[band] += length
                else:
                    second[band] += length
                    events.append(dict(pair=case["pair"], band=band, gap=p["gap"],
                                       steps=length, outcome=outcome))
                    s.charge_rehearsal(case, length)
                    s.finish_rehearsal(case, outcome)
        s.control["hard"] += length
        actions[role] += length

    replay, steps = end["buffer"], cfg["steps"]
    require(s.spent == steps == end["steps"] and end["updates"] == steps-cfg["sac"]["learning_starts"]
            and end["control"] == dict(s.control) and end["probes"] == 0 and end["memory"] == s.memory
            and end["starts"] == dict(s.episodes) and end["episodes"] == sum(starts.values())
            and end["warmup"] == cfg["reset_steps"] * end["episodes"] and end["outcomes"] == dict(outcomes)
            and all(len(field) == steps for field in replay.values()), "Resource or sampler mismatch")
    require(np.flatnonzero(replay["dones"].numpy()).tolist() == done
            and np.flatnonzero(replay["timeouts"].numpy()).tolist() == timeout, "Invalid bootstrap flags")
    pool_steps = skipped = 0
    if arm != "hard":
        require(starts["first"] == cfg["first_cases"] and set(first) == set(BANDS)
                and dict(second) == cfg["second_by_band"] and actions["second"] == cfg["second_steps"]
                and boundaries["first"] >= cfg["prefix"] and outcomes[LIMIT] <= len(BANDS),
                "Missing stratum or incorrect second dose")
        pool_steps = cfg["pool"]["reset_steps"]
        used = sum(p[k]["sumo"] in seen for p in cfg["pairs"] for k in ("a", "b"))
        skipped = pool_steps - used * cfg["reset_steps"]
        require(used == cfg["first_cases"] + (len(events) if arm == "fresh" else 0)
                and skipped >= 0, "Unexpected candidate reuse")
    return dict(actions=actions, starts=dict(starts), updates=end["updates"], controls=steps,
                first_actions=dict(first), second_actions=dict(second), second_cases=s.memory["finished"],
                boundaries=boundaries, second_events=events, administrative_stops=outcomes[LIMIT],
                reset_steps=end["warmup"], screening_actions=0, pool_steps=pool_steps,
                unused_pool_steps=skipped, logical_sim_steps=steps + end["warmup"] + pool_steps)


def reconcile(cfg, reports, fork, jobs):
    r, f = reports["replay"], reports["fresh"]
    require(r["actions"] == f["actions"] and r["boundaries"] == f["boundaries"]
            and r["first_actions"] == f["first_actions"] and r["second_actions"] == f["second_actions"]
            and r["updates"] == f["updates"] and r["pool_steps"] == f["pool_steps"] == cfg["pool"]["reset_steps"],
            "Unequal training resources")
    overlap = {}
    for b in BANDS:
        a, c = [[e["pair"] for e in report["second_events"] if e["band"] == b] for report in (r, f)]
        n = min(len(a), len(c))
        require(n >= cfg["min_common"] and a[:n] == c[:n], "Insufficient common traffic in "+b)
        overlap[b] = dict(common=n, replay_only=len(a)-n, fresh_only=len(c)-n)
    restore = sum(j["reconstruction"] for j in jobs.values())
    prefix = fork["steps"] + fork["warmup"]
    controls = sum(x["controls"] for x in reports.values()) - 2 * fork["steps"]
    resets = sum(x["reset_steps"] for x in reports.values()) - 2 * fork["warmup"]
    pool = cfg["pool"]["reset_steps"]
    total = controls + resets + restore + pool
    require(total == sum(x["logical_sim_steps"] for x in reports.values()) - 2*prefix - pool + restore,
            "Physical accounting mismatch")
    return dict(passed=True, arms=reports, common_pairs=overlap, shared_prefix_sim_steps=prefix,
                physical=dict(controls=controls, training_resets=resets, candidate_resets=pool,
                              reconstruction=restore, total_sim_steps=total))


def audit(directory, cfg, jobs):
    require(set(jobs) == set(ARMS) and len({j["initial"] for j in jobs.values()}) == 1,
            "Missing arm or inconsistent initialization")
    base = directory / "hard"
    fork = load_state(base, "fork", jobs["hard"]["fork"])
    require(fork["steps"] == cfg["prefix"] and fork["active_case"]["role"] == "background"
            and jobs["hard"]["reconstruction"] == 0, "Wrong shared prefix")
    reports, ends = {}, {}
    for arm in ARMS:
        folder, job = directory / arm, jobs[arm]
        if arm != "hard":
            compare_state(fork, load_state(folder, "restored", job["restored"]))
            require(job["restored"]["ledger"] == jobs["hard"]["fork"]["ledger"]
                    and job["reconstruction"] == cfg["reset_steps"] + len(fork["actions"]),
                    "Invalid reconstruction")
        require(digest(folder / "training.jsonl") == job["end"]["ledger"]
                and read(folder / "end.json") == job["end"], "Changed final journal or pointer")
        end = ends[arm] = load_state(folder, "end", job["end"])
        reports[arm] = trace(cfg, arm, lines(folder / "training.jsonl"), end)
        for t in cfg["grid"]:
            owner = "hard" if t <= cfg["prefix"] else arm
            file = directory / owner / f"budget-{t}.zip"
            item = jobs[owner]["checkpoints"][str(t)]
            require(digest(file) == item["sha256"] and checkpoint_info(file)["num_timesteps"] == t,
                    "Missing or changed policy checkpoint")
            if t in (0, cfg["prefix"], cfg["steps"]):
                expected = {0: job["initial"], cfg["prefix"]: jobs["hard"]["fork"]["policy"],
                            cfg["steps"]: job["end"]["policy"]}[t]
                require(item["policy"] == expected, "Policy grid drift")
    boundaries = reports["replay"]["boundaries"]
    for arm, role in (("hard", "first"), ("fresh", "second")):
        check_shared_transitions(ends["replay"]["buffer"], ends[arm]["buffer"], boundaries[role])
    return reconcile(cfg, reports, fork, jobs)
