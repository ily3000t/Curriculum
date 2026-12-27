"""Reconcile natural replay against the frozen fork, actual SAC transitions and SUMO costs."""

from collections import Counter

import numpy as np
import torch

from .audit import lines, read, require
from .darom import TERMINALS
from .matched_audit import check_shared_transitions, load_state
from .model import checkpoint_info
from .natural_replay import ARMS, plan
from .records import digest, scenario
from .step_budget import LIMIT
from .verify_resume import compare_state


def trace(cfg, arm, history, active_index, rows, end):
    """Reconstruct exposures independently of the scheduler, including SB3's last reset."""
    require(arm in ARMS and len(rows) % 2 == 1 and rows[-1]["case"] == end["active_case"],
            "Incomplete training journal")
    buffer = end["buffer"]
    offset = background = used = 0
    done, timeout, events, outcomes = [], [], [], Counter()
    cap = 0 if arm == "hard" else cfg["replay_steps"]
    for i, row in enumerate(rows[::2]):
        repeat = i > active_index and used < cap
        if repeat:
            require(len(events) < len(history) and offset > cfg["prefix"] and 2*i+1 < len(rows),
                    "Unexpected or unfinished replay")
            item = history[len(events)]
            expected = dict(scenario("train", cfg["seed"], "hard", item["index"]), role="natural",
                            rehearsal=1, rehearsal_limit=cap-used, first_hash=item["first_hash"])
            require(torch.equal(buffer["observations"][item["start"]], buffer["observations"][offset]),
                    "Original and repeated observations differ")
        else:
            expected = dict(scenario("train", cfg["seed"], "hard", background), role="background")
            background += 1
        require(row["case"] == expected, "Changed traffic order or seed")
        if 2*i+1 == len(rows):
            offset += len(end["actions"])
            break
        result = rows[2*i+1]
        length, outcome = result["steps"], result["outcome"]
        require(result["index"] == i and length > 0 and (outcome in TERMINALS or
                (outcome == LIMIT and repeat and length == cap-used)), "Invalid terminal or budget stop")
        if repeat:
            require(length <= cap-used, "Replay overrun")
            events.append(dict(index=expected["index"], start=offset, steps=length, outcome=outcome))
            used += length
        offset += length
        outcomes[outcome] += 1
        done.append(offset-1)
        if outcome in (LIMIT, "Max Steps"):
            timeout.append(offset-1)

    episodes = background + len(events)
    require(used == cap and background > active_index+1 and end["memory"] ==
            dict(background=background, used=used, active=None, finished=len(events)), "Unmet replay budget")
    require(end["steps"] == offset == cfg["steps"] and end["control"] == {"hard": offset}
            and end["updates"] == offset-cfg["sac"]["learning_starts"] and end["probes"] == 0
            and end["episodes"] == episodes and end["starts"] == {"hard": episodes}
            and end["warmup"] == episodes*cfg["reset_steps"] and end["outcomes"] == dict(outcomes)
            and all(len(field) == offset for field in buffer.values()), "Action, reset or update mismatch")
    require(np.flatnonzero(buffer["dones"].numpy()).tolist() == done and
            np.flatnonzero(buffer["timeouts"].numpy()).tolist() == timeout, "Wrong terminal flags")
    return dict(controls=offset, updates=end["updates"], replay_steps=used, background_steps=offset-used,
                background_starts=background, replay_starts=len(events), events=events,
                administrative_stops=outcomes[LIMIT], natural_timeouts=outcomes["Max Steps"],
                reset_steps=end["warmup"], logical_sim_steps=offset+end["warmup"])


def audit(directory, cfg, jobs, order):
    require(set(jobs) == set(ARMS) and len({j["initial"] for j in jobs.values()}) == 1,
            "Missing arm or inconsistent initial weights")
    ptr = jobs["hard"]["fork"]
    fork = load_state(directory / "hard", "fork", ptr)
    journal = lines(directory / "hard" / "fork.jsonl")
    require(plan(cfg, journal, fork) == order, "Changed replay plan")
    restored = jobs["natural"]["restored"]
    compare_state(fork, load_state(directory / "natural", "restored", restored))
    rebuilt = jobs["natural"]["reconstruction"]
    require(restored["ledger"] == ptr["ledger"] and jobs["hard"]["reconstruction"] == 0
            and rebuilt == cfg["reset_steps"] + len(fork["actions"]), "Invalid restoration costs")
    reports, states = {}, {}
    for arm in ARMS:
        folder, job = directory / arm, jobs[arm]
        rows = lines(folder / "training.jsonl")
        require(rows[:len(journal)] == journal and digest(folder / "training.jsonl") == job["end"]["ledger"]
                and read(folder / "end.json") == job["end"] and
                read(folder / "job.json") == {k: v for k, v in job.items() if k != "wall_seconds"},
                "Changed training ledger or job")
        state = states[arm] = load_state(folder, "end", job["end"])
        reports[arm] = trace(cfg, arm, order, len(journal)//2, rows, state)
        for t in cfg["grid"]:
            owner = "hard" if t <= cfg["prefix"] else arm
            item = jobs[owner]["checkpoints"][str(t)]
            path = directory / owner / f"budget-{t}.zip"
            header = checkpoint_info(path)
            require(header["seed"] == cfg["seed"] and header["num_timesteps"] == t
                    and digest(path) == item["sha256"], "Changed checkpoint")
            expected = {0: job["initial"], cfg["prefix"]: ptr["policy"], cfg["steps"]: job["end"]["policy"]}
            if t in expected:
                require(item["policy"] == expected[t], "Policy grid drift")
    switch = reports["natural"]["events"][0]["start"]
    check_shared_transitions(states["hard"]["buffer"], states["natural"]["buffer"], switch)
    controls = 2*cfg["steps"]-cfg["prefix"]
    resets = sum(a["reset_steps"] for a in reports.values()) - fork["warmup"]
    total = controls+resets+rebuilt
    require(total == sum(a["logical_sim_steps"] for a in reports.values()) -
            fork["steps"]-fork["warmup"]+rebuilt, "Shared simulation accounting mismatch")
    return dict(passed=True, arms=reports, first_replay=switch, resume_background=switch+cfg["replay_steps"],
                physical=dict(controls=controls, training_resets=resets, candidate_resets=0,
                              reconstruction=rebuilt, total_sim_steps=total))
