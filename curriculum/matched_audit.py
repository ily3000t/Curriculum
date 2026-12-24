"""Audit controller actions, administrative truncations and full matched-fork states."""

import hashlib

import numpy as np
import torch

from .audit import lines, require
from .darom import TERMINALS
from .matched_traffic import ExposureSchedule
from .records import digest
from .step_budget import LIMIT
from .verify_resume import compare_state


def load_state(folder, key, pointer):
    path = folder / (key+".pt")
    require(digest(path) == pointer["sha256"] and digest(folder / (key+".jsonl")) == pointer["ledger"],
            "Changed snapshot or ledger")
    state = torch.load(path, weights_only=True, map_location="cpu")
    h = hashlib.sha256()
    for name, tensor in state["parameters"]["policy"].items():
        h.update(name.encode())
        h.update(tensor.contiguous().numpy().tobytes())
    require(state["steps"] == pointer["steps"] and state["updates"] == pointer["updates"]
            and len(state["actions"]) == pointer["active"] and h.hexdigest() == pointer["policy"],
            "Changed policy or snapshot counters")
    return state


def trace(cfg, arm, rows, end):
    """Independently replay the schedule using the logged lengths and SAC buffer flags."""
    schedule = ExposureSchedule(arm, cfg, cfg["pairs"])
    require(len(rows) % 2 == 1 and rows[-1]["case"] == end["active_case"], "Missing active episode")
    costs = dict(background=0, first=0, second=0)
    truncated, cut, first_second = 0, 0, None
    expected_done, expected_timeout = [], []
    for i, start in enumerate(rows[::2]):
        case = schedule.next_case(cfg["seed"], i)
        require(case == start["case"], "Unpaired traffic or sampling order drift")
        role = case["role"]
        if role == "second" and first_second is None:
            first_second = schedule.spent
        complete = 2*i+1 < len(rows)
        length = len(end["actions"])
        if complete:
            terminal = rows[2*i+1]
            length, outcome = terminal["steps"], terminal["outcome"]
            require(terminal["index"] == i and length > 0 and outcome in (*TERMINALS, LIMIT),
                    "Unexpected episode end")
            require(outcome != LIMIT or (role == "second" and length == case["rehearsal_limit"]),
                    "Misclassified administrative stop")
            expected_done.append(schedule.spent + length - 1)
            if outcome in (LIMIT, "Max Steps"):
                expected_timeout.append(expected_done[-1])
            if outcome == LIMIT:
                truncated += 1
                cut += length
        if role == "second":
            if length:
                schedule.charge_rehearsal(case, length)
            if complete:
                schedule.finish_rehearsal(case, outcome)
        schedule.control["hard"] += length
        costs[role] += length
    buffer = end["buffer"]
    require(schedule.spent == cfg["steps"] == end["steps"] and end["control"] == dict(schedule.control)
            and end["updates"] == cfg["steps"]-cfg["sac"]["learning_starts"]
            and end["memory"] == schedule.memory and end["probes"] == 0
            and all(len(v) == cfg["steps"] for v in buffer.values()), "Budget or replay mismatch")
    require(np.flatnonzero(buffer["dones"].numpy()).tolist() == expected_done
            and np.flatnonzero(buffer["timeouts"].numpy()).tolist() == expected_timeout,
            "Wrong replay termination or bootstrap flags")
    state = schedule.memory
    require(costs["second"] == (0 if arm == "hard" else cfg["second_steps"])
            and state["second"] == state["finished"] and truncated <= 1, "Second budget not settled")
    used = cfg["pairs"][:state["second"]]
    return dict(steps=cfg["steps"], updates=end["updates"], actions=costs, reset_steps=end["warmup"],
                simulation_steps=end["warmup"]+cfg["steps"], screening_steps=0,
                pool_reset_steps=0 if arm == "hard" else cfg["pool_reset_steps"],
                starts=end["episodes"], exposure=state, first_second=first_second,
                administrative_stops=truncated, last_cut_steps=cut,
                second_bands=[p["band"] for p in used], max_gap=max((p["gap"] for p in used), default=0.))


def check_shared_transitions(reference, other, steps):
    """The first changed traffic must be the first changed SAC transition."""
    require(reference.keys() == other.keys() and 0 < steps < len(reference["observations"]),
            "Invalid shared prefix length or fields")
    for field in reference:
        require(torch.equal(reference[field][:steps], other[field][:steps]),
                f"Premature change in {field}")
    require(not torch.equal(reference["observations"][steps], other["observations"][steps]),
            "Expected a different first observation at the traffic switch")


def audit(directory, cfg, jobs):
    require(set(jobs) == {j[0] for j in cfg["jobs"]} and len({j["initial"] for j in jobs.values()}) == 1,
            "Different initializations or missing run")
    base = directory / "continuous"
    control = jobs["continuous"]
    fork = load_state(base, "fork", control["fork"])
    inside = load_state(base, "inside", control["inside"])
    require(fork["steps"] == cfg["prefix"] and fork["active_case"]["role"] == "background"
            and inside["active_case"]["role"] == "second" and len(inside["actions"]) == 7,
            "Wrong recovery boundaries")
    reference = load_state(base, "end", control["end"])
    reports, ledgers = {}, {}
    for name, arm, source in cfg["jobs"]:
        folder = directory / name
        job = jobs[name]
        require(digest(folder / "final.zip") == job["zip_sha256"] and
                digest(folder / "training.jsonl") == job["end"]["ledger"], "Changed final artifacts")
        if source:
            initial = load_state(folder, "restored", job["restored"])
            compare_state(fork if source == "fork" else inside, initial)
            require(job["restored"]["ledger"] == control[source]["ledger"], "Lost prior journal")
        end = load_state(folder, "end", job["end"])
        rows = lines(folder / "training.jsonl")
        ledgers[name] = [{k: v for k, v in r.items() if k != "argv"} for r in rows]
        reports[name] = trace(cfg, arm, rows, end)
        if arm == "fresh":
            check_shared_transitions(reference["buffer"], end["buffer"],
                                     reports["continuous"]["first_second"])
        if arm == "hard":
            cut = next(i for i, row in enumerate(ledgers["continuous"])
                       if row.get("case", {}).get("role") == "first")
            prefix_steps = sum(r["steps"] for r in ledgers["continuous"][1:cut:2])
            require(prefix_steps >= cfg["prefix"], "Exposure preceded the common checkpoint")
            check_shared_transitions(reference["buffer"], end["buffer"], prefix_steps)
        if name in ("replay", "restart"):
            compare_state(reference, end)
            require(ledgers[name] == ledgers["continuous"], "Recovery changed the trajectory")
    early = reports["replay"]["first_second"]
    require(early == reports["fresh"]["first_second"] and early is not None, "Different first exposure costs")

    def prefix(rows):
        return rows[:next(i for i, r in enumerate(rows) if r.get("case", {}).get("role") == "second")]

    require(prefix(ledgers["fresh"]) == prefix(ledgers["replay"]), "Changed first pass")
    return dict(arms=reports, restored_states=4, exact_continuations=["replay", "restart"],
                common_steps_before_second=early, fork_episode_actions=len(fork["actions"]),
                active_second_step=inside["steps"], policy=control["end"]["policy"])
