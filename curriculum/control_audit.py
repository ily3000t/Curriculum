"""Rebuild a baseline schedule from episode boundaries and the three isolated probes."""

from collections import Counter

import numpy as np

from .audit import lines, read, require
from .darom import TERMINALS
from .matched_audit import load_state
from .model import checkpoint_info
from .records import LEVELS, digest, simulation_args
from .verify_resume import compare_state
from .schedule import Schedule
from .stage4f import check_delays
from .stage4i1 import costs, probes, trial


def probe_cost(cfg, cases, rows):
    require(len(cases) == len(rows) == 3*cfg["probe_episodes"], "Incomplete probe block")
    for case, row in zip(cases, rows):
        require(all(row[k] == v for k, v in case.items()) and row["split"] == "probe" and
                0 < row["steps"] <= cfg["probe_horizon"] and row["interventions"] == 0 and
                row["sim_steps"] == row["steps"]+cfg["reset_steps"] and
                (row["outcome"] in TERMINALS or (row["outcome"] == "Probe Horizon" and
                                                 row["steps"] == cfg["probe_horizon"])), "Wrong probe")
    check_delays(rows)
    return sum(row["sim_steps"] for row in rows)


def replay(cfg, rows, end, evaluations):
    schedule = Schedule(cfg["method"], cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])
    pending = list(evaluations)
    offset, done, timeouts, results = 0, [], [], Counter()

    def refresh(t):
        data, choice = evaluations[t]
        result = schedule.update(data, cfg["probe_episodes"])
        result["top"] = list(result["top"])
        require(result == choice, "Probe selection drift")

    require(len(rows) % 2 == 1 and rows[-1]["case"] == end["active_case"], "Missing active case")
    for i, start in enumerate(rows[::2]):
        # On a terminal step SB3 resets first, then the cut-point probe is run.
        while pending and pending[0] < offset:
            refresh(pending.pop(0))
        case = start["case"]
        require(case == schedule.next_case(cfg["seed"], i), "Wrong curriculum or reused episode")
        if 2*i+1 < len(rows):
            terminal = rows[2*i+1]
            length, event = terminal["steps"], terminal["outcome"]
            require(terminal["index"] == i and 0 < length <= 2010 and event in TERMINALS,
                    "Invalid training terminal")
            results[event] += 1
            done.append(offset+length-1)
            if event == "Max Steps":
                timeouts.append(done[-1])
        else:
            length = len(end["actions"])
        schedule.control[case["level"]] += length
        offset += length
    for t in pending:
        refresh(t)
    require(offset == cfg["steps"] == end["steps"] and end["updates"] == cfg["updates"]
            and end["episodes"] == len(rows)//2+1 and end["warmup"] == cfg["reset_steps"]*end["episodes"]
            and end["outcomes"] == dict(results) and end["control"] == dict(schedule.control)
            and end["starts"] == dict(schedule.episodes) and tuple(end["top"]) == schedule.top
            and end["sampler"] == schedule.rng.bit_generator.state and end["probes"] == schedule.probe_steps,
            "Control, reset, update or schedule mismatch")
    buffer = end["buffer"]
    require(all(len(x) == offset for x in buffer.values()) and
            np.flatnonzero(buffer["dones"].numpy()).tolist() == done and
            np.flatnonzero(buffer["timeouts"].numpy()).tolist() == timeouts, "Changed SAC transitions")


def verify_arm(folder, cfg, job, initial):
    folder = folder.resolve()
    require(cfg == trial(cfg["seed"], cfg["method"], pilot=cfg["pilot"]) and
            read(folder/"job.json") == job and job["initial"] == initial and job["key"] == "end",
            "Different training configuration")
    require(set(job["checkpoints"]) == set(map(str, cfg["grid"])), "Incomplete checkpoint grid")
    for t in cfg["grid"]:
        path = folder/f"budget-{t}.zip"
        header = checkpoint_info(path)
        require(header["seed"] == cfg["seed"] and header["num_timesteps"] == t and
                digest(path) == job["checkpoints"][str(t)]["sha256"], "Changed checkpoint")
    pointer = job["pointer"]
    require(job["checkpoints"]["0"]["policy"] == initial and
            job["checkpoints"][str(cfg["steps"])]["policy"] == pointer["policy"] and
            read(folder/"end.json") == pointer and digest(folder/"training.jsonl") == pointer["ledger"],
            "Changed training history")
    end = load_state(folder, "end", pointer)
    rows = lines(folder/"training.jsonl")
    source = folder
    prefix = 0
    if cfg["pilot"]:
        midpoint = read(folder/"midpoint.json")
        require(midpoint["steps"] == cfg["steps"]//2 and job["restored"]["ledger"] == midpoint["ledger"],
                "Wrong restart boundary")
        compare_state(load_state(folder, "midpoint", midpoint), load_state(folder, "restored", job["restored"]))
        if "prefix" in job:
            prior = job["prefix"]
            source = folder.parent.parent/prior["run"]/cfg["method"]
            old = read(source.parent/"run.json")
            require(old["status"] == "failed" and old["config"]["resolved"] == cfg and
                    old["git"]["commit_sha"] == prior["sha"] and
                    digest(source.parent/"run.json") == prior["manifest"] and
                    digest(source/"job.json") == prior["job"] and read(source/"job.json")["pointer"] == midpoint,
                    "Changed pilot prefix")
            before = lines(source/"training.jsonl")
            require(digest(source/"training.jsonl") == midpoint["ledger"] and rows[:len(before)] == before,
                    "Changed prior ledger")
            prefix = len(before)//2+1
    cases, commands = [], []
    for idx, start in enumerate(rows[::2]):
        origin = source if idx < prefix else folder
        require(start["argv"] == simulation_args(start["case"], origin), "Changed SUMO training command")
        cases.append(start["case"])
        commands.append(start["argv"])
    batches = probes(cfg)
    require(set(job["probes"]) == set(map(str, batches)), "Unexpected probe grid")
    evaluations, spent = {}, {}
    for t, batch in batches.items():
        target = folder/f"probe-{t}"
        path = target/f"episodes-{cfg['seed']}.jsonl"
        evidence = job["probes"][str(t)]
        require(digest(path) == evidence["sha256"], "Changed probe ledger")
        data = lines(path)
        spent[t] = probe_cost(cfg, batch, data)
        evaluations[t] = (data, evidence["selection"])
        origin = source/f"probe-{t}" if t <= cfg["steps"]//2 else target
        commands.extend(simulation_args(case, origin) for case in batch)
        cases.extend(batch)
    replay(cfg, rows, end, evaluations)
    if cfg["pilot"]:
        require([x["step"] for x in job["restores"]] == [cfg["steps"]//2], "Missing pilot restart")
        require(set(end["control"]) == set(LEVELS), "Missing training level")
    for restart in job["restores"]:
        require(restart["steps"] == cfg["reset_steps"]+restart["active"] and
                restart["argv"] == simulation_args(restart["case"], folder), "Wrong reconstruction")
        commands.append(restart["argv"])
        cases.append(restart["case"])
    grid = costs(rows, cfg["grid"], cfg["reset_steps"], probe=spent)
    reset = sum(map(len, batches.values()))*cfg["reset_steps"]
    require(sum(spent.values()) == end["probes"]+reset and
            grid[-1] == cfg["steps"]+end["warmup"]+sum(spent.values()), "Probe accounting mismatch")
    result = dict(training=cfg["steps"], updates=end["updates"], by_level=end["control"],
                  training_resets=end["warmup"], probes=end["probes"], probe_resets=reset,
                  reconstruction=sum(x["steps"] for x in job["restores"]), costs=grid)
    return result, cases, commands
