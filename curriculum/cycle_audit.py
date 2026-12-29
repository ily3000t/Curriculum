"""Replay every schedule decision, reconcile actual controls and inspect training provenance."""

from collections import Counter

import numpy as np

from . import stage4k3 as cycles
from .audit import lines, read, require
from .darom import TERMINALS
from .matched_audit import load_state, check_shared_transitions
from .model import checkpoint_info
from .records import ROOT, digest
from .stage4h4a import BANDS
from .stage4k2 import Draws, reconstruct
from .step_budget import LIMIT


def episodes(rows, last):
    t = 0
    for i, row in enumerate(rows[::2]):
        case = row["case"]
        n, outcome = last, None
        if 2*i+1 < len(rows):
            terminal = rows[2*i+1]
            n, outcome = terminal["steps"], terminal["outcome"]
            require(terminal["index"] == i and n > 0 and outcome in (*TERMINALS, LIMIT)
                    and (outcome != LIMIT or n == case.get("rehearsal_limit")), "Invalid end")
        yield i, case, t, n, outcome
        t += n


def trace(cfg, arm, rows, end):
    s = cycles.schedule(arm, cfg)
    require(len(rows) % 2 and rows[-1]["case"] == end["active_case"]
            and end["active_case"]["role"] == "background", "Unfinished cycle")
    actions, outcomes, first = Counter(), Counter(), Counter()
    phases, events, visited, done, timeout = [Counter(), Counter()], {}, [], [], []
    for i, case, t, n, outcome in episodes(rows, len(end["actions"])):
        require(case == s.next_case(cfg["seed"], i), "Traffic, delay or queue changed")
        role = case["role"]
        actions[role] += n
        if outcome:
            outcomes[outcome] += 1
            done.append(t+n-1)
            if outcome in (LIMIT, "Max Steps"):
                timeout.append(t+n-1)
        if role == "first":
            first[cfg["pairs"][case["pair"]]["band"]] += n
        if case.get("rehearsal"):
            phase = int(t >= cfg["pivot"])
            band = "history" if role == "natural" else cfg["pairs"][case["pair"]]["band"]
            phases[phase][band] += n
            events.setdefault(f"begin{phase+1}", t)
            events[f"block{phase+1}"] = t+n
            visited.append(dict(pair=case.get("pair", case["index"]), band=band, phase=phase+1, steps=n))
            s.charge_rehearsal(case, n)
            s.finish_rehearsal(case, outcome)
        s.control["hard"] += n
    steps, buffer = cfg["steps"], end["buffer"]
    require(end["steps"] == s.spent == steps and end["updates"] == steps-cfg["sac"]["learning_starts"]
            and end["control"] == dict(s.control) and end["memory"] == s.memory and not end["probes"]
            and end["starts"] == dict(s.episodes) and end["episodes"] == (len(rows)+1)//2
            and end["warmup"] == cfg["reset_steps"]*end["episodes"] and end["outcomes"] == dict(outcomes)
            and all(len(v) == steps for v in buffer.values()), "Training record mismatch")
    require(np.flatnonzero(buffer["dones"].numpy()).tolist() == done and
            np.flatnonzero(buffer["timeouts"].numpy()).tolist() == timeout, "Wrong bootstrap flags")
    natural = arm == "natural"
    target = {"history": cfg["second_steps"]} if natural else cfg["second_by_band"]
    require(dict(phases[0]+phases[1]) == target and all(set(p) == set(target) for p in phases)
            and outcomes[LIMIT] <= len(target) and sum(phases[0].values()) >= cfg["half"]
            and (natural or (s.memory["first"] == cfg["first_cases"] and set(first) == set(BANDS)))
            and cfg["prefix"] < events["begin1"] < events["block1"] < cfg["pivot"]
            <= events["begin2"] < events["block2"] < cfg["late"], "Invalid timing, coverage or dose")
    return dict(events=events, actions=dict(actions), first=dict(first), phases=list(map(dict, phases)),
                visited=visited, stops=outcomes[LIMIT], resets=end["warmup"], updates=end["updates"])


def reconcile(cfg, reports):
    a, b = reports["replay"], reports["fresh"]
    require(a["first"] == b["first"] and a["actions"] == b["actions"]
            and a["events"]["begin1"] == b["events"]["begin1"], "Unequal first or total exposure")
    overlap = {}
    for band in BANDS:
        x, y = [[r["pair"] for r in rep["visited"] if r["band"] == band] for rep in (a, b)]
        n = min(len(x), len(y))
        require(n >= cfg["min_common"] and x[:n] == y[:n], "Insufficient common pairs")
        overlap[band] = n
    return overlap


def inspect(folder, source, arm, job):
    cfg = source["config"]
    origin = ROOT/"runs"/cfg["source"]
    fork = load_state(origin/"hard", "fork", source["fork"])
    end = load_state(folder, "end", job["end"])
    ledger = folder/"training.jsonl"
    rows = lines(ledger)
    require(digest(ledger) == job["end"]["ledger"] and job == read(folder/"job.json")
            and read(folder/"end.json") == job["end"] and
            rows[:2*cfg["background_start"]-1] == lines(origin/"hard/fork.jsonl"), "Record changed")
    report = trace(cfg, arm, rows, end)
    events = report["events"]
    require(job["events"] == events, "Wrong event markers")
    required = {cfg["pivot"], cfg["late"], cfg["steps"], events["block1"], events["block2"]}
    if arm != "natural":
        required.add(events["begin1"])
    require(set(job["checkpoints"]) == set(map(str, required)) and
            job["checkpoints"][str(cfg["steps"])]["policy"] == job["end"]["policy"], "Wrong snapshots")
    for t in required:
        file = folder/f"budget-{t}.zip"
        header = checkpoint_info(file)
        require(header["seed"] == cfg["seed"] and header["num_timesteps"] == t and
                digest(file) == job["checkpoints"][str(t)]["sha256"], "Changed policy")
    old = cycles.historical(cfg, arm)
    original = load_state(old, "end", read(old/"end.json"))
    switch = events["begin1" if arm == "natural" and cfg["pilot"] else "block1"]
    check_shared_transitions(original["buffer"], end["buffer"], switch)
    meter = Draws(cfg).load(folder/"end.npz", job["draws"])
    reconstruct(cfg, fork, end).check(meter)
    actual = rows[2*cfg["background_start"]::2]
    controls = cfg["steps"]-cfg["prefix"]
    resets = end["warmup"]-fork["warmup"]
    restores = sum(r["steps"] for r in job["restores"])
    pool = 0 if arm == "natural" else read(origin/"run.json")["config"]["resolved"]["pool"]["reset_steps"]
    require(meter.count.sum() == meter.width*controls and len(actual)*cfg["reset_steps"] == resets
            and all(r["argv"][r["argv"].index("--seed")+1] == str(r["case"]["sumo"]) for r in actual),
            "Different simulation or replay work")
    report.update(switch=switch, draws=int(meter.count.sum()), chain=meter.chain.hex(),
                  costs=dict(controls=controls, resets=resets, restores=restores, reused_pool=pool,
                             standalone=cfg["steps"]+end["warmup"]+pool, physical=controls+resets+restores))
    return report
