"""Attribute observed and independently reconstructed draws to the transition that was written."""

from collections import defaultdict

import numpy as np

from . import stage4k1 as k1, stage4k3 as cycles
from .audit import lines, read, require
from .cycle_audit import episodes
from .matched_audit import load_state
from .records import ROOT, digest
from .stage4k2 import Draws, reconstruct
from .verify_resume import compare_state


def sources(cfg, rows, active, cycle):
    spans = defaultdict(list)
    for _, case, start, length, _ in episodes(rows, active):
        stop = start+length
        if start < cfg["prefix"]:
            spans["prefix", "all"].append((start, min(stop, cfg["prefix"])))
        start = max(start, cfg["prefix"])
        if start >= stop:
            continue
        band = cfg["pairs"][case["pair"]]["band"] if "pair" in case else "all"
        role = case["role"]
        if role in ("second", "natural"):
            role = ("block1" if start < cfg["pivot"] else "block2") if cycle else "single"
        spans[role, band].append((start, stop))
    require(sum(j-i for cuts in spans.values() for i, j in cuts) == cfg["steps"], "Missing slots")
    return spans


def attribute(seed, label, spans, meter, mode):
    result = []
    for (role, band), cuts in spans.items():
        slots = np.concatenate([np.arange(i, j) for i, j in cuts])
        counts = meter.count[:, slots]
        ages = meter.when[:, slots] - counts*(slots+1)
        require(np.all(ages >= 0), "Read before write")
        result.append(dict(seed=seed, arm=label, mode=mode, source=role, band=band, written=len(slots),
                           draws=int(counts.sum()), never=int((counts.sum(axis=0) == 0).sum()),
                           to150=int(counts[0].sum()), to175=int(counts[1].sum()), to200=int(counts[2].sum()),
                           age_sum=int(ages.sum())))
    require(sum(r["draws"] for r in result) == int(meter.count.sum()), "Unattributed reads")
    return result


def report(src, q):
    cfg = src["config"]
    seed, runs = cfg["seed"], ROOT/"runs"
    fork = load_state(runs/cfg["source"]/"hard", "fork", src["fork"])
    expected = None
    data = []
    for arm in k1.ARMS:
        old = cycles.historical(cfg, arm)
        meta = read(old.parent/"run.json")
        ref = meta["job"] if arm == "natural" else meta["jobs"][arm]
        before = load_state(old, "end", ref["end"])
        require(digest(old/"training.jsonl") == ref["end"]["ledger"], "Historical ledger changed")
        if expected is None:
            expected = reconstruct(cfg, fork, before)
            rng = before["numpy"]
        compare_state(rng, before["numpy"])
        require(before["updates"] == k1.DEV.updates and before["steps"] == cfg["steps"],
                "Changed historical sampling schedule")
        spans = sources(cfg, lines(old/"training.jsonl"), len(before["actions"]), False)
        data.extend(attribute(seed, arm, spans, expected, "reconstructed"))
        del before
        label = arm+"_cycle"
        d = runs/q["verified"][f"{seed}-{arm}"]["run"]
        job = read(d/"run.json")["job"]
        meter = Draws(cfg).load(d/label/"end.npz", job["draws"])
        expected.check(meter)
        require(digest(d/label/"training.jsonl") == job["end"]["ledger"], "Changed cycle ledger")
        spans = sources(cfg, lines(d/label/"training.jsonl"), job["end"]["active"], True)
        data.extend(attribute(seed, label, spans, meter, "observed"))
    return data
