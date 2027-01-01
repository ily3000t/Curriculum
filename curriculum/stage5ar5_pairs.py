"""Post-hoc 5A-R.5 checks. Describe exposure and aligned terminal outcomes without new simulation."""

import argparse
from collections import Counter
from pathlib import Path

from . import stage5ar1 as history, stage5ar3 as design, stage5ar5_analysis as scoring
from .audit import lines, read, require
from .records import digest
from .stage5a2 import RUNS
from .stage5a7 import Draws, journal

QUEUE = RUNS / "20261231T160516.809165Z-stage5ar5-training"
RESULTS = RUNS / "20261231T220819.189181Z-stage5ar5-results"
SHA = "318eb277896cf41a0d2d5069134a495b27f6c116c01abc92e430f5ec0e3d0bad"
CODES = "ACET"


def transitions(before, after):
    require(len(before) == len(after) == 100 and set(before + after) <= set(CODES), "incomplete traffic")
    counts = Counter(x + y for x, y in zip(before, after, strict=True))
    return {a + b: counts[a + b] for a in CODES for b in CODES}


def exposure(seed, arm, entry):
    directory = RUNS / entry["run"]
    m = history.checked(directory, entry["sha256"])
    cfg, job = m["config"]["resolved"], m["job"]
    require(cfg["seed"] == seed, "training seed")
    path = directory / arm
    end = job if arm == "fresh_cycle" else job["states"]["end"]
    ptr = end["end" if arm == "fresh_cycle" else "pointer"]
    ledger = path / "training.jsonl"
    require(digest(ledger) == ptr["ledger"], "training records")
    meter = Draws(cfg).load(path / "end.npz", end["draws"])
    counts = meter.count.sum(axis=0)
    first, visits = {}, set()
    totals = Counter()
    for _, case, t, n, _ in journal(lines(ledger), ptr):
        role = case["role"]
        if role == "first":
            first[case["pair"]] = t, t + n
        elif role == "second":
            pair = case["pair"]
            require(pair in first and pair not in visits, "invalid second encounter")
            visits.add(pair)
            a, b = first[pair]
            require(b <= t, "negative gap")
            totals["gap_sum"] += t - b
            totals["selected_A_steps"] += b - a
            totals["selected_A_reads"] += int(counts[a:b].sum())
            totals["B_steps"] += n
            totals["B_reads"] += int(counts[t:t+n].sum())
            totals["early"] += int(pair < 96)
    require(len(first) == 192 and totals["B_steps"] == (15000 if arm in ("fresh", "fresh_cycle") else 7500),
            "exposure budget")
    return dict(seed=seed, arm=arm, visits=len(visits), **totals), visits


def compute():
    info = history.checked(RESULTS, SHA)["config"]["resolved"]
    require(digest(QUEUE / "run.json") == info["training"], "different queue")
    q = scoring.train.verify(QUEUE, deep=False)["verified"]
    _, past, current = design.inputs()
    _, data = history.trajectories()
    for name, sha in info["evaluations"].items():
        folder = RUNS / name
        meta = history.checked(folder, sha)
        require(read(folder / "scenarios.json") == read(RESULTS / "scenarios.json"), "unpaired scenarios")
        for key, rows in history.checked_rows(folder, meta).items():
            job = meta["config"]["resolved"]["jobs"][key]
            data[job["seed"], job["arm"], job["event"]] = "".join(
                CODES[history.EVENTS.index(row["outcome"])] for row in rows
            )
    pairs, doses = [], []
    for seed in history.dev.seeds:
        for old, new, entry in (
            ("fresh_cycle", "fresh", past[f"{seed}-fresh"]),
            ("cycle", "mixed", current[f"{seed}-cycle"]),
        ):
            before, old_ids = exposure(seed, old, entry)
            after, new_ids = exposure(seed, new, q[f"{seed}-{new}"])
            for record in (before, after):
                doses.append(dict(**record, shared_B=len(old_ids & new_ids)))
            for event in ("late", "final"):
                cells = transitions(data[seed, old, event], data[seed, new, event])
                pairs.append(dict(seed=seed, original=old, shuffled=new, event=event, **cells))
    return dict(pairs=pairs, doses=doses), dict(training_controls=0, simulation_steps=0, paired_rows=len(pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", type=Path)
    cfg = dict(seed=46001, device="cpu", source=SHA, post_hoc=True, gap="end of A to start of B in controls")
    print(history.offline_report("stage5ar5-pairs", cfg, compute, p.parse_args().verify))
