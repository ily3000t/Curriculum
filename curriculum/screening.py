"""Compare training collision screening with equal-count uniform sampling."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .audit import read, require
from .records import digest, experiment, write_json
from .stage4a1 import CUTS, PURPOSE, ROOT_SEED, SEEDS, STRIDE, inputs, totals, verified_rows

ALLOWANCE = 10_000


def ratio(n, d):
    return n / d if d else None


def observations(rows):
    """One training record per item. D1/D2 cannot change the D0 label or charge."""
    by_case = defaultdict(dict)
    for row in rows:
        cell = by_case[row["sumo"]]
        key = (row["checkpoint"], row["stream"])
        require(key not in cell, "Duplicate replay")
        cell[key] = row
    items = []
    for cell in by_case.values():
        t = next(iter(cell.values()))["cut"]
        now = cell[t, 0]
        collision = now["outcome"] == "Collision"
        require(len(cell) == (6 if collision else 1), "Unexpected conditional replay count")
        prior = cell[t - STRIDE, 0] if collision else None
        repeats = 0
        if collision:
            repeats = sum(cell[t - STRIDE, r]["outcome"] == "Arrived" and
                          cell[t, r]["outcome"] == "Collision" for r in (1, 2))
        items.append(dict(window=(now["seed"], t), end=now["end"], train=now["train_outcome"],
                          current=now["outcome"], previous=prior["outcome"] if prior else None,
                          cost=now["steps"] + (prior["steps"] if prior else 0),
                          candidate=collision and prior["outcome"] == "Arrived", repeats=repeats))
    return sorted(items, key=lambda x: (x["window"], x["end"]))


def replication(items):
    return dict(records=len(items), trials=2 * len(items), events=sum(i["repeats"] for i in items),
                any=sum(i["repeats"] > 0 for i in items), both=sum(i["repeats"] == 2 for i in items))


def screen(items):
    collisions = [i for i in items if i["current"] == "Collision"]
    candidates = [i for i in collisions if i["candidate"]]
    controls = [i for i in collisions if not i["candidate"]]
    steps = sum(i["cost"] for i in items)
    repeated = replication(candidates)
    return dict(records=len(items), steps=steps, training=dict(Counter(i["train"] for i in items)),
                current=dict(Counter(i["current"] for i in items)),
                previous=dict(Counter(i["previous"] for i in collisions)),
                retained=ratio(len(collisions), len(items)), yield_fraction=ratio(len(candidates), len(items)),
                candidates=repeated, controls=replication(controls),
                steps_per_candidate=ratio(steps, len(candidates)), steps_per_repeated=ratio(steps, repeated["any"]))


def capped(items, allowance=ALLOWANCE):
    """Each ordered record costs current + conditional prior. No label on overrun."""
    remaining = defaultdict(lambda: allowance)
    completed = candidates = spent = 0
    for item in items:
        key = item["window"]
        charge = min(remaining[key], item["cost"])
        remaining[key] -= charge
        spent += charge
        if charge == item["cost"]:
            completed += 1
            candidates += int(item["candidate"])
    return dict(steps=spent, completed=completed, candidates=candidates)


def compare(items):
    selected = [i for i in items if i["train"] == "Collision"]
    sizes = Counter(i["window"] for i in items)
    counts = Counter(i["window"] for i in selected)
    weights = [counts[i["window"]] / sizes[i["window"]] for i in items]
    cost = sum(w * i["cost"] for w, i in zip(weights, items))
    n = sum(w for w, i in zip(weights, items) if i["candidate"])
    repeated = sum(w for w, i in zip(weights, items) if i["candidate"] and i["repeats"])
    uniform = dict(records=len(selected), steps=cost, candidates=n, repeated=repeated,
                   steps_per_candidate=ratio(cost, n), steps_per_repeated=ratio(cost, repeated))
    full, subset = screen(items), screen(selected)
    return dict(all_records=full, training_collisions=subset, uniform_expectation=uniform,
                recall=ratio(subset["candidates"]["records"], full["candidates"]["records"]),
                capped=capped(selected))


def analyze(rows):
    items = observations(rows)
    seeds = {}
    for seed in SEEDS:
        subset = [i for i in items if i["window"][0] == seed]
        windows = {str(t): compare([i for i in subset if i["window"][1] == t]) for t in CUTS}
        result = compare(subset)
        actual = result["training_collisions"]["steps_per_candidate"]
        reference = result["uniform_expectation"]["steps_per_candidate"]
        cheaper = actual is not None and reference is not None and actual < reference
        seeds[str(seed)] = dict(combined=result, windows=windows, lower_cost=cheaper,
                                covered=all(w["capped"]["candidates"] > 0 for w in windows.values()))
    costs = dict(total=totals(rows), screening=totals([r for r in rows if not r["stream"]
                                                       and r["train_outcome"] == "Collision"]),
                 other_d0=totals([r for r in rows if not r["stream"] and r["train_outcome"] != "Collision"]),
                 extra_delays=totals([r for r in rows if r["stream"]]))
    return dict(costs=costs, seeds=seeds, pooled=compare(items),
                preliminary_advantage=all(s["lower_cost"] and s["covered"] for s in seeds.values()))


def run(source):
    meta = read(source / "run.json")
    require(meta["status"] == "completed" and meta["purpose"] == PURPOSE, "Expected completed 4A.1 replays")
    cfg = meta["config"]["resolved"]
    selected, first = inputs(source.parent / cfg["pilot"])
    require(selected == cfg["sources"], "Source logs or weights changed")
    rows = verified_rows(source, meta, first)
    require(totals(rows) == read(source / "summary.json"), "Unexpected replay costs")
    options = dict(seed=ROOT_SEED, source=source.name, source_git=meta["git"], training_seeds=list(SEEDS),
                   cuts=list(CUTS), allowance_per_window=ALLOWANCE, uniform="exact stratified expectation",
                   input_manifest_sha256=digest(source / "run.json"))
    cases = read(source / meta["config"]["split_manifest_path"])
    with experiment("stage4a1-analysis", options, cases,
                    deviations=["Offline accounting only. No training or SUMO calls."]) as (directory, manifest):
        manifest["command"]["simulation_argv"] = []
        manifest["seeds"].update(training_sources=list(SEEDS))
        result = analyze(rows)
        write_json(directory / "summary.json", result)
        print(result["costs"], result["pooled"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source.resolve(strict=True))
