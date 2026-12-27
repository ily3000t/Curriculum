"""Diagnose retention and estimate replay coverage without updating a policy."""

import argparse
from pathlib import Path

import numpy as np

from . import quota_diagnostics as q, stage4h5c_analysis as bootstrap, stage4h6a as natural
from .audit import read, require
from .records import REVISION, digest, experiment, write_json
from .stage4h4d import ARMS, job_key
from .stage4h5a import EVALUATION, SEEDS
from .stage4h6a import BUDGET, GRID, ORDER_SEED, ORDERS, SIZE

PURPOSE = "stage4h6a-analysis"
MODES = ("uniform", "arrival_first")


def orders(seed, first_success):
    """The ordering rule sees only the initial training result, never a later policy."""
    rng = np.random.default_rng([ORDER_SEED, seed])
    uniform = np.stack([rng.permutation(len(first_success)) for _ in range(ORDERS)])
    rank = np.argsort(~np.asarray(first_success, dtype=bool)[uniform], axis=1, kind="stable")
    return dict(uniform=uniform, arrival_first=np.take_along_axis(uniform, rank, axis=1))


def coverage(order, lengths, targets, failures, cap):
    """Count completed exposures, excluding the last if truncated. Never skip a long episode."""
    cumulative = np.cumsum(np.asarray(lengths)[order], axis=1)
    complete = cumulative <= cap
    selected = {name: int((complete & np.asarray(flags)[order]).sum())
                for name, flags in (("persistent", targets), ("initial_failure", failures))}
    selected["completed"] = int(complete.sum())
    return selected


def checkpoint_path(grid):
    trace = q.paths(grid)
    counts = trace["counts"]
    mid, end = trace["transitions"][0]["cells"], q.matrix(grid[0], grid[-1])["cells"]
    result = dict(base=trace["baseline"], persistent=counts["AFF"], restored=counts["AFA"],
                  late_loss=counts["AAF"], always=counts["AAA"])
    for name, cells in (("mid", mid), ("end", end)):
        result[name+"_lost"] = sum(cells[0][1:])
        result[name+"_new"] = sum(row[0] for row in cells[1:])
        for event, count in zip(q.EVENTS[1:], cells[0][1:]):
            result[name+"_"+event] = count
    require(result["mid_lost"] == result["persistent"]+result["restored"] and
            result["end_lost"] == result["persistent"]+result["late_loss"] and
            result["base"] == sum(counts[k] for k in ("AAA", "AAF", "AFA", "AFF")),
            "Retention totals mismatch")
    return result


def summarize_seed(seed, records, rows):
    grid = {arm: [rows[job_key(seed, f"natural-{seed}", arm, t)] for t in GRID] for arm in ARMS}
    base, mid, end = grid["hard"]
    require(len(records) == len(base) == SIZE and
            all(all(r[k] == v for k, v in h["case"].items()) for r, h in zip(base, records)),
            "History and replay mismatch")
    paths = {a: checkpoint_path(grid[a]) for a in ARMS}
    initial = [h["outcome"] == q.A for h in records]
    lengths = [r["steps"] for r in base]
    failed = [r["outcome"] != q.A for r in base]
    lost = [a["outcome"] == q.A and b["outcome"] != q.A and c["outcome"] != q.A
            for a, b, c in zip(base, mid, end)]
    require(sum(lost) == paths["hard"]["persistent"], "Persistent loss mismatch")
    # Store integer sums over permutations so a tie is exact.
    totals = {k: coverage(order, lengths, lost, failed, BUDGET)
              for k, order in orders(seed, initial).items()}
    return dict(paths=paths, training_steps=sum(h["steps"] for h in records), frozen_steps=sum(lengths),
                first_arrived=sum(initial), target_first_arrived=sum(x and y for x, y in zip(initial, lost)),
                first_and_base=sum(x and not y for x, y in zip(initial, failed)), totals=totals)


def compare(values, scale, draws):
    return dict(bootstrap.interval(values, scale, draws), positive=sum(x > 0 for x in values),
                ties=values.count(0), negative=sum(x < 0 for x in values))


def aggregate(seeds):
    require(list(seeds) == list(map(str, SEEDS)), "Incomplete or reordered seeds")
    trials = list(seeds.values())
    draws = bootstrap.draws()
    paths = {a: {k: sum(t["paths"][a][k] for t in trials) for k in trials[0]["paths"][a]} for a in ARMS}
    # Positive retention means fewer failures of formerly successful cases than Hard.
    contrasts = {}
    for arm in ("replay", "fresh"):
        diff = {}
        for metric in ("mid_lost", "end_lost", "persistent", "end_new"):
            direction = 1 if metric == "end_new" else -1
            delta = [direction * (s["paths"][arm][metric]-s["paths"]["hard"][metric]) for s in trials]
            diff[metric] = compare(delta, 1, draws)
        contrasts[arm] = diff
    fields = ("persistent", "initial_failure", "completed")
    averages = {mode: {k: sum(t["totals"][mode][k] for t in trials)/(ORDERS*len(trials))
                       for k in fields} for mode in MODES}
    deltas = {k: compare([t["totals"]["arrival_first"][k]-t["totals"]["uniform"][k] for t in trials],
                         ORDERS, draws) for k in fields}
    enough = all(min(t["training_steps"], t["frozen_steps"]) >= BUDGET for t in trials)
    signal = all(t["paths"]["hard"]["persistent"] > 0 for t in trials)
    target = deltas["persistent"]
    gate = dict(capacity=enough, persistent_all=signal, consider_random_pilot=enough and signal,
                consider_arrival_first=enough and signal and target["positive"] >= 5 and target["ci95"][0] > 0)
    return dict(seeds=seeds, paths=paths, contrasts=contrasts, averages=averages, deltas=deltas, decision=gate)


def run(ranking, registration, queue, evaluation, output=None):
    source = read(evaluation / "run.json")
    cases = read(evaluation / "scenarios.json")
    cfg = dict(seed=ORDER_SEED, device="cpu", training=list(SEEDS), orders=ORDERS, budget=BUDGET,
               modes=list(MODES), bootstrap_seed=EVALUATION["bootstrap_seed"], draws=EVALUATION["draws"],
               protocol=digest(natural.PROTOCOL), queue=queue.name, evaluation=evaluation.name,
               evaluation_sha256=digest(evaluation / "run.json"), ranking=ranking.name, registration=registration.name)

    def compute():
        design, rows = natural.verify(ranking, registration, queue, evaluation)
        require(cfg["evaluation_sha256"] == digest(evaluation / "run.json"), "Changed input")
        return aggregate({str(s): summarize_seed(s, design["training"][str(s)]["records"], rows) for s in SEEDS})

    if output:
        meta = read(output / "run.json")
        require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
                and meta["git"]["upstream_sha"] == REVISION and meta["config"]["resolved"] == cfg
                and meta["config"]["scenario_file_hashes"] == source["config"]["scenario_file_hashes"]
                and meta["command"]["simulation_argv"] == [] and read(output / "scenarios.json") == cases
                and meta["config"]["split_manifest_sha256"] == digest(output / "scenarios.json")
                and meta["config"]["summary_sha256"] == digest(output / "summary.json"),
                "Changed analysis provenance")
        require(compute() == read(output / "summary.json"), "Changed natural retention report")
        print("Verified training histories, natural replays, budget coverage and decisions.")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Training history only. Frozen policy lengths estimate exposure costs, not learning effects.",
            "Future outcomes used only to score coverage. No training, simulation or held-out data."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(SEEDS), ordering=ORDER_SEED, bootstrap=cfg["bootstrap_seed"])
        write_json(directory / "run.json", meta)
        require(meta["config"]["scenario_file_hashes"] == source["config"]["scenario_file_hashes"],
                "Changed simulation inputs")
        report = compute()
        write_json(directory / "summary.json", report)
        meta["config"]["summary_sha256"] = digest(directory / "summary.json")
        print(report["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ranking", "registration", "queue", "evaluation"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.ranking, args.registration, args.queue, args.evaluation, args.verify)
