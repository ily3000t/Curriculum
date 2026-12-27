"""Seed-paired AUC decisions and outcome transitions for the pre-registered transfer trial."""

import argparse
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean

from . import quota_diagnostics as q, stage4h4d
from .audit import read, require
from .records import REVISION, digest, experiment, write_json
from .stage4h4d import ARMS, EVALUATION, GRID, SEEDS, job_key

PURPOSE = "stage4h4d-analysis"
CONTRASTS = ("fresh-replay", "replay-fresh", *EVALUATION["comparators"])


def area(values, n):
    """Exact normalized trapezoid on the equally spaced five- or three-point grid."""
    require(len(values) in (3, 5) and n > 0 and all(0 <= x <= n for x in values), "Invalid curve")
    return Fraction(2*sum(values) - values[0] - values[-1], 2*(len(values)-1)*n)


def decision(deltas, collisions):
    require(len(deltas) == len(collisions) == len(SEEDS), "Incomplete seed contrast")
    positive = sum(delta > 0 for delta in deltas)
    auc, risk = mean(deltas), mean(collisions)
    gates = dict(direction=positive >= EVALUATION["positive_seeds_required"],
                 magnitude=auc >= Fraction(str(EVALUATION["min_mean_delta"])),
                 collision=risk <= Fraction(str(EVALUATION["max_mean_terminal_collision_increase"])))
    return dict(positive=positive, mean_delta=float(auc), mean_collision_delta=float(risk),
                gates=gates, passed=all(gates.values()))


def curve(batches):
    require(len(batches) == len(GRID) and len(set(map(len, batches))) == 1, "Unbalanced grid")
    n = len(batches[0])
    counts = [Counter(r["outcome"] for r in batch) for batch in batches]
    series = {event: [c[event] for c in counts] for event in q.EVENTS}
    require(all(sum(v[i] for v in series.values()) == n for i in range(len(GRID))), "Invalid outcomes")
    arrivals = series[q.A]
    return dict(n=n, counts=series, auc=float(area(arrivals, n)), late_auc=float(area(arrivals[2:], n)),
                retention=q.paths(batches[2:]))


def contrast(before, after):
    n = before["n"]
    require(n == after["n"], "Different comparison denominator")
    a, b = before["counts"], after["counts"]
    return (area(b[q.A], n) - area(a[q.A], n),
            Fraction(b["Collision"][-1]-a["Collision"][-1], n))


def describe(rows, seeds, contrasts):
    """Summarize a complete paired grid without applying cohort-specific thresholds."""
    result = dict(grid=list(GRID), events=list(q.EVENTS))
    for kind in ("unseen", "seen"):
        by_seed = {}
        for seed in seeds:
            group = kind if kind == "unseen" else f"seen-{seed}"
            batches = {a: [rows[job_key(seed, group, a, t)] for t in GRID] for a in ARMS}
            arms = {a: curve(batch) for a, batch in batches.items()}
            comparisons = {}
            for key in contrasts:
                after, before = key.split("-")
                delta, collision = contrast(arms[before], arms[after])
                comparisons[key] = dict(delta=float(delta), collision_delta=float(collision),
                                        terminal=q.matrix(batches[before][-1], batches[after][-1]))
            by_seed[str(seed)] = dict(arms=arms, contrasts=comparisons)
        aggregate = {}
        for arm in ARMS:
            records = [s["arms"][arm] for s in by_seed.values()]
            rates = {event: [mean(r["counts"][event][i]/r["n"] for r in records)
                             for i in range(len(GRID))] for event in q.EVENTS}
            aggregate[arm] = dict(rates=rates, auc=mean(r["auc"] for r in records),
                                  late_auc=mean(r["late_auc"] for r in records))
        result[kind] = dict(seeds=by_seed, average=aggregate)
    return result


def analyze(rows):
    result = describe(rows, SEEDS, CONTRASTS)
    result["decisions"] = {}
    for key in CONTRASTS:
        after, before = key.split("-")
        deltas = [contrast(s["arms"][before], s["arms"][after]) for s in result["unseen"]["seeds"].values()]
        result["decisions"][key] = decision(*zip(*deltas))
    return result


def run(ranking, queue, evaluation, output=None):
    source = read(evaluation / "run.json")
    cfg = dict(seed=EVALUATION["seed"], device="cpu", evaluation=evaluation.name,
               evaluation_sha256=digest(evaluation / "run.json"), queue=queue.name, ranking=ranking.name,
               protocol=EVALUATION, grid=list(GRID), training=list(SEEDS), contrasts=list(CONTRASTS))
    cases = read(evaluation / "scenarios.json")
    if output:
        meta = read(output / "run.json")
        require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
                and meta["git"]["upstream_sha"] == REVISION and meta["config"]["resolved"] == cfg
                and meta["command"]["simulation_argv"] == [] and read(output / "scenarios.json") == cases
                and meta["config"]["split_manifest_sha256"] == digest(output / "scenarios.json"),
                "Changed analysis manifest")
        require(analyze(stage4h4d.verify(ranking, queue, evaluation)) == read(output / "summary.json"),
                "Changed transfer analysis")
        print("Verified trial sources, paired episodes, curves, decision gates and transitions.")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Offline deterministic analysis, no simulation or model selection.",
            "Two historically selected seeds. Descriptive paired contrasts, no population inference.",
            "Only diagnostic traffic contributes to decisions. Equal seed weights on both panels."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(SEEDS), diagnostic=EVALUATION["seed"])
        write_json(directory / "run.json", meta)
        require(meta["config"]["scenario_file_hashes"] == source["config"]["scenario_file_hashes"],
                "Changed simulation inputs")
        result = analyze(stage4h4d.verify(ranking, queue, evaluation))
        write_json(directory / "summary.json", result)
        print(result["decisions"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.ranking, args.queue, args.evaluation, args.verify)
