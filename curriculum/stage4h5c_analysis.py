"""Pre-registered paired bootstrap and transfer diagnostics for the independent replication."""

import argparse
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np

from . import quota_diagnostics as q, stage4h4d_analysis as curves, stage4h5c
from .audit import read, require
from .records import REVISION, digest, experiment, write_json
from .stage4h4d import ARMS, GRID, job_key
from .stage4h5a import EVALUATION, SEEDS


PURPOSE = "stage4h5c-analysis"
CONTRASTS = ("fresh-hard", *EVALUATION["comparators"])


def draws():
    rng = np.random.default_rng(EVALUATION["bootstrap_seed"])
    return rng.integers(len(SEEDS), size=(EVALUATION["draws"], len(SEEDS)))


def interval(values, scale, indices):
    """Bootstrap integer differences, scaling only after summing complete seed draws."""
    samples = np.asarray(values, dtype=np.int64)[indices].sum(axis=1)
    lo, upper, hi = np.quantile(samples, [.025, .95, .975]) / (scale * len(values))
    return dict(mean=sum(values)/(scale*len(values)), ci95=[float(lo), float(hi)], upper95=float(upper))


def decision(middle, final, collision, indices):
    """Changes in counts at 150k and 200k. All earlier policies are shared."""
    n, m = EVALUATION["count"], len(SEEDS)
    require(all(len(v) == m and all(type(x) is int and abs(x) <= n for x in v)
                for v in (middle, final, collision)), "Expected paired count differences for eight seeds")
    # Five-point normalized trapezoid has weights (1, 2, 2, 2, 1)/8.
    units = [2*a+b for a, b in zip(middle, final)]
    auc = interval(units, 8*n, indices)
    risk = interval(collision, n, indices)
    wins = sum(x > 0 for x in units)
    gates = dict(direction=wins >= EVALUATION["positive_seeds_required"],
                 magnitude=Fraction(sum(units), 8*n*m) >= Fraction(str(EVALUATION["min_mean_delta"])),
                 lower=auc["ci95"][0] > EVALUATION["ci95_lower_strict_min"],
                 collision=Fraction(sum(collision), n*m) <=
                 Fraction(str(EVALUATION["max_mean_terminal_collision_increase"])))
    return dict(auc=auc, collision=risk, wins=wins, ties=units.count(0), losses=sum(x < 0 for x in units),
                arrival_150k=interval(middle, n, indices), arrival_200k=interval(final, n, indices),
                late_auc=interval(units, 4*n, indices),
                contributions=dict(at_150k=sum(middle)/(4*n*m), at_200k=sum(final)/(8*n*m)),
                leave_one_out={str(s): (sum(units)-u)/(8*n*(m-1)) for s, u in zip(SEEDS, units)},
                gates=gates, passed=all(gates.values()))


def pool_transitions(records):
    """Paired counts only. Never resample rows of the matrix as independent policies."""
    cells = np.asarray([r["cells"] for r in records], dtype=int).sum(axis=0)
    counts = {k: sum(r[k] for r in records) for k in ("both", "gained", "lost", "net")}
    require(counts["net"] == counts["gained"]-counts["lost"]
            and counts["net"] == cells[:, 0].sum()-cells[0].sum(), "Transition totals disagree")
    return dict(cells=cells.tolist(), **counts)


def analyze(rows):
    require(EVALUATION["primary"] == "normalized_arrival_auc_fresh_minus_hard"
            and tuple(EVALUATION["terminals"]) == q.EVENTS, "Unexpected decision protocol")
    result = curves.describe(rows, SEEDS, CONTRASTS)
    indices = draws()
    result["decisions"] = {}
    seeds = result["unseen"]["seeds"]
    for key in CONTRASTS:
        after, before = key.split("-")
        deltas = {k: [] for k in q.EVENTS}
        for seed in SEEDS:
            item = seeds[str(seed)]
            a, b = (item["arms"][arm] for arm in (before, after))
            require(a["n"] == b["n"] == EVALUATION["count"], "Unexpected held-out panel size")
            for event in q.EVENTS:
                diff = [v-u for u, v in zip(a["counts"][event], b["counts"][event])]
                require(diff[:3] == [0, 0, 0], "Unshared early checkpoint")
                deltas[event].append(diff)
            d = deltas[q.A][-1]
            require(curves.contrast(a, b)[0] == Fraction(2*d[3]+d[4], 8*a["n"]),
                    "AUC decomposition mismatch")
            item["contrasts"][key]["middle"] = q.matrix(*[
                rows[job_key(seed, "unseen", arm, 150000)] for arm in (before, after)])
        changes = list(zip(*deltas[q.A]))
        stats = decision(list(changes[3]), list(changes[4]), [x[-1] for x in deltas["Collision"]], indices)
        stats["terminal_rates"] = {event: interval([x[-1] for x in series], EVALUATION["count"], indices)
                                   for event, series in deltas.items()}
        stats["transitions"] = {
            time: pool_transitions([item["contrasts"][key][time] for item in seeds.values()])
            for time in ("middle", "terminal")}
        result["decisions"][key] = stats
    result["over_time"] = {
        arm: [pool_transitions([v["arms"][arm]["retention"]["transitions"][i] for v in seeds.values()])
              for i in range(2)] for arm in ARMS}
    return result


def run(ranking, registration, queue, evaluation, output=None):
    source = read(evaluation / "run.json")
    cfg = dict(seed=EVALUATION["bootstrap_seed"], device="cpu", training=list(SEEDS),
               protocol=EVALUATION, contrasts=list(CONTRASTS), grid=list(GRID), ranking=ranking.name,
               registration=registration.name, queue=queue.name, evaluation=evaluation.name,
               evaluation_sha256=digest(evaluation / "run.json"))
    inputs = read(evaluation / "scenarios.json")
    if output:
        meta = read(output / "run.json")
        require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
                and meta["git"]["upstream_sha"] == REVISION and meta["config"]["resolved"] == cfg
                and meta["command"]["simulation_argv"] == [] and read(output / "scenarios.json") == inputs
                and meta["config"]["split_manifest_sha256"] == digest(output / "scenarios.json"),
                "Changed analysis provenance")
        rows = stage4h5c.verify(ranking, registration, queue, evaluation)
        expected = analyze(rows)
        require(expected == read(output / "summary.json"), "Changed paired analysis")
        print("Verified all training sources, replay ledgers, bootstrap results and decisions.")
        return rows
    with experiment(PURPOSE, cfg, inputs, deviations=[
            "Offline analysis only. Resample paired training seeds on the fixed diagnostic panel.",
            "Do not combine with the prior two seeds. Common training A is diagnostic only."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(SEEDS), diagnostic=EVALUATION["seed"], bootstrap=cfg["seed"])
        write_json(directory / "run.json", meta)
        require(meta["config"]["scenario_file_hashes"] == source["config"]["scenario_file_hashes"],
                "Changed simulation inputs")
        result = analyze(stage4h5c.verify(ranking, registration, queue, evaluation))
        write_json(directory / "summary.json", result)
        for key, stats in result["decisions"].items():
            print(key, stats["auc"], stats["gates"], stats["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ranking", "registration", "queue", "evaluation"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.ranking, args.registration, args.queue, args.evaluation, args.verify)
