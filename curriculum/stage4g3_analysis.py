"""Paired failure transitions on the two separate 4G.3 development panels."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from . import quota_diagnostics as q, stage4f, stage4g3, stage4g_offline
from .audit import lines, read, require
from .records import REVISION, digest, experiment, write_json

PURPOSE = "stage4g3-analysis"
BANDS = ((0,), (1, 2), (3, 4, 5, 6))


def estimate(values):
    if None in values:
        return None
    n = len(values)
    indices = np.random.default_rng(stage4f.BOOTSTRAP_SEED).integers(n, size=(stage4f.DRAWS, n))
    return dict(mean=mean(values), **stage4f.bootstrap(values, indices))


def compare(pairs):
    """Keep the row-to-column transition direction for both methods and time."""
    per_seed = {str(s): q.matrix(before, after) for s, (before, after) in pairs.items()}
    sizes = {len(before) for before, _ in pairs.values()}
    require(len(sizes) == 1 and min(sizes) > 0, "Unbalanced panels")
    cells = np.array([v["cells"] for v in per_seed.values()])
    # Column marginals minus row marginals, conditional on a fixed panel.
    differences = (cells.sum(axis=1) - cells.sum(axis=2)) / min(sizes)
    rates = {event: estimate(values.tolist()) for event, values in zip(q.EVENTS, differences.T)}
    costs = {k: estimate([v[k] for v in per_seed.values()]) for k in ("paired_seconds", "paired_jerk")}
    return dict(cells=cells.sum(axis=0).tolist(), rate_delta=rates, **costs, seeds=per_seed,
                **{k: sum(v[k] for v in per_seed.values()) for k in ("gained", "lost", "net", "both")})


def cohort(grid, methods):
    first, last = stage4g3.BUDGETS
    time = {m: compare({s: (v[m, first], v[m, last]) for s, v in grid.items()}) for m in methods}
    cross = {}
    for t in (first, last):
        cross[str(t)] = {
            f"{b}-{a}": compare({s: (v[a, t], v[b, t]) for s, v in grid.items()})
            for a, b in combinations(methods, 2)}
    return dict(over_time=time, across_methods=cross)


def persistence(original, replication, budget):
    """Group traffic only by original Hard failures, then score other training seeds."""
    def failures(batch):
        return np.array([[r["outcome"] != q.A for r in grid["hard", budget]] for grid in batch.values()])

    counts = failures(original).sum(axis=0)
    target = failures(replication)
    require(len(original) == 6 and counts.size == target.shape[1], "Unexpected traffic groups")
    bands, rates = [], []
    for band in BANDS:
        subset = target[:, np.isin(counts, band)]
        n = subset.shape[1]
        rates.append(subset.mean(axis=1) if n else None)
        bands.append(dict(traffic=n, failures=int(subset.sum()), total=int(subset.size),
                          by_seed=dict(zip(map(str, replication), subset.sum(axis=1).tolist()))))
    delta = None if any(r is None for r in (rates[0], rates[-1])) else estimate(
        (rates[-1] - rates[0]).tolist())
    return dict(bands=bands, high_minus_zero=delta)


def panel(jobs, rows, cases):
    grids = {name: {} for name in stage4g3.METHODS}
    for key, job in jobs.items():
        batch = rows[key]
        require(len(batch) == len(cases) and all(all(r[k] == v for k, v in c.items())
                for r, c in zip(batch, cases)), "Panel identity mismatch")
        seed = grids[job["cohort"]].setdefault(job["seed"], {})
        slot = job["method"], job["budget"]
        require(slot not in seed, "Duplicate checkpoint")
        seed[slot] = batch
    result = {name: cohort(grids[name], methods) for name, methods in stage4g3.METHODS.items()}
    result["persistence"] = {str(t): persistence(grids["4f"], grids["4g1"], t)
                             for t in stage4g3.BUDGETS}
    return result


def analyze(pilots, traffic):
    cfg, rows = stage4g3.verify(*pilots, traffic)
    jobs = cfg["jobs"]
    old = {}
    for key, job in jobs.items():
        file = pilots[0].parent / job["run_id"] / f"validation-{job['budget']}/episodes-84.jsonl"
        require(digest(file) == job["validation_sha256"], "Changed validation input")
        old[key] = lines(file)
    return dict(events=list(q.EVENTS), diagnostic=panel(jobs, rows, stage4g3.panel()),
                validation=panel(jobs, old, stage4g_offline.manifest_cases()))


def configuration(pilots, traffic):
    return dict(seed=stage4f.BOOTSTRAP_SEED, draws=stage4f.DRAWS, unit="training_seed",
                validation=84, diagnostic=stage4g3.TRAFFIC, budgets=list(stage4g3.BUDGETS),
                bands=list(map(list, BANDS)), pilots=[p.name for p in pilots], traffic=traffic.name,
                manifest_sha256=digest(traffic / "run.json"))


def run(pilots, traffic, output=None):
    cfg = configuration(pilots, traffic)
    cases = stage4g_offline.manifest_cases() + stage4g3.panel()
    if output:
        meta = read(output / "run.json")
        inputs = output / "scenarios.json"
        require(meta["status"] == "completed" and meta["purpose"] == PURPOSE
                and meta["git"]["upstream_sha"] == REVISION and not meta["git"]["dirty"]
                and meta["config"]["resolved"] == cfg and meta["command"]["simulation_argv"] == []
                and meta["config"]["split_manifest_sha256"] == digest(inputs) and read(inputs) == cases,
                "Changed analysis manifest")
        require(read(output / "summary.json") == analyze(pilots, traffic), "Changed paired analysis")
        print("Verified both cohorts and panels, seed intervals and paired transitions.")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Offline analysis, no training or final test. No five-point AUC on the two-point panel.",
            "Exploratory recurrence groups use original Hard failures at the same budget."
    ]) as (path, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(validation=84, diagnostic=stage4g3.TRAFFIC, bootstrap=cfg["seed"])
        write_json(path / "summary.json", analyze(pilots, traffic))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replication", type=Path)
    parser.add_argument("traffic", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    sources = [p.resolve(strict=True) for p in (args.original, args.replication, args.traffic)]
    run(sources[:2], sources[2], args.verify)
