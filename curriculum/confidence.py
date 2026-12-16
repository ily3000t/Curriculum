"""Estimate cross-delay repeatability without using follow-up outcomes to form groups."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .audit import read, require
from .records import digest, experiment, write_json
from .stage4e1 import BEFORE, CONFIRM, CUT, HOLDOUT, LATER, SEEDS, load

BOOTSTRAP = 45102
RESAMPLES = 10000
NEW = CONFIRM + HOLDOUT


def cells(rows):
    grid = defaultdict(dict)
    for row in rows:
        cell = grid[row["sumo"]]
        key = (row["checkpoint"], row["stream"])
        require(key not in cell, "Duplicate policy and delay")
        cell[key] = row
    expected = {(t, r) for t in (BEFORE, CUT) for r in (0, *NEW)} | {(LATER, r) for r in HOLDOUT}
    require(grid and all(set(c) == expected for c in grid.values()), "Incomplete paired traffic")
    return list(grid.values())


def event(cell, outcome, stream):
    return (cell[BEFORE, stream]["outcome"] == "Arrived"
            and cell[CUT, stream]["outcome"] == outcome)


def hits(cell, outcome, streams):
    return sum(event(cell, outcome, r) for r in streams)


def rate(a, b):
    return a / b if b else None


def describe(group, outcome, streams):
    counts = [hits(c, outcome, streams) for c in group]
    n, trials = len(group), len(group)*len(streams)
    end = sum(c[CUT, r]["outcome"] == outcome for c in group for r in streams)
    recovered = [c[LATER, r]["outcome"] == "Arrived" for c in group for r in HOLDOUT
                 if event(c, outcome, r)]
    return dict(cases=n, events=sum(counts), trials=trials, rate=rate(sum(counts), trials),
                any=sum(x > 0 for x in counts), all=sum(x == len(streams) for x in counts),
                same_endpoint=end, later_arrivals=sum(recovered), later_trials=len(recovered))


def contrast(a, b, outcome, streams, rng):
    """Resample traffic within each source seed, retaining its entire set of streams."""
    result = dict(left=describe(a, outcome, streams), right=describe(b, outcome, streams),
                  difference=None, interval95=None, valid=0)
    if not a or not b:
        return result
    result["difference"] = result["left"]["rate"] - result["right"]["rate"]
    strata = defaultdict(list)
    for i, group in enumerate((a, b)):
        for cell in group:
            row = [0, 0, 0, 0]
            row[2*i:2*i+2] = [hits(cell, outcome, streams), len(streams)]
            strata[cell[CUT, 0]["seed"]].append(row)
    totals = np.zeros((RESAMPLES, 4), dtype=np.int64)
    for seed in sorted(strata):
        block = np.asarray(strata[seed])
        draws = rng.integers(len(block), size=(RESAMPLES, len(block)))
        totals += block[draws].sum(axis=1)
    x, n, y, m = totals[(totals[:, 1] > 0) & (totals[:, 3] > 0)].T
    if len(n):
        result.update(valid=len(n), interval95=np.quantile(x/n - y/m, [.025, .975]).tolist())
    return result


def cohorts(panel, outcome, rng):
    pool = [c for c in panel if c[CUT, 0]["outcome"] == outcome]
    candidates = [c for c in pool if event(c, outcome, 0)]
    ordinary = [c for c in pool if not event(c, outcome, 0)]
    confirmed = [c for c in candidates if hits(c, outcome, CONFIRM)]
    other = [c for c in candidates if not hits(c, outcome, CONFIRM)]
    cost = sum(c[CUT, r]["steps"] + (c[BEFORE, r]["steps"] if c[CUT, r]["outcome"] == outcome else 0)
               for c in candidates for r in CONFIRM)
    return dict(records=len(panel), reproduction=contrast(candidates, ordinary, outcome, NEW, rng),
                independent=contrast(confirmed, other, outcome, HOLDOUT, rng),
                confirmation_steps=cost)


def slices(panel):
    return {str(s): [c for c in panel if c[CUT, 0]["seed"] == s] for s in SEEDS} | {
        "4d": [c for c in panel if c[CUT, 0]["seed"] in (37, 59)], "all": panel}


def analyze(rows):
    rng = np.random.default_rng(BOOTSTRAP)
    result = {}
    for name, group in slices(cells(rows)).items():
        selected = [c for c in group if c[CUT, 0]["train_outcome"] == "Collision"]
        result[name] = dict(screened=cohorts(selected, "Collision", rng),
                            full=cohorts(group, "Collision", rng))
    return result


def analysis(source, purpose, calculate, seed, settings=None):
    rows = load(source)
    manifest = read(source / "run.json")
    cfg = dict(seed=seed, source=source.name, source_git=manifest["git"], resamples=RESAMPLES,
               training_seeds=list(SEEDS), input_sha256=digest(source / "run.json"),
               settings=settings or {})
    with experiment(purpose, cfg, read(source / manifest["config"]["split_manifest_path"]),
                    deviations=["Offline analysis only. No new simulation or training."]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training_sources=list(SEEDS), bootstrap=seed)
        write_json(directory / "summary.json", calculate(rows))


def verify(directory, purpose, calculate, seed, settings=None):
    manifest = read(directory / "run.json")
    config = manifest["config"]
    cfg = config["resolved"]
    source = directory.parent / cfg["source"]
    sm = read(source / "run.json")
    require(manifest["purpose"] == purpose and manifest["status"] == "completed"
            and cfg["seed"] == seed and cfg["resamples"] == RESAMPLES and cfg["settings"] == (settings or {})
            and digest(source / "run.json") == cfg["input_sha256"] and cfg["source_git"] == sm["git"]
            and digest(directory / config["split_manifest_path"]) == config["split_manifest_sha256"]
            == sm["config"]["split_manifest_sha256"], "Changed analysis or source")
    result = calculate(load(source))
    require(result == read(directory / "summary.json"), "Analysis differs from recorded summary")
    return result


def cli(purpose, calculate, seed, settings=None):
    parser = argparse.ArgumentParser(description=purpose)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = args.directory.resolve(strict=True)
    if args.verify:
        verify(path, purpose, calculate, seed, settings)
        print("Verified", path)
    else:
        analysis(path, purpose, calculate, seed, settings)


if __name__ == "__main__":
    cli("stage4e1-confidence", analyze, BOOTSTRAP)
