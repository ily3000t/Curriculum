"""Pair distinct Hard training resets under the frozen first-observation risk model."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import initial_risk as risk, stage4h1, stage4h2
from .audit import read, require
from .records import REVISION, digest, experiment, scenario, write_json

PURPOSE = "stage4h4a-pairing"
SEEDS = (613, 617)
START, SIZE = 50000, 1024
MATCH_SEED = 48401
BANDS = ("low", "middle", "high")
TOLERANCE, COVERAGE = .02, .90


def cases(seed):
    return [scenario("train", seed, "hard", i) for i in range(START, START + SIZE)]


def configuration(ranking, workers):
    summary, features = ranking / "summary.json", ranking / "features.json"
    meta = read(ranking / "run.json")
    require(meta["status"] == "completed" and meta["purpose"] == stage4h1.PURPOSE
            and digest(summary) == stage4h2.SUMMARY and digest(features) == stage4h2.FEATURES,
            "Expected the frozen 4H.1 ranking and features")
    model = read(summary)["model"]
    train = [r["features"] for r in read(features) if r["case"]["split"] == "train"]
    thresholds = np.quantile(risk.predict(model, train), [1/3, 2/3]).tolist()
    return dict(seed=MATCH_SEED, seeds=list(SEEDS), start=START, size=SIZE, workers=workers,
                threshold=thresholds, tolerance=TOLERANCE, min_coverage=COVERAGE,
                device="cpu", backend="libsumo", safety=False, delay_mode="uniform", max_delay=20,
                ranking=ranking.name, model=model, summary_sha256=stage4h2.SUMMARY,
                features_sha256=stage4h2.FEATURES, scenarios=meta["config"]["scenario_file_hashes"])


def match(scores, tiers, z, fingerprints, seed):
    """Greedy nearest neighbour within a score caliper, without replacement."""
    rng = np.random.default_rng([MATCH_SEED, seed])
    order = np.argsort(scores, kind="stable")
    free = np.ones(len(order), dtype=bool)
    pairs = []
    for i in order:
        if not free[i]:
            continue
        free[i] = False
        eligible = np.flatnonzero(free & (tiers == tiers[i]) &
                                  (np.abs(scores - scores[i]) <= TOLERANCE) &
                                  (fingerprints != fingerprints[i]))
        if len(eligible):
            distances = np.square(z[eligible] - z[i]).sum(axis=1)
            j = eligible[distances.argmin()]
            free[j] = False
            a, b = (i, j) if rng.integers(2) else (j, i)
            pairs.append(dict(a=int(a), b=int(b), band=BANDS[tiers[i]]))
    rng.shuffle(pairs)
    return pairs


def describe(values):
    return dict(mean=float(np.mean(values)), p95=float(np.quantile(values, .95)), max=float(max(values)))


def balance(pairs, z, rows):
    a = np.array([p["a"] for p in pairs])
    b = np.array([p["b"] for p in pairs])
    diff = z[a] - z[b]
    result = dict(rms=describe(np.sqrt(np.mean(diff**2, axis=1))),
                  max_mean_shift=float(np.abs(diff.mean(axis=0)).max()))
    for key in ("visible", "target_count", "inner_count"):
        values = np.array([r["features"][key] for r in rows])
        result[key] = describe(np.abs(values[a] - values[b]))
    features = [r["features"] for r in rows]
    for direction in ("target_front", "target_rear", "inner_front", "inner_rear"):
        gaps = []
        for i, j in zip(a, b):
            if features[i][direction+"_seen"] and features[j][direction+"_seen"]:
                gaps.append([abs(features[i][direction+k] - features[j][direction+k]) for k in ("_dx", "_dv")])
        result[direction] = dict(both=len(gaps), dx=describe([x for x, _ in gaps]) if gaps else None,
                                 dv=describe([v for _, v in gaps]) if gaps else None)
    return result


def analyze_pool(rows, cfg, seed):
    return analyze_prefix(rows, cfg, seed, SIZE)


def analyze_prefix(rows, cfg, seed, size):
    """Replay the same matcher on an ordered training prefix for offline cost analysis."""
    require(0 < size <= SIZE and len(rows) == size and
            [r["case"] for r in rows] == cases(seed)[:size] and all(r["steps"] > 0 for r in rows),
            "Changed training split or reset steps")
    model = cfg["model"]
    features = [r["features"] for r in rows]
    scores = risk.predict(model, features)
    tiers = np.searchsorted(cfg["threshold"], scores, side="right")
    cols = [k for k in model["columns"] if k not in model["constants"]]
    scales = dict(zip(model["columns"], model["scale"]))
    z = np.array([[f[k]/scales[k] for k in cols] for f in features])
    require(np.isfinite(z).all() and np.isfinite(scores).all(), "Nonfinite traffic features")
    ids = np.array([r["observation"] for r in rows])
    pairs = match(scores, tiers, z, ids, seed)
    used, gaps = set(), []
    for pair in pairs:
        a, b = pair["a"], pair["b"]
        gap = abs(float(scores[a] - scores[b]))
        require(a != b and not used.intersection((a, b)) and ids[a] != ids[b]
                and BANDS[tiers[a]] == pair["band"] == BANDS[tiers[b]] and gap <= TOLERANCE,
                "Invalid pair or traffic reuse")
        used.update((a, b))
        gaps.append(gap)
    groups = {}
    random_pairs = []
    rng = np.random.default_rng([MATCH_SEED, seed, 1])
    for name in BANDS:
        same = [p for p in pairs if p["band"] == name]
        count = int(np.sum(tiers == BANDS.index(name)))
        groups[name] = dict(candidates=count, pairs=len(same), coverage=2*len(same)/count if count else 0.)
        shuffled = rng.permutation([i for p in same for i in (p["a"], p["b"])])
        random_pairs.extend(dict(a=i, b=j) for i, j in zip(shuffled[::2], shuffled[1::2]))
    summary = dict(candidates=len(rows), pairs=len(pairs), coverage=len(used)/len(rows),
                   unmatched=len(rows)-len(used), groups=groups, gap=describe(gaps) if gaps else None,
                   reset_steps=sum(r["steps"] for r in rows), control_steps=0,
                   unused_reset_steps=sum(r["steps"] for i, r in enumerate(rows) if i not in used),
                   matched=balance(pairs, z, rows) if pairs else None,
                   random_within_band=balance(random_pairs, z, rows) if pairs else None,
                   passed=all(g["coverage"] >= COVERAGE for g in groups.values()))
    return dict(scores=scores.tolist(), pairs=pairs), summary


def analyze(cfg, records):
    expected = [c for seed in SEEDS for c in cases(seed)]
    require([r["case"] for r in records] == expected, "Unexpected candidate ledger")
    evaluation = ([scenario("validation", 84, "hard", i) for i in range(51)] +
                  [scenario("diagnostic", s, "hard", i) for s in (470, 471) for i in range(100)])
    for key in ("sumo", "behavior", "delay"):
        values = {c[key] for c in expected}
        require(len(values) == len(expected) and values.isdisjoint(c[key] for c in evaluation),
                "Training stream repeated or overlapped an evaluation panel")
    pools, summaries = {}, {}
    for i, seed in enumerate(SEEDS):
        pools[str(seed)], summaries[str(seed)] = analyze_pool(records[i*SIZE:(i+1)*SIZE], cfg, seed)
    return pools, dict(pools=summaries, passed=all(s["passed"] for s in summaries.values()))


def verify(ranking, directory):
    meta = read(directory / "run.json")
    config = meta["config"]
    cfg = config["resolved"]
    require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
            and meta["git"]["upstream_sha"] == REVISION and cfg == configuration(ranking, cfg["workers"])
            and cfg["scenarios"] == config["scenario_file_hashes"], "Changed risk pairing design")
    for name, key in (("scenarios", "split_manifest"), ("resets", "resets"), ("pairs", "pairs")):
        require(digest(directory / (name+".json")) == config[key+"_sha256"], "Changed "+name)
    records = read(directory / "resets.json")
    pools, summary = analyze(cfg, records)
    require(read(directory / "scenarios.json") == [r["case"] for r in records]
            and read(directory / "pairs.json") == pools and read(directory / "summary.json") == summary,
            "Changed pairing, coverage or balance")
    return pools, records, summary


def run(ranking, workers):
    require(1 <= workers <= 12, "Expected 1 to 12 workers")
    cfg = configuration(ranking, workers)
    inputs = [c for seed in SEEDS for c in cases(seed)]
    with experiment(PURPOSE, cfg, inputs, deviations=[
            "Training resets only. No driving actions, optimization or evaluation outcomes.",
            "Risk scores are uncalibrated. Coverage includes unmatched candidates."
    ]) as (directory, meta):
        require(meta["config"]["scenario_file_hashes"] == cfg["scenarios"], "Changed SUMO files")
        meta["seeds"].update(train=list(SEEDS), pairing=MATCH_SEED, reset=risk.SEED)
        start = time.perf_counter()
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            batches = [pool.submit(stage4h1.reset_batch, directory, inputs[i::workers]) for i in range(workers)]
            records = sorted((r for f in batches for r in f.result()), key=lambda r: r["case"]["sumo"])
        boundary = time.perf_counter()
        pools, report = analyze(cfg, records)
        meta["seconds"] = dict(reset_with_workers=boundary-start, scoring_matching_audit=time.perf_counter()-boundary)
        for name, data in (("resets", records), ("pairs", pools)):
            file = directory / f"{name}.json"
            write_json(file, data)
            meta["config"][name+"_sha256"] = digest(file)
        write_json(directory / "summary.json", report)
        print("Pairing gate:", report["passed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified pairing gate:", verify(args.ranking, args.verify)[2]["passed"])
    else:
        run(args.ranking, args.workers)
