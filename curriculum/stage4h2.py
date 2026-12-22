"""Transfer the frozen 4H.1 ranking and compare natural learning across risk strata."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import initial_risk as risk, stage4a, stage4g, stage4g_offline, stage4h1
from .audit import lines, read, require
from .evaluate import evaluate_group
from .records import REVISION, digest, experiment, scenario, simulation_args, write_json

PURPOSE = "stage4h2-transfer"
TRAFFIC = 471
BUDGETS = (100000, 150000, 200000)
SEED = 48201
DRAWS = 10000
SUMMARY = "226ffca49b907a72f78ea83b5f1809b66777dea56ac037699868622c3246576d"
FEATURES = "10dd1342048d6794534a571c7453e1cb644319c5a49eab9e38c2cc5e9626a316"


def panel():
    return [scenario("diagnostic", TRAFFIC, "hard", i) for i in range(100)]


def sources(pilot, ranking):
    summary, records = ranking / "summary.json", ranking / "features.json"
    meta = read(ranking / "run.json")
    cohort = stage4g_offline.configuration(pilot, replication=True)
    require(meta["purpose"] == stage4h1.PURPOSE and meta["status"] == "completed"
            and meta["config"]["resolved"]["cohorts"]["4g1"] == cohort
            and digest(summary) == SUMMARY and digest(records) == FEATURES, "Expected frozen 4H.1 outputs")
    model = read(summary)["model"]
    train = [r["features"] for r in read(records) if r["case"]["split"] == "train"]
    thresholds = np.quantile(risk.predict(model, train), [1/3, 2/3]).tolist()
    seeds = stage4g.verify(pilot)["seeds"]
    jobs = {}
    for s, data in seeds.items():
        path = pilot.parent / data["arms"]["hard"]["run_id"]
        cfg = read(path / "run.json")["config"]
        for point in read(path / "curve.json")[-3:]:
            t = point["budget"]
            require(t in BUDGETS and point["training_steps"] == t, "Unexpected Hard budget")
            jobs[f"{s}-{t}"] = dict(seed=int(s), budget=t, run_id=path.name,
                                     sha256=point["checkpoint_sha256"], scenarios=cfg["scenario_file_hashes"])
    require(len(jobs) == len(BUDGETS)*len(stage4g.SEEDS), "Missing policy")
    return dict(seed=TRAFFIC, device="cpu", backend="libsumo", delay_mode="uniform", max_delay=20,
                deterministic=True, safety=False, cohort=cohort, jobs=jobs, thresholds=thresholds,
                ranking=ranking.name, ranking_sha256=SUMMARY, features_sha256=FEATURES, model=model,
                bootstrap=SEED, draws=DRAWS, ranking_seed=risk.SEED, ranking_draws=risk.DRAWS)


def progress(arrivals, bands, draws=DRAWS):
    """Input axes are training seed, traffic and budget. Keep paired seeds across strata."""
    x = np.asarray(arrivals, dtype=int)
    n, m, k = x.shape
    require(k == 3 and len(bands) == m and np.isin(x, [0, 1]).all()
            and np.isin(bands, [0, 1, 2]).all(), "Invalid progress panel")
    rng = np.random.default_rng(SEED)
    seed_ids = rng.integers(n, size=(draws, n))
    groups, deltas, sampled = {}, [], []
    for i, name in enumerate(("low", "middle", "high")):
        subset = x[:, np.asarray(bands) == i, :]
        size = subset.shape[1]
        if size == 0:
            return dict(groups=groups, contrast=None, sufficient=False)
        before, mid, after = subset.transpose(2, 0, 1)
        delta = after - before
        gain = int((delta == 1).sum())
        missed = int((before == 0).sum())
        groups[name] = dict(traffic=size, total=n*size, arrivals=subset.sum(axis=(0, 1)).tolist(),
                            gained=gain, lost=int((delta == -1).sum()), net=float(delta.mean()),
                            recovered=gain/missed if missed else None, failed_at_start=missed,
                            persistent_failure=int((subset.sum(axis=2) == 0).sum()),
                            sustained_gain=int(((before == 0) & (mid == 1) & (after == 1)).sum()))
        deltas.append(delta.mean(axis=1))
        # Each row is one shared resample of this stratum's traffic.
        weights = rng.multinomial(size, np.full(size, 1/size), size=draws)
        per_seed = weights @ delta.T / size
        sampled.append(np.take_along_axis(per_seed, seed_ids, axis=1).mean(axis=1))
    diff = deltas[2] - deltas[0]
    return dict(groups=groups, sufficient=all(g["traffic"] >= 10 for g in groups.values()),
                contrast=dict(mean=float(diff.mean()), seeds=diff.tolist(), positive=int((diff > 0).sum()),
                              ci95=np.quantile(sampled[2] - sampled[0], [.025, .975]).tolist()))


def analyze(directory, meta):
    config = meta["config"]
    cfg = config["resolved"]
    file = directory / "resets.json"
    require(digest(file) == config["resets_sha256"] and config["ledgers"].keys() == cfg["jobs"].keys(),
            "Changed initial observations or incomplete ledgers")
    resets = read(file)
    cases = panel()
    require([r["case"] for r in resets] == cases, "Changed transfer traffic")
    initial = {r["case"]["sumo"]: r["observation"] for r in resets}
    features = [r["features"] for r in resets]
    scores = risk.predict(cfg["model"], features)
    bands = np.searchsorted(cfg["thresholds"], scores, side="right")
    failures = {str(t): {} for t in BUDGETS}
    steps = 0
    for name, job in cfg["jobs"].items():
        file = directory / name / f"episodes-{TRAFFIC}.jsonl"
        require(digest(file) == config["ledgers"][name] and job["scenarios"] == config["scenario_file_hashes"],
                "Changed transfer ledger or SUMO inputs")
        batch = lines(file)
        stage4a.validate_block(cases, batch, initial)
        failures[str(job["budget"])][job["seed"]] = [r["outcome"] != "Arrived" for r in batch]
        steps += sum(r["steps"] for r in batch)
    results = {t: risk.evaluate(scores, grid) for t, grid in failures.items()}
    count = [r["visible"] for r in features]
    reference = {t: risk.evaluate(count, grid) for t, grid in failures.items()}
    criteria = risk.decision(results["150000"], results["200000"])
    success = np.logical_not([[failures[str(t)][s] for t in BUDGETS] for s in stage4g.SEEDS])
    changes = progress(success.transpose(0, 2, 1), bands)
    diff = changes["contrast"]
    candidate = bool(all(criteria.values()) and changes["sufficient"] and diff
                     and diff["ci95"][0] > 0 and diff["positive"] > len(stage4g.SEEDS)/2)
    return dict(episodes=len(cases)*len(cfg["jobs"]), control_steps=steps, training_seeds=stage4g.SEEDS,
                thresholds=cfg["thresholds"], ranking=results, visible_count=reference,
                transfer=criteria, progress=changes, high_risk_candidate=candidate)


def run(pilot, ranking, workers, output=None):
    cfg = sources(pilot, ranking)
    cases = panel()
    if output:
        meta = read(output / "run.json")
        require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
                and meta["git"]["upstream_sha"] == REVISION
                and meta["config"]["resolved"] == dict(cfg, workers=meta["config"]["resolved"]["workers"])
                and digest(output / "scenarios.json") == meta["config"]["split_manifest_sha256"]
                and read(output / "scenarios.json") == cases, "Changed transfer inputs")
        require(read(output / "summary.json") == analyze(output, meta), "Changed transfer result")
        print("Verified frozen transfer, new traffic, progress and decision.")
        return
    require(1 <= workers <= 12, "Expected 1 to 12 workers")
    with experiment(PURPOSE, dict(cfg, workers=workers), cases, deviations=[
            "Fresh diagnostic traffic only. No policy updates, holdout or new training seeds.",
            "Natural learning differences do not measure the benefit of preferential sampling."
    ]) as (directory, meta):
        require(all(j["scenarios"] == meta["config"]["scenario_file_hashes"] for j in cfg["jobs"].values()),
                "SUMO inputs changed")
        meta["seeds"].update(training_sources=stage4g.SEEDS, bootstrap=SEED, ranking=risk.SEED,
                             reset=risk.SEED, diagnostic=TRAFFIC)
        meta["command"]["simulation_argv"].extend(
            simulation_args(c, directory / name) for name in cfg["jobs"] for c in cases)
        ledgers = meta["config"]["ledgers"] = {}
        write_json(directory / "run.json", meta)
        file = directory / "resets.json"
        write_json(file, stage4h1.reset_batch(directory, cases))
        meta["config"]["resets_sha256"] = digest(file)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            jobs = {}
            for name, job in cfg["jobs"].items():
                folder = directory / name
                folder.mkdir()
                path = pilot.parent / job["run_id"] / f"budget-{job['budget']}.zip"
                require(digest(path) == job["sha256"], "Changed Hard checkpoint")
                jobs[pool.submit(evaluate_group, folder, cfg, cases, path)] = name
            for i, future in enumerate(as_completed(jobs), 1):
                name = jobs[future]
                require(len(future.result()) == len(cases), "Incomplete evaluation")
                ledgers[name] = digest(directory / name / f"episodes-{TRAFFIC}.jsonl")
                print(f"Completed {i}/{len(jobs)}: {name}", flush=True)
        write_json(directory / "summary.json", analyze(directory, meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.pilot.resolve(strict=True), args.ranking.resolve(strict=True), args.workers, args.verify)
