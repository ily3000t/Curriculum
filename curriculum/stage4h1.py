"""Reconstruct training resets and test a frozen traffic risk score on new Hard policies."""

import argparse
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

from . import initial_risk as risk, stage4g3
from .audit import lines, read, require
from .darom import TERMINALS, open_env
from .records import REVISION, digest, experiment, initialize_rng, scenario, write_json

PURPOSE = "stage4h1-initial-risk"


def completed(ledger, seed):
    """Discard the crossing episode at 100k and any unfinished final reset."""
    end = 0
    for i, (start, terminal) in enumerate(zip(ledger[::2], ledger[1::2])):
        case = scenario("train", seed, "hard", i)
        require(start["case"] == case and terminal["index"] == i and terminal["outcome"] in TERMINALS
                and 0 < terminal["steps"] <= 2010, "Mismatched training episode")
        begin, end = end, end + terminal["steps"]
        if begin >= 100000 and end <= 200000:
            yield case, int(terminal["outcome"] != "Arrived")


def inputs(pilots, traffic):
    source, rows = stage4g3.verify(*pilots, traffic)
    files, training = {}, []
    targets = {str(t): {} for t in stage4g3.BUDGETS}
    for key, job in source["jobs"].items():
        if job["method"] != "hard":
            continue
        seed, budget = job["seed"], job["budget"]
        if job["cohort"] == "4f" and budget == 200000:
            file = pilots[0].parent / job["run_id"] / "training.jsonl"
            files[job["run_id"]] = digest(file)
            training.extend(completed(lines(file), seed))
        if job["cohort"] == "4g1":
            targets[str(budget)][seed] = [r["outcome"] != "Arrived" for r in rows[key]]
    train, labels = zip(*training)
    cases = list(train) + stage4g3.panel()
    require(len(files) == 6 and all(len(t) == 8 for t in targets.values())
            and len({c["sumo"] for c in cases}) == len(cases), "Split overlap or incomplete cohort")
    hashes = [r["initial_observation"] for r in next(iter(rows.values()))]
    cfg = dict(seed=risk.SEED, draws=risk.DRAWS, penalty=risk.PENALTY, training_files=files,
               cohorts=source["cohorts"], traffic=traffic.name, traffic_sha256=digest(traffic / "run.json"),
               backend="libsumo", delay_mode="uniform", max_delay=20, safety=False, device="cpu",
               training_window=[100000, 200000], diagnostic=stage4g3.TRAFFIC, budgets=list(stage4g3.BUDGETS))
    return cfg, cases, labels, targets, hashes


def reset_batch(directory, batch):
    initialize_rng(risk.SEED)
    result = []
    with (directory / f"reset-{batch[0]['sumo']}.log").open("x") as log, redirect_stdout(log), \
            open_env(directory) as env:
        for case in batch:
            obs, _ = env.reset(options={"case": case})
            result.append(dict(case=case, observation=hashlib.sha256(obs.tobytes()).hexdigest(),
                               steps=env.session.steps, features=risk.features(obs)))
    return result


def analyze(cases, labels, targets, hashes, records):
    require([r["case"] for r in records] == cases and
            [r["observation"] for r in records[len(labels):]] == hashes,
            "Reset ordering or diagnostic observation changed")
    rows = [r["features"] for r in records]
    train, test = rows[:len(labels)], rows[len(labels):]
    model = risk.fit(train, labels)
    scores = risk.predict(model, test)
    results = {t: risk.evaluate(scores, outcomes) for t, outcomes in targets.items()}
    baseline = {t: risk.evaluate([v["visible"] for v in test], outcomes) for t, outcomes in targets.items()}
    checks = risk.decision(results["150000"], results["200000"])
    return dict(training=len(train), training_failures=sum(labels), diagnostic=len(test),
                reset_steps=sum(r["steps"] for r in records), control_steps=0,
                model=model, ranking=results, visible_count=baseline, criteria=checks,
                proceed=all(checks.values()))


def run(pilots, traffic, workers, output=None):
    cfg, cases, labels, targets, hashes = inputs(pilots, traffic)
    if output:
        meta = read(output / "run.json")
        file = output / "features.json"
        config = meta["config"]
        require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
                and meta["git"]["upstream_sha"] == REVISION
                and config["resolved"] == dict(cfg, workers=config["resolved"]["workers"])
                and digest(output / "scenarios.json") == config["split_manifest_sha256"]
                and read(output / "scenarios.json") == cases and digest(file) == config["features_sha256"],
                "Changed feature inputs")
        require(analyze(cases, labels, targets, hashes, read(file)) == read(output / "summary.json"),
                "Changed initial risk results")
        print("Verified historical cohorts, frozen features, paired scores and decision.")
        return
    require(1 <= workers <= 12, "Expected 1 to 12 workers")
    with experiment(PURPOSE, dict(cfg, workers=workers), cases, deviations=[
            "Reset only, no actions or policy training. Historical stochastic training labels.",
            "Diagnostic panel only for scoring. No validation or held-out test fitting."
    ]) as (directory, meta):
        require(meta["config"]["scenario_file_hashes"] ==
                read(traffic / "run.json")["config"]["scenario_file_hashes"], "SUMO inputs changed")
        meta["seeds"].update(bootstrap=risk.SEED, diagnostic=stage4g3.TRAFFIC,
                             training_sources=cfg["cohorts"]["4f"]["design"]["seeds"])
        groups = [cases[i::workers] for i in range(workers)]
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(reset_batch, directory, batch) for batch in groups]
            by_id = {r["case"]["sumo"]: r for f in futures for r in f.result()}
        records = [by_id[case["sumo"]] for case in cases]
        path = directory / "features.json"
        write_json(path, records)
        meta["config"]["features_sha256"] = digest(path)
        write_json(directory / "summary.json", analyze(cases, labels, targets, hashes, records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replication", type=Path)
    parser.add_argument("traffic", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.original, args.replication, args.traffic)]
    run(paths[:2], paths[2], args.workers, args.verify)
