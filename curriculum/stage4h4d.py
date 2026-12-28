"""Evaluate the frozen 4H.4C policies on paired unseen traffic and common training A cases."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import stage4a, stage4g3, stage4h4c
from .audit import lines, read, require
from .evaluate import evaluate_group
from .matched_traffic import ARMS
from .model import checkpoint_info
from .records import REVISION, digest, experiment, simulation_args, write_json
from .trial_protocol import EVALUATION, PILOT, SEEDS, panel

PURPOSE = "stage4h4d-transfer"
GRID = (0, 50000, 100000, 150000, 200000)


def common_ids(report):
    def ids(arm):
        return {e["pair"] for e in report["arms"][arm]["second_events"]}
    common = sorted(ids("replay") & ids("fresh"))
    require(len(common) == sum(b["common"] for b in report["common_pairs"].values()) > 0,
            "Wrong training-only subset")
    return common


def job_key(seed, group, arm, t):
    return f"{seed}-{group}-{'hard' if t <= 100000 else arm}-{t}"


def sources(ranking, queue):
    entry = read(queue / "queue.json")
    require(entry["status"] == "completed" and entry["verified"] == entry["seeds"] == [PILOT, *SEEDS]
            and entry["arms"] == list(ARMS) and entry["gate"]["passed"], "Unverified training queue")
    gate = queue.parent / entry["runs"][str(PILOT)]
    require(entry["gate"]["run"] == gate.name and digest(gate / "run.json") == entry["gate"]["sha256"]
            and digest(gate / "summary.json") == entry["gate"]["summary_sha256"], "Changed pilot")
    reports = {}
    for seed in SEEDS:
        folder = queue.parent / entry["runs"][str(seed)]
        reports[seed] = stage4h4c.verify(ranking, folder, seed, entry["commit_sha"])
        require(read(folder / "run.json")["pilot_evidence"] == entry["gate"], "Changed pilot evidence")
    return paired_sources(queue, entry, reports, EVALUATION, panel(), "stage4h4d")


def paired_sources(queue, entry, reports, evaluation, unseen, phase):
    """Bind each verified seed to the same held-out panel and its own common originals."""
    groups, jobs, hashes, training = {"unseen": unseen}, {}, {}, {}
    for seed, report in reports.items():
        folder = queue.parent / entry["runs"][str(seed)]
        meta = read(folder / "run.json")
        cfg = meta["config"]["resolved"]
        require(meta["queue"] == queue.name and cfg["evaluation"] == evaluation
                and tuple(cfg["grid"]) == GRID, "Changed trial design")
        indices = common_ids(report)
        pairs = [cfg["pairs"][i] for i in indices]
        seen = f"seen-{seed}"
        groups[seen] = [dict(p["a"], phase=phase) for p in pairs]
        hashes.update({str(p["a"]["sumo"]): p["first_hash"] for p in pairs})
        training[str(seed)] = dict(run=folder.name, sha256=digest(folder / "run.json"), common=indices,
                                   scenarios=meta["config"]["scenario_file_hashes"])
        for arm in ARMS:
            for t in GRID:
                if t <= cfg["prefix"] and arm != "hard":
                    continue
                item = meta["jobs"][arm]["checkpoints"][str(t)]
                file = folder / arm / f"budget-{t}.zip"
                header = checkpoint_info(file)
                require(header["seed"] == seed and header["num_timesteps"] == t and digest(file) == item["sha256"],
                        "Changed checkpoint")
                for group in ("unseen", seen):
                    jobs[job_key(seed, group, arm, t)] = dict(
                        group=group, seed=seed, arm=arm, step=t, sha256=item["sha256"], policy=item["policy"])
    cases = [case for batch in groups.values() for case in batch]
    require(len({c["sumo"] for c in cases}) == len(cases), "Overlapping panel and training traffic")
    return dict(seed=evaluation["seed"], device="cpu", evaluation=evaluation, backend="libsumo",
                safety=False, delay_mode="uniform", groups=groups, training=training, initial=hashes,
                jobs=jobs, queue=queue.name, queue_sha256=digest(queue / "queue.json"))


def ledger(folder, cases):
    return folder / f"episodes-{cases[0]['seed']}.jsonl"


def checked_rows(directory, meta):
    config = meta["config"]
    cfg = config["resolved"]
    initial = {int(k): v for k, v in cfg["initial"].items()}
    cases = [case for batch in cfg["groups"].values() for case in batch]
    require(config["ledgers"].keys() == cfg["jobs"].keys()
            and read(directory / "scenarios.json") == cases
            and digest(directory / "scenarios.json") == config["split_manifest_sha256"]
            and all(s["scenarios"] == config["scenario_file_hashes"] for s in cfg["training"].values()),
            "Missing ledgers or changed inputs")
    rows = {}
    for name, job in cfg["jobs"].items():
        batch = cfg["groups"][job["group"]]
        file = ledger(directory / name, batch)
        require(digest(file) == config["ledgers"][name], "Changed outcomes")
        rows[name] = lines(file)
        stage4a.validate_block(batch, rows[name], initial)
    return rows


def verify(ranking, queue, directory):
    return verify_evaluation(directory, PURPOSE, sources(ranking, queue))


def verify_evaluation(directory, purpose, inputs):
    meta = read(directory / "run.json")
    cfg = meta["config"]["resolved"]
    require(meta["purpose"] == purpose and meta["status"] == "completed" and not meta["git"]["dirty"]
            and meta["git"]["upstream_sha"] == REVISION and meta["environment"]["device"] == "cpu"
            and cfg == dict(inputs, workers=cfg["workers"]), "Changed evaluation design")
    rows = checked_rows(directory, meta)
    require(read(directory / "summary.json") == stage4g3.totals(rows), "Changed evaluation totals")
    return rows


def run(ranking, queue, workers):
    evaluate(queue, sources(ranking, queue), PURPOSE, workers)


def evaluate(queue, design, purpose, workers, *, training_only=False, notes=None):
    require(1 <= workers <= 16, "Expected 1 to 16 workers")
    cfg = dict(design, workers=workers)
    groups = cfg["groups"]
    inputs = [case for batch in groups.values() for case in batch]
    settings = {k: cfg[k] for k in ("backend", "safety", "delay_mode")}
    notes = notes or [
            "Development panel only. No training, selection or final test.",
            "Shared weights through 100k evaluated once per seed and panel.",
            f"Common training A episodes kept separate from diagnostic {cfg['seed']}."
    ]
    if training_only:
        require(all(c["split"] == "train" for c in inputs), "Expected training traffic only")
        notes = ["Training traffic diagnostic only. No updates, selection or held-out cases.",
                 "Shared fork policy evaluated once. Later policies use the same traffic and delays."]
    with experiment(purpose, cfg, inputs, deviations=notes) as (directory, meta):
        require(all(s["scenarios"] == meta["config"]["scenario_file_hashes"] for s in cfg["training"].values()),
                "Changed SUMO inputs")
        meta["seeds"].update(training=list(map(int, cfg["training"])))
        if not training_only:
            meta["seeds"]["diagnostic"] = cfg["seed"]
        meta["command"]["simulation_argv"] = [simulation_args(c, directory / name)
            for name, job in cfg["jobs"].items() for c in groups[job["group"]]]
        ledgers = meta["config"]["ledgers"] = {}
        write_json(directory / "run.json", meta)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            pending = {}
            for name, job in cfg["jobs"].items():
                folder = directory / name
                folder.mkdir()
                src = cfg["training"][str(job["seed"])]["run"]
                file = queue.parent / src / job["arm"] / f"budget-{job['step']}.zip"
                pending[pool.submit(evaluate_group, folder, settings, groups[job["group"]], file)] = name
            for i, future in enumerate(as_completed(pending), 1):
                name = pending[future]
                cases = groups[cfg["jobs"][name]["group"]]
                require(len(future.result()) == len(cases), "Incomplete evaluation")
                ledgers[name] = digest(ledger(directory / name, cases))
                write_json(directory / "progress.json", dict(total=len(pending), completed=ledgers))
                print(f"Completed {i}/{len(pending)} {name}", flush=True)
        rows = checked_rows(directory, meta)
        write_json(directory / "summary.json", stage4g3.totals(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(stage4g3.totals(verify(args.ranking, args.queue, args.verify)))
    else:
        run(args.ranking, args.queue, args.workers)
