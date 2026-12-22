"""Replay the two frozen development cohorts on the same unseen Hard traffic."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from . import stage4a, stage4f, stage4g, stage4g_offline
from .audit import lines, read, require
from .evaluate import evaluate_group
from .model import GRU, checkpoint_info
from .records import REVISION, digest, experiment, scenario, simulation_args, write_json

PURPOSE = "stage4g3-traffic"
BUDGETS = (150000, 200000)
METHODS = {"4f": (*stage4g.ARMS, "sfl"), "4g1": stage4g.ARMS}
TRAFFIC = 470
EPISODES = 100


def panel():
    return [scenario("diagnostic", TRAFFIC, "hard", i) for i in range(EPISODES)]


def sources(original, replication):
    """Rebuild both historical audits, including the separate validation-84 ledgers."""
    require(original.parent == replication.parent, "Expected sibling pilot directories")
    cohorts, jobs = {}, {}
    settings = dict(backend="libsumo", safety=False, delay_mode="uniform", max_delay=20, gru=GRU)
    for name, pilot, study in (("4f", original, stage4f), ("4g1", replication, stage4g)):
        cohorts[name] = stage4g_offline.configuration(pilot, name == "4g1")
        seeds = study.verify(pilot)["seeds"]
        for seed, result in seeds.items():
            for method in METHODS[name]:
                path = pilot.parent / result["arms"][method]["run_id"]
                config = read(path / "run.json")["config"]
                require(all(config["resolved"][k] == v for k, v in settings.items()),
                        "Incompatible simulator settings")
                curve = read(path / "curve.json")[-2:]
                require(tuple(p["budget"] for p in curve) == BUDGETS, "Changed budget grid")
                for point in curve:
                    t = point["budget"]
                    weight = path / f"budget-{t}.zip"
                    header = checkpoint_info(weight)
                    require(header["seed"] == int(seed) and header["num_timesteps"] == point["training_steps"],
                            "Wrong checkpoint seed or training step")
                    jobs[f"{name}-{seed}-{method}-{t}"] = dict(
                        cohort=name, seed=int(seed), method=method, budget=t, run_id=path.name,
                        training_steps=point["training_steps"], checkpoint_sha256=point["checkpoint_sha256"],
                        policy_sha256=point["policy_sha256"], scenarios=config["scenario_file_hashes"],
                        validation_sha256=digest(path / f"validation-{t}/episodes-84.jsonl"))
    return dict(**settings, seed=TRAFFIC, episodes=EPISODES, device="cpu", deterministic=True,
                cohorts=cohorts, jobs=jobs)


def ledger(directory, name):
    return directory / name / f"episodes-{TRAFFIC}.jsonl"


def checked_rows(directory, manifest):
    """Check every paired reset and sampled delay, even when policies finish early."""
    cfg = manifest["config"]
    jobs = cfg["resolved"]["jobs"]
    cases = panel()
    inputs = directory / "scenarios.json"
    require(manifest["purpose"] == PURPOSE and read(inputs) == cases
            and digest(inputs) == cfg["split_manifest_sha256"]
            and cfg["ledgers"].keys() == jobs.keys(), "Changed traffic design or missing block")
    initial, duplicates, rows = {}, {}, {}
    for name, job in jobs.items():
        file = ledger(directory, name)
        sha = digest(file)
        require(sha == cfg["ledgers"][name] and job["scenarios"] == cfg["scenario_file_hashes"],
                "Changed episode ledger or SUMO files")
        require(duplicates.setdefault(job["policy_sha256"], sha) == sha,
                "Identical policies produced different episodes")
        rows[name] = lines(file)
        stage4a.validate_block(cases, rows[name], initial)
    return rows


def totals(rows):
    return dict(blocks=len(rows), episodes=sum(map(len, rows.values())),
                control_steps=sum(r["steps"] for batch in rows.values() for r in batch),
                simulation_steps=sum(r["sim_steps"] for batch in rows.values() for r in batch))


def verify(original, replication, directory):
    meta = read(directory / "run.json")
    cfg = meta["config"]["resolved"]
    require(meta["status"] == "completed" and meta["git"]["upstream_sha"] == REVISION
            and not meta["git"]["dirty"] and meta["environment"]["device"] == "cpu"
            and cfg == dict(sources(original, replication), workers=cfg["workers"]),
            "Changed sources or incompatible traffic run")
    rows = checked_rows(directory, meta)
    require(totals(rows) == read(directory / "summary.json"), "Changed simulation totals")
    return cfg, rows


def run(original, replication, workers):
    require(1 <= workers <= 24, "Expected 1 to 24 workers")
    cfg = dict(sources(original, replication), workers=workers)
    cases = panel()
    settings = {k: cfg[k] for k in ("backend", "safety", "delay_mode")}
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Diagnostic development panel only. No optimizer or final test.",
            "Budget steps include screening. Traffic and delay seeds are paired across both cohorts."
    ]) as (directory, meta):
        jobs = cfg["jobs"]
        require(all(j["scenarios"] == meta["config"]["scenario_file_hashes"] for j in jobs.values()),
                "SUMO inputs changed")
        meta["seeds"].update(traffic_split="diagnostic", diagnostic=TRAFFIC,
                             training_sources={k: v["design"]["seeds"] for k, v in cfg["cohorts"].items()})
        meta["command"]["simulation_argv"] = [
            simulation_args(case, directory / name) for name in jobs for case in cases]
        ledgers = meta["config"]["ledgers"] = {}
        write_json(directory / "run.json", meta)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            pending = {}
            for name, job in jobs.items():
                folder = directory / name
                folder.mkdir()
                path = original.parent / job["run_id"] / f"budget-{job['budget']}.zip"
                require(digest(path) == job["checkpoint_sha256"], "Changed checkpoint")
                pending[pool.submit(evaluate_group, folder, settings, cases, path)] = name
            for i, future in enumerate(as_completed(pending), 1):
                name = pending[future]
                require(len(future.result()) == EPISODES, "Incomplete block")
                ledgers[name] = digest(ledger(directory, name))
                write_json(directory / "progress.json", dict(total=len(jobs), completed=ledgers))
                print(f"Completed {i}/{len(jobs)}: {name}", flush=True)
        rows = checked_rows(directory, meta)
        write_json(directory / "summary.json", totals(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replication", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    pilots = [p.resolve(strict=True) for p in (args.original, args.replication)]
    if args.verify:
        print(totals(verify(*pilots, args.verify.resolve(strict=True))[1]))
    else:
        run(*pilots, args.workers)
