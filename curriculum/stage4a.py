"""Evaluate frozen Hard checkpoints on new traffic with paired delay streams."""

import argparse
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .audit import audit, lines, read, require
from .darom import TERMINALS
from .evaluate import evaluate_group
from .model import GRU, checkpoint_info
from .records import REVISION, digest, experiment, scenario, simulation_args, write_json

SEEDS = (11, 23)
STEPS = (50_000, 100_000, 150_000, 200_000)
TRAFFIC = 64
STREAMS = 3
PURPOSE = "stage4a-delay"
PILOT_SHA = "51468a3f2dbf2deff487dbd9eef62987fea6d51b"


def block(seed, step, stream):
    cases = []
    for i in range(TRAFFIC):
        case = scenario("diagnostic", seed, "hard", i)
        case.update(checkpoint=step, stream=stream,
                    delay=scenario("diagnostic", seed, "hard", i + 1000 * stream)["delay"])
        cases.append(case)
    return cases


def design():
    groups = {f"s{seed}-t{step}-d{r}": block(seed, step, r)
              for seed in SEEDS for step in STEPS for r in range(STREAMS)}
    cases = [case for batch in groups.values() for case in batch]
    n = len(SEEDS) * TRAFFIC
    require(len({r["sumo"] for r in cases}) == n and len({r["behavior"] for r in cases}) == n
            and len({r["delay"] for r in cases}) == n * STREAMS, "Seed collision")
    return groups, cases


def sources(pilot):
    queue = read(pilot / "queue.json")
    require(queue["sha"] == PILOT_SHA and queue["upstream_sha"] == REVISION
            and queue["status"] == "completed", "Expected the completed 200k pilot")
    selected = {}
    for seed in SEEDS:
        jobs = [j for j in queue["jobs"] if j["seed"] == seed and j["method"] == "hard"]
        require(len(jobs) == 1 and jobs[0]["status"] == "completed", "Missing Hard run")
        path = pilot.parent / jobs[0]["run_id"]
        common, summary = audit(path)
        cfg = common["settings"]
        require(summary["method"] == "hard" and cfg["seed"] == seed and cfg["gru"] == GRU
                and common["git"]["commit_sha"] == PILOT_SHA and not common["git"]["dirty"]
                and common["git"]["upstream_sha"] == REVISION and not cfg["safety"]
                and cfg["delay_mode"] == "uniform" and cfg["max_delay"] == 20
                and cfg["backend"] == "libsumo" and summary["budget"] == STEPS[-1]
                and summary["steps_per_level"] == {"hard": STEPS[-1]}, "Incompatible source")
        weights = {}
        for step in STEPS:
            file = path / f"budget-{step}.zip"
            header = checkpoint_info(file)
            require(header["seed"] == seed and header["num_timesteps"] == step, "Wrong checkpoint")
            weights[str(step)] = dict(name=file.name, sha256=digest(file))
        selected[str(seed)] = dict(run_id=path.name, git=common["git"], settings=cfg,
                                   scenarios=common["scenarios"], weights=weights,
                                   manifest_sha256=digest(path / "run.json"))
    return selected


def validate_block(cases, rows, initial):
    require(len(rows) == len(cases), "Incomplete delay block")
    for case, row in zip(cases, rows):
        require(all(row[k] == v for k, v in case.items()), "Scenario pair mismatch")
        require(row["outcome"] in TERMINALS and row["interventions"] == 0
                and 0 < row["steps"] <= row["sim_steps"] <= 2010, "Invalid terminal or cost")
        require(initial.setdefault(case["sumo"], row["initial_observation"]) == row["initial_observation"],
                "Initial traffic mismatch")
        # The wrapper samples once per control step. Episodes can differ in length.
        stream = np.random.RandomState(case["delay"]).randint(0, 21, row["steps"])
        require(hashlib.sha256(stream.astype("u1").tobytes()).hexdigest() == row["delays"],
                "Delay stream does not match the assigned random seed")


def verified_rows(directory, manifest):
    groups, cases = design()
    cfg = manifest["config"]
    inputs = directory / cfg["split_manifest_path"]
    require(manifest["purpose"] == PURPOSE and digest(inputs) == cfg["split_manifest_sha256"]
            and read(inputs) == cases, "Changed diagnostic design")
    require(set(groups) == set(cfg["ledgers"]), "Missing or extra blocks")
    initial, rows = {}, []
    for name, batch in groups.items():
        file = directory / name / f"episodes-{batch[0]['seed']}.jsonl"
        require(digest(file) == cfg["ledgers"][name], "Changed diagnostic ledger")
        records = lines(file)
        validate_block(batch, records, initial)
        rows.extend(records)
    return rows


def run(pilot, workers):
    require(1 <= workers <= 24, "Expected 1 to 24 workers")
    groups, cases = design()
    selected = sources(pilot)
    cfg = dict(seed=41001, training_seeds=list(SEEDS), checkpoints=list(STEPS),
               pilot=pilot.name, sources=selected, traffic_per_seed=TRAFFIC, delay_streams=STREAMS,
               backend="libsumo", delay_mode="uniform", max_delay=20, safety=False, device="cpu",
               gru=GRU, deterministic=True, workers=workers, horizon=None)
    notes = ["Offline paired diagnosis only, no optimizer, curriculum or held-out test",
             "Three independent delay streams share each traffic and behavior seed",
             "Stream 0 screens, streams 1 and 2 confirm the same transition"]
    with experiment(PURPOSE, cfg, cases, deviations=notes) as (directory, manifest):
        require(all(v["scenarios"] == manifest["config"]["scenario_file_hashes"]
                    for v in selected.values()), "SUMO files changed")
        manifest["seeds"].update(training_sources=list(SEEDS), traffic_split="diagnostic",
                                 delay_streams=list(range(STREAMS)))
        manifest["command"]["simulation_argv"] = [
            simulation_args(case, directory / name) for name, batch in groups.items() for case in batch]
        ledgers = manifest["config"]["ledgers"] = {}
        write_json(directory / "run.json", manifest)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            jobs = {}
            for name, batch in groups.items():
                folder = directory / name
                folder.mkdir()
                first = batch[0]
                source = selected[str(first["seed"])]
                weight = source["weights"][str(first["checkpoint"])]
                path = pilot.parent / source["run_id"] / weight["name"]
                jobs[pool.submit(evaluate_group, folder, cfg, batch, path)] = name
            for job in as_completed(jobs):
                name = jobs[job]
                batch = groups[name]
                require(len(job.result()) == len(batch), "Incomplete evaluation")
                ledgers[name] = digest(directory / name / f"episodes-{batch[0]['seed']}.jsonl")
                write_json(directory / "progress.json", dict(blocks=len(ledgers), total=len(groups)))
                print(f"Completed {len(ledgers)}/{len(groups)}: {name}", flush=True)
        require(sources(pilot) == selected, "Source runs changed during evaluation")
        rows = verified_rows(directory, manifest)
        write_json(directory / "summary.json", dict(episodes=len(rows),
                   control_steps=sum(r["steps"] for r in rows),
                   simulation_steps=sum(r["sim_steps"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.pilot.resolve(strict=True), args.workers)
