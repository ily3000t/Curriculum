"""Replay recent Hard training episodes and check only deterministic collisions."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .audit import lines, read, require
from .darom import TERMINALS
from .evaluate import evaluate_group
from .model import GRU
from .records import digest, experiment, scenario, simulation_args, write_json
from .stage4a import SEEDS, sources, validate_block

PURPOSE = "stage4a1-replay"
ROOT_SEED = 41011
CUTS = (100_000, 150_000)
STRIDE = 50_000
WINDOW = 10_000


def recent(training, seed):
    """Only an episode's end makes its outcome visible to the scheduler."""
    selected = []
    end = 0
    for i, (start, terminal) in enumerate(zip(training[::2], training[1::2])):
        case = start["case"]
        require(case == scenario("train", seed, "hard", i) and terminal["index"] == i
                and terminal["outcome"] in TERMINALS and 0 < terminal["steps"] <= 2010,
                "Inconsistent Hard training ledger")
        end += terminal["steps"]
        if end > CUTS[-1]:
            break
        for cut in CUTS:
            if cut - WINDOW < end <= cut:
                selected.append(dict(case, phase="stage4a1", end=end, train_outcome=terminal["outcome"],
                                     cut=cut, checkpoint=cut, stream=0))
    return selected


def groups(cases):
    batches = {}
    for case in cases:
        name = "s{seed}-t{cut}-p{checkpoint}-d{stream}".format(**case)
        batches.setdefault(name, []).append(case)
    return batches


def inputs(pilot):
    selected = sources(pilot)
    cases = []
    for seed in SEEDS:
        source = selected[str(seed)]
        path = pilot.parent / source["run_id"] / "training.jsonl"
        source["training_sha256"] = digest(path)
        cases.extend(recent(lines(path), seed))
    batches = groups(cases)
    require(len(batches) == len(SEEDS) * len(CUTS), "Missing training window")
    return selected, batches


def followups(first, rows):
    """Same old/new pair under three delays, conditional on the current D0 outcome."""
    cases = []
    require(len(first) == len(rows), "Missing current outcomes")
    for case, row in zip(first, rows):
        require(row["sumo"] == case["sumo"], "Reordered current outcomes")
        if row["outcome"] != "Collision":
            continue
        previous = dict(case, checkpoint=case["cut"] - STRIDE)
        cases.append(previous)
        for stream in (1, 2):
            key = [ROOT_SEED, case["seed"], case["index"], stream]
            delay = int(np.random.SeedSequence(key).generate_state(1)[0])
            cases.extend(dict(base, stream=stream, delay=delay) for base in (previous, case))
    return groups(cases)


def flat(batches):
    return [case for batch in batches.values() for case in batch]


def ledger(directory, name, batch):
    return directory / name / f"episodes-{batch[0]['seed']}.jsonl"


def checked(directory, hashes, batches, initial):
    result = []
    for name, batch in batches.items():
        path = ledger(directory, name, batch)
        require(name in hashes and digest(path) == hashes[name], "Missing or changed replay ledger")
        rows = lines(path)
        validate_block(batch, rows, initial)
        result.extend(rows)
    return result


def verified_rows(directory, manifest, first):
    cfg = manifest["config"]
    hashes = cfg["ledgers"]
    initial = {}
    rows = checked(directory, hashes, first, initial)
    extra = followups(flat(first), rows)
    batches = first | extra
    cases = flat(batches)
    path = directory / cfg["split_manifest_path"]
    require(manifest["purpose"] == PURPOSE and digest(path) == cfg["split_manifest_sha256"]
            and read(path) == cases and set(hashes) == set(batches), "Changed replay design")
    require(len({c["sumo"] for c in flat(first)}) == len(flat(first))
            and len({c["delay"] for c in cases}) == len({(c["sumo"], c["stream"]) for c in cases}),
            "Repeated traffic or delay seed")
    rows.extend(checked(directory, hashes, extra, initial))
    return rows


def run_blocks(pool, pilot, directory, manifest, batches):
    cfg = manifest["config"]["resolved"]
    hashes = manifest["config"]["ledgers"]
    jobs = {}
    for name, batch in batches.items():
        case = batch[0]
        source = cfg["sources"][str(case["seed"])]
        path = pilot.parent / source["run_id"] / source["weights"][str(case["checkpoint"])]["name"]
        folder = directory / name
        folder.mkdir()
        jobs[pool.submit(evaluate_group, folder, cfg, batch, path)] = name
    for job in as_completed(jobs):
        name = jobs[job]
        batch = batches[name]
        require(len(job.result()) == len(batch), "Incomplete evaluation")
        hashes[name] = digest(ledger(directory, name, batch))
        write_json(directory / "progress.json", dict(completed=list(hashes)))
        print(f"Completed {name} ({len(batch)} episodes)", flush=True)


def totals(rows):
    return dict(episodes=len(rows), control_steps=sum(r["steps"] for r in rows),
                simulation_steps=sum(r["sim_steps"] for r in rows))


def run(pilot, workers):
    require(1 <= workers <= 4, "Expected 1 to 4 workers")
    selected, first = inputs(pilot)
    cfg = dict(seed=ROOT_SEED, training_seeds=list(SEEDS), cuts=list(CUTS), stride=STRIDE,
               window=WINDOW, pilot=pilot.name, sources=selected, backend="libsumo",
               delay_mode="uniform", max_delay=20, safety=False, device="cpu", gru=GRU,
               deterministic=True, workers=workers, horizon=None)
    notes = ["Frozen policies only. No optimization, validation selection or held-out test.",
             "Non-collision training records and additional delays are offline controls only."]
    with experiment(PURPOSE, cfg, flat(first), deviations=notes) as (directory, manifest):
        config = manifest["config"]
        require(all(v["scenarios"] == config["scenario_file_hashes"] for v in selected.values()),
                "SUMO files changed")
        manifest["seeds"].update(training_sources=list(SEEDS), traffic_split="train",
                                 original_stream=0, extra_streams=[1, 2], delay_root=ROOT_SEED)
        config["ledgers"] = {}
        commands = manifest["command"]["simulation_argv"] = []
        batches = first
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            for phase in ("current", "conditional"):
                if phase == "conditional":
                    current = checked(directory, config["ledgers"], first, {})
                    batches = followups(flat(first), current)
                    path = directory / config["split_manifest_path"]
                    write_json(path, flat(first | batches))
                    config["split_manifest_sha256"] = digest(path)
                commands.extend(simulation_args(case, directory / name)
                                for name, batch in batches.items() for case in batch)
                write_json(directory / "run.json", manifest)
                run_blocks(pool, pilot, directory, manifest, batches)
        require(inputs(pilot) == (selected, first), "Training sources changed during evaluation")
        rows = verified_rows(directory, manifest, first)
        write_json(directory / "summary.json", totals(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.pilot.resolve(strict=True), args.workers)
