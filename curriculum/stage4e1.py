"""Offline paired delay panel on the complete training window of 4C/4D."""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit import lines, read, require
from .model import GRU, checkpoint_info
from .records import REVISION, digest, experiment, simulation_args, write_json
from .stage4a1 import checked, flat, groups, recent, run_blocks, totals

PURPOSE = "stage4e1-delay"
SOURCES = {
    "stage4c": ("d76c8d4aafa18b43a0f52b151a8b321411962953", (11, 23), "m1"),
    "stage4d": ("65dcecef4ab528bfe53ce57ea0d44df91d5aaf79", (37, 59), "d0"),
}
SEEDS = (11, 23, 37, 59)
ROOT = 45101
BEFORE, CUT, LATER = 50_000, 100_000, 150_000
CONFIRM = (1, 2)
HOLDOUT = (3, 4)


def panel(cases):
    """Generate the same traffic under five streams, withholding later outcomes."""
    result = []
    for c in cases:
        require(c["split"] == "train" and c["seed"] in SEEDS and c["level"] == "hard"
                and c["cut"] == CUT and CUT - 10000 < c["end"] <= CUT, "Invalid training window")
        for stream in (0, *CONFIRM, *HOLDOUT):
            delay = c["delay"] if stream == 0 else int(np.random.SeedSequence(
                [ROOT, c["seed"], c["index"], stream]).generate_state(1)[0])
            steps = (BEFORE, CUT, LATER) if stream in HOLDOUT else (BEFORE, CUT)
            result.extend(dict(c, phase="stage4e1", checkpoint=t, stream=stream, delay=delay)
                          for t in steps)
    require(len({c["sumo"] for c in cases}) == len(cases)
            and len({c["delay"] for c in result}) == 5 * len(cases), "Traffic or delay collision")
    return groups(result)


def inputs(pilots):
    sources, cases, originals = {}, [], []
    require(len(pilots) == len(SOURCES) and len({p.parent for p in pilots}) == 1,
            "Use both 4C and 4D queues in the same run store")
    for pilot, (study, (sha, seeds, arm)) in zip(pilots, SOURCES.items()):
        batch = read(pilot / "queue.json")
        require(batch["status"] == "completed" and batch["sha"] == sha and batch["upstream_sha"] == REVISION
                and batch["config"]["study"] == study and batch["config"]["seeds"] == list(seeds),
                "Unexpected source queue")
        for seed in seeds:
            def source(method):
                job, = [j for j in batch["jobs"] if j["method"] == method and j["seed"] == seed]
                path = pilot.parent / job["run_id"]
                meta = read(path / "run.json")
                cfg, git = meta["config"]["resolved"], meta["git"]
                require(job["status"] == meta["status"] == "completed" and not git["dirty"]
                        and git["commit_sha"] == sha and git["upstream_sha"] == REVISION
                        and cfg["method"] == method and cfg["seed"] == seed and cfg["gru"] == GRU
                        and cfg["steps"] == 200000 and cfg["interval"] == BEFORE
                        and not cfg["safety"] and cfg["backend"] == "libsumo"
                        and cfg["delay_mode"] == "uniform" and cfg["max_delay"] == 20,
                        "Unexpected frozen source")
                return path, meta, read(path / "curve.json")

            path, meta, curve = source("hard")
            screened, _, other = source(arm)
            training = path / "training.jsonl"
            require(digest(training) == meta["config"]["training_ledger_sha256"],
                    "Changed training ledger")
            window = [c for c in recent(lines(training), seed) if c["cut"] == CUT]
            require(window and [p["policy_sha256"] for p in curve[:3]] ==
                    [p["policy_sha256"] for p in other[:3]], "Different training prefix")
            cases.extend(window)
            weights = {}
            for i, step in enumerate((BEFORE, CUT, LATER), 1):
                file = path / f"budget-{step}.zip"
                header = checkpoint_info(file)
                require(curve[i]["budget"] == header["num_timesteps"] == step and header["seed"] == seed
                        and digest(file) == curve[i]["checkpoint_sha256"], "Wrong source policy")
                weights[str(step)] = dict(name=file.name, sha256=curve[i]["checkpoint_sha256"])
            screen = other[2]["screen"]
            log = screened / f"screen-{CUT}" / f"episodes-{seed}.jsonl"
            require(screen["incomplete"] == 0 and screen["attempted"] == screen["available"]
                    and digest(log) == screen["ledger_sha256"], "Incomplete historical screen")
            originals.extend(lines(log))
            sources[str(seed)] = dict(run_id=path.name, git=meta["git"], pilot=pilot.name,
                                      weights=weights, screening_run=screened.name, screen=screen,
                                      training_sha256=digest(training), manifest_sha256=digest(path / "run.json"),
                                      scenarios=meta["config"]["scenario_file_hashes"])
    return sources, panel(cases), originals


def match_screen(rows, originals, sources):
    """Cross-check stream zero against the actual training-time screening calls."""
    original = {(r["sumo"], r["checkpoint"]): r for r in originals}
    require(len(original) == len(originals), "Duplicate historical call")
    for seed in SEEDS:
        block = [r for r in rows if r["seed"] == seed and r["stream"] == 0
                 and r["train_outcome"] == "Collision"]
        hits = {r["sumo"] for r in block if r["checkpoint"] == CUT and r["outcome"] == "Collision"}
        pool, charge = [], 0
        for row in block:
            if row["checkpoint"] == BEFORE and row["sumo"] not in hits:
                continue
            ref = original.pop((row["sumo"], row["checkpoint"]), None)
            require(ref and all(row[k] == ref[k] for k in ("behavior", "delay", "initial_observation",
                    "trajectory", "delays", "steps", "sim_steps", "outcome")), "Original replay drift")
            charge += row["steps"]
            if row["checkpoint"] == BEFORE:
                pool.append(dict(index=row["index"], previous=row["outcome"]))
        screen = sources[str(seed)]["screen"]
        require(pool == screen["pool"] and charge == screen["steps"], "Changed online pool or charge")
    require(not original, "Unmatched original calls")


def verified(directory, manifest):
    config = manifest["config"]
    cfg = config["resolved"]
    pilots = [directory.parent / p for p in cfg["pilots"]]
    sources, batches, originals = inputs(pilots)
    path = directory / config["split_manifest_path"]
    require(manifest["purpose"] == PURPOSE and cfg["sources"] == sources and cfg["seed"] == ROOT
            and set(config["ledgers"]) == set(batches) and digest(path) == config["split_manifest_sha256"]
            and read(path) == flat(batches), "Changed sources, design or coverage")
    rows = checked(directory, config["ledgers"], batches, {})
    match_screen(rows, originals, sources)
    return rows


def load(directory):
    manifest = read(directory / "run.json")
    require(manifest["status"] == "completed", "Incomplete replay")
    rows = verified(directory, manifest)
    require(totals(rows) == read(directory / "summary.json"), "Unexpected replay totals")
    return rows


def run(pilots, workers):
    require(1 <= workers <= 4, "Use one to four workers")
    sources, batches, _ = inputs(pilots)
    cfg = dict(seed=ROOT, training_seeds=list(SEEDS), pilots=[p.name for p in pilots], sources=sources,
               backend="libsumo", delay_mode="uniform", max_delay=20, safety=False, device="cpu",
               gru=GRU, deterministic=True, workers=workers, cut=CUT, window=10000,
               confirm=list(CONFIRM), held_out_delays=list(HOLDOUT))
    with experiment(PURPOSE, cfg, flat(batches), deviations=[
            "Frozen Hard policies on training traffic only. Later recovery is descriptive."]) as (directory, meta):
        config = meta["config"]
        require(all(v["scenarios"] == config["scenario_file_hashes"] for v in sources.values()),
                "SUMO files changed")
        meta["seeds"].update(training_sources=list(SEEDS), delay_root=ROOT, original_stream=0)
        meta["command"]["simulation_argv"] = [simulation_args(c, directory / name)
                                               for name, block in batches.items() for c in block]
        config["ledgers"] = {}
        write_json(directory / "run.json", meta)
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            run_blocks(pool, pilots[0], directory, meta, batches)
        rows = verified(directory, meta)
        write_json(directory / "summary.json", totals(rows))
        print(totals(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilots", nargs=2, type=Path, metavar="QUEUE")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run([p.resolve(strict=True) for p in args.pilots], args.workers)
