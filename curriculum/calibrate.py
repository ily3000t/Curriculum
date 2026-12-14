"""Measure SFL score resolution and horizon cost on fixed training-pool probes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .audit import read, require
from .evaluate import evaluate_group
from .records import LEVELS, digest, experiment, scenario, simulation_args, write_json
from .schedule import Schedule


def score_at(rows, episodes, horizon):
    """Truncate complete episodes in memory, preserving events exactly at the cutoff."""
    if horizon is not None and horizon < 1:
        raise ValueError("Expected a positive horizon")
    limited = [dict(r, steps=horizon, outcome="Probe Horizon")
               if horizon is not None and r["steps"] > horizon else r for r in rows]
    report = Schedule("sfl", seed=0, budget=1).update(limited, episodes)
    report["outcomes"] = dict(Counter(r["outcome"] for r in limited))
    return report


def calibrate(source, episodes, horizons):
    metadata = read(source / "run.json")
    require(metadata["purpose"] == "darom-train" and metadata["status"] == "completed",
            "Expected a completed independent training run")
    cfg = metadata["config"]["resolved"]
    require(episodes >= 2 and all(x > 0 for x in horizons) and len(set(horizons)) == len(horizons),
            "Use repeated probes and distinct positive horizons")
    checkpoints = {}
    for entry in read(source / "validation.json"):
        t = entry["steps"]
        name = "final.zip" if t == cfg["steps"] else f"step-{t}.zip"
        require(digest(source / name) == entry["checkpoint_sha256"], f"Changed checkpoint at {t}")
        checkpoints[t] = dict(name=name, sha256=entry["checkpoint_sha256"])
    grid = [*range(cfg["validate_every"], cfg["steps"], cfg["validate_every"]), cfg["steps"]]
    require(list(checkpoints) == grid, "Missing training checkpoints")
    cases = [scenario("probe", cfg["seed"], level, i) for level in LEVELS for i in range(episodes)]
    config = dict(seed=cfg["seed"], source_run=source.name, source_git=metadata["git"],
                  training_config=cfg, checkpoints=checkpoints, device="cpu", deterministic=True,
                  backend=cfg["backend"], delay_mode=cfg["delay_mode"], safety=cfg["safety"],
                  max_delay=cfg["max_delay"], gru=cfg["gru"], probe_horizon=None,
                  episodes_per_level=episodes, offline_horizons=horizons)
    notes = ["Paired probes of fixed independent Hard training checkpoints, no adaptive training",
             "All horizons derived from complete episodes on the same training-pool scenarios"]
    with experiment("probe-calibration", config, cases, deviations=notes) as (directory, manifest):
        require(metadata["git"]["upstream_sha"] == manifest["git"]["upstream_sha"] and
                metadata["config"]["scenario_file_hashes"] == manifest["config"]["scenario_file_hashes"],
                "Scenario or DAROM version mismatch")
        manifest["seeds"]["probe"] = cfg["seed"]
        manifest["command"]["simulation_argv"] = [
            simulation_args(case, directory / f"step-{t}") for t in checkpoints for case in cases]
        write_json(directory / "run.json", manifest)
        results = {}
        for t, info in checkpoints.items():
            folder = directory / f"step-{t}"
            folder.mkdir()
            rows = evaluate_group(folder, config, cases, source / info["name"])
            require([{k: row[k] for k in cases[0]} for row in rows] == cases, "Unexpected probes")
            results[t] = dict(full=score_at(rows, episodes, None),
                              capped={str(h): score_at(rows, episodes, h) for h in horizons},
                              simulation_steps=sum(r["sim_steps"] for r in rows),
                              ledger_sha256=digest(folder / f"episodes-{cfg['seed']}.jsonl"))
            write_json(directory / "summary.json", results)
            print(t, json.dumps(results[t]["full"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--episodes", type=int, default=10, help="per traffic level")
    parser.add_argument("--horizons", type=int, nargs="+", default=[300, 1500])
    args = parser.parse_args()
    calibrate(args.source.resolve(strict=True), args.episodes, args.horizons)
