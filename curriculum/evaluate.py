"""Evaluate the published DAROM checkpoint on reproducible traffic samples."""

import argparse
import json
import math
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean

from .darom import TERMINALS, open_env
from .model import BEST, GRU, checkpoint_info, load_policy
from .records import LEVELS, experiment, initialize_rng, scenario, write_json
from .rollout import rollout


def wilson(count, n):
    """95% score interval for a proportion, conditional on the evaluated policy."""
    p, z = count / n, 1.959963984540054
    center = p + z*z / (2*n)
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n)
    scale = 1 + z*z / n
    return [0. if count == 0 else (center-half)/scale, 1. if count == n else (center+half)/scale]


def summarize(rows):
    counts = Counter(row["outcome"] for row in rows)
    if not rows or set(counts) - set(TERMINALS):
        raise ValueError("Empty evaluation or unrecognized outcome")
    steps = sum(row["steps"] for row in rows)
    changes = sum(row["interventions"] for row in rows)
    result = dict(episodes=len(rows), steps=steps, interventions=changes,
                  intervention_fraction=changes/steps, outcomes={})
    for event in TERMINALS:
        result["outcomes"][event] = dict(count=counts[event], fraction=counts[event]/len(rows),
                                         wilson95=wilson(counts[event], len(rows)))
    for name in ("reward", "speed", "jerk", "absolute_jerk"):
        values = [row[name] for row in rows if row[name] is not None]
        result[name] = mean(values) if values else None
    return result


def evaluate_group(directory, cfg, cases, path=BEST):
    seed = cases[0]["seed"]
    initialize_rng(seed)
    rows = []
    with (directory / f"simulator-{seed}.log").open("w") as log, redirect_stdout(log), \
            open_env(directory, cfg["backend"], cfg["safety"], cfg["delay_mode"]) as env, \
            (directory / f"episodes-{seed}.jsonl").open("x", encoding="utf-8") as output:
        policy = load_policy(env, path)
        for case in cases:
            horizon = cfg["probe_horizon"] if case["split"] == "probe" else None
            row = rollout(env, case, lambda obs: policy.predict(obs, deterministic=True)[0],
                          probe_horizon=horizon)
            output.write(json.dumps(row, allow_nan=False) + "\n")
            output.flush()
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=BEST, help="SB3 SAC-GRU ZIP, defaults to the published best model")
    parser.add_argument("--episodes", type=int, default=500, help="per independent traffic seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 211, 307])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--level", choices=LEVELS, default="hard")
    parser.add_argument("--backend", choices=["libsumo", "traci"], default="libsumo")
    parser.add_argument("--safety", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delay-mode", default="uniform",
                        choices=["uniform", "bimodal", "triangular", "bursty", "exponential"])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.episodes < 1 or args.workers < 1:
        parser.error("provide distinct seeds, positive episode count and worker count")
    path = args.checkpoint.resolve(strict=True)
    del args.checkpoint
    groups = [[scenario("reproduction", seed, args.level, i) for i in range(args.episodes)]
              for seed in args.seeds]
    cases = [case for group in groups for case in group]
    cfg = dict(vars(args), seed=args.seeds[0], deterministic=True, max_delay=20,
               gru=GRU, checkpoint=path.name, source=checkpoint_info(path), device="cpu")
    deviations = ["Explicit independent seeds, original route files, CPU inference",
                  "Traffic repetitions for one policy, not independent training runs"]
    if path == BEST:
        deviations.append("Published best checkpoint saved at 9.1M steps, not the 7M paper budget")
    with experiment("darom-eval", cfg, cases, checkpoint=path, deviations=deviations) as (directory, manifest):
        manifest["seeds"]["evaluation"] = args.seeds
        write_json(directory / "run.json", manifest)
        if args.workers == 1 or len(groups) == 1:
            results = [evaluate_group(directory, cfg, group, path) for group in groups]
        else:
            with ProcessPoolExecutor(min(args.workers, len(groups)), mp_context=mp.get_context("spawn")) as pool:
                jobs = [pool.submit(evaluate_group, directory, cfg, group, path) for group in groups]
                results = [job.result() for job in jobs]
        rows = [row for batch in results for row in batch]
        if [row["sumo"] for row in rows] != [case["sumo"] for case in cases]:
            raise RuntimeError("Missing or reordered scenarios")
        summary = dict(overall=summarize(rows), per_seed={
            str(batch[0]["seed"]): summarize(batch) for batch in results})
        write_json(directory / "summary.json", summary)
        print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
