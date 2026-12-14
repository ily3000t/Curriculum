"""Stage 1: check episode accounting, independent replays and TraCI parity."""

import argparse
import json
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout

from .darom import open_env
from .records import LEVELS, experiment, initialize_rng, scenario, simulation_args, write_json
from .rollout import fixed_action, rollout


def replay(directory, backend, cases):
    directory.mkdir(exist_ok=True)
    initialize_rng(cases[0]["seed"])
    rows = []
    with (directory / "simulator.log").open("w") as log, redirect_stdout(log):
        with open_env(directory, backend) as env:
            for case in cases:
                row = rollout(env, case, fixed_action)
                rows.append(row)
                write_json(directory / "episodes.json", rows)
    return os.getpid(), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=10, help="episodes per traffic level")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("at least two seeds per level are needed")
    cases = [scenario("smoke", args.seed, level, idx)
             for level in LEVELS for idx in range(args.episodes)]
    hard = [case for case in cases if case["level"] == "hard"][:1]
    config = dict(vars(args), levels=LEVELS, action=[1, 4], delay_mode="uniform", max_delay=20,
                  backend="libsumo", replays=["libsumo", "traci"], safety=False)
    with experiment("smoke", config, cases) as (directory, manifest):
        for name in config["replays"]:
            manifest["command"]["simulation_argv"].append(simulation_args(hard[0], directory / name))
        write_json(directory / "run.json", manifest)
        pid, rows = replay(directory, "libsumo", cases)
        results = {}
        for level in LEVELS:
            subset = [row for row in rows if row["level"] == level]
            distinct = len({row["departures"] for row in subset})
            if distinct != args.episodes:
                raise RuntimeError(f"Expected varied traffic for {level}")
            results[level] = dict(outcomes=Counter(row["outcome"] for row in subset),
                                  distinct_departures=distinct,
                                  control_steps=sum(row["steps"] for row in subset))
        first = next(row for row in rows if row["sumo"] == hard[0]["sumo"])
        summary = dict(levels=results, primary_episodes=len(rows), replay_episodes=2,
                       hard_reference=first, replays={})
        for name in config["replays"]:
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as pool:
                child, (other,) = pool.submit(replay, directory / name, name, hard).result()
            differences = [key for key in first if first[key] != other[key]]
            summary["replays"][name] = dict(independent_process=(pid != child), differences=differences)
            write_json(directory / "summary.json", summary)
            if differences or pid == child:
                raise RuntimeError(f"Independent replay mismatch with {name}: {differences}")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
