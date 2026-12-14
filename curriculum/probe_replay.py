"""Replay a saved SFL probe batch through termination without changing the curriculum."""

import argparse
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from .audit import audit, lines, read, require
from .darom import open_env
from .model import load_policy
from .records import digest, experiment, write_json
from .rollout import rollout
from .schedule import Schedule


def replay(source, budget):
    shared, summary = audit(source)
    cfg = shared["settings"]
    require(summary["method"] == "sfl" and 0 < budget < cfg["steps"]
            and budget % cfg["interval"] == 0, "Choose an intermediate SFL checkpoint")
    checkpoint = source / f"budget-{budget}.zip"
    log = source / f"probe-{budget}" / f"episodes-{cfg['seed']}.jsonl"
    batch = lines(log)
    cases = [{k: row[k] for k in shared["validation"][0]} for row in batch]
    config = dict(cfg, source_run=source.name, source_git=shared["git"], budget=budget,
                  source_probe_sha256=digest(log), original_horizon=cfg["probe_horizon"],
                  probe_horizon=None, device="cpu", deterministic=True)
    notes = ["Post-hoc full episodes on training probes only. No changes to training or selection."]
    with experiment("probe-replay", config, cases, checkpoint=checkpoint,
                    deviations=notes) as (directory, manifest):
        require(shared["scenarios"] == manifest["config"]["scenario_file_hashes"] and
                shared["git"]["upstream_sha"] == manifest["git"]["upstream_sha"],
                "Scenario or DAROM version mismatch")
        manifest["seeds"]["probe"] = cfg["seed"]
        write_json(directory / "run.json", manifest)
        rows = []
        with (directory / "simulator.log").open("x") as stream, redirect_stdout(stream), \
                open_env(directory, cfg["backend"], cfg["safety"], cfg["delay_mode"]) as env, \
                (directory / "episodes.jsonl").open("x", encoding="utf-8") as output:
            policy = load_policy(env, checkpoint)
            for case, original in zip(cases, batch):
                row = rollout(env, case, lambda obs: policy.predict(obs, deterministic=True)[0],
                              reference_probe=original)
                output.write(json.dumps(row, allow_nan=False) + "\n")
                output.flush()
                rows.append(row)

        def report(episodes):
            schedule = Schedule("sfl", cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])
            return dict(schedule.update(episodes, cfg["probe_episodes"]),
                        outcomes=Counter(row["outcome"] for row in episodes))

        result = dict(prefixes_verified=len(rows), original=report(batch), full=report(rows),
                      simulation_steps=sum(r["sim_steps"] for r in rows),
                      late_arrivals=sum(r["outcome"] == "Arrived" and r["steps"] > cfg["probe_horizon"]
                                        for r in rows))
        write_json(directory / "summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    replay(args.source.resolve(strict=True), args.budget)
