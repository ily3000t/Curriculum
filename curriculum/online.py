"""Evaluate paired training collisions outside the active SAC simulator."""

import json
from contextlib import redirect_stdout

from .darom import open_env
from .model import load_policy
from .records import digest, initialize_rng, simulation_args
from .retention import collisions, screen
from .rollout import rollout
from .train import record


def evaluate_screen(directory, cfg, cut, through, checkpoints):
    initialize_rng(cfg["seed"])
    folder = directory / f"screen-{cut}"
    folder.mkdir()
    training = (directory / "training.jsonl").read_text(encoding="utf-8").splitlines()
    cases = collisions([json.loads(r) for r in training], cfg["seed"], through, cfg["retention"]["window"])
    for step, expected in checkpoints.items():
        if digest(directory / f"budget-{step}.zip") != expected:
            raise ValueError("Screening checkpoint changed")
    path = folder / f"episodes-{cfg['seed']}.jsonl"
    with (folder / "simulator.log").open("w") as log, redirect_stdout(log), \
            (folder / "commands.jsonl").open("x", encoding="utf-8") as commands, \
            path.open("x", encoding="utf-8") as journal, \
            open_env(folder, cfg["backend"], False, cfg["delay_mode"]) as env:
        policies = {}

        def evaluate(case):
            step = case["checkpoint"]
            if step not in policies:
                policies[step] = load_policy(env, directory / f"budget-{step}.zip")
            record(commands, dict(case=case, argv=simulation_args(case, folder)))
            policy = policies[step]
            row = rollout(env, case, lambda obs: policy.predict(obs, deterministic=True)[0],
                          probe_horizon=case["limit"])
            record(journal, row)
            return row

        report = screen(cfg, cut, cases, evaluate)
    return dict(report, ledger_sha256=digest(path))
