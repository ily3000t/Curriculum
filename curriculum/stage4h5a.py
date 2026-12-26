"""Freeze the independent development cohort and check every eligible SUMO stream offline."""

import argparse
from pathlib import Path

import numpy as np

from . import stage4h4a, trial_protocol
from .audit import read, require
from .records import REVISION, ROOT, digest, experiment, scenario, write_json

PURPOSE = "stage4h5a-protocol"
DRAW_SEED = 48501
SEEDS = (392, 329, 361, 304, 309, 440, 426, 363)
PREVIOUS = (11, 23, 37, 42, 59, 67, 79, 89, 113, 137, 163, 191, 223, 251, 277, 613, 617)
RESERVED = (101, 211, 307, 401, 503)
EVALUATION = dict(trial_protocol.EVALUATION, seed=473, positive_seeds_required=5,
                  primary="normalized_arrival_auc_fresh_minus_hard",
                  comparators=["fresh-replay", "replay-hard"], bootstrap_seed=46001,
                  draws=10000, unit="paired_training_seed", ci95_lower_strict_min=0.)
PROTOCOL = ROOT / "docs" / "stage-4h5.md"


def panel():
    e = EVALUATION
    return [scenario(e["split"], e["seed"], e["level"], i) for i in range(e["count"])]


def cohort():
    eligible = sorted(set(range(300, 470)) - set(PREVIOUS) - set(RESERVED))
    drawn = np.random.default_rng(DRAW_SEED).choice(eligible, 8, replace=False).tolist()
    require(drawn == list(SEEDS) and EVALUATION["seed"] not in drawn, "Changed seed draw or order")
    return drawn


def configuration(ranking, seed):
    seeds = cohort()
    require(seed in seeds, "Unregistered replication seed")
    return dict(trial_protocol.training_settings(ranking, seed), formal_seeds=seeds,
                pilot_seed=None, evaluation=EVALUATION, draw_seed=DRAW_SEED,
                protocol_sha256=digest(PROTOCOL))


def plan(ranking):
    return dict(seed=DRAW_SEED, device="cpu", previous=list(PREVIOUS), reserved=list(RESERVED),
                trials={str(s): configuration(ranking, s) for s in cohort()})


def check_streams(training, protected):
    keys = ("sumo", "behavior", "delay")
    forbidden = {k: {c[k] for c in protected} for k in keys}
    require(all(len(v) == len(protected) for v in forbidden.values()), "Duplicate evaluation streams")
    count = 0
    for case in training:
        require(case["split"] == "train" and case["level"] == "hard" and case["seed"] in SEEDS
                and all(case[k] not in forbidden[k] for k in keys), "Unregistered or overlapping traffic")
        count += 1
    return count


def audit(cfg):
    protected = panel() + [scenario("diagnostic", s, "hard", i)
                           for s in (470, 471, 472) for i in range(100)]
    protected += [scenario("validation", 84, "hard", i) for i in range(51)]
    limit = stage4h4a.START + stage4h4a.SIZE
    training = (scenario("train", s, "hard", i) for s in SEEDS for i in range(limit))
    checked = check_streams(training, protected)
    trials = list(cfg["trials"].values())
    require(checked == len(SEEDS)*limit and [t["seed"] for t in trials] == list(SEEDS),
            "Incomplete verification")
    logical = sum(t["steps"] * len(t["arms"]) for t in trials)
    saved = sum(t["prefix"] * (len(t["arms"]) - 1) for t in trials)
    return dict(passed=True, seeds=list(SEEDS), training_streams=checked, protected=len(protected),
                jobs=sum(len(t["arms"]) for t in trials), logical_controls=logical,
                physical_controls=logical-saved, validation=len(panel()))


def verify(ranking, directory):
    meta = read(directory / "run.json")
    cfg = plan(ranking)
    require(meta["purpose"] == PURPOSE and meta["status"] == "completed"
            and not meta["git"]["dirty"] and meta["git"]["upstream_sha"] == REVISION
            and meta["command"]["simulation_argv"] == [] and meta["config"]["resolved"] == cfg
            and read(directory / "scenarios.json") == panel()
            and digest(directory / "scenarios.json") == meta["config"]["split_manifest_sha256"]
            and all(c["matching"]["scenarios"] == meta["config"]["scenario_file_hashes"]
                    for c in cfg["trials"].values()), "Changed replication registration")
    require(read(directory / "summary.json") == audit(cfg), "Changed stream audit")
    return cfg


def run(ranking):
    cfg = plan(ranking)
    with experiment(PURPOSE, cfg, panel(), deviations=[
            "Registration only. Enumerate stream identifiers without simulating or reading outcomes.",
            "Independent development seeds. No final test traffic."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=cohort(), diagnostic=EVALUATION["seed"],
                             bootstrap=EVALUATION["bootstrap_seed"], matching=stage4h4a.MATCH_SEED)
        require(all(c["matching"]["scenarios"] == meta["config"]["scenario_file_hashes"]
                    for c in cfg["trials"].values()), "SUMO configuration changed")
        report = audit(cfg)
        write_json(directory / "summary.json", report)
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        verify(args.ranking, args.verify)
        print("Verified registration and training/evaluation separation.")
    else:
        run(args.ranking)
