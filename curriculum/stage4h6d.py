"""Evaluate only the two new Natural checkpoints per seed on the fixed development panel."""

import argparse
from pathlib import Path

from . import stage4g3, stage4h4d as shared, stage4h5a as historical, stage4h6c as training
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, installed_versions

PURPOSE = "stage4h6d-transfer"
SOURCES = (*training.SOURCE_NAMES, "natural_queue")
BASELINES = ("hard", "replay", "fresh")


def design(panel, checkpoints, initial, trials, source):
    DEV.check_seeds(checkpoints.keys())
    require(panel == historical.panel() and len(initial) == DEV.cases
            and set(initial) == {str(c["sumo"]) for c in panel}, "Changed evaluation panel")
    jobs = {}
    for seed in DEV.seeds:
        require(set(checkpoints[seed]) == set(map(str, DEV.grid[-2:])), "Incomplete Natural grid")
        for step in DEV.grid[-2:]:
            item = checkpoints[seed][str(step)]
            jobs[shared.job_key(seed, "unseen", "natural", step)] = dict(
                group="unseen", seed=seed, arm="natural", step=step, sha256=item["sha256"], policy=item["policy"])
    rules = dict(historical.EVALUATION, primary="normalized_arrival_auc_natural_minus_hard",
                 comparators=["natural-replay", "natural-fresh"])
    return dict(seed=DEV.panel, device="cpu", evaluation=rules, backend="libsumo", safety=False,
                delay_mode="uniform", groups={"unseen": panel}, training=trials, initial=initial,
                jobs=jobs, source=source, kind="fixed-development")


def prepare(inputs):
    queue = inputs[-1]
    training.verify(inputs[:-1], queue)
    audit(queue)
    state = read(queue / "queue.json")
    cohort = read(queue / "run.json")["config"]["resolved"]
    require(inputs[3].name == cohort["sources"]["evaluation"]["run"], "Wrong historical panel")
    historical_meta = read(inputs[3] / "run.json")
    require(installed_versions() == (inputs[3] / "requirements.txt").read_text(encoding="utf8"),
            "Use the historical evaluation environment")
    old = shared.checked_rows(inputs[3], historical_meta)
    panel = historical.panel()
    first = old[shared.job_key(DEV.seeds[0], "unseen", "hard", 0)]
    initial = {str(x["sumo"]): x["initial_observation"] for x in first}
    trials, checkpoints = {}, {}
    for key, evidence in state["verified"].items():
        folder = queue.parent / evidence["run"]
        meta = read(folder / "run.json")
        audit(folder)
        require(meta["seeds"]["train"] == int(key) and digest(folder / "run.json") == evidence["sha256"],
                "Changed Natural training source")
        trials[key] = dict(run=folder.name, sha256=evidence["sha256"],
                           scenarios=meta["config"]["scenario_file_hashes"])
        checkpoints[int(key)] = meta["job"]["checkpoints"]
    source = dict(queue=queue.name, sha256=digest(queue / "queue.json"),
                  history=cohort["sources"]["evaluation"])
    return design(panel, checkpoints, initial, trials, source), old


def verify(inputs, directory):
    cfg, old = prepare(inputs)
    require(audit(directory) == DEV.cases, "Unexpected panel size")
    require(read(directory / "run.json")["environment"] == read(inputs[3] / "run.json")["environment"]
            and digest(directory / "requirements.txt") == digest(inputs[3] / "requirements.txt"),
            "Different evaluation environment")
    new = shared.verify_evaluation(directory, PURPOSE, cfg)
    require(not old.keys() & new.keys() and len(new) == 2*len(DEV.seeds), "Duplicate or missing job")
    return old, new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SOURCES:
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    inputs = tuple(getattr(args, name) for name in SOURCES)
    if args.verify:
        print(stage4g3.totals(verify(inputs, args.verify)[1]))
    else:
        cfg, _ = prepare(inputs)
        shared.evaluate(inputs[-1], cfg, PURPOSE, args.workers)
