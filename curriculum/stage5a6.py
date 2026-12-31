"""5A.6. Evaluate four post-fork policies per seed and schedule without learning."""

import argparse
from pathlib import Path

from . import stage4h4d as shared, stage4k1 as k1, stage5a1 as plan, stage5a5 as training
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .model import checkpoint_info
from .provenance import audit
from .records import digest, installed_versions
from .stage5a2 import RUNS

SCHEDULES = RUNS/"20261230T072646.097812Z-stage5a3-schedules"
PILOT = RUNS/"20261230T093945.569174Z-stage5a4-pilot"
QUEUE = RUNS/"20261230T141639.994305Z-stage5a5-training"
QUEUE_SHA = "ae3a42ad4f120bda492de27c9c65d98458af7aa34ef3e0b83835bbe512ef6c7c"
HISTORY = RUNS/"20261230T020451.615482Z-stage4k7-analysis"
HISTORY_SHA = "a4c43c8c31bf9dcc9c372db9c34bbd930ec6cf4ff789933d3417f90ca4637024"
FORMAL = ("pivot", "final")


def points(job):
    first = job["events"]["first_end"]
    values = dict(first=first, pivot=150000, late=175000, final=200000)
    require(130000 < first < 150000 and set(map(str, values.values())) == set(job["checkpoints"]),
            "Wrong checkpoint grid")
    return values


def purpose(mode):
    require(mode in plan.MODES, "Unknown mixed schedule")
    return "stage5a6-"+mode


def historical_inputs():
    require(digest(HISTORY/"run.json") == HISTORY_SHA and audit(HISTORY) == DEV.cases, "Changed 4K results")
    inputs = read(HISTORY/"run.json")["config"]["resolved"]["inputs"]
    paths = [RUNS/n for n in inputs]
    require(len(paths) == 6 and all(digest(p/"run.json") == inputs[p.name] for p in paths),
            "Changed historical training or panel")
    return paths


def prepare():
    require(digest(QUEUE/"run.json") == QUEUE_SHA, "Wrong training run")
    q = training.verify(SCHEDULES, PILOT, QUEUE, deep=False)
    reference = historical_inputs()[-1]
    meta = read(reference/"run.json")
    panel = k1.previous.panel.panel()
    original = meta["config"]["resolved"]
    require(audit(reference) == DEV.cases and original["groups"] == {"unseen": panel}
            and installed_versions() == (reference/"requirements.txt").read_text(encoding="utf8")
            and set(original["initial"]) == {str(c["sumo"]) for c in panel}, "Different panel or environment")
    configs = {}
    for mode in plan.MODES:
        jobs, trials = {}, {}
        for seed in DEV.seeds:
            entry = q["verified"][f"{seed}-{mode}"]
            d = RUNS/entry["run"]
            m = read(d/"run.json")
            trials[str(seed)] = dict(**entry, scenarios=m["config"]["scenario_file_hashes"])
            for event, t in points(m["job"]).items():
                file = d/mode/f"budget-{t}.zip"
                record = m["job"]["checkpoints"][str(t)]
                header = checkpoint_info(file)
                require(header["seed"] == seed and header["num_timesteps"] == t
                        and digest(file) == record["sha256"], "Mismatched evaluation checkpoint")
                key = shared.job_key(seed, "unseen", mode, t)
                jobs[key] = dict(group="unseen", seed=seed, arm=mode, step=t, event=event, **record)
        configs[mode] = dict(seed=DEV.panel, device="cpu", backend="libsumo", safety=False,
                             delay_mode="uniform", groups={"unseen": panel}, training=trials,
                             initial=original["initial"], jobs=jobs, queue=QUEUE.name, training_sha=QUEUE_SHA,
                             queue_sha256=digest(QUEUE/"queue.json"), history=HISTORY_SHA,
                             evaluation=plan.protocol()["evaluation"])
    return configs


def verify(directories):
    configs = prepare()
    reference = historical_inputs()[-1]
    old = read(reference/"run.json")
    historical = shared.checked_rows(reference, old)
    results = {}
    for mode, d in zip(plan.MODES, directories, strict=True):
        cfg = configs[mode]
        require(audit(d) == DEV.cases and read(d/"run.json")["environment"] == old["environment"]
                and digest(d/"requirements.txt") == digest(reference/"requirements.txt"), "Different runtime")
        rows = shared.verify_evaluation(d, purpose(mode), cfg)
        for name, job in cfg["jobs"].items():
            seed, event = job["seed"], job["event"]
            key = (seed, mode, event)
            require(key not in results and len(rows[name]) == DEV.cases, "Partial or duplicate evaluation")
            if event == "first":
                previous = shared.job_key(seed, "unseen", "fresh_cycle", job["step"])
                require(rows[name] == historical[previous], "Shared first-round behavior changed")
            results[key] = rows[name]
    require(len(results) == 96, "Missing policies")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--verify", type=Path, nargs=3)
    mode.add_argument("--preflight", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.verify:
        print("Verified", len(verify(args.verify)), "policies")
    else:
        for arm, cfg in prepare().items():
            print(arm, len(cfg["jobs"]), "policies", flush=True)
            if args.evaluate:
                shared.evaluate(QUEUE, cfg, purpose(arm), args.workers, notes=[
                    "Reused Hard grid at 0/50k/100k. Only 150k and 200k are added to the formal grid.",
                    "First round and 175k are diagnostic only. Fixed development panel, no learning or testing."
                ])
