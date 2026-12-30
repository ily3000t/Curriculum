"""Score the full cycle grid on the existing 100-case CPU development panel."""

import argparse
from pathlib import Path

from . import stage4h4d as shared, stage4k1 as k1, stage4k5 as training
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import ROOT, digest, installed_versions


def points(arm, job):
    require(arm in k1.ARMS, "Unknown cycle")
    markers = job["events"]
    steps = dict(pivot=150000, final=200000, late=175000,
                 block1=markers["block1"], block2=markers["block2"])
    if arm != "natural":
        steps["first"] = markers["begin1"]
    require(len(set(steps.values())) == len(steps) and min(steps.values()) > DEV.fork and
            set(map(str, steps.values())) == set(job["checkpoints"]), "Missing or extra policy")
    return steps


def purpose(arm):
    return "stage4k6-"+arm


def prepare(reg, pilot, queue):
    q = training.verify(reg, pilot, queue, deep=False)
    old = k1.previous.sources()[3]
    m = read(old/"run.json")
    require(audit(old) > 0 and installed_versions() == (old/"requirements.txt").read_text(encoding="utf8"),
            "Different evaluation environment")
    panel = k1.previous.panel.panel()
    original = shared.checked_rows(old, m)
    first = original[shared.job_key(DEV.seeds[0], "unseen", "hard", 0)]
    initial = {str(r["sumo"]): r["initial_observation"] for r in first}
    require(len(initial) == DEV.cases and set(initial) == {str(c["sumo"]) for c in panel},
            "Panel or observations changed")
    configs = {}
    for arm in k1.ARMS:
        label = arm+"_cycle"
        jobs, trials = {}, {}
        for seed in DEV.seeds:
            entry = q["verified"][f"{seed}-{arm}"]
            d = ROOT/"runs"/entry["run"]
            meta = read(d/"run.json")
            job = meta["job"]
            trials[str(seed)] = dict(**entry, scenarios=meta["config"]["scenario_file_hashes"])
            for event, t in points(arm, job).items():
                item = job["checkpoints"][str(t)]
                require(digest(d/label/f"budget-{t}.zip") == item["sha256"], "Changed evaluation policy")
                name = shared.job_key(seed, "unseen", label, t)
                jobs[name] = dict(group="unseen", seed=seed, arm=label, step=t, event=event, **item)
        configs[arm] = dict(seed=DEV.panel, device="cpu", backend="libsumo", safety=False, delay_mode="uniform",
                            groups={"unseen": panel}, training=trials, initial=initial, jobs=jobs,
                            queue=queue.name, queue_sha256=digest(queue/"queue.json"),
                            history=digest(old/"run.json"), evaluation=k1.plan()["evaluation"])
    return configs


def verify(reg, pilot, queue, directories):
    configs = prepare(reg, pilot, queue)
    old = k1.previous.sources()[3]
    data = {}
    for arm, d in zip(k1.ARMS, directories, strict=True):
        require(audit(d) == DEV.cases and read(d/"run.json")["environment"] == read(old/"run.json")["environment"]
                and digest(d/"requirements.txt") == digest(old/"requirements.txt"), "Different evaluation runtime")
        cfg = configs[arm]
        rows = shared.verify_evaluation(d, purpose(arm), cfg)
        for name, job in cfg["jobs"].items():
            key = (job["seed"], job["arm"], job["event"])
            require(key not in data and len(rows[name]) == DEV.cases, "Duplicated or partial panel")
            data[key] = rows[name]
    require(len(data) == 136, "Incomplete policies")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("registration", "pilot", "queue"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--verify", nargs=3, type=Path)
    parser.add_argument("--workers", default=16, type=int)
    args = parser.parse_args()
    inputs = (args.registration, args.pilot, args.queue)
    if args.verify:
        print("Verified", len(verify(*inputs, args.verify)), "policies on 100 cases.")
    else:
        for arm, cfg in prepare(*inputs).items():
            shared.evaluate(args.queue, cfg, purpose(arm), args.workers, notes=[
                "Development panel only. Reuse historical observations at 0, 50k and 100k.",
                "Only 150k and 200k enter formal comparisons. Other saved policies are diagnostic."])
