"""5A.1: freeze schedule contrasts and derive targets using only published 4K data."""

import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np

from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import ROOT, digest, experiment, scenario, write_json
from .stage4k8 import ORDER, RULES

PURPOSE = "stage5a1-protocol"
MODES = ("cycle", "window", "continuous")
PIVOT, END = DEV.grid[-2:]
DOC = ROOT/"docs/stage-5a.md"
PUBLISHED = ROOT/"summaries"
BASE = "5ec2a987ba527c29ccbcf05d7472eaecb8108292"
BATCH = 512
MAX_EPISODE = 2000  # conservative bound: Session <=2010 simulation steps including 101 reset steps


def fingerprint(path):
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def csv_text(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()


def protocol():
    rules = dict(RULES, primary=["continuous-cycle"], secondary=["window-cycle", "continuous-window"],
                 panel=DEV.panel, cases=DEV.cases, split="diagnostic", level="hard",
                 grid=list(DEV.grid), weights=[1, 2, 2, 2, 1], diagnostic_only=["first", 175000],
                 bootstrap_order=list(ORDER), unit="paired_training_seed", deterministic=True)
    return dict(seed=DEV.order_seed, device="cpu", base=BASE, protocol=fingerprint(DOC),
                inputs={name: fingerprint(PUBLISHED/f"stage-4k7-{name}.csv")
                        for name in ("checkpoints", "metrics", "replay")},
                seeds=list(DEV.seeds), jobs=[f"{s}-{a}" for s in DEV.seeds for a in MODES],
                evaluation=rules, fork=DEV.fork, optional_shared_at=130000, end=END, pivot=PIVOT,
                updates=DEV.updates, batch_size=BATCH, first_cases=DEV.window, history=DEV.window,
                pairing_seed=48401, history_seed=DEV.order_seed, second=DEV.replay_steps,
                quotas=dict(history=7500, transfer=7500), first_target=7500,
                min_common_per_band=8, max_episode=MAX_EPISODE, new_training_controls=0)


def targets(first):
    require(130000 < first < PIVOT-DEV.replay_steps//2, "Unexpected end of first round")
    return dict(start=first, remaining=END-first, background=END-first-DEV.replay_steps,
                special=DEV.replay_steps, half=DEV.replay_steps//2)


def estimates():
    rows = {}
    for name in ("checkpoints", "metrics", "replay"):
        with (PUBLISHED/f"stage-4k7-{name}.csv").open(encoding="utf8") as f:
            rows[name] = list(csv.DictReader(f))
    # Write before sampling. An occupied slot is read an expected batch/t times at update t.
    future = np.cumsum(BATCH/np.arange(END, 0, -1, dtype=float))[::-1]
    suite = []
    for s in DEV.seeds:
        def point(arm, event):
            values = [int(r["step"]) for r in rows["checkpoints"] if
                      (r["seed"], r["arm"], r["event"]) == (str(s), arm+"_cycle", event)]
            require(len(values) == 1, "Missing or repeated checkpoint")
            return values[0]
        t = point("fresh", "first")
        require(point("replay", "first") == t, "Different A boundaries")
        spec = targets(t)
        half = spec["half"]
        dose = [r for r in rows["replay"] if r["seed"] == str(s) and r["arm"] == "fresh_cycle"
                and r["source"] in ("block1", "block2") and r["mode"] == "observed"]
        require(sum(int(r["written"]) for r in dose) == DEV.replay_steps and
                sum(int(r["written"]) for r in dose if r["source"] == "block1") == point("fresh", "block1")-t,
                "Different reference dose")
        share = DEV.replay_steps/(END-t)
        suite.append(dict(seed=s, **spec, history=half, transfer=half,
                          continuous_percent=round(100*share, 5),
                          continuous_at_pivot=round(share*(PIVOT-t), 5),
                          cycle_reads=round(float(np.r_[future[t:t+half], future[PIVOT:PIVOT+half]].mean()), 5),
                          window_reads=round(float((future[t:PIVOT].mean()+future[PIVOT:].mean())/2), 5),
                          continuous_reads=round(float(future[t:].mean()), 5),
                          fresh_cycle_measured=round(sum(int(r["draws"]) for r in dose)/DEV.replay_steps, 5)))
    require(len(rows["metrics"]) == 80 and len(rows["checkpoints"]) == 136, "Incomplete baseline")
    jobs = len(suite)*len(MODES)
    return dict(rows=suite, planned_from_fork=jobs*(END-DEV.fork),
                planned_if_shared=len(suite)*(130000-DEV.fork)+jobs*(END-130000),
                actual_training=0)


def cases():
    return [scenario("train", s, "hard", 0) for s in DEV.seeds]


def seal(d, meta, result):
    (d/"report.csv").write_text(csv_text(result["rows"]), encoding="utf8", newline="")
    meta["report_sha256"] = digest(d/"report.csv")
    write_json(d/"summary.json", result)


def validate(d, purpose, cfg, manifest, result=None):
    m = read(d/"run.json")
    saved = read(d/"summary.json")
    require(audit(d) == len(manifest) and m["purpose"] == purpose and m["config"]["resolved"] == cfg
            and read(d/"scenarios.json") == manifest and m["seeds"]["training"] == list(DEV.seeds)
            and digest(d/"report.csv") == m["report_sha256"]
            and (d/"report.csv").read_text(encoding="utf8") == csv_text(saved["rows"])
            and (result is None or result == saved), "Changed 5A evidence")
    return saved


def offline(purpose, cfg, compute):
    with experiment(purpose, cfg, cases(), deviations=[
            "Offline development audit. Manifest lists train stream identifiers only. No simulator or learning."
    ]) as (d, m):
        m["seeds"].update(training=list(DEV.seeds), ordering=DEV.order_seed, matching=48401)
        m["command"]["simulation_argv"] = []
        write_json(d/"run.json", m)
        result = compute()
        seal(d, m, result)
    return result


def verified(d):
    return validate(d, PURPOSE, protocol(), cases(), estimates())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    out = verified(args.verify) if args.verify else offline(PURPOSE, protocol(), estimates)
    print("Bound", len(out["rows"]), "seed budgets. New training:", out["actual_training"])
