"""Score First-Only and separate the initial A block from later practice on the fixed panel."""

import argparse
from pathlib import Path
import numpy as np

from . import stage4k7 as original, stage5ar1 as history, stage5ar6 as training
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .model import checkpoint_info
from .provenance import audit
from .records import digest, installed_versions
from .stage5a2 import RUNS
from .stage5a6 import shared, points, historical_inputs
from .stage5ar5_analysis import score
from .stage5ar5_pairs import transitions
from .stage5ar6_gate import ARM, PLAN

EVAL = "stage5ar6-evaluation"
REPORT = "stage5ar6-comparison"
SECOND = ("fresh_cycle", "replay_cycle", "cycle")
METHODS = ("hard", ARM, *SECOND)
CONTRASTS = ((ARM, "hard"), *((a, ARM) for a in SECOND), *((a, "hard") for a in SECOND))
PRIMARY = ("auc5", "a150", "a200", "collision", "emergency", "kept100", "recovered100")
EXTRA = ("auc6", "auc7", "a175", "lost", "recovered")


def config(queue):
    return policy_panel(queue, training.verify(queue, deep=False), ARM, points, PLAN)


def policy_panel(queue, q, arm, grid, plan):
    source = historical_inputs()[-1]
    old = read(source / "run.json")["config"]["resolved"]
    require(
        installed_versions() == (source / "requirements.txt").read_text(encoding="utf8")
        and old["groups"] == {"unseen": read(history.RESULTS / "scenarios.json")},
        "CPU environment or traffic",
    )
    jobs, refs = {}, {}
    for s in DEV.seeds:
        entry = q["verified"][str(s)]
        d = RUNS / entry["run"]
        m = read(d / "run.json")
        refs[str(s)] = dict(**entry, scenarios=m["config"]["scenario_file_hashes"])
        for kind, t in grid(m["job"]).items():
            path = d / arm / f"budget-{t}.zip"
            ckpt = m["job"]["checkpoints"][str(t)]
            header = checkpoint_info(path)
            require(
                header["seed"] == s and header["num_timesteps"] == t and digest(path) == ckpt["sha256"],
                "checkpoint",
            )
            jobs[shared.job_key(s, "unseen", arm, t)] = dict(
                group="unseen", seed=s, arm=arm, step=t, event=kind, **ckpt
            )
    return dict(
        seed=DEV.panel,
        device="cpu",
        backend="libsumo",
        safety=False,
        delay_mode="uniform",
        groups=old["groups"],
        initial=old["initial"],
        training=refs,
        jobs=jobs,
        queue=queue.name,
        training_sha=digest(queue / "run.json"),
        queue_sha256=digest(queue / "queue.json"),
        protocol=digest(plan),
    )


def encoded(rows):
    panel = read(history.RESULTS / "scenarios.json")
    require(
        len(rows) == len(panel) == 100
        and all(all(r[k] == v for k, v in p.items()) for r, p in zip(rows, panel)),
        "unpaired traffic",
    )
    return "".join("ACET"[history.EVENTS.index(r["outcome"])] for r in rows)


def paired(data, comparisons):
    output = []
    for left, right in comparisons:
        fields = PRIMARY if right == "hard" else PRIMARY + EXTRA
        for field in fields:
            delta = np.array(
                [data[s, left][field] - data[s, right][field] for s in history.order], dtype=float
            )
            lo, hi = np.quantile(delta[history.blocks].mean(axis=1), [0.025, 0.975])
            output.append(
                dict(
                    left=left,
                    right=right,
                    metric=field,
                    mean=float(delta.mean()),
                    low=float(lo),
                    high=float(hi),
                    positive=int((delta > 0).sum()),
                    negative=int((delta < 0).sum()),
                    **{str(s): float(v) for s, v in zip(history.order, delta)},
                )
            )
    by = {(r["left"], r["right"], r["metric"]): r for r in output}
    passed = {}
    for left, right in comparisons:
        a = by[left, right, "auc5"]
        passed[left + "-" + right] = (
            a["mean"] >= 1
            and a["positive"] >= 5
            and a["low"] > 0
            and by[left, right, "collision"]["mean"] <= 1
        )
    return output, passed


def contrasts(data):
    output, passed = paired(data, CONTRASTS)
    by = {(r["left"], r["right"], r["metric"]): r for r in output}
    for arm in SECOND:
        for field in PRIMARY:
            for s in map(str, DEV.seeds):
                require(
                    by[arm, "hard", field][s] == by[arm, ARM, field][s] + by[ARM, "hard", field][s],
                    "nonadditive",
                )
    return output, passed


def historical():
    cp, events = history.trajectories()
    rows, _ = original.historical()
    old = {(int(r["seed"]), r["arm"]): r for r in history.table(history.RESULTS, "metrics")}
    for s in DEV.seeds:
        for t in DEV.grid:
            values = encoded(rows[shared.job_key(s, "unseen", "hard", t)])
            events[s, "hard", t] = values
            require(values.count("A") == int(old[s, "hard"]["a" + str(t // 1000)]), "Hard reference")
        events[s, "hard", "final"] = events[s, "hard", 200000]
    return cp, events, old


def results(cp, events, old, resources):
    scores = {}
    matrices = []
    for s in DEV.seeds:
        base = old[s, "hard"]
        first = int(cp[s, "fresh_cycle", "first"]["step"])
        start = events[s, "hard", 100000]
        for arm in METHODS:
            if arm == "hard":
                outcome = events[s, arm, "final"]
                row = dict(
                    seed=s,
                    arm=arm,
                    auc5=history.area({t: events[s, arm, t].count("A") for t in DEV.grid}),
                    auc6="",
                    auc7="",
                    a150=int(base["a150"]),
                    a175="",
                    a200=outcome.count("A"),
                    collision=outcome.count("C"),
                    emergency=outcome.count("E"),
                    timeout=outcome.count("T"),
                    lost="",
                    recovered="",
                    kept="",
                )
            else:
                require(
                    events[s, arm, "first"] == events[s, "fresh_cycle", "first"], "different first policy"
                )
                row = score(s, arm, base, first, events)
            cells = transitions(start, events[s, arm, "final"])
            row.update(
                a100=start.count("A"),
                kept100=cells["AA"],
                recovered100=cells["CA"] + cells["EA"] + cells["TA"],
            )
            if arm != ARM:
                published = old[s, arm]
                require(
                    row["auc5"] == float(published["auc"])
                    and all(
                        row[a] == int(published[b])
                        for a, b in (
                            ("kept100", "kept"),
                            ("recovered100", "recovered"),
                            ("collision", "collision"),
                            ("emergency", "emergency"),
                            ("a200", "a200"),
                            ("a150", "a150"),
                        )
                    ),
                    "historical mismatch",
                )
                row["standalone"] = int(published["sim"])
            else:
                row["standalone"] = resources[s]["standalone"]
            scores[s, arm] = row
        for left, right in CONTRASTS:
            cells = transitions(events[s, right, "final"], events[s, left, "final"])
            matrices.append(dict(seed=s, before=right, after=left, **cells))
    comparison, passed = contrasts(scores)
    return dict(scores=list(scores.values()), comparisons=comparison, transitions=matrices), dict(
        training_controls=0, simulation_steps=0, evaluated_episodes=3200, passed=passed
    )


def analyze(queue, evaluation, verify=None):
    cfg = config(queue)
    ref = historical_inputs()[-1]
    require(
        audit(evaluation) == 100
        and read(evaluation / "run.json")["environment"] == read(ref / "run.json")["environment"]
        and digest(evaluation / "requirements.txt") == digest(ref / "requirements.txt"),
        "evaluation environment",
    )

    def compute():
        cp, events, old = historical()
        data = shared.verify_evaluation(evaluation, EVAL, cfg)
        for name, job in cfg["jobs"].items():
            seed = job["seed"]
            events[seed, ARM, job["event"]] = encoded(data[name])
            if job["event"] == "first":
                require(job["step"] == int(cp[seed, "fresh_cycle", "first"]["step"]), "first timestamp")
        resources = {r["seed"]: r for r in read(queue / "summary.json")["rows"]}
        return results(cp, events, old, resources)

    registration = dict(
        seed=46001,
        device="cpu",
        protocol=digest(PLAN),
        training=digest(queue / "run.json"),
        evaluation=evaluation.name,
        manifest=digest(evaluation / "run.json"),
        reference=history.ANALYSIS_SHA,
        order=list(history.order),
        bootstrap=10000,
    )
    return history.offline_report(REPORT, registration, compute, verify)


def evaluate(queue, workers):
    existing = set(RUNS.glob("*-" + EVAL))
    shared.evaluate(
        queue,
        config(queue),
        EVAL,
        workers,
        notes=["Panel 473. Four frozen policies per seed. Hard prefix reused. No training."],
    )
    new = set(RUNS.glob("*-" + EVAL)) - existing
    require(len(new) == 1, "ambiguous evaluation")
    print(analyze(queue, new.pop()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("queue", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--evaluate", action="store_true")
    g.add_argument("--analyze", type=Path)
    g.add_argument("--verify", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.queue, args.workers)
    elif args.analyze:
        print(analyze(args.queue, args.analyze))
    else:
        name = read(args.verify / "run.json")["config"]["resolved"]["evaluation"]
        print(analyze(args.queue, RUNS / name, args.verify))
