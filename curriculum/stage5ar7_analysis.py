"""Blind panel evaluation and paired comparisons for both delayed B blocks."""

import argparse
from pathlib import Path

from . import stage5ar1 as history, stage5ar6_analysis as base, stage5ar7 as training
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest
from .stage5a2 import RUNS
from .stage5a6 import historical_inputs, shared
from .stage5ar6_late import EVALUATION, SHA
from .stage5ar7_gate import ARM, BASE, BASE_SHA, PLAN

EVAL = "stage5ar7-evaluation"
REPORT = "stage5ar7-comparison"
PAIRS = tuple((ARM, a) for a in ("fresh_cycle", base.ARM, "hard", "cycle", "replay_cycle"))


def config(queue):
    return base.policy_panel(queue, training.verify(queue, deep=False), ARM, training.points, PLAN)


def baseline():
    cp, events, old = base.historical()
    meta = history.checked(EVALUATION, SHA)
    history.checked(BASE, BASE_SHA)
    for name, rows in history.checked_rows(EVALUATION, meta).items():
        job = meta["config"]["resolved"]["jobs"][name]
        require(job["arm"] == base.ARM, "non First-Only evaluation")
        events[job["seed"], base.ARM, job["event"]] = base.encoded(rows)
    original = {r["seed"]: r for r in read(BASE / "summary.json")["rows"]}
    scores = base.results(cp, events, old, original)[0]["scores"]
    return cp, events, old, {(r["seed"], r["arm"]): r for r in scores}


def results(cp, events, old, scores, resources):
    matrices, checkpoints = [], []
    for s in DEV.seeds:
        for key in ("first", "pivot"):
            events[s, ARM, key] = events[s, base.ARM, key]
        first = int(cp[s, "fresh_cycle", "first"]["step"])
        row = base.score(s, ARM, old[s, "hard"], first, events)
        start = events[s, "hard", 100000]
        end = events[s, ARM, "final"]
        cells = base.transitions(start, end)
        row.update(
            a100=start.count("A"),
            kept100=cells["AA"],
            recovered100=sum(cells[k + "A"] for k in "CET"),
            standalone=resources[s]["standalone"],
        )
        scores[s, ARM] = row
        steps = dict(
            pivot=150000,
            block1=resources[s]["block1"],
            late=175000,
            block2=resources[s]["block2"],
            final=200000,
        )
        before = None
        for event, t in steps.items():
            after = events[s, ARM, event]
            item = dict(
                seed=s,
                event=event,
                step=t,
                arrived=after.count("A"),
                collision=after.count("C"),
                emergency=after.count("E"),
                timeout=after.count("T"),
                lost="",
                recovered="",
            )
            if before:
                matrix = base.transitions(before, after)
                item.update(lost=before.count("A") - matrix["AA"], recovered=after.count("A") - matrix["AA"])
            checkpoints.append(item)
            before = after
        for _, other in PAIRS:
            matrices.append(
                dict(seed=s, before=other, after=ARM, **base.transitions(events[s, other, "final"], end))
            )
        for _, other in PAIRS:
            ref = scores[s, other]
            require(
                row["auc5"] - ref["auc5"]
                == (row["a150"] - ref["a150"]) / 4 + (row["a200"] - ref["a200"]) / 8,
                "unshared prefix",
            )
    contrasts, passed = base.paired(scores, PAIRS)
    return dict(
        scores=list(scores.values()), comparisons=contrasts, checkpoints=checkpoints, transitions=matrices
    ), dict(training_controls=0, simulation_steps=0, evaluated_episodes=3200, passed=passed)


def analyze(queue, evaluation, verify=None):
    cfg = config(queue)
    reference = historical_inputs()[-1]
    require(
        audit(evaluation) == 100
        and read(evaluation / "run.json")["environment"] == read(reference / "run.json")["environment"]
        and digest(evaluation / "requirements.txt") == digest(reference / "requirements.txt"),
        "evaluation environment",
    )

    def compute():
        cp, events, old, scores = baseline()
        data = shared.verify_evaluation(evaluation, EVAL, cfg)
        for name, job in cfg["jobs"].items():
            events[job["seed"], ARM, job["event"]] = base.encoded(data[name])
        resources = {r["seed"]: r for r in read(queue / "summary.json")["rows"]}
        return results(cp, events, old, scores, resources)

    registration = dict(
        seed=46001,
        device="cpu",
        protocol=digest(PLAN),
        training=digest(queue / "run.json"),
        evaluation=evaluation.name,
        manifest=digest(evaluation / "run.json"),
        reference=history.ANALYSIS_SHA,
        first_only=SHA,
        parent=BASE_SHA,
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
        notes=["Delayed B blocks. CPU panel 473. Reuse First-Only through 150k."],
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
