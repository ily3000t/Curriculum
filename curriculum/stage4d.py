"""Matched single-screen controls and training-only feedback diagnostics."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import stage4c
from .audit import lines, read, require
from .records import digest
from .retention import MATCHED, protocol, regression_quota

ARMS = ("hard", *MATCHED)
PAIRS = (("d0", "hard"), ("d1", "d0"), ("d2", "d1"), ("d3", "d2"), ("d3", "d1"), ("d3", "hard"))


def exposure(ledger, arm, method):
    """Exclude an open final reset from completed rehearsals."""
    report, = arm["rounds"]
    size, count = report["candidates"], report["regressions"]
    steps = arm["training_steps"] + arm["probe_steps"]
    spec = protocol(method, steps, steps // 4)
    choices, completed = [], []
    for i, start in enumerate(ledger[::2]):
        case = start["case"]
        if "rehearsal" in case:
            choices.append((case["index"], case["regression"]))
            if 2*i + 1 < len(ledger):
                completed.append(ledger[2*i+1]["outcome"])
    slots = size * spec["slots_per_case"]
    target = regression_quota(spec, size, count)
    require(len(choices) == report["starts"] <= slots and
            sum(reg for _, reg in choices) == report["regression_starts"] <= target,
            "Mismatched slot accounting")
    if len(choices) == slots:
        require(report["regression_starts"] == target, "Wrong regression quota")
    arm["allocation"] = dict(slots=slots, regression_slots=target, completed=len(completed),
                             completed_regressions=sum(reg for _, reg in choices[:len(completed)]),
                             outcomes=dict(Counter(completed)))
    return choices


def diagnose(arms, choices):
    """Separate a configured comparison from one with a realized treatment."""
    k = arms["d0"]["rounds"][0]["candidates"]
    a, b, c = (choices[m] for m in MATCHED[1:])
    require(not choices["d0"] and arms["d0"]["probe_steps"] == arms["d0"]["rounds"][0]["charge"],
            "Invalid screening-only control")
    require(len({arms[m]["probe_steps"] for m in MATCHED}) == 1, "Different screening charges")
    common = min(len(a), len(b), len(c), k)
    require(a[:common] == b[:common] == c[:common], "Different initial coverage")
    for left, right in zip(b, c):
        require(left[1] == right[1] and (left[1] or left == right), "Different category or ordinary choice")
    changed = [i for i, (x, y) in enumerate(zip(b, c), 1) if x != y]
    complete = all(arms[m]["allocation"]["completed"] == 2*k for m in MATCHED[1:])
    return dict(pool_size=k, complete=complete, matched_starts=len(a) == len(b) == len(c) == 2*k,
                weighted_extra=arms["d2"]["allocation"]["regression_slots"] -
                               arms["d1"]["allocation"]["regression_slots"],
                changed_regression_slots=changed, feedback_identifiable=complete and bool(changed))


def origin(path, cut, method):
    """Follow ordinary recovery attempts back to the actual branching snapshot."""
    visited = set()
    while path.name not in visited:
        visited.add(path.name)
        meta = read(path / "run.json")
        resume = meta.get("resume")
        require(resume and meta["purpose"] == "baseline-" + method, "Missing shared snapshot")
        source = path.parent / resume["source"]
        require(source.parent == path.parent and source.name not in (".", ".."), "Invalid snapshot path")
        if resume.get("kind") == "hard_prefix" or (method == "hard" and resume["steps"] == cut):
            require(resume["steps"] == resume["budget"] == cut, "Wrong fork point")
            return source, resume["sha256"]
        path = source
    raise ValueError("Cycle in snapshot history")


def training_trace(ledger, through):
    """Keep the last open case but compare outcomes only through the shorter run."""
    result = []
    for i, start in enumerate(ledger[::2]):
        result.append(start["case"])
        if 2*i + 1 == len(ledger):
            break
        terminal = ledger[2*i+1]
        through -= terminal["steps"]
        if through < 0:
            break
        result.append(terminal)
    return result


def shared_training(root, result, *, independent=()):
    """Check the shared Hard state independently of the subsequent screening policy."""
    require(result["matching_prefix"], "Changed policies or validation before treatment")
    arms = result["arms"]
    ledgers = {}
    prefix = None
    sources = set()
    for method, arm in arms.items():
        if method in independent:
            continue
        ledger = lines(root / arm["run_id"] / "training.jsonl")
        ledgers[method] = ledger
        cut = (arm["training_steps"] + arm["probe_steps"]) // 2
        sources.add(origin(root / arm["run_id"], cut, method))
        trace = training_trace(ledger, cut)
        if prefix is None:
            prefix = trace
        require(trace == prefix, "Different training prefix")
    require(len(sources) == 1, "Different Hard snapshots")
    source, checksum = sources.pop()
    pointer = read(source / "resume.json")
    require(pointer["steps"] == pointer["budget"] == cut and pointer["slot"] in (0, 1)
            and pointer["sha256"] == checksum
            and digest(source / f"resume-{pointer['slot']}.pt") == checksum, "Changed Hard snapshot")
    result["shared_prefix"] = dict(run_id=source.name, sha256=checksum, steps=pointer["steps"])
    return ledgers


def compare(paths):
    result = stage4c.compare(paths, methods=ARMS, pairs=PAIRS)
    require(result["matching_first_screen"], "Changed screening pool before treatment")
    ledgers = shared_training(paths[0].parent, result)
    arms = result["arms"]
    choices = {m: exposure(ledgers[m], arms[m], m) for m in MATCHED}
    result["diagnosis"] = diagnose(arms, choices)
    return result


def verify(directory):
    return stage4c.verify(directory, study="stage4d", methods=ARMS, analyze=compare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory.resolve(strict=True)), indent=2, allow_nan=False))
