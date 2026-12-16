"""Paired ablations of step budgets, confirmation cost and priority choices."""

import argparse
import json
from pathlib import Path

from . import stage4c, stage4d
from .audit import lines, read, require
from .retention import CONFIRMED, STEP_METHODS

ARMS = ("hard", "d0", "d2", *STEP_METHODS)
PAIRS = (("d0", "hard"), ("d2", "d0"), ("e0", "d2"), ("e1", "e0"),
         ("e2", "e1"), ("e3", "e2"), ("e3", "d2"), ("e3", "hard"))


def check_screens(reports, rows):
    """Compare primary trajectories separately from the charged confirmation passes."""
    original = reports["d0"]
    repeated = reports["e1"]
    extra = repeated["confirmation"]
    for method in ARMS[1:]:
        primary = [r for r in rows[method] if "confirmation_stream" not in r]
        require(primary == rows["d0"] and reports[method]["pool"] == original["pool"],
                "Different primary screen")
        expected = repeated if method in CONFIRMED else original
        require(reports[method] == expected, "Different within-group screening results")
    require(repeated["steps"] == original["steps"] + extra["steps"], "Incorrect confirmation cost")
    return dict(primary=original["steps"], extra=extra["steps"], complete=extra["complete"],
                fallback=not extra["complete"], evidence=extra["evidence"])


def paid_choices(ledger, steps):
    """Ignore a final reset that received no actions."""
    choices = []
    for i, start in enumerate(ledger[::2]):
        case = start["case"]
        if steps and "rehearsal" in case:
            choices.append((case["index"], case["regression"]))
        if 2*i + 1 < len(ledger):
            steps -= ledger[2*i+1]["steps"]
    return choices


def contrast(current, reference):
    changed = [i for i, (a, b) in enumerate(zip(current, reference), 1) if a != b]
    return dict(changed_positions=changed, extra_starts=len(current)-len(reference),
                first_change=changed[0] if changed else None)


def compare(paths):
    result = stage4c.compare(paths, methods=ARMS, pairs=PAIRS)
    result.pop("matching_first_screen")  # Total charge includes the extra passes.
    root = paths[0].parent
    ledgers = stage4d.shared_training(root, result)
    cut = result["shared_prefix"]["steps"]
    arms = result["arms"]
    reports, rows, choices = {}, {}, {}
    for method in ARMS[1:]:
        arm = arms[method]
        path = root / arm["run_id"]
        reports[method] = read(path / "curve.json")[2]["screen"]
        rows[method] = lines(path / f"screen-{cut}" / f"episodes-{result['seed']}.jsonl")
        if method in STEP_METHODS:
            arm["step_budget"] = read(path / "summary.json")["step_budget"]
            choices[method] = paid_choices(ledgers[method], arm["training_steps"])
        else:
            stage4d.exposure(ledgers[method], arm, method)
    result["screening"] = check_screens(reports, rows)
    require(not arms["d0"]["rounds"][0]["starts"], "Unexpected rehearsal in cost control")
    through = arms["e1"]["training_steps"]
    result["same_cost_control_trace"] = (stage4d.training_trace(ledgers["e1"], through) ==
                                         stage4d.training_trace(ledgers["e0"], through))
    classes = ("ordinary", "regression")
    for key in ("target", "used"):
        values = {m: [arms[m]["step_budget"][c][key] for c in classes] for m in STEP_METHODS}
        equal = all(v == values["e0"] for v in values.values())
        if key == "target":
            require(equal, "Different class targets")
        else:
            result["matching_step_use"] = equal
    for a, b in PAIRS:
        if a in choices and b in choices:
            row = result["contrasts"][f"{a}-{b}"]
            row["rehearsals"] = contrast(choices[a], choices[b])
            row["regressions"] = contrast([x for x, r in choices[a] if r],
                                          [x for x, r in choices[b] if r])
            row["matched_use"] = all(arms[a]["step_budget"][c]["used"] ==
                                     arms[b]["step_budget"][c]["used"] for c in classes)
    return result


def verify(directory):
    return stage4c.verify(directory, study="stage4e5", methods=ARMS, analyze=compare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory.resolve(strict=True)), indent=2, allow_nan=False))
