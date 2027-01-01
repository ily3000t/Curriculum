"""Post-hoc comparison on identical traffic stratified by both policies at 175k."""

import argparse
from collections import Counter
from pathlib import Path

from . import stage5ar1 as history
from .audit import require
from .stage5ar6_analysis import ARM, DEV, RUNS, SECOND, encoded

EVALUATION = RUNS / "20270101T054137.382987Z-stage5ar6-evaluation"
SHA = "69be7707a0774f02e72eabda1dcd08d3f163c8ef2a2d88ec226a61e8a7eb8442"
GROUPS = ("neither", "first_only", "other_only", "both")


def split(first_late, other_late, first_final, other_final):
    """Use First-Only as reference in both snapshots. Count arrivals in mutually exclusive groups."""

    def label(a, b):
        return GROUPS[int(a == "A") + 2 * int(b == "A")]

    series = (first_late, other_late, first_final, other_final)
    require(all(len(s) == 100 and set(s) <= set("ACET") for s in series), "invalid panel")
    cells = Counter((label(a, b), label(x, y)) for a, b, x, y in zip(*series, strict=True))
    return [dict(at175=g, **{k: cells[g, k] for k in GROUPS}) for g in GROUPS]


def compute():
    _, events = history.trajectories()
    meta = history.checked(EVALUATION, SHA)
    for name, rows in history.checked_rows(EVALUATION, meta).items():
        job = meta["config"]["resolved"]["jobs"][name]
        require(job["arm"] == ARM, "unexpected method")
        events[job["seed"], ARM, job["event"]] = encoded(rows)
    output = []
    for s in DEV.seeds:
        for arm in SECOND:
            groups = split(*(events[s, a, t] for t in ("late", "final") for a in (ARM, arm)))
            output.extend(dict(seed=s, arm=arm, **g) for g in groups)
    return dict(late=output), dict(training_controls=0, simulation_steps=0, rows=len(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    cfg = dict(seed=473, device="cpu", reference=history.ANALYSIS_SHA, evaluation=SHA, steps=[175000, 200000])
    print(history.offline_report("stage5ar6-late", cfg, compute, parser.parse_args().verify))
