"""Post-hoc matched traffic breakdown of the original and delayed policies from 175k to 200k."""

import argparse
from collections import Counter
from pathlib import Path

from . import stage5ar1 as history
from .audit import require
from .stage5ar7_analysis import ARM, DEV, RUNS, base

EVALUATION = RUNS / "20270101T091311.509063Z-stage5ar7-evaluation"
SHA = "9fad2be0c37e541e803ac0d4a7fdc1ed3676fe375504da9b4f7c19da454a0abf"
GROUPS = ("neither", "original_only", "delayed_only", "both")


def matched(seed, original, delayed, original_end, delayed_end):
    series = (original, delayed, original_end, delayed_end)
    require(all(len(s) == 100 and set(s) <= set("ACET") for s in series), "invalid panel")
    counts = Counter(
        (GROUPS[int(a == "A") + 2 * int(b == "A")], x + y) for a, b, x, y in zip(*series, strict=True)
    )
    return [
        dict(seed=seed, at175=g, **{x + y: counts[g, x + y] for x in "ACET" for y in "ACET"}) for g in GROUPS
    ]


def compute():
    _, events = history.trajectories()
    meta = history.checked(EVALUATION, SHA)
    for name, rows in history.checked_rows(EVALUATION, meta).items():
        job = meta["config"]["resolved"]["jobs"][name]
        require(job["arm"] == ARM, "delayed evaluation required")
        events[job["seed"], ARM, job["event"]] = base.encoded(rows)
    output = []
    for s in DEV.seeds:
        output.extend(matched(s, *(events[s, a, t] for t in ("late", "final") for a in ("fresh_cycle", ARM))))
    return dict(late=output), dict(training_controls=0, simulation_steps=0, rows=len(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    cfg = dict(seed=473, device="cpu", reference=history.ANALYSIS_SHA, evaluation=SHA, steps=[175000, 200000])
    print(history.offline_report("stage5ar7-late", cfg, compute, parser.parse_args().verify))
