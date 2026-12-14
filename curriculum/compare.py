"""Validate the matched controller ablation, then report per-seed and paired counts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .evaluate import summarize
from .records import digest


def read(path):
    manifest = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["purpose"] != "darom-eval":
        raise ValueError(f"Expected a finished DAROM evaluation at {path}")
    config = manifest["config"]
    inputs = path / config["split_manifest_path"]
    if digest(inputs) != config["split_manifest_sha256"]:
        raise ValueError("Scenario manifest changed")
    cases = json.loads(inputs.read_text(encoding="utf-8"))
    rows = []
    for seed in config["resolved"]["seeds"]:
        file = path / f"episodes-{seed}.jsonl"
        rows.extend(json.loads(line) for line in file.read_text(encoding="utf-8").splitlines())
    if len(rows) != len(cases) or len({row["sumo"] for row in rows}) != len(cases):
        raise ValueError("Incomplete or duplicate scenarios")
    for row, case in zip(rows, cases):
        if any(row[k] != v for k, v in case.items()):
            raise ValueError("Episode does not match its assigned scenario")
    report = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if report["overall"] != summarize(rows):
        raise ValueError("Aggregate metrics do not match individual episodes")
    return manifest, rows


def compare(on, off):
    a, first = read(on)
    b, second = read(off)
    if a["git"] != b["git"] or a["environment"] != b["environment"]:
        raise ValueError("Software differs between runs")
    settings = a["config"]["resolved"]
    if not settings["safety"] or b["config"] != dict(a["config"], resolved=dict(settings, safety=False)):
        raise ValueError("Only the controller setting may differ")
    paired = Counter(f"{x['outcome']} / {y['outcome']}" for x, y in zip(first, second))
    for x, y in zip(first, second):
        if y["interventions"] or (not x["interventions"] and x["trajectory"] != y["trajectory"]):
            raise ValueError(f"Unexpected trajectory or intervention in scenario {x['sumo']}")
    return dict(on=a["run_id"], off=b["run_id"], pairs=len(first), outcomes_on_off=paired,
                intervened_episodes=sum(row["interventions"] > 0 for row in first))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on", type=Path)
    parser.add_argument("off", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.on, args.off), indent=2))
