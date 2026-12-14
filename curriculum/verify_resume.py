"""Check a resumed curriculum run against an independent continuous control."""

import argparse
from pathlib import Path

import torch

from .audit import audit, lines, read, require
from .records import digest


def compare_state(a, b, name="state"):
    if isinstance(a, torch.Tensor):
        require(a.dtype == b.dtype and torch.equal(a, b), f"Different tensor {name}")
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), f"Different keys in {name}")
        for k in a:
            compare_state(a[k], b[k], f"{name}.{k}")
    elif isinstance(a, (list, tuple)):
        require(len(a) == len(b), f"Different size for {name}")
        for i, (left, right) in enumerate(zip(a, b)):
            compare_state(left, right, f"{name}[{i}]")
    else:
        require(a == b, f"Different value for {name}")


def results(directory):
    shared, summary = audit(directory)
    summary.pop("seconds")
    ledger = lines(directory / "training.jsonl")
    for row in ledger:
        row.pop("argv", None)  # Output paths are per run.
    history = read(directory / "curve.json")
    for item in history:
        item.pop("checkpoint_sha256")  # ZIP timestamps vary. Compare policy tensors by hash.
    rows = {str(f.relative_to(directory)): digest(f) for f in directory.glob("*/episodes-*.jsonl")}
    return shared, summary, ledger, history, rows


def snapshot(directory):
    entry = read(directory / "resume.json")
    path = directory / f"resume-{entry['slot']}.pt"
    require(digest(path) == entry["sha256"], "Damaged snapshot")
    data = torch.load(path, weights_only=True, map_location="cpu")
    return {k: v for k, v in data.items() if k not in ("progress", "files", "ledger")}


def verify(control, resumed):
    require("resume" not in read(control / "run.json") and "resume" in read(resumed / "run.json"),
            "Specify continuous and resumed runs in this order")
    left, right = results(control), results(resumed)
    compare_state(left, right, "results")
    a, b = snapshot(control), snapshot(resumed)
    require(a["steps"] > read(resumed / "run.json")["resume"]["steps"],
            "Need a shared snapshot after the restart")
    compare_state(a, b)
    return left[1]["final_policy_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("resumed", type=Path)
    args = parser.parse_args()
    print("Matched final policy", verify(args.control, args.resumed))
