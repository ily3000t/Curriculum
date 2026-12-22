"""Independent quota replication with a second, equal-training-step policy grid."""

import argparse
import json
from pathlib import Path
from statistics import mean

from . import stage4c, stage4d, stage4f
from .audit import lines, read, require
from .records import digest

SEEDS = [89, 113, 137, 163, 191, 223, 251, 277]
ARMS = ("hard", "d0", "d1", "d2")
PAIRS = (("d2", "d1"), ("d2", "hard"), ("d2", "d0"), ("d1", "d0"), ("d0", "hard"))


def validate(cfg):
    design = (cfg["seeds"], cfg["steps"], cfg["interval"], cfg["validation_episodes"], cfg["save_every"])
    require(cfg["study"] == "stage4g" and cfg["device"] in ("cpu", "cuda") and
            design in ((SEEDS, 200000, 50000, 51, 10000), ([42], 480, 120, 1, 100)),
            "Unexpected replication design")


def grid_file(root, row):
    name = row["run_id"]
    require(Path(name).name == name and name not in ("", ".", ".."), "Invalid policy source")
    return root / name / f"train-{row['training_steps']}.zip"


def check_grid(path, meta, arm):
    cfg = meta["config"]["resolved"]
    stride = cfg["save_every"]
    start = (cfg["steps"] // (2*stride) + 1)*stride
    grid = read(path / "summary.json")["train_grid"]
    expected = list(range(start, min(cfg["steps"], arm["training_steps"] + 1), stride))
    require(cfg["diagnostic_grid"] and [p["training_steps"] for p in grid] == expected,
            "Incomplete diagnostic grid")
    for p in grid:
        file = grid_file(path.parent, p)
        source = read(file.parent / "run.json")
        require(source["git"] == meta["git"] and source["config"]["resolved"] == cfg and
                p["updates"] == p["training_steps"] - cfg["sac"]["learning_starts"] and
                p["budget"] == p["training_steps"] + arm["probe_steps"] and
                digest(file) == p["sha256"], "Changed training-step policy")
    return grid


def allocation(arms, choices):
    first, second = choices["d1"], choices["d2"]
    k = arms["d1"]["rounds"][0]["candidates"]
    require(not choices["d0"] and len({arms[m]["probe_steps"] for m in ARMS[1:]}) == 1,
            "Unmatched screen charges")
    n = min(k, len(first), len(second))
    require(first[:n] == second[:n], "Changed first pass")
    changed = [i for i, (a, b) in enumerate(zip(first, second), 1) if a != b]
    return dict(complete=all(arms[m]["allocation"]["completed"] == 2*k for m in ("d1", "d2")),
                extra_regressions=arms["d2"]["allocation"]["completed_regressions"] -
                                  arms["d1"]["allocation"]["completed_regressions"],
                first_difference=changed[0] if changed else None, changed=len(changed))


def compare(paths):
    result = stage4c.compare(paths, methods=ARMS, pairs=PAIRS)
    require(result["matching_first_screen"], "Different screening decisions")
    root = paths[0].parent
    ledgers = stage4d.shared_training(root, result)
    arms, choices = result["arms"], {}
    for method, arm in arms.items():
        path = root / arm["run_id"]
        meta = read(path / "run.json")
        stage4f.check_seeds(meta, result["seed"])
        for p in read(path / "curve.json"):
            stage4f.check_delays(lines(path / f"validation-{p['budget']}" / "episodes-84.jsonl"))
        arm["grid"] = check_grid(path, meta, arm)
        if method != "hard":
            choices[method] = stage4d.exposure(ledgers[method], arm, method)
    result["quota"] = allocation(arms, choices)
    return result


def aggregate(results):
    report = stage4f.aggregate(results)
    delta = {s: r["contrasts"]["d2-d1"]["delta"]["auc"] for s, r in results.items()}
    if len(delta) > 1:
        report["loo_auc"] = {s: mean(v for t, v in delta.items() if s != t) for s in delta}
    return report


def verify(directory):
    validate(read(directory / "queue.json")["config"])
    return stage4c.verify(directory, study="stage4g", methods=ARMS, analyze=compare, summarize=aggregate)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory.resolve(strict=True)), indent=2, allow_nan=False))
