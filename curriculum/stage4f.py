"""Paired comparison of baseline curricula and single-screen rehearsal on Hard."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np

from . import stage4c, stage4d
from .audit import lines, read, require
from .records import ROOT

INDEPENDENT = ("uniform", "staged", "sfl")
SCREENED = ("d0", "d1", "d2", "e0")
ARMS = ("hard", *INDEPENDENT, *SCREENED)
PAIRS = tuple(("d2", m) for m in ARMS if m != "d2")
BOOTSTRAP_SEED = 46001
DRAWS = 10000


def validate(cfg):
    """Keep the development grid and the small end-to-end fixture distinct."""
    name = "stage4f-smoke" if cfg.get("device") == "cpu" else "stage4f"
    require(cfg == read(ROOT / "configs" / (name + ".json")), "Unexpected 4F design")


def settings(cfg, method):
    keys = ["steps", "interval", "save_every", "validation_episodes", "device"]
    if method == "sfl":
        keys.extend(("probe_episodes", "probe_horizon"))
    return {k: cfg[k] for k in keys}


def check_seeds(metadata, seed):
    cfg = metadata["config"]["resolved"]
    streams = metadata["seeds"]
    require(cfg["seed"] == seed and all(streams[k] == seed for k in ("train", "python", "numpy", "torch"))
            and streams["curriculum"] == cfg["curriculum_seed"] == 10000 + seed
            and streams["validation"] == cfg["validation_seed"] == 84
            and (cfg["method"] not in SCREENED or streams["screening"] == seed),
            "Inconsistent training, validation or curriculum seeds")


def check_delays(rows):
    for row in rows:
        stream = np.random.RandomState(row["delay"]).randint(0, 21, row["steps"])
        require(hashlib.sha256(stream.astype("u1").tobytes()).hexdigest() == row["delays"],
                "Validation delay stream changed")


def compare(paths, *, cfg):
    result = stage4c.compare(paths, methods=ARMS, pairs=PAIRS, independent=INDEPENDENT)
    require(result["matching_first_screen"], "Different Hard screening evidence")
    root = paths[0].parent
    ledgers = stage4d.shared_training(root, result, independent=INDEPENDENT)
    for method, arm in result["arms"].items():
        path = root / arm["run_id"]
        meta = read(path / "run.json")
        check_seeds(meta, result["seed"])
        resolved = meta["config"]["resolved"]
        require(all(resolved[k] == v for k, v in settings(cfg, method).items())
                and resolved["random_fraction"] == 0.2 and resolved["backend"] == "libsumo",
                "Changed study settings")
        curve = read(path / "curve.json")
        for point in curve:
            check_delays(lines(path / f"validation-{point['budget']}" / "episodes-84.jsonl"))
        summary = read(path / "summary.json")
        require(summary["initial_policy_sha256"] == curve[0]["policy_sha256"]
                and summary["final_policy_sha256"] == curve[-1]["policy_sha256"],
                "Inconsistent policy hashes")
        arm["training_levels"] = summary["steps_per_level"]
        if method in ("d0", "d1", "d2"):
            stage4d.exposure(ledgers[method], arm, method)
        if method == "e0":
            arm["step_budget"] = summary["step_budget"]
        if method == "sfl":
            arm["probe_truncations"] = [point["next_selection"]["outcomes"].get("Probe Horizon", 0)
                                        for point in curve[1:-1]]
    return result


def bootstrap(values, indices):
    """Resample whole matched seed differences, conditional on the fixed panel."""
    if None in values:
        return None
    data = np.asarray(values)
    sampled = data[indices].mean(axis=1)
    lo, upper, hi = np.quantile(sampled, [.025, .95, .975])
    return dict(ci95=[float(lo), float(hi)], upper95=float(upper),
                positive=int((data > 1e-12).sum()), negative=int((data < -1e-12).sum()),
                tied=int((np.abs(data) <= 1e-12).sum()))


def aggregate(results):
    report = stage4c.aggregate(results)
    n = len(results)
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(DRAWS, n))
    report["resampling"] = dict(seed=BOOTSTRAP_SEED, draws=DRAWS, unit="training_seed")
    intervals = report["paired"] = {}
    for pair, metrics in report["differences"].items():
        deltas = [row["contrasts"][pair]["delta"] for row in results.values()]
        intervals[pair] = {k: bootstrap([d[k] for d in deltas], indices) for k in metrics}
    return report


def verify(directory):
    cfg = read(directory / "queue.json")["config"]
    validate(cfg)
    return stage4c.verify(directory, study="stage4f", methods=ARMS,
                          analyze=partial(compare, cfg=cfg), summarize=aggregate, method_settings=settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory.resolve(strict=True)), indent=2, allow_nan=False))
