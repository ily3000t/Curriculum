"""Check four completed runs for matching settings and rebuild their validation curves."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .evaluate import summarize
from .records import LEVELS, digest, scenario
from .schedule import METHODS, Schedule, normalized_area


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(path):
    metadata = read(path / "run.json")
    config = metadata["config"]
    cfg = config["resolved"]
    method = cfg["method"]
    require(metadata["status"] == "completed" and metadata["purpose"] == "baseline-" + method,
            "Incomplete or incompatible run")
    summary = read(path / "summary.json")
    require(summary["method"] == method, "Mislabeled method")
    manifest = path / config["split_manifest_path"]
    ledger = path / "training.jsonl"
    require(digest(manifest) == config["split_manifest_sha256"] and
            digest(ledger) == config["training_ledger_sha256"], "Scenario or training records changed")
    valid = [scenario("validation", cfg["validation_seed"], "hard", i)
             for i in range(cfg["validation_episodes"])]
    grid = list(range(0, cfg["steps"] + 1, cfg["interval"]))
    probes = [scenario("probe", cfg["seed"], level, i * cfg["probe_episodes"] + j)
              for i in range(len(grid) - 2) for level in LEVELS
              for j in range(cfg["probe_episodes"])] if method == "sfl" else []
    require(read(manifest) == valid + probes, "Validation or probe split drift")
    controls = Counter()
    starts = Counter()
    episodes = []
    training = lines(ledger)
    outcomes = Counter(r["outcome"] for r in training[1::2])
    require(outcomes == Counter(summary["training_outcomes"]), "Training event mismatch")
    expected = cfg["steps"] - summary["probe_steps"]
    require(len(training) % 2 == 1, "Missing final training reset")
    for index in range(0, len(training), 2):
        case = training[index]["case"]
        level = case["level"]
        starts[level] += 1
        require(case == scenario("train", cfg["seed"], level, index // 2), "Unexpected train scenario")
        if index + 1 < len(training):
            require(training[index + 1]["index"] == case["index"], "Broken episode ordering")
            steps = training[index + 1]["steps"]
        else:
            steps = expected - sum(controls.values())
        require(steps >= 0, "Training overran the budget")
        controls[level] += steps
        episodes.append((level, steps))
    require(controls == Counter(summary["steps_per_level"]), "Level exposure mismatch")
    curve = read(path / "curve.json")
    require(Counter(curve[-1]["starts_per_level"]) == starts, "Episode starts mismatch")
    require([x["budget"] for x in curve] == grid, "Invalid evaluation grid")
    require(curve[-1]["updates"] == summary["updates"] and
            curve[-1]["validation"] == summary["final_validation"] and
            Counter(curve[-1]["steps_per_level"]) == controls, "Final checkpoint mismatch")
    schedule = Schedule(method, cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])
    points = []
    used = []
    selections = []
    for item in curve:
        step = item["budget"]
        require(item["training_steps"] + schedule.probe_steps == step and
                item["probe_steps"] == schedule.probe_steps, f"Step accounting error at {step}")
        require(item["updates"] == max(0, item["training_steps"] - cfg["sac"]["learning_starts"]),
                "Optimizer step mismatch")
        require(digest(path / f"budget-{step}.zip") == item["checkpoint_sha256"], "Checkpoint changed")
        rows = lines(path / f"validation-{step}" / f"episodes-{cfg['validation_seed']}.jsonl")
        require([{k: row[k] for k in valid[0]} for row in rows] == valid, "Validation episodes changed")
        metrics = summarize(rows)
        require(metrics == item["validation"], "Inconsistent validation results")
        points.append([step, metrics["outcomes"]["Arrived"]["fraction"]])
        if method == "sfl" and 0 < step < cfg["steps"]:
            batch = lines(path / f"probe-{step}" / f"episodes-{cfg['seed']}.jsonl")
            require(all(0 < row["steps"] <= cfg["probe_horizon"] for row in batch), "Invalid probe cost")
            used.extend({k: row[k] for k in valid[0]} for row in batch)
            report = schedule.update(batch, cfg["probe_episodes"])
            report["top"] = list(report["top"])
            report["outcomes"] = dict(Counter(row["outcome"] for row in batch))
            require(report == item["next_selection"], "SFL score mismatch")
            selections.append((item["training_steps"], batch))
    require(used == probes and len({r["sumo"] for r in used}) == len(used), "Unexpected probes")
    require(summary["training_steps"] == expected and summary["probe_steps"] == schedule.probe_steps
            and summary["budget"] == cfg["steps"], "Budget mismatch")
    require(summary["validation_curve"] == points and normalized_area(points) == summary["validation_auc"],
            "Learning curve mismatch")
    # SB3 resets a terminal episode before handing the checkpoint back to the
    # sampler. A reset exactly at a boundary still uses the preceding scores.
    replay = Schedule(method, cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])
    updates = iter(selections)
    pending = next(updates, None)
    consumed = 0
    for level, steps in episodes:
        while pending and pending[0] < consumed:
            replay.update(pending[1], cfg["probe_episodes"])
            pending = next(updates, None)
        require(replay.next_level() == level, f"Sampler replay mismatch at step {consumed}")
        replay.control[level] += steps
        consumed += steps
    shared = dict(git=metadata["git"], environment=metadata["environment"],
                  dependencies=digest(path / metadata["environment"]["dependencies_lock_path"]),
                  settings={k: v for k, v in cfg.items() if k != "method"},
                  scenarios=config["scenario_file_hashes"], validation=valid,
                  initial_policy=summary["initial_policy_sha256"])
    return shared, summary


def compare(paths):
    reference = None
    results = {}
    for path in paths:
        common, summary = audit(path)
        if reference is None:
            reference = common
        require(reference == common, "Incompatible environments, settings, seeds or initial policy")
        method = summary["method"]
        require(method not in results, f"Duplicate method {method}")
        results[method] = {k: summary[k] for k in ("training_steps", "probe_steps", "updates",
                                                 "steps_per_level", "validation_curve", "validation_auc")}
    require(set(results) == set(METHODS), "Need one run per baseline")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs=4)
    print(json.dumps(compare(parser.parse_args().directories), indent=2))
