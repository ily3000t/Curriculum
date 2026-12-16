"""Rebuild one training run or compare the original four matched baselines."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import step_budget
from .darom import TERMINALS
from .evaluate import summarize
from .records import LEVELS, digest, scenario
from .retention import SCREENED, Retention, collisions, screen
from .schedule import METHODS, Schedule, normalized_area


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_screen(path, config, training, item):
    cfg = config["resolved"]
    cut = item["budget"]
    folder = path / f"screen-{cut}"
    ledger = folder / f"episodes-{cfg['seed']}.jsonl"
    commands = folder / "commands.jsonl"
    require(digest(commands) == config["screening_commands_sha256"][f"screen-{cut}/commands.jsonl"],
            "Screening command log changed")
    rows, calls = lines(ledger), lines(commands)
    require(len(rows) == len(calls), "Missing screening calls")
    initial = {}
    pairs = iter(zip(rows, calls))

    def evaluate(case):
        pair = next(pairs, None)
        require(pair is not None, "Missing screening result")
        row, call = pair
        argv = call["argv"]
        require(call["case"] == case and all(row[k] == v for k, v in case.items())
                and argv[argv.index("--seed") + 1] == str(case["sumo"])
                and row["interventions"] == 0 and 0 < row["steps"] <= row["sim_steps"] <= 2010,
                "Screening case or charge mismatch")
        require(initial.setdefault(case["sumo"], row["initial_observation"]) == row["initial_observation"],
                "Changed traffic in policy pair")
        delays = np.random.RandomState(case["delay"]).randint(0, 21, row["steps"])
        require(hashlib.sha256(delays.astype("u1").tobytes()).hexdigest() == row["delays"],
                "Screening delay mismatch")
        return row

    cases = collisions(training, cfg["seed"], item["training_steps"], cfg["retention"]["window"])
    result = screen(cfg, cut, cases, evaluate)
    require(next(pairs, None) is None and dict(result, ledger_sha256=digest(ledger)) == item["screen"],
            "Unexpected calls or screening decision")
    return result


def check_exposure(training, episodes, item):
    through = item["training_steps"]
    consumed = 0
    counts = dict(fresh=0, rehearsals=0, regressions=0, rehearsal_steps=0)
    for i, (_, steps) in enumerate(episodes):
        if not through or consumed > through:
            break
        case = training[2 * i]["case"]
        if "rehearsal" in case:
            counts["rehearsals"] += 1
            counts["regressions"] += int(case["regression"])
            counts["rehearsal_steps"] += min(steps, through - consumed)
        else:
            counts["fresh"] += 1
        consumed += steps
    require(counts == item["exposure"] and
            counts["fresh"] + counts["rehearsals"] == item["starts_per_level"].get("hard", 0),
            "Rehearsal exposure mismatch")


def audit(path):
    metadata = read(path / "run.json")
    config = metadata["config"]
    cfg = config["resolved"]
    method = cfg["method"]
    adaptive = method in SCREENED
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
        if not adaptive:
            require(case == scenario("train", cfg["seed"], level, index // 2), "Unexpected train scenario")
        if index + 1 < len(training):
            require(training[index + 1]["index"] == index // 2, "Broken episode ordering")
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

    def new_schedule():
        if adaptive:
            return Retention(cfg)
        return Schedule(method, cfg["curriculum_seed"], cfg["steps"], cfg["random_fraction"])

    schedule = new_schedule()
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
        if adaptive:
            check_exposure(training, episodes, item)
            require(("screen" in item) == (step in cfg["retention"]["cuts"]), "Unexpected screening grid")
            if "screen" in item:
                report = check_screen(path, config, training, item)
                schedule.probe_steps += report["steps"]
                selections.append((item["training_steps"], report))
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
    replay = new_schedule()
    updates = iter(selections)
    pending = next(updates, None)
    consumed = 0
    for episode, (level, steps) in enumerate(episodes):
        while pending and pending[0] < consumed:
            if adaptive:
                replay.refresh(pending[1])
            else:
                replay.update(pending[1], cfg["probe_episodes"])
            pending = next(updates, None)
        case = replay.next_case(cfg["seed"], episode)
        require(case == training[2 * episode]["case"], f"Sampler replay mismatch at step {consumed}")
        if "rehearsal" in case:
            replay.charge_rehearsal(case, steps)
            if episode + 1 < len(episodes):
                replay.finish_rehearsal(case, training[2 * episode + 1]["outcome"])
            elif "rehearsal_limit" in case:
                require(steps < case["rehearsal_limit"], "Open rehearsal at budget limit")
        elif episode + 1 < len(episodes):
            require(training[2 * episode + 1]["outcome"] in TERMINALS, "Unexpected training endpoint")
        replay.control[level] += steps
        consumed += steps
    if adaptive:
        if replay.by_step:
            if pending:
                replay.refresh(pending[1])
            require(step_budget.report(replay.memory) == summary["step_budget"], "Step budget mismatch")
        exposure = replay.exposure()
        require(exposure == summary["exposure"] == curve[-1]["exposure"] and
                exposure["rehearsals"] * 10 <= len(episodes) and schedule.probe_steps * 10 <= cfg["steps"],
                "Invalid rehearsal or screening totals")
        require(sum(r["simulation_steps"] for _, r in selections) == summary["simulation_steps"]["probe"],
                "Missing screening simulation steps")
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
    parser.add_argument("directories", type=Path, nargs="+", help="one training run or all four baselines")
    paths = parser.parse_args().directories
    if len(paths) not in (1, 4):
        parser.error("Specify one run or the four baselines")
    print(json.dumps(audit(paths[0])[1] if len(paths) == 1 else compare(paths), indent=2))
