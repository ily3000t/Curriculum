"""Shared, simulator-free checks for a SUMO run, both at runtime and on disk."""

import argparse
import hashlib
import json
import re
from pathlib import Path

UPSTREAM = "https://github.com/amin-tabrizian/DAROM.git"
REVISION = "eabd572fc0aece579e5b553bdc7af27a8b81d03a"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(directory, record, *, expected="completed"):
    require(record["run_id"] == directory.name and record["purpose"] and record["status"] == expected,
            "Wrong identity or incomplete run")
    git = record["git"]
    require(re.fullmatch("[0-9a-f]{40}", git["commit_sha"] or "") and git["dirty"] is False and
            not git["patch_path"], "Expected clean committed code")
    require(git["upstream_url"] == UPSTREAM and git["upstream_sha"] == REVISION and
            not git["upstream_patch_path"], "Unverified DAROM source")
    command = record["command"]
    require(command["cwd"] and isinstance(command["argv"], list) and len(command["argv"]) >= 2
            and all(isinstance(x, str) and x for x in command["argv"]), "Missing invocation")
    cfg, seeds, env = record["config"], record["seeds"], record["environment"]
    seed = cfg["resolved"]["seed"]
    require(type(seed) is int and all(type(seeds[k]) is int and seeds[k] == seed
                                    for k in ("python", "numpy", "torch")), "Inconsistent RNGs")
    require(all(env[k] for k in ("os", "python", "torch", "sumo", "sumolib", "gymnasium",
                                "traci", "stable_baselines3", "device")), "Missing environment")
    if env["device"] == "cuda":
        require(env["cuda"] and env["gpu"], "Missing GPU version")
    lock = directory / "requirements.txt"
    require(env["dependencies_lock_path"] == lock.name and lock.stat().st_size, "Missing dependency lock")
    require(cfg["scenario_file_hashes"] and all(re.fullmatch("[0-9a-f]{64}", h)
            for h in cfg["scenario_file_hashes"].values()), "Missing SUMO source hashes")
    inputs = directory / "scenarios.json"
    require(seeds["episode_seed_manifest_path"] == cfg["split_manifest_path"] == inputs.name and
            sha(inputs) == cfg["split_manifest_sha256"], "Changed scenario manifest")
    cases = json.loads(inputs.read_text(encoding="utf8"))
    require(cases and isinstance(cases, list), "Empty split")
    owners = {}
    for case in cases:
        split = case["split"]
        require(split in ("smoke", "train", "validation", "test", "reproduction", "probe", "diagnostic")
                and all(type(case[k]) is int for k in ("seed", "index", "sumo", "behavior", "delay")),
                "Missing episode seeds or split")
        require(owners.setdefault(case["sumo"], split) == split, "SUMO traffic reused across splits")
    if expected == "completed":
        result = directory / "summary.json"
        require(record["summary_path"] == result.name and result.stat().st_size, "Missing summary")
        if "summary_sha256" in cfg:
            require(sha(result) == cfg["summary_sha256"], "Changed summary")
    return len(cases)


def audit(directory):
    record = json.loads((directory / "run.json").read_text(encoding="utf8"))
    return validate(directory, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for folder in parser.parse_args().runs:
        print(folder.name, audit(folder), "scenario entries")
