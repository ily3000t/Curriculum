"""Run manifests, independent episode seeds and reproducible checkout checks."""

import hashlib
import json
import os
import platform
import random
import re
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path

import numpy as np

from .provenance import REVISION, UPSTREAM, validate

ROOT = Path(__file__).resolve().parents[1]
DAROM = ROOT / "external" / "DAROM"
LEVELS = ("easy", "medium", "hard")
SPLITS = ("smoke", "train", "validation", "test", "reproduction", "probe", "diagnostic")


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def checkout(path):
    sha = git(path, "rev-parse", "HEAD")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise RuntimeError(f"Commit or isolate outstanding changes before running: {path}")
    return sha


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def installed_versions():
    """Resolve the visible version once, even when a venv shadows a parent package."""
    names = {re.sub(r"[-_.]+", "-", dist.name).lower() for dist in distributions() if dist.name}
    return "".join(f"{name}=={version(name)}\n" for name in sorted(names))


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def scenario(split, seed, level, index):
    """Disjoint ranges for SUMO, independent MT19937 streams for upstream NumPy."""
    if not (0 <= seed < 1000 and 0 <= index < 100_000):
        raise ValueError("seed must be in [0, 999], episode index in [0, 99999]")
    key = SPLITS.index(split) * 3 + LEVELS.index(level)
    number = (key * 1000 + seed) * 100_000 + index
    behavior, delay = np.random.SeedSequence(number).generate_state(2)
    return dict(split=split, seed=seed, level=level, index=index,
                sumo=number + 1, behavior=int(behavior), delay=int(delay))


def simulation_args(case, directory):
    files = DAROM / "sumo_files"
    suffix = f"-repeat-{case['rehearsal']}" if "rehearsal" in case else ""
    if case.get("phase") == "stage4b":
        suffix = f"-policy-{case['checkpoint']}"
        if "confirmation_stream" in case:
            suffix += f"-confirm-{case['confirmation_stream']}"
    return [
        str(Path(os.environ["SUMO_HOME"]) / "bin" / ("sumo.exe" if os.name == "nt" else "sumo")),
        "-c", str(files / "mergingP.sumocfg"),
        "--route-files", str(files / f"mergingP_{case['level']}.rou.xml"),
        "--seed", str(case["sumo"]), "--step-length", "0.1", "--no-step-log",
        "--collision.check-junctions", "--collision.action", "remove",
        "--tripinfo-output", str(directory / f"tripinfo-{case['sumo']}{suffix}.xml"), "-Q",
    ]


def initialize_rng(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


@contextmanager
def experiment(purpose, config, cases, *, checkpoint=None, deviations=()):
    """Record the exact episode inputs before starting SUMO, including failed runs."""
    sha = checkout(ROOT)
    upstream = checkout(DAROM)
    if upstream != REVISION:
        raise RuntimeError(f"Expected DAROM {REVISION}, got {upstream}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    directory = ROOT / "runs" / f"{stamp}-{purpose}"
    directory.mkdir(parents=True)
    manifest = json.loads((ROOT / "templates/run.json").read_text(encoding="utf-8"))
    manifest.update(run_id=directory.name, purpose=purpose, status="starting",
                    protocol_deviations=list(deviations))
    manifest["git"].update(commit_sha=sha, dirty=False, upstream_sha=upstream,
                           upstream_url=UPSTREAM)
    manifest["command"].update(cwd=os.getcwd(), argv=[sys.executable, *sys.orig_argv[1:]],
                               non_secret_overrides={"SUMO_HOME": os.environ.get("SUMO_HOME")})
    manifest["config"]["resolved"] = config
    start = time.perf_counter()
    try:
        write_json(directory / "run.json", manifest)
        import torch
        seed = config["seed"]
        initialize_rng(seed)
        inputs = directory / "scenarios.json"
        write_json(inputs, cases)
        files = DAROM / "sumo_files"
        manifest["config"].update(
            scenario_file_hashes={f.name: digest(f) for f in sorted(files.glob("mergingP.*"))
                                  if f.is_file()} | {
                f.name: digest(f) for f in sorted(files.glob("mergingP_*.rou.xml"))},
            split_manifest_path=inputs.name, split_manifest_sha256=digest(inputs),
            checkpoint_sha256=digest(checkpoint) if checkpoint else None)
        manifest["command"]["simulation_argv"] = [simulation_args(case, directory) for case in cases]
        manifest["seeds"].update(python=seed, numpy=seed, torch=seed,
                                 episode_seed_manifest_path=inputs.name)
        lock = directory / "requirements.txt"
        lock.write_text(installed_versions(), encoding="utf-8")
        env = manifest["environment"]
        env.update(os=platform.platform(), python=platform.python_version(),
                   cuda=torch.version.cuda, device=config.get("device", "cpu"),
                   dependencies_lock_path=lock.name, torch_threads=torch.get_num_threads())
        if env["device"] == "cuda":
            env["gpu"] = torch.cuda.get_device_name()
            env["cudnn"] = torch.backends.cudnn.version()
        for name in ("traci", "sumolib", "libsumo", "torch", "gymnasium", "stable_baselines3"):
            env[name] = version(name)
        env["sumo"] = subprocess.check_output(
            [simulation_args(cases[0], directory)[0], "--version"], text=True).splitlines()[0]
        manifest["status"] = "running"
        validate(directory, manifest, expected="running")
        write_json(directory / "run.json", manifest)
        print(f"Run: {directory}", flush=True)
        yield directory, manifest
        if manifest["status"] != "paused":
            manifest["status"] = "completed"
            manifest["summary_path"] = "summary.json"
            if manifest["git"]["commit_sha"] != sha:
                raise ValueError("Revision changed in the run record")
            manifest["config"].setdefault("summary_sha256", digest(directory / "summary.json"))
            validate(directory, manifest)
    except BaseException:
        manifest["status"] = "failed"
        (directory / "failure.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - start
        write_json(directory / "run.json", manifest)
