"""Sequential development runs with per-seed audits and restartable state."""

import argparse
import json
import os
import platform
import subprocess
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .records import DAROM, REVISION, ROOT, checkout, digest, installed_versions, write_json
from .report import publish_report
from .schedule import METHODS

RUNS = ROOT / "runs"
OPTIONS = ("steps", "interval", "validation_episodes", "probe_episodes", "probe_horizon", "save_every")
MATCHED_STUDIES = ("stage4d", "stage4e5", "stage4g")
RETENTION_STUDIES = ("stage4c", *MATCHED_STUDIES)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


@contextmanager
def exclusive(path):
    # OS-level lock is released on process exit, including most crash cases.
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def options(cfg):
    if cfg.get("study") in RETENTION_STUDIES:
        return ("steps", "interval", "validation_episodes", "save_every")
    return OPTIONS


def plan(cfg):
    if cfg.get("study") == "stage4f":
        from . import stage4f
        stage4f.validate(cfg)
        return [dict(seed=s, method=m, status="pending", attempts=[])
                for s in cfg["seeds"] for m in stage4f.ARMS]
    retention = cfg.get("study") in RETENTION_STUDIES
    keys = {*options(cfg), "device", "seeds"}
    if retention:
        keys.add("study")
    if (set(cfg) != keys or cfg["device"] not in ("cpu", "cuda")
            or any(type(cfg[k]) is not int or cfg[k] < 1 for k in options(cfg))):
        raise ValueError("Invalid pilot options")
    seeds = cfg["seeds"]
    if (not seeds or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s <= 999 for s in seeds)):
        raise ValueError("Expected unique training seeds in [0, 999]")
    if retention:
        if cfg["study"] == "stage4g":
            from .stage4g import ARMS, validate
            validate(cfg)
        elif cfg["study"] == "stage4e5":
            from .stage4e5 import ARMS
        elif cfg["study"] == "stage4d":
            from .stage4d import ARMS
        else:
            from .stage4c import ARMS
        if cfg["steps"] != 4 * cfg["interval"] or cfg["interval"] <= 100:
            raise ValueError("Retention needs four equal intervals longer than warmup")
        return [dict(seed=s, method=m, status="pending", attempts=[]) for s in seeds for m in ARMS]
    if (cfg["steps"] <= cfg["interval"] or cfg["steps"] % cfg["interval"]
            or cfg["interval"] <= 100 or min(cfg["probe_episodes"], cfg["probe_horizon"]) < 2
            or 3 * cfg["probe_episodes"] * cfg["probe_horizon"] >= cfg["interval"]):
        raise ValueError("Insufficient interval for training and probes")
    return [dict(seed=s, method=m, status="pending", attempts=[]) for s in seeds for m in METHODS]


def run_settings(cfg, job):
    if cfg.get("study") == "stage4f":
        from .stage4f import settings
        return settings(cfg, job["method"])
    return {k: cfg[k] for k in (*options(cfg), "device")}


def arguments(cfg, job, previous):
    args = [sys.executable, "-m", "curriculum.baseline"]
    if previous:
        return args + ["--resume", str(previous)]
    settings = dict(run_settings(cfg, job), seed=job["seed"], method=job["method"])
    for key, value in settings.items():
        args.extend(["--" + key.replace("_", "-"), str(value)])
    if cfg.get("study") == "stage4g":
        args.append("--diagnostic-grid")
    return args


def matched_arguments(cfg, job, previous, hard):
    """Produce the common prefix once, then preserve it in its own paused run."""
    args = arguments(cfg, job, previous)
    if job["seed"] != hard["seed"] or hard["method"] != "hard":
        raise ValueError("Wrong Hard control")
    if cfg.get("study") == "stage4f":
        from .stage4f import INDEPENDENT
        if job["method"] in INDEPENDENT:
            return args
    cut = 2 * cfg["interval"]
    if job["method"] == "hard":
        through = read(previous / "resume.json")["steps"] if previous else 0
        if through < cut:
            args.extend(["--pause-after", str(cut)])
        elif through == cut:
            hard["prefix"] = previous.name
        elif "prefix" not in hard:
            raise ValueError("Missing Hard midpoint")
    elif not previous:
        if "prefix" not in hard:
            raise ValueError("Missing Hard midpoint")
        args.extend(["--fork-hard", str(RUNS / hard["prefix"])])
    return args


def previous_run(job, cfg):
    for attempt in reversed(job["attempts"]):
        if not attempt.get("run_id"):
            continue
        path = RUNS / attempt["run_id"]
        entry = read(path / "run.json")
        settings = entry["config"]["resolved"]
        if (path.parent != RUNS or entry["purpose"] != "baseline-" + job["method"]
                or settings["seed"] != job["seed"]
                or any(settings[k] != v for k, v in run_settings(cfg, job).items())):
            raise ValueError("Unexpected previous run")
        if entry["status"] == "completed" or (path / "resume.json").is_file():
            return path
    return None


def execute(directory, batch):
    from .audit import audit, compare

    def publish():
        batch["updated"] = now()
        write_json(directory / "queue.json", batch)
        publish_report(directory, batch)

    cfg = batch["config"]
    pause = directory / "PAUSE"
    results = {}
    for seed in cfg["seeds"]:
        paths = []
        jobs = [j for j in batch["jobs"] if j["seed"] == seed]
        for job in jobs:
            source = previous_run(job, cfg)
            while not (source and read(source / "run.json")["status"] == "completed"):
                if pause.exists():
                    batch["status"] = "paused"
                    publish()
                    return
                if checkout(ROOT) != batch["sha"] or checkout(DAROM) != REVISION:
                    raise RuntimeError("Checkout changed during batch")
                if cfg.get("study") in (*MATCHED_STUDIES, "stage4f"):
                    command = matched_arguments(cfg, job, source, jobs[0])
                else:
                    command = arguments(cfg, job, source)
                command.extend(["--pause-file", str(pause)])
                name = f"{seed}-{job['method']}-{len(job['attempts']) + 1}.log"
                attempt = dict(start=now(), argv=command, log=name)
                job["attempts"].append(attempt)
                job["status"] = "running"
                publish()
                with (directory / name).open("x", encoding="utf-8") as output, subprocess.Popen(
                        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=output,
                        text=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                        encoding="utf-8") as process:
                    attempt["pid"] = process.pid
                    publish()
                    for line in process.stdout:
                        output.write(line)
                        output.flush()
                        if line.startswith("Run: "):
                            attempt["run_id"] = Path(line[5:].strip()).name
                            publish()
                    attempt.update(exit_code=process.wait(), end=now())
                if attempt["exit_code"] or "run_id" not in attempt:
                    job["status"] = "failed"
                    raise RuntimeError(f"Training exited early, inspect {name}")
                source = RUNS / attempt["run_id"]
                status = read(source / "run.json")["status"]
                if status == "paused":
                    if ("--pause-after" in command and not pause.exists()
                            and read(source / "resume.json")["steps"] == 2 * cfg["interval"]):
                        continue
                    job["status"] = batch["status"] = "paused"
                    publish()
                    return
                if status != "completed":
                    raise RuntimeError(f"Unexpected run status: {status}")
            path = source
            shared, summary = audit(path)
            if (shared["git"]["commit_sha"] != batch["sha"] or summary["method"] != job["method"]
                    or shared["settings"]["seed"] != seed or shared["dependencies"] != batch["packages"]):
                raise RuntimeError("Child run differs from pilot identity")
            job.update(status="completed", run_id=path.name, validation_auc=summary["validation_auc"])
            paths.append(path)
            publish()
        if cfg.get("study") == "stage4f":
            from . import stage4f
            results[str(seed)] = stage4f.compare(paths, cfg=cfg)
            write_json(directory / "summary.json", stage4f.aggregate(results))
        elif cfg.get("study") in RETENTION_STUDIES:
            from .stage4c import aggregate
            if cfg["study"] == "stage4g":
                from .stage4g import aggregate, compare as compare_retention
            elif cfg["study"] == "stage4e5":
                from .stage4e5 import compare as compare_retention
            elif cfg["study"] == "stage4d":
                from .stage4d import compare as compare_retention
            else:
                from .stage4c import compare as compare_retention
            results[str(seed)] = compare_retention(paths)
            write_json(directory / "summary.json", aggregate(results))
        else:
            results[str(seed)] = compare(paths)
            write_json(directory / "summary.json", results)
    batch["status"] = "completed"
    publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path)
    group.add_argument("--resume", type=Path)
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    with exclusive(RUNS / "pilot.lock"):
        sha = checkout(ROOT)
        if checkout(DAROM) != REVISION:
            raise RuntimeError("Unexpected DAROM revision")
        packages = installed_versions()
        if args.resume:
            directory = args.resume.resolve(strict=True)
            if directory.parent != RUNS:
                raise ValueError("Specify a local pilot directory")
            batch = read(directory / "queue.json")
            if (batch["sha"] != sha or batch["packages"] != digest(directory / "requirements.txt")
                    or (directory / "requirements.txt").read_text(encoding="utf-8") != packages):
                raise ValueError("Pilot requires the original revision and dependencies")
            expected = plan(batch["config"])
            if [(j["method"], j["seed"]) for j in expected] != [
                    (j["method"], j["seed"]) for j in batch["jobs"]]:
                raise ValueError("Changed job order")
            if (directory / "PAUSE").exists():
                raise ValueError("Rename the PAUSE file before continuing")
        else:
            cfg = read(args.config)
            jobs = plan(cfg)
            directory = RUNS / (now() + "-pilot")
            directory.mkdir()
            lock = directory / "requirements.txt"
            lock.write_text(packages, encoding="utf-8")
            batch = dict(sha=sha, upstream_sha=REVISION, config=cfg, jobs=jobs,
                         python=platform.python_version(), packages=digest(lock), launches=[])
        batch["launches"].append(dict(start=now(), pid=os.getpid(),
                                      argv=[sys.executable, *sys.orig_argv[1:]], cwd=os.getcwd()))
        batch["status"] = "running"
        write_json(directory / "queue.json", batch)
        print(f"Pilot: {directory}", flush=True)
        try:
            execute(directory, batch)
        except BaseException:
            batch["status"] = "failed"
            batch["launches"][-1]["error"] = traceback.format_exc()
            write_json(directory / "queue.json", batch)
            publish_report(directory, batch)
            raise


if __name__ == "__main__":
    main()
