"""One audited GPU continuation per seed, with restart and automatic CPU evaluation."""

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from . import stage5ar5 as prior
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h6c import check_environment
from .stage5a1 import cases, csv_text
from .stage5a2 import RUNS


@dataclass(frozen=True)
class Continuation:
    arm: str
    queue_name: str
    trial_name: str
    cap: int
    prepare: Callable
    allocation: Callable
    settings: Callable
    parent: Callable
    train: Callable
    inspect: Callable
    trial_note: str
    queue_note: str
    analysis: str

    def trial(self, d, q, src, task):
        previous = None
        if q["active_run"]:
            old = RUNS / q["active_run"]
            paused = read(old / "run.json")
            require(
                paused["status"] == "paused"
                and digest(old / "run.json") == q["paused_sha"]
                and paused["git"]["commit_sha"] == q["commit_sha"]
                and paused["config"]["resolved"] == task,
                "invalid restart",
            )
            previous = old / self.arm
        seed = task["seed"]
        parent = self.parent(task["shared"], src)
        with experiment(
            self.trial_name,
            task,
            [scenario("train", seed, "hard", 0)],
            deviations=[self.trial_note],
        ) as (folder, m):
            check_environment(folder, m, src)
            require(m["git"]["commit_sha"] == q["commit_sha"], "training checkout")
            q["active_run"] = folder.name
            write_json(d / "queue.json", q)
            m.update(queue=d.name, resumed_from=previous.parent.name if previous else None)
            m["seeds"].update(train=seed, curriculum=task["curriculum_seed"], matching=48401)
            m["command"].update(simulation_argv=[], training_argv_ledgers=[self.arm + "/training.jsonl"])
            write_json(folder / "run.json", m)
            job = m["job"] = prior.process.isolated(
                self.train, folder / self.arm, src, parent, d / "PAUSE", previous
            )
            write_json(folder / "run.json", m)
            if job["remaining"]:
                m["status"] = "paused"
                return None
            result, records = self.inspect(folder / self.arm, src, task, job)
            write_json(folder / "scenarios.json", [r["case"] for r in records])
            m["config"]["split_manifest_sha256"] = digest(folder / "scenarios.json")
            m["command"]["simulation_argv"] = [r["argv"] for r in job["restores"] + records]
            write_json(folder / "summary.json", result)
        return dict(run=folder.name, sha256=digest(folder / "run.json"))

    def evidence(self, q, cfg, bank, s, deep):
        item = q["verified"][s]
        d = RUNS / item["run"]
        m = prior.design.checked(d, item["sha256"])
        src = bank[s]
        task = self.settings(cfg, src, s)
        require(
            m["purpose"] == self.trial_name
            and m["git"]["commit_sha"] == q["commit_sha"]
            and m["config"]["resolved"] == task
            and m["job"] == read(d / self.arm / "job.json"),
            "trial identity",
        )
        check_environment(d, m, src)
        result = read(d / "summary.json")
        if deep:
            report, records = self.inspect(d / self.arm, src, task, m["job"])
            require(
                report == result
                and read(d / "scenarios.json") == [r["case"] for r in records]
                and m["command"]["simulation_argv"] == [r["argv"] for r in m["job"]["restores"] + records],
                "trial integrity",
            )
        return result

    def totals(self, q, cfg, bank, deep=False):
        require(list(q["verified"]) == list(self.allocation()), "missing training seed")
        rows = [self.evidence(q, cfg, bank, s, deep) for s in q["verified"]]
        require(sum(x["controls"] for x in rows) == self.cap, "formal training budget")
        return dict(controls=self.cap, simulation=sum(x["simulation"] for x in rows), rows=rows)

    def verify(self, d, deep=True):
        bank, cfg = self.prepare()
        m = read(d / "run.json")
        q = read(d / "queue.json")
        require(
            audit(d) == 8
            and m["purpose"] == self.queue_name
            and m["config"]["resolved"] == cfg
            and digest(d / "queue.json") == m["config"]["queue_sha256"]
            and q["status"] == "completed"
            and q["commit_sha"] == m["git"]["commit_sha"]
            and read(d / "scenarios.json") == cases(),
            "training queue",
        )
        result = self.totals(q, cfg, bank, deep)
        require(
            read(d / "summary.json") == result
            and (d / "resources.csv").read_text(encoding="utf8") == csv_text(result["rows"]),
            "resource mismatch",
        )
        return q

    def run(self, previous=None):
        require(torch.cuda.is_available(), "GPU required")
        bank, cfg = self.prepare(full=True)
        existing = sorted(RUNS.glob("*-" + self.queue_name))
        require(
            (not previous and not existing)
            or (previous and existing and previous.resolve() == existing[-1].resolve()),
            "inspect existing queue",
        )
        remaining = 8 if previous is None else 8 - len(read(previous / "queue.json")["verified"])
        require(shutil.disk_usage(RUNS).free > (2 + remaining) * 1024**3, "insufficient storage")
        with experiment(self.queue_name, cfg, cases(), deviations=[self.queue_note]) as (d, m):
            q = dict(
                commit_sha=m["git"]["commit_sha"],
                verified={},
                active=None,
                active_run=None,
                status="running",
                previous=None,
            )
            if previous:
                old = read(previous / "queue.json")
                manifest = read(previous / "run.json")
                require(
                    manifest["purpose"] == self.queue_name
                    and old["status"] == manifest["status"] == "paused"
                    and manifest["git"]["commit_sha"] == old["commit_sha"] == q["commit_sha"]
                    and manifest["config"]["resolved"] == cfg
                    and digest(previous / "queue.json") == manifest["config"]["queue_sha256"]
                    and list(old["verified"]) == list(cfg["work"])[: len(old["verified"])],
                    "invalid pause",
                )
                q.update(old, previous=previous.name, status="running")
            m["seeds"].update(training=list(DEV.seeds), matching=48401)
            m["command"]["simulation_argv"] = []
            write_json(d / "run.json", m)
            write_json(d / "queue.json", q)
            try:
                for s in cfg["work"]:
                    if s in q["verified"]:
                        self.evidence(q, cfg, bank, s, True)
                        continue
                    if (d / "PAUSE").exists():
                        m["status"] = q["status"] = "paused"
                        return
                    prior.process.check_source(q["commit_sha"])
                    check_environment(d, m, bank[s])
                    require(q["active"] in (None, s), "wrong active trial")
                    q["active"] = s
                    print("Starting", s, flush=True)
                    rec = self.trial(d, q, bank[s], self.settings(cfg, bank[s], s))
                    if not rec:
                        q["paused_sha"] = digest(RUNS / q["active_run"] / "run.json")
                        m["status"] = q["status"] = "paused"
                        return
                    q["verified"][s] = rec
                    q.update(active=None, active_run=None)
                    write_json(d / "queue.json", q)
                    print("Verified", s, flush=True)
                result = self.totals(q, cfg, bank)
                write_json(d / "summary.json", result)
                (d / "resources.csv").write_text(csv_text(result["rows"]), encoding="utf8", newline="")
                q["status"] = "completed"
                print("Completed", d, self.cap, flush=True)
            except BaseException:
                q["status"] = "failed"
                raise
            finally:
                write_json(d / "queue.json", q)
                m["config"]["queue_sha256"] = digest(d / "queue.json")
        return d

    def cli(self):
        p = argparse.ArgumentParser()
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--start", action="store_true")
        g.add_argument("--resume", type=Path)
        g.add_argument("--preflight", action="store_true")
        g.add_argument("--verify", type=Path)
        p.add_argument("--evaluate-after", action="store_true")
        args = p.parse_args()
        if args.verify:
            print("Verified", len(self.verify(args.verify)["verified"]))
        elif args.preflight:
            print(self.prepare(full=True)[1]["work"])
        else:
            cpu = RUNS.parent / ".venv/Scripts/python.exe"
            if args.evaluate_after:
                require(cpu.is_file(), "missing CPU runtime")
            d = self.run(args.resume)
            if d and args.evaluate_after:
                prior.process.check_source(read(d / "run.json")["git"]["commit_sha"])
                subprocess.run([str(cpu), "-u", "-m", self.analysis, str(d), "--evaluate"], check=True)
