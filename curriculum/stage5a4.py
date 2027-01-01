"""5A.4 engineering only. Exercise mixed SUMO schedules and two kinds of SAC restore."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import recovery, stage4k1 as k1, stage5a2 as pools, stage5a3 as offline
from .audit import lines, read, require
from .cycle_training import Milestones
from .matched_audit import load_state
from .mixed_schedule import MixedSchedule
from .provenance import audit
from .records import digest, experiment, scenario, write_json
from .stage4h4b import snapshot
from .stage4h6c import check_environment
from .stage4k2 import Draws, learner
from .stage5a1 import MODES, protocol
from .verify_resume import compare_state

PURPOSE = "stage5a4-pilot"
REFERENCE = pools.RUNS/"20261229T122853.682508Z-stage4k4-pilot"
REFERENCE_SHA = "772aec08e09b2102ccd00241d63231928ae0466b8f314fe7087bc12b28ac6aa9"
SCHEDULE_SHA = "ed0568eee2649e751735b4a99d1f68c7bb46699decb8c1cc7d39e0f5c1ce4413"
SHARED = 6000
REPEAT = "continuous"
CAP = 17500


def budget(cfg):
    require(cfg["pilot"] and cfg["seed"] == k1.PILOT and cfg["device"] == "cuda"
            and (cfg["prefix"], cfg["pivot"], cfg["steps"], cfg["second_steps"]) == (5000, 7500, 10000, 750)
            and cfg["sac"]["train_freq"] == cfg["sac"]["gradient_steps"] == 1, "Wrong pilot")
    jobs = {mode: cfg["steps"]-cfg["prefix"] for mode in MODES}
    jobs["resumed"] = cfg["steps"]-cfg["pivot"]
    require(sum(jobs.values()) == CAP, "Unapproved budget")
    return jobs


def predictions(cfg):
    """Freeze a same-seed, same-horizon estimate before observing the new learner."""
    require(digest(REFERENCE/"run.json") == REFERENCE_SHA and audit(REFERENCE) == 1, "Wrong pilot reference")
    old = read(REFERENCE/"run.json")["jobs"]

    def stream(arm):
        ledger = REFERENCE/arm/"training.jsonl"
        require(digest(ledger) == old[arm]["end"]["ledger"], "Changed reference journal")
        rows = lines(ledger)
        return [(a["case"], b["steps"], b["outcome"]) for a, b in zip(rows[:-1:2], rows[1::2], strict=True)]

    first = cfg["background_start"]+cfg["first_cases"]
    prefix = stream("fresh")[:first]
    cases = stream("natural")[cfg["background_start"]:]
    cases += [e for e in stream("fresh")[first:] if e[0]["role"] == "second"]
    supply = {offline.identity(c): (n, end) for c, n, end in cases}
    draws = Draws(cfg).load(REFERENCE/"fresh/end.npz", old["fresh"]["draws"])
    cumulative = np.r_[0, np.cumsum(draws.count.sum(axis=0))]
    require(len(supply) == len(cases) and prefix == stream("replay")[:first]
            and SHARED < sum(n for _, n, _ in prefix) == old["fresh"]["events"]["begin1"],
            "Invalid common prefix or reference supply")
    result = {}
    for mode in MODES:
        row, _, _ = offline.replay(cfg, mode, prefix, supply, cumulative)
        result[mode] = dict(first_end=row["first_end"], H=row["H_read_proxy"], B=row["B_read_proxy"],
                            at_pivot=row["special150"], last=row["last_special"], trace=row["trace"])
    return result


def inputs(schedules):
    require(digest(schedules/"run.json") == SCHEDULE_SHA and audit(schedules) > 0
            and read(schedules/"run.json")["config"]["resolved"]["protocol"] == protocol()["protocol"]
            and digest(pools.REG/"run.json") == pools.REG_SHA, "Wrong 5A protocol or registration")
    src = k1.bind(k1.PILOT)
    require(src == k1.registered(pools.REG)[str(k1.PILOT)], "Changed training fork")
    cfg = src["config"]
    return src, dict(cfg, controls=budget(cfg), schedules=SCHEDULE_SHA, registration=pools.REG_SHA,
                     predictions=predictions(cfg), reference=REFERENCE_SHA, source_sha256=src["manifest"],
                     shared=SHARED, resumed=REPEAT, max_new_controls=CAP)


def cpu(x):
    if isinstance(x, torch.Tensor):
        return x.cpu()
    if isinstance(x, dict):
        return {k: cpu(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [cpu(v) for v in x]
    return x


class Monitor(Milestones):
    def _on_rollout_start(self):
        t = self.model.num_timesteps
        mix = self.env.schedule.memory.get("mix")
        if mix and t == mix["start"]:
            self.job["events"]["first_end"] = t
            self.save_policy(t)
        if t == self.cfg["late"]:
            self.save_policy(t)


def saved(folder, key, cfg):
    entry = read(folder/(key+"-state.json"))
    state = load_state(folder, key, entry["pointer"])
    meter = Draws(cfg).load(folder/(key+".npz"), entry["draws"])
    require(state["steps"] == meter.t, "Unsynchronized snapshot")
    return state, meter, folder/(key+".jsonl")


def segment(folder, cfg, mode, job, start, targets, *, schedule=None, monitor_class=Monitor):
    state, meter, ledger = start
    s = MixedSchedule(mode, cfg) if schedule is None else schedule
    require(s.mode == mode and s.cfg == cfg, "Incompatible training schedule")
    with learner(folder, cfg, s, state, ledger) as (model, env, cost):
        require(cost["steps"] == cfg["reset_steps"]+len(state["actions"]), "Wrong recovery cost")
        compare_state(state, cpu(recovery.capture(model, env)))
        job["restores"].append(cost)
        meter.attach(model.replay_buffer)
        monitor = monitor_class(folder, env, job, cfg, meter)
        for key, t in targets:
            n = t-model.num_timesteps
            require(0 < n <= job["remaining"] and t <= cfg["steps"], "Control overrun")
            before = time.perf_counter()
            model.learn(n, reset_num_timesteps=False, callback=monitor)
            job["learn_seconds"] += time.perf_counter()-before
            job["remaining"] -= n
            require(model.num_timesteps == meter.t == s.spent == t and not s.probe_steps
                    and model._n_updates == t-cfg["sac"]["learning_starts"]
                    and all(torch.isfinite(p).all().item() for p in model.policy.parameters()),
                    "Invalid steps, updates or parameters")
            if t in cfg["grid"]:
                monitor.save_policy(t)
            entry = dict(pointer=snapshot(folder, key, model, env), draws=meter.save(folder/(key+".npz")))
            job["states"][key] = entry
            write_json(folder/(key+"-state.json"), entry)
            write_json(folder/"job.json", job)


def train(directory, src, name, controls):
    cfg, folder = src["config"], directory/name
    job = dict(remaining=controls, events={}, checkpoints={}, restores=[], states={}, learn_seconds=0.)
    end = [("end", cfg["steps"])]
    if name == "resumed":
        segment(folder, cfg, REPEAT, job, saved(directory/REPEAT, "pivot", cfg), end)
    else:
        owner = pools.RUNS/cfg["source"]/"hard"
        start = load_state(owner, "fork", src["fork"]), Draws(cfg), owner/"fork.jsonl"
        prefix = [("shared", SHARED)]
        tail = [("pivot", cfg["pivot"]), *end]
        if name == "cycle":
            segment(folder, cfg, name, job, start, prefix+tail)
        else:
            # Independently train the first 1000 steps, then actually use Cycle's full state.
            segment(folder, cfg, name, job, start, prefix)
            shared = saved(directory/"cycle", "shared", cfg)
            local = saved(folder, "shared", cfg)
            compare_state(shared[0], local[0])
            shared[1].check(local[1])
            segment(folder, cfg, name, job, shared, tail)
    require(job["remaining"] == 0, "Short run")
    return job


def run(schedules):
    src, cfg = inputs(schedules)
    require(not any(pools.RUNS.glob("*-"+PURPOSE)), "Existing pilot. Inspect it before spending more controls.")
    with experiment(PURPOSE, cfg, [scenario("train", k1.PILOT, "hard", 0)],
                    deviations=["Engineering only. Shared state at 6000. Repeat Continuous from 7500."]) as (d, m):
        check_environment(d, m, src)
        m["jobs"] = {}
        m["seeds"].update(train=k1.PILOT, curriculum=cfg["curriculum_seed"], ordering=cfg["order_seed"])
        m["command"].update(simulation_argv=[], training_argv_ledgers=[])
        for name, controls in cfg["controls"].items():
            m["command"]["training_argv_ledgers"].append(name+"/training.jsonl")
            write_json(d/"run.json", m)
            m["jobs"][name] = job = train(d, src, name, controls)
            write_json(d/"run.json", m)
            print(name, controls, job["states"]["end"]["pointer"]["policy"], flush=True)
        write_json(d/"summary.json", dict(controls=cfg["controls"], total=sum(cfg["controls"].values()),
                   policies={a: j["states"]["end"]["pointer"]["policy"] for a, j in m["jobs"].items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedules", type=Path)
    parser.add_argument("--start", action="store_true", help="Train the 17500-control pilot once")
    args = parser.parse_args()
    if args.start:
        run(args.schedules)
    else:
        _, config = inputs(args.schedules)
        print(config["controls"], config["predictions"])
