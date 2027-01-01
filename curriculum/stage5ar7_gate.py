"""Verify both delayed switches in real SUMO using recorded actions, without learning."""

import argparse
from pathlib import Path

import numpy as np

from . import recovery, stage5ar5 as prior
from .audit import lines, read, require
from .cycle_audit import episodes
from .matched_audit import load_state
from .mixed_training import reference
from .provenance import audit
from .records import ROOT, digest, experiment, scenario, write_json
from .stage4h6c import check_environment
from .stage4k2 import learner
from .stage4k3 import background
from .stage5a2 import RUNS
from .stage5a4 import cpu, saved
from .stage5a7 import queue
from .stage5ar6_gate import FirstOnly
from .stratified_traffic import StratifiedSchedule
from .verify_resume import compare_state

PLAN = ROOT / "docs/stage-5ar7.md"
ARM = "delayed_fresh"
PURPOSE = "stage5ar7-replay"
BASE = RUNS / "20270101T023555.113572Z-stage5ar6-training"
BASE_SHA = "375e2fb0480439d93105697806f43003e3df6c979166f5ce3ffd5ab37f0e6d16"


class DelayedFresh(FirstOnly):
    mode = ARM

    def next_case(self, seed, episode):
        if self.spent < self.cfg["pivot"]:
            return super().next_case(seed, episode)
        state = self.memory
        require(
            seed == self.cfg["seed"]
            and episode == self.episodes["hard"]
            and state["active"] is None
            and state["first"] == len(self.pairs)
            and state["mix"]["rule"] == ["first_only"],
            "wrong fork or reset",
        )
        if sum(state["used"].values()) >= self.cfg["half"] and self.spent < self.cfg["late"]:
            return background(self, seed)
        return StratifiedSchedule.next_case(self, seed, episode)


def parent(item, src):
    folder = RUNS / item["run"]
    meta = prior.design.checked(folder, item["sha256"])
    check_environment(folder, meta, src)
    cfg = meta["config"]["resolved"]
    path = folder / "first_only"
    require(
        meta["purpose"] == "stage5ar6-trial"
        and cfg["source_sha256"] == src["manifest"]
        and cfg["seed"] == src["config"]["seed"]
        and cfg["pairs"] == src["config"]["pairs"]
        and meta["job"] == read(path / "job.json")
        and all(meta["job"]["states"][k] == read(path / (k + "-state.json")) for k in ("pivot", "end"))
        and meta["job"]["states"]["pivot"]["pointer"]["policy"]
        == meta["job"]["checkpoints"]["150000"]["policy"],
        "changed First-Only source",
    )
    return path


def settings():
    bank, base = prior.prepare()
    src = bank["304"]
    cfg = src["config"]
    item = queue(BASE, BASE_SHA)["304"]
    return src, dict(
        seed=304,
        device="cuda",
        protocol=digest(PLAN),
        first_only=item,
        fresh=base["historical"]["304"],
        base=BASE_SHA,
        source_sha256=src["manifest"],
        new_training_controls=0,
        starts=[cfg["pivot"], cfg["late"]],
        half=cfg["half"],
    )


def verify(folder):
    src, cfg = settings()
    m = read(folder / "run.json")
    check_environment(folder, m, src)
    file = folder / ARM / "training.jsonl"
    require(
        audit(folder) == 1
        and m["purpose"] == PURPOSE
        and m["config"]["resolved"] == cfg
        and digest(file) == m["ledger"]
        and m["model_updates"] == 0,
        "replay metadata",
    )
    origin = parent(cfg["first_only"], src)
    old, job = reference(cfg["fresh"])
    rows = lines(file)
    prefix = lines(origin / "pivot.jsonl")
    require(rows[: len(prefix)] == prefix and rows[-1]["case"]["role"] == "background", "journal boundary")
    actual = [
        (r["case"], u["steps"], u["outcome"])
        for r, u in zip(rows[::2], rows[1::2])
        if r["case"]["role"] == "second"
    ]
    require(digest(old / "training.jsonl") == job["end"]["ledger"], "historical ledger")
    prior_cases = [
        (c, n, k)
        for _, c, _, n, k in episodes(lines(old / "training.jsonl"), job["end"]["active"])
        if c["role"] == "second"
    ]
    require(actual == prior_cases, "B sequence, duration or result changed")
    event = m["events"]
    end = event["block2"]
    require(
        150000 <= event["begin1"] < event["block1"] < 175000 <= event["begin2"] < end < 200000
        and all(
            event["block" + i] - event["begin" + i] == job["events"]["block" + i] - job["events"]["begin" + i]
            for i in ("1", "2")
        )
        and sum(x["steps"] for x in rows[1::2]) == end
        and m["matched"] == end - 150000,
        "wrong switches",
    )
    result = dict(
        training_controls=0,
        model_updates=0,
        matched=m["matched"],
        events=event,
        B_cases=len(actual),
        simulation_steps=m["matched"]
        + m["restore"]["steps"]
        + ((len(rows) - len(prefix)) // 2) * src["config"]["reset_steps"],
    )
    if (folder / "summary.json").exists():
        require(read(folder / "summary.json") == result, "changed replay summary")
    return result


def run():
    src, cfg = settings()
    base = src["config"]
    origin = parent(cfg["first_only"], src)
    old, job = reference(cfg["fresh"])
    initial, _, ledger = saved(origin, "pivot", base)
    natural = saved(origin, "end", base)[0]["buffer"]
    fresh = load_state(old, "end", job["end"])["buffer"]
    times = job["events"]
    b_positions = iter([t for i in ("1", "2") for t in range(times["begin" + i], times["block" + i])])
    schedule = DelayedFresh(base)
    with experiment(
        PURPOSE,
        cfg,
        [scenario("train", 304, "hard", 0)],
        deviations=["Reorder recorded actions from First-Only and Fresh-Cycle. No model updates."],
    ) as (d, m):
        check_environment(d, m, src)
        m["seeds"].update(train=304, curriculum=base["curriculum_seed"], matching=48401)
        m["command"].update(simulation_argv=[], training_argv_ledgers=[ARM + "/training.jsonl"])
        m["events"] = events = {}
        with learner(d / ARM, base, schedule, initial, ledger) as (model, env, cost):
            compare_state(initial, cpu(recovery.capture(model, env)))
            m["restore"] = cost
            vec, obs = model.get_env(), model._last_obs
            pos = 150000
            while schedule.spent < 200000:
                t = schedule.spent
                if env.case["role"] == "second":
                    events.setdefault("begin1" if t < 175000 else "begin2", t)
                    ref, j = fresh, next(b_positions)
                else:
                    if "begin2" in events:
                        events["block2"] = t
                        break
                    if "begin1" in events:
                        events.setdefault("block1", t)
                    ref, j = natural, pos
                    pos += 1
                require(np.array_equal(obs, ref["observations"][j].numpy()), f"observation {t} at {j}")
                action = model.policy.unscale_action(ref["actions"][j].numpy())
                obs, reward, done, _ = vec.step(action)
                require(
                    np.array_equal(reward, ref["rewards"][j].numpy())
                    and np.array_equal(done, ref["dones"][j].numpy()),
                    f"outcome {t} at {j}",
                )
            require(
                next(b_positions, None) is None and sum(schedule.memory["used"].values()) == 15000, "B budget"
            )
            m.update(matched=schedule.spent - 150000, model_updates=model._n_updates - initial["updates"])
        file = d / ARM / "training.jsonl"
        m["ledger"] = digest(file)
        resets = lines(file)[2 * initial["episodes"] :: 2]
        m["command"]["simulation_argv"] = [cost["argv"]] + [r["argv"] for r in resets]
        write_json(
            d / "summary.json",
            dict(
                training_controls=0,
                model_updates=m["model_updates"],
                matched=m["matched"],
                events=events,
                B_cases=sum(r["case"]["role"] == "second" for r in resets),
                simulation_steps=m["matched"] + cost["steps"] + len(resets) * base["reset_steps"],
            ),
        )
    print(verify(d), digest(d / "run.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--replay", action="store_true")
    g.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.replay:
        run()
    else:
        print(verify(args.verify))
