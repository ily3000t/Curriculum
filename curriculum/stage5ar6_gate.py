"""First-Only dispatch and a simulator replay of the last A through the first natural reset."""

import argparse
from pathlib import Path

import numpy as np

from . import recovery, stage5ar4 as gate
from .audit import lines, read, require
from .provenance import audit
from .records import ROOT, digest, experiment, scenario, write_json
from .scenario_pools import ScenarioPool, Source
from .stage4h6c import check_environment
from .stage4k2 import learner
from .stage5a4 import cpu, saved
from .stage5a4_audit import clean_log
from .stratified_traffic import StratifiedSchedule
from .verify_resume import compare_state

PLAN = ROOT / "docs/stage-5ar6.md"
PURPOSE = "stage5ar6-replay"
ARM = "first_only"


class FirstOnly(StratifiedSchedule):
    mode = ARM

    def __init__(self, cfg):
        super().__init__("fresh", cfg)
        self.pool = ScenarioPool.from_config(cfg)

    def next_case(self, seed, episode):
        state = self.memory
        if state["first"] < len(self.pairs):
            return super().next_case(seed, episode)
        require(
            seed == self.cfg["seed"]
            and episode == self.episodes["hard"]
            and state["active"] is None
            and not any(state["used"].values())
            and not any(state["finished"].values())
            and state["first"] == len(self.pairs),
            "invalid first-only state",
        )
        if "mix" not in state:
            require(
                state["background"] == self.pool.background_start and self.spent < self.cfg["pivot"],
                "wrong first-round boundary",
            )
            # The existing snapshot monitor records mix.start as the end of round one.
            state["mix"] = dict(start=self.spent, rule=[ARM], history_used=0)
        require(state["mix"]["rule"] == [ARM] and state["mix"]["history_used"] == 0, "foreign schedule")
        case = self.pool.case(Source.NEW, state["background"])
        state["background"] += 1
        self.episodes["hard"] += 1
        return case


def settings():
    src, _ = gate.settings()
    old = read(gate.ORIGIN / "run.json")["jobs"]["cycle"]
    cfg = src["config"]
    return src, dict(
        cfg,
        protocol=digest(PLAN),
        origin=gate.PILOT_SHA,
        initial=old["states"]["shared"],
        reference=old["states"]["end"],
        first_end=old["events"]["first_end"],
        new_training_controls=0,
        active_second_steps=0,
    )


def check(d, m, src, cfg):
    check_environment(d, m, src)
    require(m["purpose"] == PURPOSE and m["config"]["resolved"] == cfg, "pilot protocol")
    n = cfg["first_end"] - cfg["initial"]["pointer"]["steps"]
    log = d / ARM / "training.jsonl"
    records = clean_log(log)
    ref = clean_log(gate.ORIGIN / "cycle/end.jsonl")
    count = 2 * (cfg["background_start"] + cfg["first_cases"])
    expected = dict(scenario("train", cfg["seed"], "hard", cfg["background_start"]), role="background")
    require(
        len(records) == count + 1
        and records[:count] == ref[:count]
        and records[-1]["case"] == expected
        and digest(log) == m["ledger"]
        and n > 0
        and m["matched"] == n,
        "replay boundary",
    )
    resets = len(records[::2]) - len(lines(gate.ORIGIN / "cycle/shared.jsonl")[::2])
    restore = cfg["reset_steps"] + cfg["initial"]["pointer"]["active"]
    require(m["restore"]["steps"] == restore and m["model_updates"] == 0, "unexpected update")
    return dict(
        seed=cfg["seed"],
        replayed_controls=n,
        model_updates=0,
        training_controls=0,
        simulation_steps=restore + resets * cfg["reset_steps"] + n,
        first_end=cfg["first_end"],
        first_natural_index=expected["index"],
        first_natural_sumo=expected["sumo"],
    )


def verify(d):
    src, cfg = settings()
    result = check(d, read(d / "run.json"), src, cfg)
    require(audit(d) == 1 and read(d / "summary.json") == result, "engineering gate")
    return result


def run():
    src, cfg = settings()
    base = src["config"]
    origin = gate.ORIGIN / "cycle"
    with experiment(
        PURPOSE,
        cfg,
        [scenario("train", cfg["seed"], "hard", cfg["background_start"])],
        deviations=["Frozen recorded actions through the first natural reset. Zero SAC learning."],
    ) as (d, m):
        check_environment(d, m, src)
        require(
            read(origin / "shared-state.json") == cfg["initial"]
            and read(origin / "end-state.json") == cfg["reference"],
            "unbound pilot",
        )
        state, _, log = saved(origin, "shared", base)
        ref = saved(origin, "end", base)[0]["buffer"]
        s = FirstOnly(base)
        m["command"].update(simulation_argv=[], training_argv_ledgers=[ARM + "/training.jsonl"])
        m["seeds"].update(train=cfg["seed"], curriculum=cfg["curriculum_seed"], matching=48401)
        m["matched"] = 0
        with learner(d / ARM, base, s, state, log) as (model, env, cost):
            compare_state(state, cpu(recovery.capture(model, env)))
            m["restore"] = cost
            vec = model.get_env()
            obs = model._last_obs
            for t in range(state["steps"], cfg["first_end"]):
                require(
                    np.array_equal(obs, ref["observations"][t].numpy()) and env.case["role"] == "first",
                    "divergent A prefix",
                )
                action = model.policy.unscale_action(ref["actions"][t].numpy())
                obs, reward, done, _ = vec.step(action)
                require(
                    np.array_equal(reward, ref["rewards"][t].numpy())
                    and np.array_equal(done, ref["dones"][t].numpy()),
                    "changed A reward or terminal",
                )
                m["matched"] += 1
            require(
                s.spent == cfg["first_end"] and s.memory["mix"]["start"] == s.spent and env.length == 0,
                "did not return to natural traffic",
            )
            m["model_updates"] = model._n_updates - state["updates"]
        file = d / ARM / "training.jsonl"
        m["ledger"] = digest(file)
        m["command"]["simulation_argv"] = [cost["argv"]] + [
            r["argv"] for r in lines(file)[2 * state["episodes"] :: 2]
        ]
        write_json(d / "summary.json", check(d, m, src, cfg))
    print(verify(d), digest(d / "run.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    command = p.add_mutually_exclusive_group(required=True)
    command.add_argument("--replay", action="store_true")
    command.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        print(verify(args.verify))
    else:
        run()
