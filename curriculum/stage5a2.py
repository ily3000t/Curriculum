"""5A.2: reconstruct the frozen sources and compare their SUMO resets with recorded observations."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path

from . import stage4k1 as k1, stage5a1 as plan
from .audit import lines, read, require
from .darom import open_env
from .development import DEVELOPMENT as DEV
from .matched_audit import load_state
from .records import ROOT, digest, experiment, simulation_args, write_json
from .scenario_pools import ScenarioPool, Source

PURPOSE = "stage5a2-pools"
RUNS = ROOT/"runs"
REG = RUNS/"20261229T121529.158034Z-stage4k1-registration"
REG_SHA = "0b7ed2207996637b79465f3545e8ae29e05cf847bca40123b6c4cec81739995e"


def prepare(protocol, rebuild=False):
    plan.verified(protocol)
    require(digest(REG/"run.json") == REG_SHA, "Wrong pool registration")
    bank = k1.registered(REG)
    if rebuild:
        for seed in DEV.seeds:
            require(k1.bind(seed) == bank[str(seed)], "Changed pairing or history")
    cfg = dict(seed=DEV.order_seed, device="cpu", protocol=digest(protocol/"run.json"),
               registry=REG_SHA, order_seed=DEV.order_seed, matching=48401, seeds=list(DEV.seeds),
               backend="libsumo", safety=False, delay_mode="uniform", actions=0)
    return cfg, {s: bank[str(s)]["config"] for s in DEV.seeds}


def observations(cfg):
    """One new background, all history and both members of every pair, in train partition."""
    pool = ScenarioPool.from_config(cfg)
    n = len(pool.pairs)
    for i, p in enumerate(pool.pairs):
        yield pool.case(Source.FIRST, i, completed=i), p.first_hash
    for i, (_, h) in enumerate(pool.history):
        yield pool.case(Source.HISTORY, i, completed=n, limit=7500), h
    for i, p in enumerate(pool.pairs):
        b = pool.case(Source.TRANSFER, i, completed=n, limit=7500)
        a = pool.case(Source.REPEAT, i, completed=n, limit=7500)
        require(a["sumo"] != b["sumo"] and a["delay"] == b["delay"], "Broken pair or delay")
        yield b, p.fresh_hash
    owner = RUNS/cfg["source"]
    job = read(owner/"run.json")["jobs"]["hard"]
    end = load_state(owner/"hard", "end", job["end"])
    journal = lines(owner/"hard"/"end.jsonl")
    i = pool.background_start
    case = pool.case(Source.NEW, i)
    require(case == journal[2*i]["case"], "Different next background")
    t = sum(r["steps"] for r in journal[1:2*i:2])
    yield case, sha256(end["buffer"]["observations"][t].numpy().tobytes()).hexdigest()


def summarize(configs, expected, measured):
    require(len(measured) == len(expected), "Missing SUMO reset")
    rows = []
    for (case, h), r in zip(expected, measured, strict=True):
        require(r["observation"] == h and r["sumo"] == case["sumo"]
                and r["steps"] == configs[case["seed"]]["reset_steps"], "Reset changed")
    for s, cfg in configs.items():
        pool = ScenarioPool.from_config(cfg)
        rows.append(dict(seed=s, background=pool.background_start, history=len(pool.history),
                         pairs=len(pool.pairs), **{k: len(v) for k, v in pool.queues().items()},
                         max_gap=max(p["gap"] for p in cfg["pairs"]),
                         checked_resets=len(pool.history)+2*len(pool.pairs)+1))
    return dict(rows=rows, actual_training=0, reset_count=len(measured),
                simulation_steps=sum(r["steps"] for r in measured))


def execute(protocol, verify=None):
    cfg, configs = prepare(protocol, rebuild=verify is None)
    expected = [pair for c in configs.values() for pair in observations(c)]
    cases = [c for c, _ in expected]
    require(len({c["sumo"] for c in cases}) == len(cases), "Repeated scenario")
    if verify:
        verify = verify.resolve()
        measured = read(verify/"observed.json")
        m = read(verify/"run.json")
        require(m["config"]["observed_sha256"] == digest(verify/"observed.json") and
                m["command"]["simulation_argv"] == [simulation_args(c, verify) for c in cases],
                "Changed commands or evidence")
        return plan.validate(verify, PURPOSE, cfg, cases, summarize(configs, expected, measured))
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Reset-only train scenarios. No controller action, policy update, scoring or selection.",
            "Rehearsal limits are placeholders for reset verification only."
    ]) as (d, m):
        m["seeds"].update(training=list(DEV.seeds), matching=48401, ordering=DEV.order_seed)
        write_json(d/"run.json", m)
        measured = []
        with (d/"simulator.log").open("w") as log, redirect_stdout(log), open_env(d) as env:
            for i, (case, h) in enumerate(expected):
                obs, _ = env.reset(options={"case": case})
                require(env.session.args == m["command"]["simulation_argv"][i], "Different reset command")
                row = dict(sumo=case["sumo"], steps=env.session.steps,
                           observation=sha256(obs.tobytes()).hexdigest())
                require(row["observation"] == h, f"First observation changed at {i}")
                measured.append(row)
        write_json(d/"observed.json", measured)
        m["config"]["observed_sha256"] = digest(d/"observed.json")
        result = summarize(configs, expected, measured)
        plan.seal(d, m, result)
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("protocol", type=Path)
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    result = execute(a.protocol, a.verify)
    print("Matched resets", result["reset_count"], "simulation steps", result["simulation_steps"])
