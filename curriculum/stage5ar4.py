"""5A-R.4. Two real SUMO continuations and two independent midpoint restores."""

import argparse
from pathlib import Path
import torch

from . import stage5ar3 as design, stage5a4 as pilot, stage5a4_audit as gate
from .audit import lines, read, require
from .matched_audit import load_state
from .model import checkpoint_info
from .provenance import audit
from .records import experiment, digest, scenario, write_json
from .stage4h6c import check_environment
from .stage4k2 import reconstruct
from .stage5a2 import RUNS
from .stage5a5 import PILOT_SHA

ORDER = RUNS / "20261231T155038.620461Z-stage5ar3-order"
ORDER_SHA = "39b6c9b7239df50db7e726b8f6037f8c18e0bc1d83d71606e2fe03a3281bd0e4"
ORIGIN = design.panel.PILOT
PURPOSE = "stage5ar4-pilot"
CAP = 13000


def allocation():
    work = {a + suffix: n for a in design.ARMS for suffix, n in (("", 4000), ("_resume", 2500))}
    require(sum(work.values()) == CAP, "pilot budget")
    return work


def settings():
    m = design.checked(ORDER, ORDER_SHA)
    require(m["config"]["resolved"] == design.settings(), "changed protocol")
    old = design.checked(ORIGIN, PILOT_SHA)
    bank, _, _ = design.inputs()
    src = bank[str(design.k1.PILOT)]
    cfg = src["config"]
    require(
        cfg["pilot"]
        and (cfg["seed"], cfg["steps"], cfg["pivot"], cfg["second_steps"]) == (617, 10000, 7500, 750)
        and cfg["device"] == "cuda"
        and cfg["sac"]["batch_size"] == 512,
        "unexpected pilot",
    )
    shared = old["jobs"]["cycle"]["states"]["shared"]
    require(shared == read(ORIGIN / "cycle/shared-state.json") and shared["pointer"]["steps"] == 6000, "fork")
    return src, dict(
        cfg,
        order_seed_second=design.SHUFFLE,
        registration=ORDER_SHA,
        origin=PILOT_SHA,
        controls=allocation(),
        protocol=digest(design.PLAN),
        fork=shared,
        source_sha256=src["manifest"],
    )


def validate_policy(folder, job, cfg, first, expected, resumed=False):
    times = [cfg["late"], cfg["steps"]]
    if not resumed:
        times.extend((first, cfg["pivot"]))
        require(
            job["events"] == dict(first_end=first) and job["checkpoints"][str(first)]["policy"] == expected,
            "first-round policy changed",
        )
        require(
            job["checkpoints"][str(cfg["pivot"])]["policy"] == job["states"]["pivot"]["pointer"]["policy"],
            "pivot policy mismatch",
        )
    require(
        set(job["checkpoints"]) == set(map(str, times))
        and job["checkpoints"][str(cfg["steps"])]["policy"] == job["states"]["end"]["pointer"]["policy"],
        "policy grid",
    )
    for t in times:
        f = folder / f"budget-{t}.zip"
        header = checkpoint_info(f)
        require(
            header["num_timesteps"] == t
            and header["seed"] == cfg["seed"]
            and digest(f) == job["checkpoints"][str(t)]["sha256"],
            "policy integrity",
        )


def inspect(d, m, src, cfg):
    check_environment(d, m, src)
    require(m["config"]["resolved"] == cfg and list(m["jobs"]) == list(allocation()), "settings")
    base = src["config"]
    old = read(ORIGIN / "run.json")["jobs"]["cycle"]
    reference = load_state(ORIGIN / "cycle", "end", old["states"]["end"]["pointer"])
    first = old["events"]["first_end"]
    shared = pilot.saved(ORIGIN / "cycle", "shared", base)[0]
    fork = load_state(RUNS / base["source"] / "hard", "fork", src["fork"])
    reports, visits, costs = {}, {}, []
    for arm in design.ARMS:
        for repeat in (False, True):
            name = arm + ("_resume" if repeat else "")
            folder = d / name
            job = m["jobs"][name]
            require(
                job == read(folder / "job.json")
                and not job["remaining"]
                and set(job["states"]) == ({"end"} if repeat else {"pivot", "end"}),
                "job incomplete",
            )
            for key, entry in job["states"].items():
                require(entry == read(folder / (key + "-state.json")), "changed checkpoint")
            end, meter, log = pilot.saved(folder, "end", base)
            require(digest(log) == digest(folder / "training.jsonl"), "training ledger changed")
            reconstruct(base, fork, end).check(meter)
            validate_policy(folder, job, base, first, old["checkpoints"][str(first)]["policy"], repeat)
            lines_now = lines(log)
            packet = end, meter, gate.clean_log(log)
            if repeat:
                gate.equal(direct, packet)
                require(
                    job["checkpoints"][str(cfg["late"])]["policy"]
                    == m["jobs"][arm]["checkpoints"][str(cfg["late"])]["policy"],
                    "late divergence",
                )
                origin = mid
            else:
                direct = packet
                origin = shared
                mid, mid_meter, mid_log = pilot.saved(folder, "pivot", base)
                require(
                    mid["steps"] == cfg["pivot"] and lines(mid_log) == lines_now[: 2 * mid["episodes"] - 1],
                    "pilot midpoint",
                )
                reconstruct(base, fork, mid).check(mid_meter)
                for k, v in reference["buffer"].items():
                    require(torch.equal(v[:first], end["buffer"][k][:first]), "changed first round")
                # Historical Cycle costs provide only a reference; no prediction cutoff.
                forecasts = read(ORIGIN / "run.json")["config"]["resolved"]["predictions"]["cycle"]
                row, ids = gate.trace(
                    base, "cycle", lines_now, end, meter, forecasts, schedule=design.schedule(base, arm)
                )
                require(
                    mid["memory"]["mix"]["history_used"] == row["pivot_H"]
                    and sum(mid["memory"]["used"].values()) == row["pivot_B"],
                    "pilot dose",
                )
                reports[arm] = {
                    k: row[k]
                    for k in (
                        "first_end",
                        "H_steps",
                        "B_steps",
                        "H_reads",
                        "B_reads",
                        "low_steps",
                        "middle_steps",
                        "high_steps",
                        "reads",
                        "cuts",
                        "E_steps",
                    )
                }
                visits[arm] = ids
            controls = cfg["controls"][name]
            resets = end["warmup"] - origin["warmup"]
            restores = job["restores"]
            require(
                len(restores) == 1
                and restores[0]["at"] == origin["steps"]
                and restores[0]["steps"] == cfg["reset_steps"] + len(origin["actions"])
                and end["steps"] - origin["steps"] == end["updates"] - origin["updates"] == controls
                and resets == (end["episodes"] - origin["episodes"]) * cfg["reset_steps"]
                and all(
                    r["argv"][r["argv"].index("--seed") + 1] == str(r["case"]["sumo"]) for r in lines_now[::2]
                ),
                "reset, action or update counts",
            )
            costs.append(
                dict(
                    name=name,
                    controls=controls,
                    simulation=controls + resets + restores[0]["steps"],
                    resets=resets,
                    restore=restores[0]["steps"],
                    seconds=round(job["learn_seconds"], 3),
                    policy=job["states"]["end"]["pointer"]["policy"],
                )
            )
    common = design.compare_visits(visits["fresh"], visits["mixed"], 1)
    require(sum(x["controls"] for x in costs) == CAP, "budget")
    return dict(
        controls=CAP,
        costs=costs,
        common=common,
        visits=visits,
        exposure=reports,
        simulation=sum(x["simulation"] for x in costs),
    )


def verify(d):
    src, cfg = settings()
    m = read(d / "run.json")
    require(
        audit(d) == 1 and m["purpose"] == PURPOSE and read(d / "summary.json") == inspect(d, m, src, cfg),
        "pilot gate",
    )
    return read(d / "summary.json")


def run():
    require(not any(RUNS.glob("*-" + PURPOSE)), "existing pilot")
    src, cfg = settings()
    design.verify_run(ORDER)
    require(torch.cuda.is_available(), "GPU required")
    with experiment(
        PURPOSE,
        cfg,
        [scenario("train", cfg["seed"], "hard", 0)],
        deviations=[
            "Engineering seed only. Two branches, each replayed once from its pivot. No evaluations."
        ],
    ) as (d, m):
        check_environment(d, m, src)
        m["jobs"] = {}
        m["seeds"].update(
            train=cfg["seed"],
            curriculum=cfg["curriculum_seed"],
            ordering=cfg["order_seed"],
            matching=48401,
            second_order=design.SHUFFLE,
        )
        m["command"].update(
            simulation_argv=[], training_argv_ledgers=[k + "/training.jsonl" for k in cfg["controls"]]
        )
        for name, n in cfg["controls"].items():
            arm = name.split("_")[0]
            targets = [("end", cfg["steps"])]
            if name == arm:
                start = pilot.saved(ORIGIN / "cycle", "shared", src["config"])
                targets.insert(0, ("pivot", cfg["pivot"]))
            else:
                start = pilot.saved(d / arm, "pivot", src["config"])
            m["jobs"][name] = job = dict(
                remaining=n, events={}, checkpoints={}, restores=[], states={}, learn_seconds=0.0
            )
            write_json(d / "run.json", m)
            pilot.segment(
                d / name,
                src["config"],
                "cycle",
                job,
                start,
                targets,
                schedule=design.schedule(src["config"], arm),
            )
            print(name, n, job["states"]["end"]["pointer"]["policy"], flush=True)
            write_json(d / "run.json", m)
        result = inspect(d, m, src, cfg)
        write_json(d / "summary.json", result)
    print("Pilot verified", result["controls"], digest(d / "run.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--start", action="store_true")
    group.add_argument("--verify", type=Path)
    group.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    if args.verify:
        print(verify(args.verify)["exposure"])
    elif args.start:
        run()
    else:
        print(settings()[1]["controls"])
