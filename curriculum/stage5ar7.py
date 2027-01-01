"""Continue the frozen 150k states for a delayed paired-traffic intervention."""

from collections import Counter
import numpy as np

from . import stage5ar5 as prior, stage5ar7_gate as gate
from .audit import lines, read, require
from .continuation import Continuation
from .cycle_audit import episodes
from .cycle_training import Milestones
from .development import DEVELOPMENT as DEV
from .matched_audit import check_shared_transitions
from .mixed_training import END, PIVOT, targets, copy_paused, reference
from .model import checkpoint_info
from .records import digest
from .stage4h4a import BANDS
from .stage4k2 import Draws
from .stage5a1 import MAX_EPISODE
from .stage5a2 import RUNS
from .stage5a4 import saved, segment
from .stage5a4_audit import add_exposure, clean_log
from .stage5a7 import queue
from .stage5ar7_gate import ARM, DelayedFresh
from .step_budget import LIMIT

PILOT = RUNS / "20270101T064029.065311Z-stage5ar7-replay"
PILOT_SHA = "1f44d87faeba47d0f92da9ef14043434c765063c0097e97efb46ba45b422f26b"
LATE = 175000
CAP = 400000


def allocation():
    work = {str(s): END - PIVOT for s in DEV.seeds}
    require(len(work) == 8 and sum(work.values()) == CAP and PIVOT == 150000, "wrong continuation")
    return work


def prepare(full=False):
    require(digest(PILOT / "run.json") == PILOT_SHA, "different action replay")
    gate.verify(PILOT)
    bank, base = prior.prepare(full=full)
    parents = queue(gate.BASE, gate.BASE_SHA)
    for s in allocation():
        src = bank[s]
        cfg = src["config"]
        folder = gate.parent(parents[s], src)
        require(
            (cfg["pivot"], cfg["late"], cfg["half"], cfg["second_steps"], cfg["first_cases"])
            == (PIVOT, LATE, 7500, 15000, 192)
            and read(folder.parent / "run.json")["config"]["resolved"]["reference"] == base["historical"][s],
            "different protocol",
        )
        if full:
            state, meter, _ = saved(folder, "pivot", cfg)
            require(
                state["steps"] == PIVOT
                and state["updates"] == 149900
                and state["active_case"]["role"] == "background"
                and state["memory"]["first"] == 192
                and not any(state["memory"]["used"].values())
                and state["memory"]["mix"]["rule"] == ["first_only"]
                and meter.count.sum() == 50000 * 512,
                "incorrect fork",
            )
    return bank, dict(
        seed=46001,
        device="cuda",
        work=allocation(),
        pilot=PILOT_SHA,
        protocol=digest(gate.PLAN),
        shared=parents,
        historical=base["historical"],
        base=gate.BASE_SHA,
        new_training_controls=CAP,
        starts=[PIVOT, LATE],
    )


def settings(cfg, src, s):
    return dict(
        src["config"],
        phase=ARM,
        history_steps=0,
        replay_steps=0,
        shared=cfg["shared"][s],
        reference=cfg["historical"][s],
        new_controls=cfg["work"][s],
        protocol=cfg["protocol"],
        pilot_sha=cfg["pilot"],
        fork=src["fork"],
        source_sha256=src["manifest"],
        starts=cfg["starts"],
    )


class Monitor(Milestones):
    def _on_rollout_start(self):
        t = self.model.num_timesteps
        if t == LATE:
            self.save_policy(t)
        if self.env.length:
            return
        events = self.job["events"]
        if self.env.case["role"] == "second":
            events.setdefault("begin1" if t < LATE else "begin2", t)
        else:
            for i in ("1", "2"):
                if "begin" + i in events and "block" + i not in events:
                    events["block" + i] = t
                    self.save_policy(t)


def train(folder, src, parent, pause, previous):
    cfg = src["config"]
    if previous:
        job, start = copy_paused(folder, previous, cfg)
    else:
        start = saved(parent, "pivot", cfg)
        job = dict(
            remaining=END - PIVOT, events={}, checkpoints={}, restores=[], states={}, learn_seconds=0.0
        )
    t = start[0]["steps"]
    require(PIVOT <= t == END - job["remaining"], "incorrect remaining budget")
    segment(
        folder,
        cfg,
        ARM,
        job,
        start,
        targets("cycle", t, pause),
        schedule=DelayedFresh(cfg),
        monitor_class=Monitor,
    )
    require(not job["remaining"] or pause.exists(), "partial continuation")
    return job


def points(job):
    e = job["events"]
    pts = dict(block1=e["block1"], late=LATE, block2=e["block2"], final=END)
    require(
        PIVOT <= e["begin1"] < e["block1"] < LATE <= e["begin2"] < e["block2"] < END
        and set(job["checkpoints"]) == set(map(str, pts.values())),
        "wrong event grid",
    )
    return pts


def exposure(cfg, rows, last, meter, events):
    visits = {b: [] for b in BANDS}
    totals = Counter()
    phase_bands = [set(), set()]
    for _, case, t, n, _ in episodes(rows, last):
        if case["role"] != "second":
            continue
        i = case["pair"]
        band = cfg["pairs"][i]["band"]
        visits[band].append(i)
        phase = 1 if t < events["block1"] else 2
        require(events[f"begin{phase}"] <= t < t + n <= events[f"block{phase}"], "B outside block")
        phase_bands[phase - 1].add(band)
        add_exposure(totals, meter, "B" + str(phase), t, n)
        totals[band + "_steps"] += n
        totals["early"] += int(i < cfg["first_cases"] // 2)
    require(
        all(group == set(BANDS) for group in phase_bands)
        and all(totals[b + "_steps"] == cfg["second_by_band"][b] for b in BANDS)
        and cfg["half"] <= totals["B1_steps"] < cfg["half"] + MAX_EPISODE
        and totals["B1_steps"] + totals["B2_steps"] == cfg["second_steps"],
        "risk coverage or dose",
    )
    totals["B_reads"] = totals["B1_reads"] + totals["B2_reads"]
    totals["B_cases"] = sum(map(len, visits.values()))
    return dict(totals), visits


def dispatch(cfg, rows, end, meter):
    schedule = DelayedFresh(cfg)
    events = {}
    out, totals = Counter(), Counter()
    done, timeouts = [], []
    add_exposure(totals, meter, "prefix", 0, cfg["prefix"])
    for i, c, t, n, outcome in episodes(rows, len(end["actions"])):
        require(
            schedule.spent == t and c == schedule.next_case(cfg["seed"], i) and 0 <= n <= MAX_EPISODE,
            "wrong reset or traffic",
        )
        if outcome:
            out[outcome] += 1
            done.append(t + n - 1)
            if outcome in (LIMIT, "Max Steps"):
                timeouts.append(t + n - 1)
        if c["role"] == "second":
            phase = "1" if t < LATE else "2"
            events.setdefault("begin" + phase, t)
            events["block" + phase] = t + n
            schedule.charge_rehearsal(c, n)
            schedule.finish_rehearsal(c, outcome)
        elif t + n > cfg["prefix"]:
            start = max(cfg["prefix"], t)
            field = "A" if c["role"] == "first" else "E"
            add_exposure(totals, meter, field, start, t + n - start)
        schedule.control["hard"] += n
    buff = end["buffer"]
    require(
        schedule.spent == end["steps"] == END
        and end["updates"] == 199900
        and not end["probes"]
        and rows[-1]["case"] == end["active_case"]
        and end["active_case"]["role"] == "background"
        and end["memory"] == schedule.memory
        and end["control"] == dict(schedule.control)
        and end["starts"] == dict(schedule.episodes)
        and end["episodes"] == len(rows[::2])
        and end["warmup"] == cfg["reset_steps"] * end["episodes"]
        and end["outcomes"] == dict(out)
        and np.flatnonzero(buff["dones"].numpy()).tolist() == done
        and np.flatnonzero(buff["timeouts"].numpy()).tolist() == timeouts,
        "learner counters or terminal flags",
    )
    return events, dict(totals)


def inspect(folder, src, task, job):
    cfg = src["config"]
    require(
        job == read(folder / "job.json")
        and job["remaining"] == 0
        and set(job["states"]) == {"end", "rolling-0", "rolling-1"}
        and all(v == read(folder / (k + "-state.json")) for k, v in job["states"].items()),
        "incomplete state",
    )
    end, meter, ledger = saved(folder, "end", cfg)
    require(digest(ledger) == digest(folder / "training.jsonl"), "incomplete journal")
    for t in points(job).values():
        file = folder / f"budget-{t}.zip"
        hdr = checkpoint_info(file)
        require(
            hdr["seed"] == cfg["seed"]
            and hdr["num_timesteps"] == t
            and digest(file) == job["checkpoints"][str(t)]["sha256"],
            "policy",
        )
    require(
        job["checkpoints"][str(END)]["policy"] == job["states"]["end"]["pointer"]["policy"], "last policy"
    )
    parent = gate.parent(task["shared"], src)
    initial, _, prefix = saved(parent, "pivot", cfg)
    first, original_meter, original_log = saved(parent, "end", cfg)
    original_meter.check(meter)
    rows = lines(ledger)
    events, source = dispatch(cfg, rows, end, meter)
    require(events == job["events"], "event times")
    check_shared_transitions(first["buffer"], end["buffer"], events["begin1"])
    index = next(i for i, r in enumerate(rows[::2]) if r["case"]["role"] == "second")
    require(
        rows[: 2 * initial["episodes"] - 1] == lines(prefix)
        and clean_log(ledger)[: 2 * index] == clean_log(original_log)[: 2 * index],
        "natural prefix",
    )
    dose, visits = exposure(cfg, rows, len(end["actions"]), meter, events)
    require(
        source["prefix_steps"] + source["A_steps"] + source["E_steps"] + cfg["second_steps"] == END
        and source["prefix_reads"] + source["A_reads"] + source["E_reads"] + dose["B_reads"]
        == int(meter.count.sum())
        == 51200000,
        "draw count",
    )
    old, original = reference(task["reference"])
    require(digest(old / "training.jsonl") == original["end"]["ledger"], "historical journal")
    Draws(cfg).load(old / "end.npz", original["draws"]).check(meter)
    comparison, seen = exposure(
        cfg, lines(old / "training.jsonl"), original["end"]["active"], meter, original["events"]
    )
    common = {}
    for b in BANDS:
        k = min(len(visits[b]), len(seen[b]))
        require(k >= cfg["min_common"] and visits[b][:k] == seen[b][:k], "changed queue")
        common["common_" + b] = k
        common["cases_" + b] = len(visits[b])
    new = rows[2 * initial["episodes"] :: 2]
    resets = end["warmup"] - initial["warmup"]
    restore = sum(x["steps"] for x in job["restores"])
    require(
        resets == len(new) * cfg["reset_steps"]
        and end["updates"] - initial["updates"] == task["new_controls"]
        and job["restores"][0]["at"] == PIVOT
        and job["restores"][0]["steps"] == cfg["reset_steps"] + len(initial["actions"])
        and all(x["argv"][x["argv"].index("--seed") + 1] == str(x["case"]["sumo"]) for x in new),
        "simulation budget",
    )
    pool = read(RUNS / cfg["source"] / "run.json")["config"]["resolved"]["pool"]["reset_steps"]
    return (
        dict(
            seed=cfg["seed"],
            controls=END - PIVOT,
            updates=END - PIVOT,
            resets=resets,
            restore=restore,
            simulation=END - PIVOT + resets + restore,
            standalone=END + end["warmup"] + pool,
            pool=pool,
            seconds=round(job["learn_seconds"], 3),
            **events,
            **source,
            **dose,
            **common,
            **{"original_" + k: v for k, v in comparison.items()},
        ),
        new,
    )


runner = Continuation(
    ARM,
    "stage5ar7-training",
    "stage5ar7-trial",
    CAP,
    prepare,
    allocation,
    settings,
    gate.parent,
    train,
    inspect,
    "Delayed paired B after the 150k and 175k policies. Preserve ordered risk queues.",
    "Resume eight First-Only pivots. 400000 new controls, no probes.",
    "curriculum.stage5ar7_analysis",
)
verify = runner.verify

if __name__ == "__main__":
    runner.cli()
