"""Run one common SAC prefix or one mixed suffix. Keep the logical and physical budgets separate."""

import shutil

import torch

from . import stage5a4 as pilot
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .matched_audit import check_shared_transitions, load_state
from .model import checkpoint_info
from .records import digest
from .stage4h4a import BANDS
from .stage4k2 import Draws, reconstruct
from .stage5a1 import END, MODES, PIVOT
from .stage5a2 import RUNS
from .stage5a4_audit import clean_log, trace

SHARED = 130000
INTERVAL = 10000
CAP = 1920000
PHASES = ("shared", *MODES)


def bounds(phase):
    require(phase in PHASES, "Unknown phase")
    return (DEV.fork, SHARED) if phase == "shared" else (SHARED, END)


def allocation():
    work = {}
    for seed in DEV.seeds:
        for phase in PHASES:
            start, stop = bounds(phase)
            work[f"{seed}-{phase}"] = stop-start
    require(sum(work.values()) == CAP and len(work) == 32, "Unexpected training budget")
    return work


def targets(phase, start, pause):
    """A pause takes effect after a complete, post-update checkpoint."""
    lower, stop = bounds(phase)
    require(lower <= start < stop and (start-lower) % INTERVAL == 0, "Off-grid restart")
    for t in range(start+INTERVAL, stop+1, INTERVAL):
        key = {SHARED: "shared", PIVOT: "pivot", END: "end"}.get(t, f"rolling-{t//INTERVAL % 2}")
        yield key, t
        if pause.exists():
            break


def copy_paused(folder, previous, cfg):
    job = read(previous/"job.json")
    require(job == read(previous.parent/"run.json")["job"], "Changed paused job")
    key = max(job["states"], key=lambda k: job["states"][k]["pointer"]["steps"])
    folder.mkdir()
    for t, checkpoint in job["checkpoints"].items():
        name = f"budget-{int(t)}.zip"
        require(digest(previous/name) == checkpoint["sha256"], "Changed paused policy")
        shutil.copyfile(previous/name, folder/name)
    for k, record in job["states"].items():
        require(k in ("rolling-0", "rolling-1", "pivot") and read(previous/(k+"-state.json")) == record,
                "Wrong restart point")
        for suffix in (".pt", ".json", ".jsonl", ".npz", "-state.json"):
            shutil.copyfile(previous/(k+suffix), folder/(k+suffix))
    return job, pilot.saved(folder, key, cfg)


def train(folder, src, phase, parent, pause, previous=None, schedule=None):
    cfg = src["config"]
    lower, stop = bounds(phase)
    if previous:
        job, start = copy_paused(folder, previous, cfg)
    else:
        job = dict(remaining=stop-lower, events={}, checkpoints={}, restores=[], states={}, learn_seconds=0.)
        if phase == "shared":
            owner = RUNS/cfg["source"]/"hard"
            start = load_state(owner, "fork", src["fork"]), Draws(cfg), owner/"fork.jsonl"
        else:
            require(read(parent/"shared-state.json") == read(parent/"job.json")["states"]["shared"],
                    "Changed shared state")
            start = pilot.saved(parent, "shared", cfg)
    t = start[0]["steps"]
    require(t == stop-job["remaining"] and (previous or t == lower), "Incorrect remaining budget")
    if t == SHARED:
        require("mix" not in start[0]["memory"], "Shared state already assigned a mode")
    mode = "cycle" if phase == "shared" else phase
    pilot.segment(folder, cfg, mode, job, start, targets(phase, t, pause), schedule=schedule)
    require(not job["remaining"] or pause.exists(), "Unexpected partial training")
    return job


def reference(entry):
    folder = RUNS/entry["run"]
    require(digest(folder/"run.json") == entry["sha256"], "Changed 4K evidence")
    return folder/"fresh_cycle", read(folder/"run.json")["job"]


def reconcile(reports):
    require(list(reports) == list(MODES), "Missing mixed schedule")
    common = {}
    for band in BANDS:
        orders = [reports[m]["visits"][band] for m in MODES]
        n = min(map(len, orders))
        require(n >= 8 and len({tuple(order[:n]) for order in orders}) == 1, "Insufficient identical B cases")
        common[band] = n
    require(len({reports[m]["first_policy"] for m in MODES}) == 1, "First-round policy drift")
    return common


def inspect(folder, src, phase, job, ref, forecast, parent, *, schedule=None):
    cfg = src["config"]
    lower, stop = bounds(phase)
    shared = phase == "shared"
    key = "shared" if shared else "end"
    owner = RUNS/cfg["source"]/"hard"
    fork = load_state(owner, "fork", src["fork"])
    require(job == read(folder/"job.json") and job["remaining"] == 0 and
            read(folder/(key+"-state.json")) == job["states"][key], "Incomplete final record")
    end, meter, journal = pilot.saved(folder, key, cfg)
    require(end["steps"] == stop and end["updates"] == stop-cfg["sac"]["learning_starts"]
            and digest(folder/"training.jsonl") == digest(journal) and not end["probes"],
            "Wrong training counters or ledger")
    reconstruct(cfg, fork, end).check(meter)
    old, old_job = reference(ref)
    original = load_state(old, "end", old_job["end"])
    rows = lines(journal)
    if shared:
        before = fork
        require(rows[:2*cfg["background_start"]-1] == lines(owner/"fork.jsonl")
                and "mix" not in end["memory"] and end["active_case"]["role"] == "first"
                and not job["checkpoints"] and not job["events"]
                and clean_log(journal) == clean_log(old/"training.jsonl")[:len(rows)]
                and all(torch.equal(v, original["buffer"][k][:stop]) for k, v in end["buffer"].items()),
                "Common prefix differs from historical Fresh-Cycle")
        report = dict(first_cases_started=end["memory"]["first"])
    else:
        before, _, ledger = pilot.saved(parent, "shared", cfg)
        first = forecast["first_end"]
        require(rows[:2*before["episodes"]-1] == lines(ledger)
                and first == old_job["events"]["begin1"] == job["events"]["first_end"]
                and set(job["checkpoints"]) == set(map(str, (first, PIVOT, cfg["late"], END))),
                "Missing grid or changed shared prefix")
        check_shared_transitions(original["buffer"], end["buffer"], first)
        for t, record in job["checkpoints"].items():
            file = folder/f"budget-{t}.zip"
            header = checkpoint_info(file)
            require(header["seed"] == cfg["seed"] and header["num_timesteps"] == int(t)
                    and digest(file) == record["sha256"], "Different policy")
        policy = job["checkpoints"][str(first)]["policy"]
        require(policy == old_job["checkpoints"][str(first)]["policy"] and all(
            job["checkpoints"][str(t)]["policy"] == job["states"][k]["pointer"]["policy"]
            for t, k in ((PIVOT, "pivot"), (END, "end"))), "Policy mismatch")
        row, visits = trace(cfg, phase, rows, end, meter, forecast,
                            boundaries=range(SHARED, END+1, 5000), schedule=schedule)
        mid, _, mid_log = pilot.saved(folder, "pivot", cfg)
        require(read(folder/"pivot-state.json") == job["states"]["pivot"] and mid["steps"] == PIVOT
                and mid["memory"]["mix"]["history_used"] == row["pivot_H"]
                and sum(mid["memory"]["used"].values()) == row["pivot_B"]
                and lines(mid_log) == rows[:2*mid["episodes"]-1], "Midpoint snapshot differs")
        report = dict(exposure=row, visits=visits, first_policy=policy)
    cases = rows[2*before["episodes"]::2]
    resets = end["warmup"]-before["warmup"]
    restores = job["restores"]
    controls = stop-lower
    require(resets == len(cases)*cfg["reset_steps"] and end["updates"]-before["updates"] == controls
            and restores[0]["at"] == lower and restores[0]["steps"] == cfg["reset_steps"]+len(before["actions"])
            and all(r["argv"][r["argv"].index("--seed")+1] == str(r["case"]["sumo"]) for r in cases),
            "Wrong simulation or update budget")
    recovery = sum(r["steps"] for r in restores)
    report.update(seed=cfg["seed"], phase=phase, controls=controls, resets=resets, restore=recovery,
                  physical=controls+resets+recovery, draws=controls*meter.width, chain=meter.chain.hex(),
                  policy=job["states"][key]["pointer"]["policy"], learn_seconds=round(job["learn_seconds"], 3))
    return report, cases
