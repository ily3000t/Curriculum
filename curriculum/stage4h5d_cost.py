"""Offline accounting and candidate-prefix feasibility for the 4H.5 decision."""

from statistics import mean

from . import stage4h4a as matching
from .audit import read, require
from .matched_traffic import ARMS
from .records import digest
from .stage4h5a import SEEDS
from .stratified_traffic import apportion

SIZES = (384, 416, 448, 512, 768, 1024)


def capacity(groups, first_cases):
    """A high fraction matched alone cannot guarantee enough pairs in every stratum."""
    weights = {b: groups[b]["candidates"] for b in matching.BANDS}
    coverage = min(g["coverage"] for g in groups.values())
    if not min(weights.values()):
        return dict(feasible=False, min_coverage=coverage, spare=None)
    target = apportion(first_cases, weights)
    spare = min(groups[b]["pairs"] - target[b] for b in matching.BANDS)
    return dict(feasible=coverage >= matching.COVERAGE and spare >= 0,
                min_coverage=coverage, spare=spare)


def prefixes(cfg, rows):
    """Vary only candidate count. Do not use subsequent actions or outcomes to form pairs."""
    out = {}
    for size in SIZES:
        _, report = matching.analyze_prefix(rows[:size], cfg["matching"], cfg["seed"], size)
        if size == matching.SIZE:
            require(report == cfg["pool"], "Full bank failed to reproduce registered matching")
        cap = capacity(report["groups"], cfg["first_cases"])
        out[str(size)] = dict(cap, reset_steps=report["reset_steps"],
                              rms=report["matched"]["rms"]["mean"] if report["matched"] else None)
    return out


def accounting(reports, durations):
    """Use one bank per stand-alone intervention, and one per triplet for physical totals."""
    fields = ("controls", "reset_steps", "pool_steps", "unused_pool_steps", "logical_sim_steps")
    totals = {a: {k: sum(r["arms"][a][k] for r in reports) for k in fields} for a in ARMS}
    hard = totals["hard"]
    baseline = hard["logical_sim_steps"]
    pool = totals["fresh"]["pool_steps"]
    require(baseline > 0 and hard["pool_steps"] == 0 and pool == totals["replay"]["pool_steps"] > 0,
            "Unexpected pool allocation")
    for arm in totals.values():
        total = arm["logical_sim_steps"]
        require(arm["controls"] == hard["controls"] and 0 <= arm["unused_pool_steps"] <= arm["pool_steps"]
                and total == arm["controls"] + arm["reset_steps"] + arm["pool_steps"],
                "Invalid simulator accounting")
        arm.update(extra=total-baseline, extra_fraction=(total-baseline)/baseline,
                   reset_delta=arm["reset_steps"]-hard["reset_steps"])
    actual = sum(r["physical"]["total_sim_steps"] for r in reports)
    saved = sum(r["shared_prefix_sim_steps"]*2 for r in reports)
    restore = sum(r["physical"]["reconstruction"] for r in reports)
    require(actual == sum(a["logical_sim_steps"] for a in totals.values()) - saved - pool + restore,
            "Shared cost mismatch")
    elapsed = sum(t["elapsed_seconds"] for t in durations)
    prep = sum(t["pool_with_worker"] for t in durations)
    match = sum(t["matching_and_audit"] for t in durations)
    require(len(durations) == len(reports) and 0 <= prep + match <= elapsed and elapsed > 0,
            "Inconsistent trial timers")
    return dict(arms=totals, physical=actual, shared_prefix_saving=saved, reconstruction=restore,
                trial_seconds=elapsed, pool_seconds=prep, matching_seconds=match,
                preparation_fraction=(prep+match)/elapsed)


def study(queue):
    state = read(queue / "queue.json")
    reports, times, banks = [], [], {}
    for seed in map(str, SEEDS):
        folder = queue.parent / state["runs"][seed]
        meta = read(folder / "run.json")
        cfg = meta["config"]
        require(digest(folder / "run.json") == state["evidence"][seed]["manifest_sha256"]
                and digest(folder / "summary.json") == cfg["summary_sha256"]
                and digest(folder / "resets.json") == cfg["resets_sha256"], "Changed trial input")
        reports.append(read(folder / "summary.json"))
        times.append(dict(meta["seconds"], elapsed_seconds=meta["elapsed_seconds"]))
        banks[seed] = prefixes(cfg["resolved"], read(folder / "resets.json"))
    costs = accounting(reports, times)
    table = {}
    hard = costs["arms"]["hard"]["logical_sim_steps"]
    for size in map(str, SIZES):
        trials = [b[size] for b in banks.values()]
        total = sum(t["reset_steps"] for t in trials)
        # Only bank resets are observed at these sizes. No assumed performance or action durations.
        table[size] = dict(feasible_seeds=sum(t["feasible"] for t in trials),
                           min_coverage=min(t["min_coverage"] for t in trials),
                           min_spare=min(t["spare"] for t in trials) if all(t["spare"] is not None for t in trials) else None,
                           rms=mean(t["rms"] for t in trials) if all(t["rms"] is not None for t in trials) else None,
                           bank_steps=total, bank_fraction_of_hard=total/hard)
    require(table[str(matching.SIZE)]["bank_steps"] == costs["arms"]["fresh"]["pool_steps"]
            and table[str(matching.SIZE)]["feasible_seeds"] == len(SEEDS), "Bank consistency error")
    return dict(costs, capacity=table, prefixes=banks)
