"""Cross-delay replication, grouped uncertainty and cost checks for stage 4A."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .audit import read, require
from .darom import TERMINALS
from .records import digest, experiment, write_json
from .stage4a import PURPOSE, SEEDS, STEPS, STREAMS, TRAFFIC, sources, verified_rows

BOOTSTRAP_SEED = 41001
BUDGET_SEED = 41002
RESAMPLES = 10_000
ORDERS = 2_000
ALLOWANCES = (4000, 8000, 8000)


def arrays(rows):
    """Preserve traffic clusters, policy chronology and screening/confirmation roles."""
    events = np.full((TRAFFIC, len(STEPS), STREAMS), "", dtype="<U20")
    cost = np.zeros(events.shape, dtype=int)
    for row in rows:
        i, t, r = row["index"], STEPS.index(row["checkpoint"]), row["stream"]
        require(0 <= i < TRAFFIC and 0 <= r < STREAMS and not cost[i, t, r],
                "Invalid or duplicate cell")
        require(row["outcome"] in TERMINALS and row["steps"] > 0, "Unfinished cell")
        events[i, t, r] = row["outcome"]
        cost[i, t, r] = row["steps"]
    require(bool(cost.all()), "Missing paired events")
    return events, cost


def ratio(a, b):
    return a / b if b else None


def group_stats(mask, replicated, collision):
    counts = replicated.sum(axis=-1)[mask]
    n = int(mask.sum())
    hits = int(counts.sum())
    return dict(pairs=n, distinct_flows=int(mask.any(axis=1).sum()),
                replications=hits, trials=2*n, rate=ratio(hits, 2*n),
                any=int((counts >= 1).sum()), both=int((counts == 2).sum()),
                new_collisions=int(collision[mask].sum()),
                collision_rate=ratio(int(collision[mask].sum()), 2*n))


def differences(totals):
    """Each row holds candidate hits, trials and control hits, trials."""
    valid = (totals[:, 1] > 0) & (totals[:, 3] > 0)
    a, n, b, m = totals[valid].T
    return a / n - b / m


def contrast(events, draws):
    before = events[:, :-1, :] == "Arrived"
    after = events[:, 1:, :] == "Collision"
    candidate = before[:, :, 0] & after[:, :, 0]
    control = ~before[:, :, 0] & after[:, :, 0]
    replicated = before[:, :, 1:] & after[:, :, 1:]
    confirm_hits = replicated.sum(axis=-1)
    result = {}
    columns = []
    for key, mask in (("candidate", candidate), ("control", control)):
        result[key] = group_stats(mask, replicated, after[:, :, 1:])
        columns.extend([(mask * confirm_hits).sum(axis=1), 2 * mask.sum(axis=1)])
    per_flow = np.column_stack(columns)
    total = per_flow.sum(axis=0, keepdims=True)
    estimate = differences(total)
    result["difference"] = float(estimate[0]) if estimate.size else None
    # One draw indexes all windows, both follow-ups and both groups together.
    sampled = differences(per_flow[draws].sum(axis=1))
    deleted = differences(total - per_flow)
    result["bootstrap_valid"] = int(sampled.size)
    result["interval95"] = np.quantile(sampled, [.025, .975]).tolist() if sampled.size else None
    result["leave_one_valid"] = int(deleted.size)
    result["leave_one_range"] = [float(deleted.min()), float(deleted.max())] if deleted.size else None
    return result


def transition_table(earlier, later):
    return {old: dict(Counter(later[earlier == old].tolist())) for old in TERMINALS}


def budget_trial(events, cost, order, allowances=ALLOWANCES):
    """Chronological offline accounting. No access to the final evaluation policy."""
    cached = set()
    active = list(order)
    spent = screens = complete = confirmed = incomplete = 0
    for t, allowance in enumerate(allowances):
        remaining = allowance
        ready = []

        def pay(i, step, r):
            nonlocal remaining, spent
            key = (i, step, r)
            if key in cached:
                return True
            charge = int(cost[key])
            spent += min(remaining, charge)
            if remaining < charge:
                remaining = 0
                return False
            remaining -= charge
            cached.add(key)
            return True

        for i in active:
            if not pay(i, t, 0):
                break
            ready.append(i)
            if not t or events[i, t - 1, 0] != "Arrived" or events[i, t, 0] != "Collision":
                continue
            screens += 1
            # Pay for the four needed episodes, reusing results from the previous window.
            if not all(pay(i, step, r) for r in (1, 2) for step in (t - 1, t)):
                incomplete += 1
                break
            complete += 1
            confirmed += int(any(events[i, t - 1, r] == "Arrived" and
                                 events[i, t, r] == "Collision" for r in (1, 2)))
        active = ready
    return spent, screens, complete, confirmed, incomplete


def budget_study(events, cost, seed):
    rng = np.random.default_rng([BUDGET_SEED, seed])
    # Slice away the 200k policy so accidental future access cannot affect the result.
    trials = np.array([budget_trial(events[:, :3], cost[:, :3], rng.permutation(len(events)))
                       for _ in range(ORDERS)])
    names = ("spent", "candidates", "completed", "confirmed", "incomplete")
    return dict(averages=dict(zip(names, trials.mean(axis=0).tolist())),
                max_steps=int(trials[:, 0].max()), zero_confirmed=int((trials[:, 3] == 0).sum()),
                zero_fraction=float((trials[:, 3] == 0).mean()),
                confirmed_histogram=dict(Counter(map(int, trials[:, 3]))))


def analyze_seed(events, cost, seed):
    rng = np.random.default_rng([BOOTSTRAP_SEED, seed])
    draws = rng.integers(len(events), size=(RESAMPLES, len(events)))
    windows = {}
    for t, upper in enumerate(STEPS[1:]):
        panel = events[:, t:t+2]
        result = contrast(panel, draws)
        result["transitions"] = {
            str(r): transition_table(panel[:, 0, r], panel[:, 1, r]) for r in range(STREAMS)}
        windows[str(upper)] = result
    return dict(all_windows=contrast(events, draws), actionable=contrast(events[:, :3], draws),
                windows=windows, budget=budget_study(events, cost, seed),
                outcomes={str(step): dict(Counter(events[:, i].ravel().tolist()))
                          for i, step in enumerate(STEPS)})


def analyze(source):
    meta = read(source / "run.json")
    require(meta["status"] == "completed" and meta["purpose"] == PURPOSE,
            "Expected a complete stage 4A diagnostic")
    cfg = meta["config"]["resolved"]
    require(sources(source.parent / cfg["pilot"]) == cfg["sources"], "Source weights changed")
    rows = verified_rows(source, meta)
    costs = dict(episodes=len(rows), control_steps=sum(r["steps"] for r in rows),
                 simulation_steps=sum(r["sim_steps"] for r in rows))
    require(costs == read(source / "summary.json"), "Episode count or step costs changed")
    options = dict(seed=BOOTSTRAP_SEED, order_seed=BUDGET_SEED, resamples=RESAMPLES, orders=ORDERS,
                   allowances=list(ALLOWANCES), training_seeds=list(SEEDS), source=source.name,
                   source_git=meta["git"], input_manifest_sha256=digest(source / "run.json"))
    cases = read(source / "scenarios.json")
    with experiment("stage4a-analysis", options, cases,
                    deviations=["Offline analysis only. SUMO commands belong to the source run."]) as (directory, manifest):
        manifest["command"]["simulation_argv"] = []
        manifest["seeds"].update(bootstrap=BOOTSTRAP_SEED, budget_order=BUDGET_SEED,
                                 training_sources=list(SEEDS))
        write_json(directory / "run.json", manifest)
        results = {}
        for seed in SEEDS:
            events, cost = arrays([r for r in rows if r["seed"] == seed])
            results[str(seed)] = analyze_seed(events, cost, seed)
        write_json(directory / "summary.json", dict(**costs, seeds=results))
        for seed, result in results.items():
            print(seed, json.dumps({k: result[k] for k in ("all_windows", "actionable", "budget")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    analyze(parser.parse_args().source.resolve(strict=True))
