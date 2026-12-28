"""Whole-curve paired decisions for the seven registered methods."""

import argparse
import csv
import io
from fractions import Fraction
from pathlib import Path
from statistics import mean

from . import quota_diagnostics as events, stage4h4d_analysis as curves, stage4h5c_analysis as old_stats
from . import stage4i1 as plan, stage4i4 as evaluation
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, write_json

PURPOSE = "stage4i5-analysis"
WEIGHTS = (1, 2, 2, 2, 1)


def at_cap(costs):
    """Latest actual checkpoint within the common cap. No interpolation."""
    require(set(costs) == set(plan.ARMS) and all(len(x) == 5 and x[0] == 0 and
            all(a < b for a, b in zip(x, x[1:])) for x in costs.values()), "Incomplete simulator costs")
    limit = min(row[-1] for row in costs.values())
    return limit, {a: max(i for i, t in enumerate(row) if t <= limit) for a, row in costs.items()}


def contrast(arms, reference):
    before, after = arms[reference], arms["fresh"]
    require(before["n"] == after["n"] == DEV.cases, "Invalid panel size")
    changes = {e: [y-x for x, y in zip(before["counts"][e], after["counts"][e])] for e in events.EVENTS}
    require(all(len(d) == 5 and d[0] == 0 for d in changes.values()), "Different zero-step policies")
    units = sum(w*d for w, d in zip(WEIGHTS, changes[events.A]))
    require(curves.contrast(before, after)[0] == Fraction(units, 8*DEV.cases), "Wrong AUC weights")
    return dict(units=units, delta=changes)


def decision(samples, rules, indices):
    require(len(samples) == len(DEV.seeds), "Incomplete paired seeds")
    units = [x["units"] for x in samples]
    collisions = [x["delta"]["Collision"][-1] for x in samples]
    scale = 8*DEV.cases
    auc = old_stats.interval(units, scale, indices)
    wins = sum(v > 0 for v in units)
    gates = dict(direction=wins >= rules["positive_seeds_required"],
                 magnitude=Fraction(sum(units), scale*len(samples)) >= Fraction(str(rules["min_mean_delta"])),
                 lower=auc["ci95"][0] > rules["ci95_lower_strict_min"],
                 collision=Fraction(sum(collisions), DEV.cases*len(samples)) <=
                 Fraction(str(rules["max_mean_terminal_collision_increase"])))
    return dict(auc=auc, wins=wins, ties=units.count(0), losses=sum(v < 0 for v in units),
                gates=gates, passed=all(gates.values()),
                final={k: old_stats.interval([x["delta"][k][-1] for x in samples], DEV.cases, indices)
                       for k in events.EVENTS},
                by_step=[old_stats.interval([x["delta"][events.A][i] for x in samples], DEV.cases, indices)
                         for i in range(5)])


def analyze(rows, costs):
    cfg = plan.configuration()
    indices = old_stats.draws()
    paired, summary, decisions = {}, {}, {}
    for seed in cfg["bootstrap_order"]:
        key = str(seed)
        limit, selected = at_cap(costs[key])
        arms = {}
        for arm in plan.ARMS:
            data = [rows[evaluation.block(seed, arm, t)] for t in DEV.grid]
            curve = curves.curve(data)
            require(curve["n"] == DEV.cases, "Panel changed")
            i = selected[arm]
            matched = dict(step=DEV.grid[i], remaining=limit-costs[key][arm][i],
                           arrivals=curve["counts"][events.A][i], collisions=curve["counts"]["Collision"][i])
            curve.update(cost=costs[key][arm][-1], cumulative_cost=costs[key][arm], matched=matched)
            arms[arm] = curve
        contrasts = {a: contrast(arms, a) for a in plan.ARMS if a != "fresh"}
        paired[key] = dict(arms=arms, cap=limit, contrasts=contrasts)
    for arm in plan.ARMS:
        values = [item["arms"][arm] for item in paired.values()]
        summary[arm] = dict(
                auc=mean(x["auc"] for x in values), total_cost=sum(x["cost"] for x in values),
                cap_arrivals=sum(x["matched"]["arrivals"] for x in values),
                cap_unused=sum(x["matched"]["remaining"] for x in values),
                counts={k: [sum(x["counts"][k][i] for x in values) for i in range(5)] for k in events.EVENTS})
        if arm != "fresh":
            decisions["fresh-"+arm] = decision([p["contrasts"][arm] for p in paired.values()], cfg["rules"], indices)
    require(set(decisions) == {"fresh-sfl", *cfg["rules"]["comparators"]}, "Comparison changed")
    return dict(primary="fresh-sfl", summary=summary, decisions=decisions, paired=paired)


def csv_table(result):
    """Keep the integers needed to recalculate both comparisons without raw runs."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    series = ("arrived", "collision", "emergency", "timeout", "sim")
    writer.writerow(["seed", "arm", "n", *[f"{name}_{t}" for name in series for t in DEV.grid],
                     "auc_percent", "cap", "cap_step", "cap_unused", "cap_arrivals", "cap_collisions"])
    for seed in DEV.seeds:
        pair = result["paired"][str(seed)]
        for arm in plan.ARMS:
            row = pair["arms"][arm]
            grid = [row["counts"][event] for event in events.EVENTS] + [row["cumulative_cost"]]
            cap = row["matched"]
            writer.writerow([seed, arm, row["n"], *[n for values in grid for n in values],
                             f'{row["auc"]*100:.3f}', pair["cap"], cap["step"], cap["remaining"],
                             cap["arrivals"], cap["collisions"]])
    return buffer.getvalue()


def run(registration, pilot, queue, folders, verify=None):
    rows = evaluation.verify(registration, pilot, queue, folders)
    protocol, evidence = plan.registered(registration)
    costs = evidence["costs"]
    state = read(queue/"queue.json")
    for s in DEV.seeds:
        for arm in plan.NEW:
            costs[str(s)][arm] = state["verified"][f"{s}-{arm}"]["result"]["costs"]
    previous = read(plan.sources()[-1]/"summary.json")
    cfg = dict(seed=protocol["seed"], device="cpu", rules=protocol["rules"], grid=list(DEV.grid),
               inputs={p.name: digest(p/"run.json") for p in [registration, pilot, queue, *folders]})

    def compute():
        result = analyze(rows, costs)
        for a in plan.EXISTING:
            require(all(result["paired"][str(s)]["arms"][a]["counts"] ==
                        previous["paired"][str(s)]["arms"][a]["counts"] for s in DEV.seeds),
                    "Historical outcomes changed")
        return result

    if verify:
        result = compute()
        meta = read(verify/"run.json")
        require(audit(verify) == DEV.cases and meta["purpose"] == PURPOSE and
                meta["config"]["resolved"] == cfg and read(verify/"summary.json") == result and
                meta["seeds"]["training"] == list(DEV.seeds) and meta["seeds"]["diagnostic"] == DEV.panel and
                meta["seeds"]["bootstrap"] == cfg["seed"] and
                (verify/"paired.csv").read_text(encoding="utf-8") == csv_table(result) and
                read(verify/"scenarios.json") == plan.panel.panel() and meta["command"]["simulation_argv"] == [],
                "Changed paired comparison")
        print("Verified 56 trials, 280 policy references and six paired comparisons.")
        return
    with experiment(PURPOSE, cfg, plan.panel.panel(), deviations=[
            "Offline development comparison only. All historical results were previously inspected.",
            "Common simulator cap uses the latest available snapshot per method and retains residual costs."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel, bootstrap=cfg["seed"])
        write_json(directory/"run.json", meta)
        result = compute()
        write_json(directory/"summary.json", result)
        (directory/"paired.csv").write_text(csv_table(result), encoding="utf-8", newline="")
        print(result["decisions"]["fresh-sfl"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "pilot", "queue"):
        parser.add_argument(name, type=Path)
    parser.add_argument("folders", nargs=3, type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.registration, args.pilot, args.queue, args.folders, args.verify)
