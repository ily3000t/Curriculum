"""Paired evaluation of timing, transfer, state transitions, replay exposure and cost."""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path

from . import cycle_exposure, stage4i5 as original, stage4k1 as k1, stage4k6 as scoring
from . import quota_diagnostics as events, stage4h4d as shared
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import ROOT, digest, experiment, write_json

PURPOSE = "stage4k7-analysis"
LABELS = tuple(a+"_cycle" for a in k1.ARMS)
METHODS = (*k1.previous.ARMS, *LABELS)
RUNS = ROOT/"runs"


def csv_text(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def historical():
    inputs = read(k1.HISTORY/"run.json")["config"]["resolved"]["inputs"]
    folders = [RUNS/name for name in inputs]
    require(all(digest(d/"run.json") == inputs[d.name] and audit(d) > 0 for d in folders),
            "Changed historical input")
    sources = k1.previous.sources()
    rows = {}
    for d in (sources[3], sources[7], *folders[3:]):
        rows.update(shared.checked_rows(d, read(d/"run.json")))
    return rows, read(folders[2]/"queue.json")["verified"]


def resource(seed, label, cfg, q, oldq, old):
    """Separate incremental cost from retraining a method from zero."""
    if label in k1.previous.NEW:
        entry = oldq[f"{seed}-{label}"]
        d = RUNS/entry["run"]
        require(digest(d/"run.json") == entry["sha256"], "Changed comparator")
        job = read(d/"run.json")["job"]
        r = entry["result"]
        return dict(sim=r["costs"][-1], extra=r["probes"]+r["probe_resets"], new_controls=200000,
                    learn_s=round(job["training_seconds"], 2), setup_s=round(job["probe_seconds"], 2),
                    restores=r["reconstruction"], sim150=r["costs"][3])
    legacy = read(RUNS/cfg["source"]/"run.json")
    arm = label.removesuffix("_cycle")
    pool = legacy["config"]["resolved"]["pool"]["reset_steps"] if arm in ("replay", "fresh") else 0
    if label in LABELS:
        d = RUNS/q["verified"][f"{seed}-{arm}"]["run"]
        job = read(d/"run.json")["job"]
        report = read(d/"summary.json")
        grid = k1.previous.costs(lines(d/label/"training.jsonl"), DEV.grid, cfg["reset_steps"], pool=pool)
        require(grid[-1] == report["costs"]["standalone"], "Inconsistent independent simulator cost")
        restore = report["costs"]["restores"]
    else:
        job = (read(RUNS/cfg["natural_source"]/"run.json")["job"] if arm == "natural"
               else legacy["jobs"][arm])
        grid = old["cumulative_cost"]
        restore = job["reconstruction"]
    return dict(sim=grid[-1], extra=pool, new_controls=200000 if arm == "hard" else 100000,
                learn_s=round(job["learn_seconds"], 2),
                setup_s=round(sum(legacy["seconds"].values()), 2) if pool else 0,
                restores=restore, sim150=grid[3])


def metrics(seed, arm, blocks, curve, cost):
    table = events.matrix(blocks[2], blocks[4])
    cells = table["cells"]
    paths = curve["retention"]["counts"]
    counts = curve["counts"]
    return dict(seed=seed, arm=arm, auc=round(curve["auc"]*100, 3),
                **{f"a{t//1000}": n for t, n in zip(DEV.grid, counts[events.A])},
                collision=counts["Collision"][-1], emergency=counts["Emergency Stopping"][-1],
                timeout=counts["Max Steps"][-1], kept=table["both"], recovered=table["gained"],
                lost=table["lost"], stable=paths["AAA"], regained=paths["AFA"],
                lost_middle=paths["AFA"]+paths["AFF"], a_to_c=cells[0][1], a_to_e=cells[0][2],
                c_to_e=cells[1][2], e_to_c=cells[2][1], **cost)


def differences(arms, weights):
    changes = {key: [sum(w*arms[a]["counts"][key][i] for a, w in weights.items())
                     for i in range(5)] for key in events.EVENTS}
    require(sum(weights.values()) == 0 and all(not any(x[:3]) for x in changes.values()),
            "Not a common-fork comparison")
    return dict(units=sum(w*v for w, v in zip(original.WEIGHTS, changes[events.A])), delta=changes)


def comparisons(paired, rules):
    order = k1.previous.configuration()["bootstrap_order"]
    indices = original.old_stats.draws()
    definitions = {}
    for key in rules["primary"]+rules["comparators"]:
        a, b = key.split("-")
        definitions[key] = {a: 1, b: -1}
    definitions["interaction"] = dict(fresh_cycle=1, replay_cycle=-1, fresh=-1, replay=1)
    reports, samples = {}, []
    for key, weights in definitions.items():
        values = [differences(paired[s], weights) for s in order]
        for s, v in zip(order, values):
            samples.append(dict(seed=s, comparison=key, auc=v["units"]/8,
                                middle=v["delta"][events.A][3], final=v["delta"][events.A][4],
                                collision=v["delta"]["Collision"][-1]))
        result = original.decision(values, rules, indices)
        if key not in rules["primary"]:
            del result["gates"], result["passed"]
        reports[key] = result
    return reports, samples


def analyze(reg, pilot, queue, folders):
    scored = scoring.verify(reg, pilot, queue, folders)
    bank, q = k1.registered(reg), read(queue/"queue.json")
    history, oldq = historical()
    original_scores = read(k1.HISTORY/"summary.json")["paired"]
    paired, metrics_rows, checkpoints, draws, transitions = {}, [], [], [], []
    for seed in DEV.seeds:
        print("Checking", seed, flush=True)
        src = bank[str(seed)]
        arms = paired[seed] = {}
        old = original_scores[str(seed)]["arms"]
        for arm in METHODS:
            blocks = [history[original.evaluation.block(seed, arm, t)]
                      for t in (DEV.grid[:3] if arm in LABELS else DEV.grid)]
            if arm in LABELS:
                blocks += [scored[seed, arm, k] for k in ("pivot", "final")]
                parent = arm.removesuffix("_cycle")
                d = RUNS/q["verified"][f"{seed}-{parent}"]["run"]
                points = scoring.points(parent, read(d/"run.json")["job"])
                previous = blocks[2]
                for event, t in sorted(points.items(), key=lambda item: item[1]):
                    current = scored[seed, arm, event]
                    counts = Counter(r["outcome"] for r in current)
                    tr = events.matrix(previous, current)
                    checkpoints.append(dict(seed=seed, arm=arm, event=event, step=t, arrived=counts[events.A],
                                            collision=counts["Collision"], emergency=counts["Emergency Stopping"],
                                            timeout=counts["Max Steps"], gained=tr["gained"], lost=tr["lost"],
                                            sim=sum(r["sim_steps"] for r in current)))
                    previous = current
            curve = arms[arm] = original.curves.curve(blocks)
            if arm in old:
                require(all(curve[k] == old[arm][k] for k in ("counts", "auc", "retention")),
                        "No longer matches 4I")
            cost = resource(seed, arm, src["config"], q, oldq, old.get(arm))
            metrics_rows.append(metrics(seed, arm, blocks, curve, cost))
            for x, y in ((2, 3), (3, 4), (2, 4)):
                mat = events.matrix(blocks[x], blocks[y])["cells"]
                transitions.append(dict(seed=seed, arm=arm, start=DEV.grid[x], end=DEV.grid[y],
                                        **{a+b: mat[i][j] for i, a in enumerate("ACET")
                                           for j, b in enumerate("ACET")}))
        draws.extend(cycle_exposure.report(src, q))
    results, samples = comparisons(paired, k1.plan()["evaluation"])
    return results, dict(metrics=metrics_rows, checkpoints=checkpoints, replay=draws,
                         transitions=transitions, contrasts=samples)


def settings(paths):
    return dict(seed=k1.plan()["seed"], device="cpu", rules=k1.plan()["evaluation"],
                history=digest(k1.HISTORY/"run.json"), inputs={p.name: digest(p/"run.json") for p in paths})


def verify(paths, d, deep=True):
    m = read(d/"run.json")
    require(audit(d) == DEV.cases and m["purpose"] == PURPOSE and m["config"]["resolved"] == settings(paths)
            and read(d/"scenarios.json") == k1.previous.panel.panel()
            and all(digest(d/(name+".csv")) == sha for name, sha in m["files"].items()),
            "Changed comparison inputs")
    if deep:
        result, tables = analyze(*paths[:3], paths[3:])
        require(read(d/"summary.json") == result and all(
            (d/(name+".csv")).read_text() == csv_text(rows) for name, rows in tables.items()),
            "Changed comparisons or tables")
    print("Verified ten methods and 24 timing contrasts.")


def run(paths):
    cfg = settings(paths)
    with experiment(PURPOSE, cfg, k1.previous.panel.panel(), deviations=[
            "Development comparisons. Reconstructed historical reads are distinguished from live counts.",
            "Only 3 parent comparisons use gates. Diagnostic checkpoints are excluded from ranking."
    ]) as (d, m):
        m["command"]["simulation_argv"] = []
        m["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel, bootstrap=cfg["seed"])
        write_json(d/"run.json", m)
        result, tables = analyze(*paths[:3], paths[3:])
        m["files"] = {}
        for name, rows in tables.items():
            file = d/(name+".csv")
            file.write_text(csv_text(rows), encoding="utf-8", newline="")
            m["files"][name] = digest(file)
        write_json(d/"summary.json", result)
        for k, v in result.items():
            print(k, v["auc"], v["wins"], v.get("passed"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path, nargs=6)
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.verify:
        verify(args.inputs, args.verify)
    else:
        run(args.inputs)
