"""Paired driving outcomes on the fixed diagnostic panel. Never update or select a policy here."""

import argparse
import csv
import io
from collections import Counter
from pathlib import Path

import numpy as np

from . import quota_diagnostics as events, stage4i5 as stats, stage4k7 as legacy, stage5a6 as scoring
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import ROOT, digest, experiment, write_json
from .stage5a1 import MODES, csv_text, protocol
from .stage5a2 import RUNS

PURPOSE = "stage5a6-comparison"
METHODS = (*legacy.METHODS, *MODES)
OUT = ROOT/"summaries"
FIELDS = ("auc", "a150", "a200", "collision", "emergency", "timeout")
CODES = "ACET"


def cells(before, after):
    matrix = events.matrix(before, after)["cells"]
    return {a+b: matrix[i][j] for i, a in enumerate(CODES) for j, b in enumerate(CODES)}


def historical():
    paths = scoring.historical_inputs()
    legacy.verify(paths, scoring.HISTORY, deep=False)
    history, _ = legacy.historical()
    for folder in paths[3:]:
        history.update(scoring.shared.checked_rows(folder, read(folder/"run.json")))
    for name in ("metrics", "transitions"):
        require((scoring.HISTORY/(name+".csv")).read_text(encoding="utf8")
                == (OUT/f"stage-4k7-{name}.csv").read_text(encoding="utf8"), "Changed historical table")
    return history


def resource(seed, mode, q):
    def folder(phase):
        return RUNS/q["verified"][f"{seed}-{phase}"]["run"]
    d, shared = folder(mode), folder("shared")
    m = read(d/"run.json")
    cfg = m["config"]["resolved"]
    base = read(RUNS/cfg["source"]/"run.json")
    pool = base["config"]["resolved"]["pool"]["reset_steps"]
    cost = scoring.k1.previous.costs(lines(d/mode/"training.jsonl"), DEV.grid, cfg["reset_steps"], pool=pool)
    reports = [read(p/"summary.json") for p in (shared, d)]
    require(cost[-1] == DEV.fork+cfg["background_start"]*cfg["reset_steps"]+pool
            +sum(r["controls"]+r["resets"] for r in reports), "Incorrect standalone cost")
    return dict(sim=cost[-1], extra=pool, new_controls=reports[-1]["controls"],
                learn_s=round(m["job"]["learn_seconds"], 2), setup_s=round(sum(base["seconds"].values()), 2),
                restores=reports[-1]["restore"], sim150=cost[-2])


def diagnostics(seed, mode, prefix, data, q):
    d = RUNS/q["verified"][f"{seed}-{mode}"]["run"]
    steps = scoring.points(read(d/"run.json")["job"])
    previous = prefix
    for event, t in steps.items():
        current = data[seed, mode, event]
        counts = Counter(r["outcome"] for r in current)
        tr = events.matrix(previous, current)
        yield dict(seed=seed, arm=mode, event=event, step=t, formal=int(event in scoring.FORMAL),
                   arrived=counts[events.A], collision=counts["Collision"], emergency=counts["Emergency Stopping"],
                   timeout=counts["Max Steps"], gained=tr["gained"], lost=tr["lost"],
                   sim=sum(r["sim_steps"] for r in current))
        previous = current


def contrasts(metrics, rules):
    """Pair whole training seeds, preserving the frozen bootstrap order even when displayed in sorted order."""
    data = {(int(r["seed"]), r["arm"]): r for r in metrics}
    require(len(metrics) == len(data) == len(METHODS)*len(DEV.seeds), "Duplicate or missing trial")
    indices = np.random.default_rng(rules["bootstrap_seed"]).integers(8, size=(rules["draws"], 8))
    ordered = rules["bootstrap_order"]
    DEV.check_seeds(ordered)
    keys = rules["primary"]+rules["secondary"]+[a+"-"+b for a in MODES for b in legacy.METHODS]
    results, paired = [], []
    for key in keys:
        a, b = key.split("-")
        values = np.array([[float(data[s, a][field])-float(data[s, b][field])
                            for field in FIELDS] for s in ordered])
        for seed, row in zip(ordered, values):
            paired.append(dict(comparison=key, seed=seed, **dict(zip(FIELDS, row.tolist()))))
        low, high = np.quantile(values[indices].mean(axis=1), [.025, .975], axis=0)
        kind = "primary" if key in rules["primary"] else "secondary" if key in rules["secondary"] else "history"
        out = dict(comparison=key, kind=kind, wins=int((values[:, 0] > 0).sum()),
                   ties=int((values[:, 0] == 0).sum()), losses=int((values[:, 0] < 0).sum()))
        for j, name in enumerate(FIELDS):
            out.update({name: float(values[:, j].mean()), name+"_lo": float(low[j]), name+"_hi": float(high[j])})
        out["passed"] = int(passes(out, rules)) if kind == "primary" else ""
        results.append(out)
    return results, paired


def passes(r, rules):
    return (r["auc"] >= rules["min_mean_delta"]*100 and r["wins"] >= rules["positive_seeds_required"]
            and r["auc_lo"] > rules["ci95_lower_strict_min"]*100
            and r["collision"] <= rules["max_mean_terminal_collision_increase"]*100)


def exposure(metrics, training):
    index = {(int(r["seed"]), r["arm"]): r for r in metrics}
    rows = []
    for r in training:
        seed, mode = r["seed"], r["mode"]
        scored = index[seed, mode]
        rows.append(dict(seed=seed, arm=mode, reads=r["reads"], reads_per_slot=r["reads"]/15000,
                         at_pivot=r["pivot_H"]+r["pivot_B"], **{k: scored[k] for k in FIELDS}))
    require([(r["seed"], r["arm"]) for r in rows] == [(s, m) for s in DEV.seeds for m in MODES],
            "Exposure and performance pairing changed")
    # Descriptive only. Within each seed compare the three schedules, never treat episodes as replicates.
    def centered(k):
        values = np.array([r[k] for r in rows], dtype=float).reshape(len(DEV.seeds), len(MODES))
        return (values-values.mean(axis=1, keepdims=True)).ravel()
    x = centered("reads")
    associations = {}
    for name in FIELDS:
        y = centered(name)
        associations[name] = (round(float(np.corrcoef(x, y)[0, 1]), 6)
                              if np.any(x) and np.any(y) else None)
    return rows, associations


def analyze(dirs):
    current = scoring.verify(dirs)
    history = historical()
    q = read(scoring.QUEUE/"queue.json")
    published = list(csv.DictReader(io.StringIO((OUT/"stage-4k7-metrics.csv").read_text(encoding="utf8"))))
    old = {(int(r["seed"]), r["arm"]): r for r in published}
    metrics, transitions, checkpoints, paired = [], [], [], []
    rules = protocol()["evaluation"]
    for seed in DEV.seeds:
        blocks = {}
        for arm in METHODS:
            mixed = arm in MODES
            blocks[arm] = grid = [history[stats.evaluation.block(seed, arm, t)]
                                  for t in (DEV.grid[:3] if mixed else DEV.grid)]
            if mixed:
                checkpoints.extend(diagnostics(seed, arm, grid[2], current, q))
                grid.extend(current[seed, arm, k] for k in scoring.FORMAL)
                cost = resource(seed, arm, q)
            else:
                cost = {k: old[seed, arm][k] for k in
                        ("sim", "extra", "new_controls", "learn_s", "setup_s", "restores", "sim150")}
            curve = stats.curves.curve(grid)
            metrics.append(legacy.metrics(seed, arm, grid, curve, cost))
            for x, y in ((2, 3), (3, 4), (2, 4)):
                transitions.append(dict(seed=seed, arm=arm, start=DEV.grid[x], end=DEV.grid[y],
                                        **cells(grid[x], grid[y])))
        for key in rules["primary"]+rules["secondary"]:
            a, b = key.split("-")
            for i in (3, 4):
                paired.append(dict(seed=seed, comparison=key, step=DEV.grid[i], source=b, destination=a,
                                   **cells(blocks[b][i], blocks[a][i])))
    for name, rows in (("metrics", metrics), ("transitions", transitions)):
        require(csv_text([r for r in rows if r["arm"] in legacy.METHODS]) ==
                (OUT/f"stage-4k7-{name}.csv").read_text(encoding="utf8"), "Historical driving results changed")
    contrasts_table, samples = contrasts(metrics, rules)
    training = read(scoring.QUEUE/"summary.json")["rows"]
    reads, assoc = exposure(metrics, training)
    total = sum(len(v) for v in current.values())
    require(total == 9600 and len(checkpoints) == 96 and len(metrics) == 104 and len(transitions) == 312
            and len(paired) == 48 and len(contrasts_table) == 33, "Missing panel")
    result = dict(primary=contrasts_table[0], seed_centered_correlation=assoc, episodes=total,
                  sim=sum(r["sim"] for r in checkpoints), formal=sum(r["formal"] for r in checkpoints)*DEV.cases,
                  training_controls=0)
    return result, dict(metrics=metrics, transitions=transitions, checkpoints=checkpoints, paired=paired,
                        contrasts=contrasts_table, differences=samples, exposure=reads)


def execute(dirs, verify):
    rules = protocol()["evaluation"]
    cfg = dict(seed=rules["bootstrap_seed"], device="cpu", evaluation=rules,
               evaluations={d.name: digest(d/"run.json") for d in dirs}, training=scoring.QUEUE_SHA,
               history=scoring.HISTORY_SHA, methods=list(METHODS), training_controls=0)
    panel = scoring.k1.previous.panel.panel()
    if verify:
        d = verify
        m = read(d/"run.json")
        require(audit(d) == DEV.cases and m["purpose"] == PURPOSE and m["config"]["resolved"] == cfg
                and read(d/"scenarios.json") == panel, "Changed analysis record")
        result, tables = analyze(dirs)
        require(result == read(d/"summary.json") and all(
            digest(d/(name+".csv")) == m["files"][name] and
            (d/(name+".csv")).read_text(encoding="utf8") == csv_text(rows)
            for name, rows in tables.items()), "Changed analysis result")
        print("Verified 13 methods, 104 trial curves, 9600 new episodes and 33 paired comparisons")
        return
    with experiment(PURPOSE, cfg, panel, deviations=[
        "Offline analysis of reused development seeds. Continuous minus Cycle is the only primary contrast.",
        "Training exposure associations are descriptive. Diagnostic scores excluded from the official grid."
    ]) as (d, m):
        m["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel, bootstrap=cfg["seed"])
        m["command"]["simulation_argv"] = []
        write_json(d/"run.json", m)
        result, tables = analyze(dirs)
        m["files"] = {}
        for name, rows in tables.items():
            file = d/(name+".csv")
            file.write_text(csv_text(rows), encoding="utf8", newline="")
            m["files"][name] = digest(file)
        write_json(d/"summary.json", result)
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path, nargs=3)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    execute(args.evaluations, args.verify)
