"""Audit an existing 4F queue and diagnose the fixed quota without running SUMO episodes."""

import argparse
from pathlib import Path
from statistics import mean

from . import quota_diagnostics as q, stage4d, stage4f
from .audit import lines, read, require
from .records import REVISION, ROOT, digest, experiment, scenario, write_json

TRAINING_SHA = "31ac532517c4f9aa305df1f9f2277cdebc799796"
BUDGETS = (0, 50000, 100000, 150000, 200000)
MATCHED = ("hard", "d0", "d1", "d2")
REFERENCES = ("d1", "hard", "d0", "sfl")
PURPOSE = "stage4g-offline"


def configuration(source):
    pilot = read(source / "queue.json")
    require(pilot["config"] == read(ROOT / "configs/stage4f.json") and pilot["status"] == "completed"
            and pilot["sha"] == TRAINING_SHA and pilot["upstream_sha"] == REVISION,
            "Expected the completed historical 4F grid")
    return dict(seed=q.SEED, draws=q.DRAWS, source=source.name, training_sha=pilot["sha"],
                design=pilot["config"], validation_seed=84, budgets=list(BUDGETS),
                queue_sha256=digest(source / "queue.json"), summary_sha256=digest(source / "summary.json"),
                seed_resampling=dict(seed=stage4f.BOOTSTRAP_SEED, draws=stage4f.DRAWS))


def checked_resources(ledger, arm):
    report, = arm["rounds"]
    trace = q.repeated(ledger, arm["training_steps"], arm["probe_steps"])
    actual = q.resources(trace)
    for key, prefix in (("total", ""), ("regression", "regression_")):
        require(actual[key]["count"] == report[prefix+"starts"] and
                actual[key]["steps"] == report[prefix+"steps"], "Rehearsal accounting changed")
    return trace, actual


def allocation(ledgers, arms):
    charge = arms["d0"]["probe_steps"]
    require(all(arms[m]["probe_steps"] == charge and arms[m]["updates"] == arms["d0"]["updates"]
                for m in MATCHED[1:]), "Different screening cost or training updates")
    k = arms["d0"]["rounds"][0]["candidates"]
    left, d1 = checked_resources(ledgers["d1"], arms["d1"])
    right, d2 = checked_resources(ledgers["d2"], arms["d2"])
    effect = q.divergence(left, right, k)

    def before_choice(method):
        """Include every completed training episode, excluding the first changed reset."""
        slot = effect["first_slot"]
        ledger = ledgers[method]
        if slot is None:
            return ledger
        starts = [i for i, row in enumerate(ledger[::2]) if "rehearsal" in row["case"]]
        return ledger[:2*starts[slot-1]]

    require(stage4d.training_trace(before_choice("d1"), arms["d1"]["training_steps"]) ==
            stage4d.training_trace(before_choice("d2"), arms["d2"]["training_steps"]),
            "Different training before quota choices")
    through = arms["d0"]["training_steps"]
    equal = stage4d.training_trace(ledgers["hard"], through) == stage4d.training_trace(ledgers["d0"], through)
    return dict(screen_steps=charge, candidates=k, d1=d1, d2=d2, contrast=effect,
                second_pass=dict(d1=q.resources(left[k:]), d2=q.resources(right[k:])),
                hard_d0_equal_episodes=equal, updates=arms["d2"]["updates"])


def panel(grids):
    histories = {m: q.paths(grid[2:]) for m, grid in grids.items()}
    arrivals = {m: [sum(r["outcome"] == q.A for r in block) for block in grid[3:]]
                for m, grid in grids.items()}
    comparisons = {m: {str(BUDGETS[t]): q.matrix(grids[m][t], grids["d2"][t]) for t in (3, 4)}
                   for m in REFERENCES}
    common = {m: q.common_support(grids[m][2:], grids["d2"][2:]) for m in MATCHED[:-1]}
    return dict(histories=histories, arrivals=arrivals, decomposition=q.decompose(arrivals),
                to_d2=comparisons, common=common)


def sensitivities(rows, differences, ref):
    pair = "d2-" + ref
    deltas = {s: r["contrasts"][pair]["delta"] for s, r in rows.items()}
    crossed = q.crossed_intervals(differences)
    for metric, result in crossed.items():
        require(abs(result["delta"] - mean(d[metric] for d in deltas.values())) < 1e-12,
                "Crossed estimate differs from 4F metric")
    leave_out = {s: {k: mean(d[k] for j, d in deltas.items() if j != s)
                     for k in (*crossed, "fr", "loss_rate")} for s in rows}
    return dict(crossed=crossed, leave_one_out=leave_out)


def analyze(source):
    data = stage4f.verify(source)
    rows = data["seeds"]
    pooled = {m: [[] for _ in BUDGETS] for m in stage4f.ARMS}
    differences = {m: [] for m in REFERENCES}
    results, hashes = {}, {}
    for seed, row in rows.items():
        arms = row["arms"]
        grids, ledgers = {}, {}
        for method, arm in arms.items():
            path = source.parent / arm["run_id"]
            files = [path / f"validation-{t}/episodes-84.jsonl" for t in BUDGETS]
            grids[method] = [lines(f) for f in files]
            for target, batch in zip(pooled[method], grids[method]):
                target.extend(batch)
            if method in MATCHED:
                ledgers[method] = lines(path / "training.jsonl")
            files.extend(path / name for name in ("run.json", "curve.json", "training.jsonl", "summary.json"))
            for f in files:
                hashes[f.relative_to(source.parent).as_posix()] = digest(f)
        results[seed] = dict(**panel(grids), allocation=allocation(ledgers, arms),
                             deltas={m: row["contrasts"]["d2-"+m]["delta"] for m in REFERENCES})
        for m in REFERENCES:
            differences[m].append(q.case_metrics(grids["d2"]) - q.case_metrics(grids[m]))
    aggregate = panel(pooled)
    # Pool counts, but keep comfort and travel time paired and seed-weighted.
    for m in REFERENCES:
        for t, comparison in aggregate["to_d2"][m].items():
            for k in ("paired_seconds", "paired_jerk"):
                values = [r["to_d2"][m][t][k] for r in results.values()]
                comparison[k] = mean(values) if None not in values else None
    return dict(events=list(q.EVENTS), inputs=hashes, seeds=results, pooled=aggregate,
                mean_differences=data["differences"], paired=data["paired"],
                sensitivity={m: sensitivities(rows, differences[m], m) for m in REFERENCES})


def manifest_cases():
    return [scenario("validation", 84, "hard", i) for i in range(51)]


def run(source):
    cfg = configuration(source)
    with experiment(PURPOSE, cfg, manifest_cases(),
                    deviations=["Historical 4F reanalysis only. No simulation, training or holdout."]) as (path, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training_sources=cfg["design"]["seeds"], validation=84, bootstrap=q.SEED)
        write_json(path / "summary.json", analyze(source))


def verify(source, output):
    cfg = configuration(source)
    meta = read(output / "run.json")
    manifest = output / "scenarios.json"
    require(meta["status"] == "completed" and meta["purpose"] == PURPOSE and not meta["git"]["dirty"]
            and meta["config"]["resolved"] == cfg and meta["command"]["simulation_argv"] == []
            and meta["config"]["split_manifest_sha256"] == digest(manifest) and read(manifest) == manifest_cases()
            and meta["seeds"]["training_sources"] == cfg["design"]["seeds"]
            and meta["seeds"]["validation"] == 84 and meta["seeds"]["bootstrap"] == q.SEED,
            "Changed analysis settings or validation manifest")
    require(read(output / "summary.json") == analyze(source), "Changed diagnostic results or source files")
    print("Verified 4F inputs, paired trajectories, quota accounting and sensitivity estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Complete historical 4F queue")
    parser.add_argument("--verify", type=Path, help="Recompute an existing offline result")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    if args.verify:
        verify(source, args.verify.resolve(strict=True))
    else:
        run(source)
