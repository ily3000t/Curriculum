"""Exploratory, offline decision evidence. Keep the registered 4H.5C tests unchanged."""

import argparse
from fractions import Fraction
from pathlib import Path
from statistics import mean, median, stdev

from . import quota_diagnostics as q, stage4h5c_analysis as replication, stage4h5d_cost
from .audit import read, require
from .records import REVISION, digest, experiment, write_json
from .stage4h4a import MATCH_SEED
from .stage4h4d import ARMS, job_key
from .stage4h5a import EVALUATION, SEEDS

PURPOSE = "stage4h5d-decision"
TIMES = (150000, 200000)


def anchored(base, later):
    """Keep the cohort fixed at the last shared policy, even for the terminal contrast."""
    cells = q.matrix(base, later)["cells"]
    return {event: row[0] for event, row in zip(q.EVENTS, cells)}


def paired(arms, contrast, n):
    after, before = contrast.split("-")
    differences = [{event: a[event] - b[event] for event in q.EVENTS}
                   for a, b in zip(arms[after], arms[before], strict=True)]
    mid, end = differences
    # All checkpoints up to and including 100k are shared.
    units = {e: 2*mid[e]+end[e] for e in q.EVENTS}
    total = sum(units.values())
    return dict(mid=mid, end=end, units=units, retained=units[q.A], rescued=total-units[q.A],
                delta=float(Fraction(total, 8*n)))


def signs(values):
    return dict(wins=sum(v > 0 for v in values), ties=values.count(0), losses=sum(v < 0 for v in values))


def aggregate(seeds, key):
    entries = [s["contrasts"][key] for s in seeds.values()]
    auc = [e["delta"] for e in entries]
    mid, end = [[sum(e[t].values()) for e in entries] for t in ("mid", "end")]
    by_event = {t: {event: sum(e[t][event] for e in entries) for event in q.EVENTS}
                for t in ("mid", "end", "units")}
    # Each row represents one training seed. Never weight by the number of training A cases.
    contributions = {event: float(mean(Fraction(s["contrasts"][key]["units"][event], 8*s["n"])
                                       for s in seeds.values())) for event in q.EVENTS}
    return dict(mean=mean(auc), median=median(auc), sd=stdev(auc), auc=signs(auc),
                mid=signs(mid), end=signs(end), both_positive=sum(a > 0 and b > 0 for a, b in zip(mid, end)),
                totals=by_event, contributions=contributions)


def diagnose(rows, registered, group):
    seeds = {}
    for seed in SEEDS:
        label = group if group == "unseen" else f"seen-{seed}"
        base = rows[job_key(seed, label, "hard", 100000)]
        n = len(base)
        support = {e: sum(row["outcome"] == e for row in base) for e in q.EVENTS}
        arms = {a: [anchored(base, rows[job_key(seed, label, a, t)]) for t in TIMES] for a in ARMS}
        contrasts = {key: paired(arms, key, n) for key in replication.CONTRASTS}
        original = registered[group]["seeds"][str(seed)]["contrasts"]
        require(all(c["delta"] == original[k]["delta"] for k, c in contrasts.items()),
                "Components do not reproduce registered AUC")
        seeds[str(seed)] = dict(n=n, support=support, arrivals=arms, contrasts=contrasts)
    totals = {e: sum(s["support"][e] for s in seeds.values()) for e in q.EVENTS}
    by_arm = {a: [{e: sum(s["arrivals"][a][i][e] for s in seeds.values()) for e in q.EVENTS}
                  for i in range(len(TIMES))] for a in ARMS}
    return dict(seeds=seeds, support=totals, arrivals=by_arm,
                contrasts={k: aggregate(seeds, k) for k in replication.CONTRASTS})


def sensitivity(unseen):
    """Descriptive checks on the two contributions, never new pass/fail criteria."""
    n = EVALUATION["count"]
    seeds = unseen["seeds"]
    require(list(seeds) == list(map(str, SEEDS)) and all(s["n"] == n for s in seeds.values()),
            "Expected the complete fixed panel")
    draws = replication.draws()
    result = {}
    for key in replication.CONTRASTS:
        result[key] = {}
        for component in ("retained", "rescued"):
            values = [s["contrasts"][key][component] for s in seeds.values()]
            loo = {str(s): (sum(values)-v)/(8*n*(len(SEEDS)-1)) for s, v in zip(SEEDS, values)}
            result[key][component] = dict(interval=replication.interval(values, 8*n, draws),
                                          signs=signs(values), leave_one_out=loo)
    return result


def conclusions(registered, unseen):
    decisions = registered["decisions"]
    for key, d in decisions.items():
        a = unseen["contrasts"][key]
        require(abs(a["mean"]-d["auc"]["mean"]) < 1e-12 and
                a["auc"] == {k: d[k] for k in ("wins", "ties", "losses")}, "Registered contrast changed")
    primary = decisions["fresh-hard"]["passed"]
    mechanism = decisions["fresh-replay"]["passed"]
    return dict(primary_passed=primary, switch_passed=mechanism,
                retain_hard=not primary, training_started=False)


def configuration(ranking, registration, queue, evaluation, analysis):
    return dict(seed=EVALUATION["bootstrap_seed"], device="cpu", training=list(SEEDS),
                diagnostic=EVALUATION["seed"], times=list(TIMES), anchor=100000,
                prefix_sizes=list(stage4h5d_cost.SIZES), matching_seed=MATCH_SEED,
                inputs={p.name: digest(p / f) for p, f in (
                    (ranking, "run.json"), (registration, "run.json"), (queue, "queue.json"),
                    (evaluation, "run.json"), (analysis, "run.json"))},
                registered_summary=digest(analysis / "summary.json"))


def compute(ranking, registration, queue, evaluation, analysis, cfg):
    rows = replication.run(ranking, registration, queue, evaluation, output=analysis)
    registered = read(analysis / "summary.json")
    unseen = diagnose(rows, registered, "unseen")
    result = dict(decision=conclusions(registered, unseen), unseen=unseen, sensitivity=sensitivity(unseen),
                  seen=diagnose(rows, registered, "seen"), resources=stage4h5d_cost.study(queue))
    require(cfg == configuration(ranking, registration, queue, evaluation, analysis),
            "Source changed during offline analysis")
    return result


def run(ranking, registration, queue, evaluation, analysis, output=None):
    inputs = ranking, registration, queue, evaluation, analysis
    cfg = configuration(*inputs)
    cases = read(evaluation / "scenarios.json")
    files = read(evaluation / "run.json")["config"]["scenario_file_hashes"]
    if output:
        meta = read(output / "run.json")
        require(meta["purpose"] == PURPOSE and meta["status"] == "completed" and not meta["git"]["dirty"]
                and meta["git"]["upstream_sha"] == REVISION and meta["config"]["resolved"] == cfg
                and meta["config"]["scenario_file_hashes"] == files and meta["command"]["simulation_argv"] == []
                and read(output / "scenarios.json") == cases
                and meta["config"]["split_manifest_sha256"] == digest(output / "scenarios.json")
                and meta["config"]["summary_sha256"] == digest(output / "summary.json"),
                "Changed decision inputs or output")
        require(compute(*inputs, cfg) == read(output / "summary.json"), "Decision evidence mismatch")
        print("Verified 4H.5D paired components, costs and offline matching.")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Post-hoc diagnostics on the fixed development panel. Keep registered decisions unchanged.",
            "Prefix checks use training resets only. No retraining, simulation or policy selection."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(SEEDS), diagnostic=cfg["diagnostic"],
                             bootstrap=cfg["seed"], matching=MATCH_SEED)
        write_json(directory / "run.json", meta)
        require(meta["config"]["scenario_file_hashes"] == files, "Changed simulation files")
        result = compute(*inputs, cfg)
        write_json(directory / "summary.json", result)
        meta["config"]["summary_sha256"] = digest(directory / "summary.json")
        print(result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ranking", "registration", "queue", "evaluation", "analysis"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.ranking, args.registration, args.queue, args.evaluation, args.analysis, args.verify)
