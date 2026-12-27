"""Compare Natural and all historical baselines on matched seed, traffic and checkpoint."""

import argparse
from pathlib import Path
from statistics import mean

from . import quota_diagnostics as events, stage4h4d_analysis as curves
from . import stage4h5c_analysis as stats, stage4h6d as transfer
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, write_json
from .stage4h4d import job_key

PURPOSE = "stage4h6d-analysis"
ARMS = (*transfer.BASELINES, "natural")


def analyze(rows):
    indices = stats.draws()
    paired, decisions, summary = {}, {}, {}
    DEV.check_seeds(stats.SEEDS)
    for seed in stats.SEEDS:  # retain the exact original bootstrap draw order
        batches = {arm: [rows[job_key(seed, "unseen", arm, t)] for t in DEV.grid] for arm in ARMS}
        curves_by_arm = {arm: curves.curve(batch) for arm, batch in batches.items()}
        require(all(x["n"] == DEV.cases for x in curves_by_arm.values()), "Incomplete development panel")
        contrasts = {}
        for arm in transfer.BASELINES:
            base, new = curves_by_arm[arm], curves_by_arm["natural"]
            auc, _ = curves.contrast(base, new)
            delta = {k: [v-u for u, v in zip(base["counts"][k], new["counts"][k])] for k in events.EVENTS}
            require(all(v[:3] == [0, 0, 0] for v in delta.values()), "Different shared prefix")
            contrasts[arm] = dict(auc=float(auc), delta=delta, **{
                label: events.matrix(batches[arm][i], batches["natural"][i])
                for label, i in (("middle", 3), ("terminal", 4))})
        paired[str(seed)] = dict(arms=curves_by_arm, contrasts=contrasts)
    for arm in ARMS:
        series = [x["arms"][arm] for x in paired.values()]
        summary[arm] = dict(auc=mean(x["auc"] for x in series),
                            counts={k: [sum(x["counts"][k][i] for x in series) for i in range(len(DEV.grid))]
                                    for k in events.EVENTS})
    for arm in transfer.BASELINES:
        values = [item["contrasts"][arm] for item in paired.values()]
        middle = [x["delta"][events.A][3] for x in values]
        final = [x["delta"][events.A][4] for x in values]
        collision = [x["delta"]["Collision"][4] for x in values]
        d = stats.decision(middle, final, collision, indices)
        d["transitions"] = {time: stats.pool_transitions([x[time] for x in values])
                            for time in ("middle", "terminal")}
        require(abs(summary["natural"]["auc"]-summary[arm]["auc"]-d["auc"]["mean"]) < 1e-12,
                "Whole curve and paired differences disagree")
        decisions["natural-"+arm] = d
    return dict(summary=summary, decisions=decisions, paired=paired, events=list(events.EVENTS))


def run(inputs, directory, verify=None):
    old, new = transfer.verify(inputs, directory)
    source = read(directory / "run.json")
    rules = source["config"]["resolved"]["evaluation"]
    cfg = dict(seed=rules["bootstrap_seed"], device="cpu", training=list(stats.SEEDS), grid=list(DEV.grid),
               evaluation=rules, trial=directory.name, trial_sha256=digest(directory / "run.json"),
               history=inputs[3].name, history_sha256=digest(inputs[3] / "run.json"))
    cases = transfer.historical.panel()
    if verify:
        meta = read(verify / "run.json")
        require(audit(verify) == DEV.cases and meta["purpose"] == PURPOSE and
                meta["config"]["resolved"] == cfg and meta["command"]["simulation_argv"] == [] and
                read(verify / "scenarios.json") == cases and read(verify / "summary.json") == analyze(old | new),
                "Changed paired analysis")
        print("Verified 8 paired seeds, 100 common scenarios, 4 arms, 5 checkpoints and 10000 draws.")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Development comparison on the previously inspected 473 panel. No independent test.",
            "Only 150k and 200k Natural evaluations are new. Resample paired training seeds only."
    ]) as (out, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(stats.SEEDS), diagnostic=DEV.panel, bootstrap=cfg["seed"])
        write_json(out / "run.json", meta)
        result = analyze(old | new)
        write_json(out / "summary.json", result)
        for key, item in result["decisions"].items():
            print(key, item["auc"], item["gates"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in transfer.SOURCES:
        parser.add_argument(name, type=Path)
    parser.add_argument("transfer", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(tuple(getattr(args, name) for name in transfer.SOURCES), args.transfer, args.verify)
