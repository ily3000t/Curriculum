"""5B.1. Verify training-pool probes and reproduce the state and scheduling checks."""

import argparse
import csv
import json
from pathlib import Path

from . import learning_state as study
from .development import DEVELOPMENT as DEV
from .provenance import audit, require
from .records import ROOT, digest, experiment, write_json

PURPOSE = "stage5b1-analysis"
EVENTS = dict(zip(("Arrived", "Collision", "Emergency Stopping", "Max Steps"), study.CODES))
OUT = ROOT/"summaries"


def collect(directory):
    from . import stage5b1 as probe

    data, results = probe.verify(directory)
    panel, costs = [], []
    for seed in DEV.seeds:
        for event in ("first", "pivot", "final"):
            batch = results[seed, event]
            controls = sum(r["steps"] for r in batch)
            sim = sum(r["sim_steps"] for r in batch)
            costs.append(dict(seed=seed, event=event, episodes=len(batch), controls=controls,
                              resets=sim-controls, sim=sim))
        for i, item in enumerate(data[seed]):
            codes = {}
            for event in ("first", "pivot", "final"):
                episode = results[seed, event][i]
                require(episode["pair"] == item["pair"] and episode["seed"] == seed, "Wrong case")
                codes[event] = EVENTS[episode["outcome"]]
            panel.append(dict(**item, **codes, state=study.state(codes["first"], codes["pivot"])))
    return panel, costs


def compute(panel, costs):
    DEV.check_seeds([c["seed"] for c in costs if c["event"] == "first"])
    require(len(panel) == 1170 and [(c["seed"], c["event"]) for c in costs] ==
            [(s, e) for s in DEV.seeds for e in ("first", "pivot", "final")], "Incomplete panel")
    for c in costs:
        require(c["episodes"] == sum(x["seed"] == c["seed"] for x in panel)
                and c["episodes"]*101 == c["resets"] and c["resets"]+c["controls"] == c["sim"],
                "Invalid cost")
    seeds, strata = study.describe(panel)
    result = study.summary(panel, seeds, strata)
    result["training_controls"] = 0
    for key, events in (("probe_cost", ("first", "pivot")), ("check_cost", ("final",))):
        result[key] = {k: sum(c[k] for c in costs if c["event"] in events)
                       for k in ("episodes", "controls", "resets", "sim")}
    return result, dict(panel=panel, costs=costs, seeds=seeds, strata=strata)


def public():
    def load(name):
        with (OUT/f"stage-5b1-{name}.csv").open(encoding="utf8") as f:
            return [{k: v if k in ("event", "band", "state", "first", "pivot", "final") else
                     float(v) if k in (*study.FEATURES, "risk") else int(v) for k, v in row.items()}
                    for row in csv.DictReader(f)]

    summary, tables = compute(load("panel"), load("costs"))
    for key in ("seeds", "strata"):
        with (OUT/f"stage-5b1-{key}.csv").open(encoding="utf8") as f:
            ref = list(csv.DictReader(f))
        require(len(ref) == len(tables[key]), "Missing rows")
        for recorded, row in zip(ref, tables[key], strict=True):
            require(recorded.keys() == row.keys() and all(
                abs(float(recorded[k])-v) < 1e-10 if isinstance(v, float)
                else recorded[k] == ("" if v is None else str(v)) for k, v in row.items()),
                "Changed public "+key)
    return summary


PROBES_SHA = "ab1a2623e5e131e97ccc5de5610eece292b57c6b3a1da6caaec29d49423b289d"


def run(directory, verify):
    from . import stage5b1 as probe
    from .audit import read
    from .stage5a1 import csv_text

    require(digest(directory/"run.json") == PROBES_SHA, "Changed source manifest")
    cfg = dict(seed=46001, device="cpu", source=PROBES_SHA, protocol=digest(probe.PLAN),
               events=["first", "pivot", "final"], train_seeds=list(DEV.seeds), draws=10000,
               order=list(study.ORDER), risk_bands=list(study.BANDS), l2=1, updates=0)
    cases = read(directory/"scenarios.json")
    if verify:
        m = read(verify/"run.json")
        require(audit(verify) == 1170 and m["purpose"] == PURPOSE and m["config"]["resolved"] == cfg
                and read(verify/"scenarios.json") == cases, "Changed study")
        result, tables = compute(*collect(directory))
        require(result == read(verify/"summary.json") and all(
            m["files"][k] == digest(verify/(k+".csv")) and
            (verify/(k+".csv")).read_text(encoding="utf8") == csv_text(t) for k, t in tables.items()),
            "Changed analysis")
        print("Verified all training cases, summary statistics and assignment estimates.")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Training A outcomes under existing Fresh-Cycle, not an adaptive trial or independent validation.",
            "Only first and pivot define state. Final is an outcome. Suffix lengths inform capacity only."
    ]) as (out, m):
        m["command"]["simulation_argv"] = []
        m["seeds"].update(training=list(DEV.seeds), bootstrap=cfg["seed"], matching=48401)
        write_json(out/"run.json", m)
        summary, tables = compute(*collect(directory))
        m["files"] = {}
        for name, rows in tables.items():
            file = out/(name+".csv")
            file.write_text(csv_text(rows), encoding="utf8", newline="")
            m["files"][name] = digest(file)
        write_json(out/"summary.json", summary)
        print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probes", type=Path)
    mode.add_argument("--tables", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.tables:
        if args.verify:
            parser.error("--verify requires --probes")
        print(json.dumps(public(), indent=2))
    else:
        run(args.probes, args.verify)
