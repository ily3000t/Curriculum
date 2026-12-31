"""5B.1B. Count historical losses covered by rankings. No driving or policy updates."""

import argparse
import csv
import io
import json
import math
from pathlib import Path

from . import priority_ranking as ranking, stage5b1_analysis as prior
from .development import DEVELOPMENT as DEV
from .provenance import audit, require
from .records import ROOT, digest, experiment, write_json

OUT = ROOT/"summaries"
PLAN = ROOT/"docs/stage-5b1b.md"
SOURCE = ROOT/"runs"/"20261231T033220.357161Z-stage5b1-analysis"
SOURCE_SHA = "b87f1cd41b60c2e225ba58a4b9fee4b1a39084a97e999f5a2384bfc8f02dffbe"
PROBES = ROOT/"runs"/"20261231T032719.145495Z-stage5b1-training-probes"
PURPOSE = "stage5b1b-ranking"
HISTORY = ("panel", "strata", "seeds", "costs")
WORDS = ("band", "event", "state", "first", "pivot", "final")
FLOATS = ("risk", *ranking.state.FEATURES, "random_expected", "speed", "absolute_jerk")


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def table(name, stage="5b1"):
    with (OUT/f"stage-{stage}-{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def numeric(rows):
    return [{k: v if k in WORDS else float(v) if k in FLOATS else int(v)
             for k, v in r.items()} for r in rows]


def source():
    require(digest(SOURCE/"run.json") == SOURCE_SHA and audit(SOURCE) == 1170
            and digest(PROBES/"run.json") == prior.PROBES_SHA and audit(PROBES) == 1170,
            "Wrong source experiment")
    original = read(SOURCE/"run.json")
    require(original["config"]["resolved"]["source"] == prior.PROBES_SHA
            and read(SOURCE/"scenarios.json") == read(PROBES/"scenarios.json"), "Different A cohorts")
    for name in HISTORY:
        file = SOURCE/(name+".csv")
        require(digest(file) == original["files"][name] and file.read_text(encoding="utf8") ==
                (OUT/f"stage-5b1-{name}.csv").read_text(encoding="utf8"), "Changed historical "+name)
    return read(PROBES/"run.json")["config"]


def pivot_signals(config):
    """Only ingest driving metrics from the pivot for the 150k-step successes."""
    cfg = config["resolved"]
    expected = {(int(r["seed"]), int(r["pair"])): r["pivot"] for r in table("panel")}
    rows = []
    for seed in DEV.seeds:
        (key, job), = [(k, j) for k, j in cfg["jobs"].items() if j["seed"] == seed and j["event"] == "pivot"]
        path = PROBES/key/f"episodes-{seed}.jsonl"
        require(job["step"] == DEV.grid[-2] and job["arm"] == "fresh_cycle" and
                digest(path) == config["ledgers"][key], "Not the original pivot ledger")
        cases = cfg["groups"][job["group"]]
        for case, line in zip(cases, path.read_text(encoding="utf8").splitlines(), strict=True):
            r = json.loads(line)
            pair = case["pair"]
            require(all(r[k] == v for k, v in case.items()) and case["seed"] == seed and
                    case["split"] == "train" and r["initial_observation"] == cfg["initial"][str(case["sumo"])]
                    and expected.pop((seed, pair)) == prior.EVENTS[r["outcome"]], "Changed candidate or outcome")
            if r["outcome"] == "Arrived":
                rows.append(dict(seed=seed, pair=pair, steps=r["steps"],
                                 speed=r["speed"], absolute_jerk=r["absolute_jerk"]))
    require(not expected and len(rows) == 871, "Incomplete pivot records")
    return rows


def compute(signals):
    original = prior.public()
    summary, tables = ranking.analyze(numeric(table("panel")), signals,
                                      numeric(table("strata")), numeric(table("costs")))
    require(math.isclose(original["brier_gain"]["mean"], summary["history_gain"]["mean"], abs_tol=1e-10), "Brier reference changed")
    for r, past in zip(tables["brier"], table("seeds"), strict=True):
        require(r["seed"] == int(past["seed"]) and all(
            math.isclose(r[k], float(past["brier_"+k]), abs_tol=1e-10)
            for k in ("base", "history")), "Prediction mismatch")
    index = {(r["scope"], r["method"]): r for r in tables["methods"]}
    for (scope, method), row in index.items():
        n, k = {"main": (871, 273), "blind": (1170, 378), "unused": (598, None)}[scope]
        require(row["n"] == n and (k is None or row["slots"] == k) and
                row["losses"] == (104 if scope == "unused" else 158), "Cohort changed")
    require(index["main", "P0"]["hits"] == index["blind", "P0"]["hits"] == 54
            and index["main", "P3"]["hits"] == 64 and index["main", "P3"]["entered"] == 81,
            "Published P0/P3 comparison changed")
    return summary, tables

def public():
    summary, tables = compute(numeric(table("signals", "5b1b")))
    for name, rows in tables.items():
        if name == "signals":
            continue
        saved = table(name, "5b1b")
        require(len(saved) == len(rows), "Incomplete "+name)
        for r, ref in zip(rows, saved, strict=True):
            require(r.keys() == ref.keys() and all(
                math.isclose(float(ref[k]), v, rel_tol=1e-10, abs_tol=1e-10) if isinstance(v, float)
                else ref[k] == ("" if v is None else str(v)) for k, v in r.items()), "Changed "+name)
    return summary, tables


def run(verify):
    source_cfg = source()
    cases = read(SOURCE/"scenarios.json")
    cfg = dict(seed=46001, device="cpu", protocol=digest(PLAN), source=SOURCE_SHA, probes=prior.PROBES_SHA,
               seeds=list(DEV.seeds), bootstrap_order=list(ranking.state.ORDER), draws=10000,
               rules=list(ranking.RULES), scopes=list(ranking.SCOPE), weights=[.5, .25, .25],
               random_control="exact", steps=0, updates=0)
    if verify:
        m = read(verify/"run.json")
        require(audit(verify) == len(cases) and m["purpose"] == PURPOSE and m["config"]["resolved"] == cfg
                and read(verify/"scenarios.json") == cases, "Wrong design")
        result, tables = compute(pivot_signals(source_cfg))
        require(result == read(verify/"summary.json") and all(
            digest(verify/(k+".csv")) == m["files"][k] and
            (verify/(k+".csv")).read_text(encoding="utf8") == csv_text(t)
            for k, t in tables.items()), "Different ranking evidence")
        print("Verified the original cohort, signals and six result tables")
        return result, tables
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Exploratory. Historical P0 and P3 counts were known before ranking.",
            "Held slot counts from Fresh-Cycle. No new training, simulation or counterfactual outcomes."
    ]) as (folder, m):
        m["seeds"].update(training=list(DEV.seeds), bootstrap=46001, matching=48401)
        m["command"]["simulation_argv"] = []
        write_json(folder/"run.json", m)
        result, tables = compute(pivot_signals(source_cfg))
        m["files"] = {}
        for name, rows in tables.items():
            path = folder/(name+".csv")
            path.write_text(csv_text(rows), encoding="utf8", newline="")
            m["files"][name] = digest(path)
        write_json(folder/"summary.json", result)
    return result, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--tables", action="store_true")
    args = parser.parse_args()
    report, details = public() if args.tables else run(args.verify)
    print(json.dumps(report))
    print(csv_text(details["methods"]))
