"""Post-hoc check of Cycle's low collision count, pairing the actual 200k outcomes."""

import argparse
from pathlib import Path

from . import stage5a6 as panel, stage5a6_analysis as analysis
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest, experiment, write_json
from .stage5a1 import csv_text
from .stage5a2 import RUNS

PURPOSE = "stage5a6-failures"
ANALYSIS_SHA = "5e56560b2ebd02d80a9d2c659f9c73a5c4e14a40ff4f66d51b6de9ebdaa1e581"
SOURCES = ("hard", "fresh_cycle")


def compute(refs):
    current = panel.verify(refs)
    history = analysis.historical()
    rows = []
    for seed in DEV.seeds:
        for arm in SOURCES:
            key = panel.shared.job_key(seed, "unseen", arm, DEV.grid[-1])
            transition = analysis.cells(history[key], current[seed, "cycle", "final"])
            rows.append(dict(seed=seed, source=arm, destination="cycle", **transition))
    totals = {a: {i+j: sum(r[i+j] for r in rows if r["source"] == a)
                  for i in analysis.CODES for j in analysis.CODES} for a in SOURCES}
    require(all(sum(matrix.values()) == DEV.cases*len(DEV.seeds) for matrix in totals.values()),
            "Incomplete failure comparison")
    return dict(transitions=totals, training_controls=0), csv_text(rows)


def run(source, verify):
    require(digest(source/"run.json") == ANALYSIS_SHA and audit(source) == DEV.cases, "Changed 5A.6 analysis")
    refs = read(source/"run.json")["config"]["resolved"]["evaluations"]
    folders = [RUNS/k for k in refs]
    require(all(digest(f/"run.json") == refs[f.name] for f in folders), "Changed assessment")
    cfg = dict(seed=DEV.panel, device="cpu", inputs=refs, analysis=ANALYSIS_SHA, source=list(SOURCES),
               destination="cycle", step=DEV.grid[-1], training_controls=0, post_hoc=True)
    cases = panel.k1.previous.panel.panel()
    if verify:
        m = read(verify/"run.json")
        result, table = compute(folders)
        require(audit(verify) == DEV.cases and m["purpose"] == PURPOSE and m["config"]["resolved"] == cfg
                and read(verify/"scenarios.json") == cases and read(verify/"summary.json") == result
                and digest(verify/"failures.csv") == m["table_sha256"]
                and (verify/"failures.csv").read_text(encoding="utf8") == table, "Failed reproduction")
    else:
        with experiment(PURPOSE, cfg, cases, deviations=[
            "Exploratory after the ranking. No change to the registered primary contrast."
        ]) as (d, m):
            m["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel)
            m["command"]["simulation_argv"] = []
            write_json(d/"run.json", m)
            result, table = compute(folders)
            (d/"failures.csv").write_text(table, encoding="utf8", newline="")
            m["table_sha256"] = digest(d/"failures.csv")
            write_json(d/"summary.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    run(args.source, args.verify)
