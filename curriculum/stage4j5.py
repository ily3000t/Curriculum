"""Summarize the four existing methods. No new controller or training schedule."""

import csv
import hashlib
import json
from pathlib import Path

from .j_panel import ARMS, DEV, OUT, auc_delta, count, require, run, subset, table
from .stage4j3 import failures, pattern
from .stage4j4 import FEATURES, labels, source
from .stage4j4_speed import speed_labels

TEMPLATE = Path(__file__).with_name("stage4j5.html")
SOURCES = (FEATURES, "stage-4i5.csv", "stage-4j4-selection.csv", "stage-4j4-speed-selection.csv")


def records(name):
    with (OUT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def overlap(rows, bins):
    summary = []
    for k in bins[0]:
        for level in sorted({b[k] for b in bins}):
            group = [r for r, b in zip(rows, bins) if b[k] == level]
            for t in ("15", "20"):
                codes = [pattern(r, t) for r in group]
                summary.append(dict(feature=k, level=level, step=int(t)*10000, n=len(group),
                                    fresh_only=codes.count("--F-"), natural_only=codes.count("---N"),
                                    both_arrive=sum(code.endswith("FN") for code in codes),
                                    **failures(group, t)))
    return summary


def compare(rows, ref):
    data = []
    for arm in ARMS:
        runs = [r for r in ref if r["arm"] == arm]
        DEV.check_seeds(int(r["seed"]) for r in runs)
        costs = sum(int(r["sim_200000"]) for r in runs)
        auc = sum(float(r["auc_percent"]) for r in runs)/len(runs)
        deltas = [auc_delta(subset(rows, seed), arm) for seed in DEV.seeds]
        require(abs(auc_delta(rows, arm) - sum(deltas)/8) < 1e-9, "Bad panel weights")
        data.append(dict(arm=arm, auc=auc, delta=auc_delta(rows, arm), wins=sum(d > 0 for d in deltas),
                         mid=count(rows, arm+"15"), end=count(rows, arm+"20"),
                         collisions=count(rows, arm+"20", "C"), stops=count(rows, arm+"20", "E"),
                         cost=costs, cap_end=sum(int(r["cap_arrivals"]) for r in runs)))
    return data


def compute(rows, _):
    features = source(None, None)
    bins, _ = labels(rows, features)
    speed, _ = speed_labels(rows, features)
    bins = [b | v for b, v in zip(bins, speed)]
    cross = overlap(rows, bins)
    arms = compare(rows, records("stage-4i5.csv"))
    checks = records(SOURCES[2])+records(SOURCES[3])
    require(len(checks) == len(bins[0]) == len({c["feature"] for c in checks}) and
            {c["feature"] for c in checks} == bins[0].keys(), "Missing selection experiment")
    payload = dict(arms=arms, features=features, checks=checks,
                   rows=[[r["seed"], r["case"], "".join(list(r.values())[3:]), b["history"], r["base"]]
                         for r, b in zip(rows, bins)],
                   fixed=[{k: v for k, v in b.items() if k not in ("baseline", "history", "risk_history")}
                          for b in bins[:DEV.cases]])
    encoded = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf8")
    require(template.count("@DATA@") == 1, "Invalid report template")
    page = template.replace("@DATA@", encoded)
    return dict(arms=arms, overlap=cross, checks=checks), {
        "stage-4j5.csv": table(arms), "stage-4j5-overlap.csv": table(cross), "stage-4j5.html": page}


def fingerprint(path):
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


if __name__ == "__main__":
    run(5, compute, settings=dict(files={n: fingerprint(OUT/n) for n in SOURCES},
                                  template=fingerprint(TEMPLATE)))
