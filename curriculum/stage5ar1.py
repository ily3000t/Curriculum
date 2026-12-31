"""5A-R.1. Recompute performance over common grids without interpolating missing checkpoints."""

import argparse
import csv
from pathlib import Path

import numpy as np


from curriculum.records import ROOT, experiment, digest, write_json
from curriculum.audit import read, require
from curriculum.provenance import audit
from curriculum.development import DEVELOPMENT as dev
from curriculum.stage5a7 import RESULTS, ANALYSIS_SHA, panel
from curriculum.stage4h4d import checked_rows
from curriculum.quota_diagnostics import EVENTS

runs = ROOT / "runs"
ref = panel.HISTORY
order = (392, 329, 361, 304, 309, 440, 426, 363)
keys = ("natural_cycle", "replay_cycle", "fresh_cycle", "cycle", "window", "continuous")
require(set(order) == set(dev.seeds) and len(order) == 8, "seeds")
blocks = np.random.default_rng(46001).integers(8, size=(10000, 8))


def checked(d, sha):
    require(digest(d / "run.json") == sha and audit(d) > 0, "run " + d.name)
    return read(d / "run.json")


def table(dr, stem):
    path = dr / (stem + ".csv")
    require(digest(path) == read(dr / "run.json")["files"][stem], "table " + stem)
    published = ROOT / "summaries" / ("stage-" + ("4k7" if dr == ref else "5a6") + "-" + stem + ".csv")
    require(path.read_text(encoding="utf8") == published.read_text(encoding="utf8"), "published")
    return list(csv.DictReader(path.open(encoding="utf8")))


def trajectories():
    setup = checked(RESULTS, ANALYSIS_SHA)["config"]["resolved"]["evaluations"]
    checked(ref, panel.HISTORY_SHA)
    folders = panel.historical_inputs()[3:] + [runs / k for k in setup]
    cp = {(int(x["seed"]), x["arm"], x["event"]): x for d in (RESULTS, ref) for x in table(d, "checkpoints")}
    data = {}
    for dr in folders:
        m = checked(dr, setup[dr.name]) if dr.name in setup else read(dr / "run.json")
        require(read(dr / "scenarios.json") == read(RESULTS / "scenarios.json"), "panel")
        for name, rows in checked_rows(dr, m).items():
            job = m["config"]["resolved"]["jobs"][name]
            k = (job["seed"], job["arm"], job["event"])
            rec = cp[k]
            outcomes = "".join("ACET"[EVENTS.index(x["outcome"])] for x in rows)
            require(
                len(rows) == 100
                and int(rec["step"]) == job["step"]
                and [outcomes.count(x) for x in "ACET"]
                == [int(rec[x]) for x in ("arrived", "collision", "emergency", "timeout")],
                "unverified eval",
            )
            require(k not in data, "duplicate")
            data[k] = outcomes
    require(set(cp) == set(data), "missing")
    return cp, data


def area(pts):
    times = sorted(pts)
    return sum((r - l) * (pts[l] + pts[r]) for l, r in zip(times, times[1:])) / 400000


def drivers():
    cp, data = trajectories()
    metrics = {(int(x["seed"]), x["arm"]): x for x in table(RESULTS, "metrics")}
    scores = {}
    transitions = []
    for s in dev.seeds:
        shared = {}
        for arm in keys:
            r = metrics[s, arm]
            g = {i * 1000: int(r["a" + str(i)]) for i in (0, 50, 100, 150, 200)}
            require(area(g) == float(r["auc"]), "AUC5")
            scores[s, arm] = v = dict(seed=s, arm=arm, auc5=area(g))
            for event, t in (("pivot", 150000), ("late", 175000), ("final", 200000)):
                key = (s, arm, event)
                n = data[key].count("A")
                require(int(cp[key]["step"]) == t and g.get(t, n) == n, "shared metric")
                g[t] = n
            v.update(
                auc6=area(g),
                auc7="",
                a150=g[150000],
                a175=g[175000],
                a200=g[200000],
                collision=int(r["collision"]),
                emergency=int(r["emergency"]),
            )
            if arm != "natural_cycle":
                k = (s, arm, "first")
                t = int(cp[k]["step"])
                g[t] = data[k].count("A")
                v["auc7"] = area(g)
                signature = (t, data[k], tuple(g[t0] for t0 in [0, 50000, 100000]))
                require(shared.setdefault(s, signature) == signature, "fork grid")
        for event in ("pivot", "late"):
            F, C = "fresh_cycle", "cycle"
            for both in ("AA", "AF", "FA", "FF"):
                pos = [
                    i
                    for i, (a, b) in enumerate(zip(data[s, F, event], data[s, C, event]))
                    if ("A" if a == "A" else "F") + ("A" if b == "A" else "F") == both
                ]
                v = dict(seed=s, at=event, group=both, n=len(pos))
                for arm in (F, C):
                    final = [data[s, arm, "final"][i] for i in pos]
                    v.update({arm + "_" + x: final.count(x) for x in "ACET"})
                transitions.append(v)
    comparisons = []
    for left, right in (
        ("cycle", "fresh_cycle"),
        ("continuous", "cycle"),
        ("window", "cycle"),
        ("fresh_cycle", "replay_cycle"),
    ):
        for field in ("auc5", "auc6", "auc7", "a150", "a175", "a200", "collision", "emergency"):
            delta = np.array([scores[s, left][field] - scores[s, right][field] for s in order])
            lo, hi = np.quantile(delta[blocks].mean(axis=1), [0.025, 0.975])
            omit = (delta.sum() - delta) / 7
            comparisons.append(
                dict(
                    left=left,
                    right=right,
                    field=field,
                    difference=delta.mean(),
                    lo=lo,
                    hi=hi,
                    win=int((delta > 0).sum()),
                    tie=int((delta == 0).sum()),
                    loss=int((delta < 0).sum()),
                    omit_min=omit.min(),
                    omit_max=omit.max(),
                    **{str(s): x for s, x in zip(order, delta)}
                )
            )
    late = []
    for v in transitions:
        if v["at"] == "late" and v["group"] not in [x["group"] for x in late]:
            late.append(
                dict(
                    group=v["group"],
                    **{
                        j: sum(
                            row[j]
                            for row in transitions
                            if row["group"] == v["group"] and row["at"] == "late"
                        )
                        for j in list(v)[3:]
                    }
                )
            )
    return dict(scores=list(scores.values()), differences=comparisons, retention=transitions, late=late)


def offline_report(name, config, compute, verify, *, cases=None):
    """Validate all artifacts against computations, including when used as downstream gates."""
    from .stage5a1 import csv_text

    if cases is None:
        cases = read(RESULTS / "scenarios.json")

    def results():
        outputs, report = compute()
        require(report["training_controls"] == 0 and report["simulation_steps"] == 0, "not offline")
        return {k + ".csv": csv_text(v) for k, v in outputs.items()}, report

    if verify:
        m = read(verify / "run.json")
        require(
            audit(verify) == len(cases)
            and m["purpose"] == name
            and m["config"]["resolved"] == config
            and read(verify / "scenarios.json") == cases,
            "audit protocol mismatch",
        )
        texts, summary = results()
        require(
            summary == read(verify / "summary.json")
            and m["files"] == {n: digest(verify / n) for n in texts}
            and all((verify / n).read_text(encoding="utf8") == v for n, v in texts.items()),
            "audit mismatch",
        )
        print("Verified", name, verify.name)
        return summary
    with experiment(
        name,
        config,
        cases,
        deviations=["Offline development audit. No new policy or independent replication."],
    ) as (d, m):
        m["seeds"].update(training=list(dev.seeds), bootstrap=46001, diagnostic=473, matching=48401)
        m["command"]["simulation_argv"] = []
        texts, summary = results()
        for n, v in texts.items():
            (d / n).write_text(v, encoding="utf8", newline="")
        m["files"] = {n: digest(d / n) for n in texts}
        write_json(d / "summary.json", summary)
    require(audit(d) == len(cases), "manifest")
    print("Manifest", digest(d / "run.json"))
    return summary


def compute():
    out = drivers()
    require(
        len(out["scores"]) == 48
        and len(out["differences"]) == 32
        and all(
            sum(r["n"] for r in out["retention"] if r["seed"] == s and r["at"] == event) == 100
            for s in dev.seeds
            for event in ("pivot", "late")
        ),
        "incomplete comparison",
    )
    return out, dict(
        training_controls=0,
        simulation_steps=0,
        late=out["late"],
        seeds=list(dev.seeds),
        delta={r["field"]: r["difference"] for r in out["differences"] if r["left"] == "cycle"},
    )


def verify_run(path=None):
    cfg = dict(
        seed=46001,
        device="cpu",
        sources=[ANALYSIS_SHA, panel.HISTORY_SHA],
        order=list(order),
        bootstrap=10000,
        formal=list(dev.grid),
        diagnostic=[175000, "first"],
        panel=473,
    )
    return offline_report("stage5ar1-evaluation", cfg, compute, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    print(verify_run(parser.parse_args().verify)["delta"])
