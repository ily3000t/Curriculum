"""Create a standalone reader and independently recompute the decision from compact tables."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from .provenance import require
from .development import DEVELOPMENT as DEV
from .records import ROOT

ORDER = (392, 329, 361, 304, 309, 440, 426, 363)
METHODS = ("hard", "replay", "fresh", "natural", "sfl", "staged", "uniform",
           "replay_cycle", "fresh_cycle", "natural_cycle")
RULES = dict(primary=["natural_cycle-natural", "replay_cycle-replay", "fresh_cycle-fresh"],
             min_mean_delta=.01, positive_seeds_required=5, max_mean_terminal_collision_increase=.01,
             ci95_lower_strict_min=0., bootstrap_seed=46001, draws=10000)
TEMPLATE = Path(__file__).with_name("cycle_report.html")
OUT = ROOT/"summaries"
NAMES = ("metrics", "checkpoints", "replay", "transitions", "contrasts")


def gate(rows, rules):
    data = {}
    for r in rows:
        s, a = int(r["seed"]), r["arm"]
        require(s in DEV.seeds and a in METHODS and (s, a) not in data, "Wrong trial scope")
        counts = [int(r["a"+str(t//1000)]) for t in DEV.grid]
        units = sum(w*c for w, c in zip((1, 2, 2, 2, 1), counts))
        require(units == 8*float(r["auc"]) and
                sum(int(r[k]) for k in ("a200", "collision", "emergency", "timeout")) == DEV.cases and
                int(r["kept"])+int(r["recovered"]) == counts[-1], "Inconsistent outcomes")
        data[s, a] = (units, int(r["collision"]))
    require(len(data) == len(DEV.seeds)*len(METHODS), "Incomplete ranking")
    winners = []
    for key in rules["primary"]:
        a, b = key.split("-")
        changes = [data[s, a][0]-data[s, b][0] for s in DEV.seeds]
        crashes = sum(data[s, a][1]-data[s, b][1] for s in DEV.seeds)
        if (sum(changes) >= 8*len(DEV.seeds)*DEV.cases*rules["min_mean_delta"]
                and sum(x > 0 for x in changes) >= rules["positive_seeds_required"]
                and crashes <= len(DEV.seeds)*DEV.cases*rules["max_mean_terminal_collision_increase"]):
            winners.append(key)
    return winners


def capped(rows):
    """Exploratory latest affordable formal point, with exactly the same caps as 4I."""
    ref = list(csv.DictReader(io.StringIO((OUT/"stage-4i5.csv").read_text(encoding="utf8"))))
    old = {(r["seed"], r["arm"]): r for r in ref}
    stats = {a: dict(arrived=0, steps=[], unused=0) for a in METHODS}
    for s in DEV.seeds:
        cohort = [r for r in rows if int(r["seed"]) == s]
        limit = min(int(r["sim"]) for r in cohort)
        for r in cohort:
            key = r["arm"]
            source = old[str(s), key.removesuffix("_cycle")]
            costs = {100: int(source["sim_100000"]), 150: int(r["sim150"]), 200: int(r["sim"])}
            require(limit == int(source["cap"]) and costs[100] <= limit, "Common cap changed")
            step = max(t for t, cost in costs.items() if cost <= limit)
            stats[key]["arrived"] += int(r[f"a{step}"])
            stats[key]["steps"].append(step)
            stats[key]["unused"] += limit-costs[step]
    return stats


def render(tables, results):
    data = {k: list(csv.DictReader(io.StringIO(v))) for k, v in tables.items() if k != "transitions"}
    require(len(data["checkpoints"]) == 136 and len(data["contrasts"]) == 64, "Incomplete reader data")
    payload = json.dumps(dict(data, results=results), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return TEMPLATE.read_text(encoding="utf8").replace("__PAYLOAD__", payload.replace("<", r"\u003c"))


def compact(tables):
    """Use only the published small files. Recover primary effects, interaction and intervals."""
    rows = list(csv.DictReader(io.StringIO(tables["metrics"])))
    eligible = gate(rows, RULES)
    data = {(int(r["seed"]), r["arm"]): r for r in rows}
    samples = list(csv.DictReader(io.StringIO(tables["contrasts"])))
    lookup = {(int(r["seed"]), r["comparison"]): r for r in samples}
    require(len(samples) == len(lookup) == 64, "Repeated or incomplete paired table")
    idx = np.random.default_rng(RULES["bootstrap_seed"]).integers(8, size=(RULES["draws"], 8))
    result = {}
    for name in (*RULES["primary"], "fresh_cycle-replay_cycle", "natural_cycle-hard",
                 "replay_cycle-hard", "fresh_cycle-hard", "interaction"):
        weights = (dict(fresh_cycle=1, replay_cycle=-1, fresh=-1, replay=1) if name == "interaction"
                   else dict(zip(name.split("-"), (1, -1))))
        values = []
        for s in ORDER:
            def delta(k):
                return sum(float(data[s, a][k])*w for a, w in weights.items())
            row = lookup[s, name]
            for k, col in (("auc", "auc"), ("middle", "a150"), ("final", "a200"), ("collision", "collision")):
                require(float(row[k]) == delta(col), "Paired difference changed")
            values.append(delta("auc"))
        values = np.asarray(values)
        resampled = values[idx].mean(axis=1)
        ci = np.quantile(resampled, [.025, .975])/100
        result[name] = dict(auc=dict(mean=float(values.mean()/100), ci95=ci.tolist()),
                            wins=int((values > 0).sum()), ties=int((values == 0).sum()),
                            losses=int((values < 0).sum()))
        if name in RULES["primary"]:
            result[name]["passed"] = name in eligible and bool(ci[0] > 0)
    return result


def run(d, check):
    tables = {name: (OUT/f"stage-4k7-{name}.csv").read_text(encoding="utf8") for name in NAMES}
    result = compact(tables)
    print("Exploratory cost cap", capped(list(csv.DictReader(io.StringIO(tables["metrics"])))))
    if d:
        from . import stage4k7 as analysis
        from .audit import read
        cfg = read(d/"run.json")["config"]["resolved"]
        paths = [ROOT/"runs"/n for n in cfg["inputs"]]
        analysis.verify(paths, d, deep=False)
        require(all(cfg["rules"][k] == v for k, v in RULES.items())
                and list(ORDER) == analysis.k1.previous.configuration()["bootstrap_order"]
                and all((d/(k+".csv")).read_text(encoding="utf8") == v for k, v in tables.items()),
                "Published table or design changed")
        full = read(d/"summary.json")
        for k, item in result.items():
            ref = full[k]
            require(all(ref[key] == v for key, v in item.items() if key != "auc") and
                    all(np.allclose(ref["auc"][key], v, rtol=0, atol=1e-12)
                        for key, v in item["auc"].items()), "Different inference from raw evidence")
    page = render(tables, result)
    file = OUT/"stage-4k8.html"
    if check:
        require(page == file.read_text(encoding="utf8"), "Reader changed")
    else:
        file.write_text(page, encoding="utf8", newline="")
    for k, item in result.items():
        print(k, item)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.evidence, args.check)
