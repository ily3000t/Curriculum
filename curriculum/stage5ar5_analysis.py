"""Frozen 5A-R.5 scoring. Run with the historical CPU environment after all 16 jobs finish."""

import argparse
from pathlib import Path
import numpy as np

from . import stage5ar5 as train, stage5ar1 as history, stage5ar3 as design
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .records import digest, installed_versions
from .stage5a2 import RUNS
from .stage5a6 import shared, points, historical_inputs
from .provenance import audit

ARMS = design.ARMS
LABELS = ("fresh_cycle", "cycle", *ARMS)
FIELDS = ("auc5", "auc6", "auc7", "a150", "a175", "a200", "collision", "emergency", "lost", "recovered")
COEFFICIENTS = {
    "interaction": (1, -1, -1, 1),
    "original": (-1, 1, 0, 0),
    "shuffled": (0, 0, -1, 1),
    "fresh_order": (-1, 0, 1, 0),
    "mixed_order": (0, -1, 0, 1),
}


def configs(queue):
    q = train.verify(queue, deep=False)
    ref = historical_inputs()[-1]
    require(
        installed_versions() == (ref / "requirements.txt").read_text(encoding="utf8"),
        "use historical CPU runtime",
    )
    old = read(ref / "run.json")["config"]["resolved"]
    require(old["groups"] == {"unseen": read(history.RESULTS / "scenarios.json")}, "panel")
    plans = {}
    for arm in ARMS:
        jobs, trials = {}, {}
        for s in DEV.seeds:
            item = q["verified"][f"{s}-{arm}"]
            d = RUNS / item["run"]
            m = read(d / "run.json")
            trials[str(s)] = dict(**item, scenarios=m["config"]["scenario_file_hashes"])
            for event, t in points(m["job"]).items():
                record = m["job"]["checkpoints"][str(t)]
                require(digest(d / arm / f"budget-{t}.zip") == record["sha256"], "changed policy")
                jobs[shared.job_key(s, "unseen", arm, t)] = dict(
                    group="unseen", seed=s, arm=arm, step=t, event=event, **record
                )
        plans[arm] = dict(
            seed=DEV.panel,
            device="cpu",
            backend="libsumo",
            safety=False,
            delay_mode="uniform",
            groups=old["groups"],
            initial=old["initial"],
            training=trials,
            jobs=jobs,
            queue=queue.name,
            training_sha=digest(queue / "run.json"),
            queue_sha256=digest(queue / "queue.json"),
            protocol=digest(design.PLAN),
        )
    return plans


def score(s, arm, base, first, records):
    g = {i * 1000: int(base["a" + str(i)]) for i in (0, 50, 100)}
    for t, event in ((150000, "pivot"), (200000, "final")):
        g[t] = records[s, arm, event].count("A")
    a5 = history.area(g)
    late, final = records[s, arm, "late"], records[s, arm, "final"]
    g[175000] = late.count("A")
    a6 = history.area(g)
    g[first] = records[s, arm, "first"].count("A")
    lost = sum(x == "A" and y != "A" for x, y in zip(late, final, strict=True))
    recovered = sum(x != "A" and y == "A" for x, y in zip(late, final, strict=True))
    require(len(final) == 100 and g[175000] + recovered - lost == g[200000], "late transitions")
    return dict(
        seed=s,
        arm=arm,
        auc5=a5,
        auc6=a6,
        auc7=history.area(g),
        a150=g[150000],
        a175=g[175000],
        a200=g[200000],
        collision=final.count("C"),
        emergency=final.count("E"),
        timeout=final.count("T"),
        lost=lost,
        recovered=recovered,
        kept=g[175000] - lost,
    )


def contrasts(scores):
    rows = []
    for key, coef in COEFFICIENTS.items():
        for field in FIELDS:
            delta = np.array(
                [
                    sum(c * scores[s, a][field] for c, a in zip(coef, LABELS, strict=True))
                    for s in history.order
                ]
            )
            lo, hi = np.quantile(delta[history.blocks].mean(axis=1), [0.025, 0.975])
            rows.append(
                dict(
                    comparison=key,
                    metric=field,
                    mean=float(delta.mean()),
                    low=float(lo),
                    high=float(hi),
                    positive=int((delta > 0).sum()),
                    negative=int((delta < 0).sum()),
                    **{str(s): float(v) for s, v in zip(history.order, delta)},
                )
            )
    return rows


def analyze(queue, folders, verify=None):
    plans = configs(queue)
    ref = historical_inputs()[-1]

    def compute():
        cp, data = history.trajectories()
        for arm, d in zip(ARMS, folders, strict=True):
            cfg = plans[arm]
            require(
                audit(d) == 100
                and read(d / "run.json")["environment"] == read(ref / "run.json")["environment"]
                and digest(d / "requirements.txt") == digest(ref / "requirements.txt"),
                "runtime mismatch",
            )
            rows = shared.verify_evaluation(d, "stage5ar5-eval-" + arm, cfg)
            for name, job in cfg["jobs"].items():
                s, kind = job["seed"], job["event"]
                data[s, arm, kind] = "".join("ACET"[history.EVENTS.index(x["outcome"])] for x in rows[name])
                if kind == "first":
                    require(
                        data[s, arm, kind] == data[s, "fresh_cycle", kind]
                        and job["step"] == int(cp[s, "fresh_cycle", kind]["step"]),
                        "changed first policy",
                    )
        base = {
            int(r["seed"]): r for r in history.table(history.RESULTS, "metrics") if r["arm"] == "fresh_cycle"
        }
        scores = {
            (s, a): score(s, a, base[s], int(cp[s, "fresh_cycle", "first"]["step"]), data)
            for s in DEV.seeds
            for a in LABELS
        }
        comparisons = contrasts(scores)
        by = {(r["comparison"], r["metric"]): r for r in comparisons}
        check = by["shuffled", "auc5"]
        passed = (
            check["mean"] >= 1
            and check["positive"] >= 5
            and check["low"] > 0
            and by["shuffled", "collision"]["mean"] <= 1
        )
        return dict(scores=list(scores.values()), comparisons=comparisons), dict(
            training_controls=0,
            simulation_steps=0,
            evaluated_episodes=6400,
            interaction=by["interaction", "auc5"],
            shuffled=check,
            stable_mixed=passed,
            resources=read(queue / "summary.json")["simulation"],
        )

    cfg = dict(
        seed=46001,
        device="cpu",
        training=digest(queue / "run.json"),
        protocol=digest(design.PLAN),
        evaluations={d.name: digest(d / "run.json") for d in folders},
        order=list(history.order),
        bootstrap=10000,
    )
    return history.offline_report("stage5ar5-results", cfg, compute, verify)


def evaluate(queue, workers):
    folders = []
    for arm, cfg in configs(queue).items():
        label = "stage5ar5-eval-" + arm
        prior = set(RUNS.glob("*-" + label))
        shared.evaluate(
            queue, cfg, label, workers, notes=["Fixed diagnostic traffic. No additional SAC updates."]
        )
        new = set(RUNS.glob("*-" + label)) - prior
        require(len(new) == 1, "ambiguous result")
        folders.append(new.pop())
    print(analyze(queue, folders), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("queue", type=Path)
    p.add_argument("--workers", type=int, default=8)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--evaluate", action="store_true")
    g.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.evaluate:
        evaluate(args.queue, args.workers)
    else:
        inputs = read(args.verify / "run.json")["config"]["resolved"]["evaluations"]
        print(analyze(args.queue, [RUNS / k for k in inputs], args.verify))
