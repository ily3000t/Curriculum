"""Fixed-slot selection from pre-pivot information. No simulator or model dependencies."""

from dataclasses import dataclass
from math import comb, fsum, isclose, isfinite
from statistics import mean

import numpy as np

from . import learning_state as state
from .development import DEVELOPMENT as DEV
from .provenance import require

RULES = ("P0", "P1", "P2", "P3", "P4")
SCOPE = {"main": (*RULES, "shuffle"), "blind": ("P0", "P2"), "unused": RULES}
TOTALS = ("n", "slots", "losses", "hits", "collision", "stop", "timeout", "pivot_fail", "entered")


@dataclass(frozen=True)
class Candidate:
    pair: int
    risk: float
    recent: bool = False
    instability: float = 0.


def rank(values):
    """One-based ascending midranks. A pool has at most 192 pairs."""
    require(all(isfinite(v) for v in values), "Nonfinite driving feature")
    return [1+sum(t < v for t in values)+(values.count(v)-1)/2 for v in values]


def instability(features):
    require(all(r["steps"] > 0 and r["absolute_jerk"] >= 0 for r in features), "Invalid pivot data")
    j = rank([r["absolute_jerk"] for r in features])
    t = rank([r["steps"] for r in features])
    v = rank([-r["speed"] for r in features])
    return [(2*a+b+c)/(4*len(features)) for a, b, c in zip(j, t, v)]


def shuffled(n, k, m):
    """Inclusion probabilities after uniformly placing m flags, then stable-partitioning."""
    require(0 <= k <= n and 0 <= m <= n, "Invalid shuffle counts")
    probs = []
    for i in range(n):
        weight = 0
        for before in range(min(m, i)+1):
            # If flagged, rank = earlier flags. Otherwise rank = m plus earlier nonflags.
            for flag, position in ((1, before), (0, m+i-before)):
                after = m-before-flag
                if position < k and 0 <= after <= n-i-1:
                    weight += comb(i, before)*comb(n-i-1, after)
        probs.append(weight/comb(n, m))
    return probs


def inclusion(items, k, method):
    n = len(items)
    ids = [a.pair for a in items]
    require(ids == sorted(set(ids)) and 0 <= k <= n and method in SCOPE["main"], "Bad cohort or quota")
    if method == "P1":
        return [k/n]*n if n else []
    if method == "shuffle":
        return shuffled(n, k, sum(a.recent for a in items))
    attr = {"P0": lambda a: 0., "P2": lambda a: -a.risk,
            "P3": lambda a: -int(a.recent), "P4": lambda a: -a.instability}
    order = sorted(items, key=attr[method])
    selected = {a.pair for a in order[:k]}
    return [int(a.pair in selected) for a in items]


def rates(counts):
    return dict(precision=100*counts["hits"]/counts["slots"] if counts["slots"] else None,
                recall=100*counts["hits"]/counts["losses"] if counts["losses"] else None)


def measure(labels, probs, k):
    """Only after the list is frozen, join outcomes. '-' denotes failure at the pivot."""
    require(len(labels) == len(probs) and all(y in (*state.CODES, "-") for y in labels)
            and all(0 <= v <= 1 for v in probs) and isclose(fsum(probs), k, abs_tol=1e-10), "Invalid membership")
    def count(codes):
        return fsum(p for y, p in zip(labels, probs) if y in codes)
    values = dict(n=len(labels), slots=k, losses=sum(y in "CET" for y in labels),
                  hits=count("CET"), collision=count("C"), stop=count("E"), timeout=count("T"),
                  pivot_fail=count("-"), entered=fsum(probs[k:]))
    return dict(**values, **rates(values))


def row_key(r):
    return r["seed"], r["pair"]


def compare_pool(rows, signals, quota):
    """One seed, one band. Keep the original rank to break ties in every scope."""
    seed, band = quota["seed"], quota["band"]
    require(all((r["seed"], r["band"]) == (seed, band) for r in rows)
            and len(rows) == quota["cases"] and [r["pair"] for r in rows] ==
            sorted({r["pair"] for r in rows}), "Bad stratum")
    ok = [r for r in rows if r["pivot"] == "A"]
    values = instability([signals[row_key(r)] for r in ok])
    scores = {row_key(r): v for r, v in zip(ok, values)}
    k = quota["success_slots"]
    require(0 <= k <= len(ok) and 0 <= quota["slots"] <= len(rows)
            and all((r["later_steps"] > 0) == (i < quota["slots"]) for i, r in enumerate(rows))
            and sum(r["later_steps"] > 0 for r in ok) == k, "Original windows changed")
    remaining = ok[k:]
    sub_k = (2*len(remaining)*k+len(ok))//(2*len(ok)) if ok else 0
    result = []
    for scope, group, size in (("main", ok, k), ("blind", rows, quota["slots"]),
                               ("unused", remaining, sub_k)):
        if scope == "blind":
            items = [Candidate(r["pair"], r["risk"]) for r in group]
        else:
            items = [Candidate(r["pair"], r["risk"], r["first"] != "A", scores[row_key(r)]) for r in group]
        for method in SCOPE[scope]:
            probs = inclusion(items, size, method)
            labels = [r["final"] if r["pivot"] == "A" else "-" for r in group]
            counts = measure(labels, probs, size)
            if scope == "main" and method in ("P3", "shuffle"):
                ref = quota["entered" if method == "P3" else "random_expected"]
                require(isclose(counts["entered"], ref, abs_tol=1e-7), "Changed priority convention")
            result.append(dict(seed=seed, band=band, scope=scope, method=method, **counts))
    return result, scores


def aggregate(groups):
    counts = {k: sum(row[k] for row in groups) for k in TOTALS}
    return dict(**counts, **rates(counts))


def predict(panel, scores):
    """Supplementary only. Fit all three regressions without the held-out training seed."""
    data = [r for r in panel if r["pivot"] == "A"]
    base = np.array([[r["risk"], *(r["band"] == b for b in state.BANDS),
                      *(r[k] for k in state.FEATURES), r["train_success"]] for r in data], float)
    y = np.array([r["final"] != "A" for r in data], float)
    columns = dict(history=[r["first"] != "A" for r in data],
                   stability=[scores[row_key(r)] for r in data])
    out = []
    for s in DEV.seeds:
        mask = np.array([r["seed"] == s for r in data])
        def error(x):
            p = state.logistic(x[~mask], y[~mask], x[mask])
            return float(np.mean((p-y[mask])**2))
        baseline = error(base)
        entry = dict(seed=s, base=baseline)
        for key, v in columns.items():
            entry[key] = error(np.column_stack((base, v)))
            entry[key+"_gain"] = baseline-entry[key]
        out.append(entry)
    return out

def contrast(scope, a, b, rows):
    result = dict(scope=scope, comparison=a+"-"+b)
    for metric in ("precision", "recall"):
        diff = []
        for s in DEV.seeds:
            x, y = (rows[s, scope, m][metric] for m in (a, b))
            delta = x-y if x is not None and y is not None else None
            diff.append(dict(seed=s, value=delta))
        stats = state.distribution(diff, "value")
        lo, hi = stats["interval"] or (None, None)
        result.update({metric: stats["mean"], metric+"_wins": stats["wins"], metric+"_n": stats["n"],
                       metric+"_lo": lo, metric+"_hi": hi})
    result["stable"] = int(result["precision_n"] == result["recall_n"] == len(DEV.seeds)
                           and result["precision_wins"] >= 5 and result["precision_lo"] > 0
                           and result["recall"] > 0)
    return result


def compare(seeds):
    index = {(r["seed"], r["scope"], r["method"]): r for r in seeds}
    require(len(index) == len(seeds) == len(DEV.seeds)*sum(map(len, SCOPE.values())), "Incomplete comparison")
    pairs = [("P2", "P0"), ("P2", "P1"), ("P3", "P0"), ("P3", "P1"), ("P3", "P2"),
             ("P4", "P0"), ("P4", "P1"), ("P4", "P2"), ("P4", "P3"), ("P3", "P4")]
    rows = [contrast(scope, a, b, index) for scope in ("main", "unused") for a,b in pairs]
    rows += [contrast("main", "P3", "shuffle", index), contrast("blind", "P2", "P0", index)]
    passed = {(r["scope"], r["comparison"]) for r in rows if r["stable"]}
    def wins(method, opponents):
        return all(("main", method+"-"+m) in passed for m in opponents)
    p2 = wins("P2", ["P0", "P1"]) and ("blind", "P2-P0") in passed
    p3 = wins("P3", ["P0", "P1", "P2", "shuffle"])
    p4 = wins("P4", ["P0", "P1", "P2"])
    candidate = "stop"
    if p3 and (not p4 or wins("P3", ["P4"])):
        candidate = "P3"
    elif p4:
        candidate = "P4"
    elif p2:
        candidate = "P2"
    return rows, dict(P2=p2, P3=p3, P4=p4, recommendation=candidate)


def analyze(panel, signal_rows, quotas, costs):
    signals = {row_key(r): r for r in signal_rows}
    expected = {(s, b) for s in DEV.seeds for b in state.BANDS}
    require(len(quotas) == len(expected) and {(r["seed"], r["band"]) for r in quotas} == expected
            and len(set(map(row_key, panel))) == len(panel) and
            all((r["seed"], r["band"]) in expected and r["state"] == state.state(r["first"], r["pivot"])
                for r in panel) and len(signals) == len(signal_rows) and
            set(signals) == {row_key(r) for r in panel if r["pivot"] == "A"}, "Wrong input coverage")
    strata, scores = [], {}
    for q in quotas:
        batch = [r for r in panel if r["seed"] == q["seed"] and r["band"] == q["band"]]
        group, derived = compare_pool(batch, signals, q)
        strata.extend(group)
        scores.update(derived)
    brier = predict(panel, scores)
    seeds, methods = [], []
    for scope, rules in SCOPE.items():
        for method in rules:
            selected = [r for r in strata if r["scope"] == scope and r["method"] == method]
            events = () if scope == "blind" else (("first", "pivot") if method in ("P3", "shuffle")
                                                  else ("pivot",))
            by_seed = []
            for s in DEV.seeds:
                sim = sum(c["sim"] for c in costs if c["seed"] == s and c["event"] in events)
                by_seed.append(dict(seed=s, scope=scope, method=method, probe_sim=sim,
                                    **aggregate([r for r in selected if r["seed"] == s])))
            seeds.extend(by_seed)
            report = dict(scope=scope, method=method, probe_sim=sum(r["probe_sim"] for r in by_seed),
                          **aggregate(by_seed))
            for k in ("precision", "recall"):
                valid = [r[k] for r in by_seed if r[k] is not None]
                report["mean_"+k] = mean(valid) if valid else None
                report["n_"+k] = len(valid)
            methods.append(report)
    contrasts, decision = compare(seeds)
    summary = dict(decision=decision, new_training_steps=0, new_simulation_steps=0,
                   history_gain=state.distribution(brier, "history_gain"),
                   stability_gain=state.distribution(brier, "stability_gain"))
    return summary, dict(signals=signal_rows, strata=strata, seeds=seeds, methods=methods,
                         contrasts=contrasts, brier=brier)
