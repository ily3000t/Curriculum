"""Pure calculations for the frozen 5B.1 protocol, usable without local rollouts."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from .development import DEVELOPMENT as DEV
from .provenance import require
from .stage4k8 import ORDER

BANDS = ("low", "middle", "high")
STATES = ("AA", "FA", "AF", "FF")
CODES = "ACET"
FEATURES = ("visible", "target_count", "target_front_seen", "target_front_dx",
            "target_rear_seen", "target_rear_dx")


def state(first, pivot):
    require(first in tuple(CODES) and pivot in tuple(CODES), "Unknown event")
    return "".join("A" if k == "A" else "F" for k in (first, pivot))


def selections(ids, labels, slots):
    """Historical window length only. The order never uses any subsequent outcome or visit."""
    require(len(ids) == len(labels) == len(set(ids)) and 0 <= slots <= len(ids)
            and all(x in STATES for x in labels), "Invalid window")
    # Only the currently successful positions move. Stable partition within them.
    favored = [i for i, s in zip(ids, labels) if s == "FA"]
    others = [i for i, s in zip(ids, labels) if s == "AA"]
    priority = iter(favored + others)
    new = [next(priority) if s in ("FA", "AA") else i for i, s in zip(ids, labels)]
    top = sum(s in ("FA", "AA") for s in labels[:slots])
    count, total = len(favored), len(favored)+len(others)
    # Uniformly placing count flags has expected top*count/total flags already in the prefix.
    expected = min(count, top) - (top*count/total if total else 0)
    entered = len(set(new[:slots])-set(ids[:slots]))
    require(entered == min(count, top)-labels[:slots].count("FA"), "Substitution count mismatch")
    return dict(slots=slots, success_slots=top, before=labels[:slots].count("FA"), after=min(count, top),
                entered=entered, moved=sum(i != j for i, j in zip(ids[:slots], new[:slots])),
                random_expected=round(expected, 8))


def adjusted(rows, fields):
    """ATT-style standardization over the observed recent-success mix, not a causal effect."""
    groups = defaultdict(Counter)
    for r in rows:
        if r["state"] in ("FA", "AA"):
            cell = groups[tuple(r[k] for k in fields)]
            cell[r["state"]] += 1
            cell[r["state"]+"_loss"] += int(r["final"] != "A")
    weighted, n, excluded_fa, excluded_aa = 0., 0, 0, 0
    for c in groups.values():
        if c["FA"] and c["AA"]:
            weighted += c["FA_loss"]-c["FA"]*c["AA_loss"]/c["AA"]
            n += c["FA"]
        else:
            excluded_fa += c["FA"]
            excluded_aa += c["AA"]
    return (100*weighted/n if n else None), excluded_fa, excluded_aa


def logistic(train, y, test):
    """Training-only scaling. Newton's method for sum log loss + 0.5 * squared slopes."""
    mu, std = train.mean(axis=0), train.std(axis=0)
    std[std < 1e-12] = 1.

    def design(x):
        return np.column_stack((np.ones(len(x)), (x-mu)/std))

    def sigmoid(z):
        return np.exp(-np.logaddexp(0., -z))

    x = design(train)
    beta = np.zeros(x.shape[1])
    reg = np.eye(x.shape[1])
    reg[0, 0] = 0
    require(0 < y.sum() < len(y), "No outcome contrast on fitting seeds")
    for _ in range(60):
        p = sigmoid(x@beta)
        grad = x.T@(p-y)+reg@beta
        if np.max(np.abs(grad)) < 1e-8:
            return sigmoid(design(test)@beta)
        hess = (x.T*(p*(1-p)))@x+reg
        beta -= np.linalg.solve(hess, grad)
    raise ValueError("Logistic fit did not converge")


def predictions(rows):
    """Only pivot successes. The only history input added in fit two is the first policy outcome."""
    data = [r for r in rows if r["state"] in ("FA", "AA")]
    x = np.array([[r["risk"], *(r["band"] == b for b in BANDS),
                   *(r[k] for k in FEATURES), r["train_success"], r["state"] == "FA"] for r in data], float)
    y = np.array([r["final"] != "A" for r in data], float)
    owner = np.array([r["seed"] for r in data])
    metrics = {}
    for s in DEV.seeds:
        test = owner == s
        require(test.any(), "No pivot successes")
        def brier(features):
            p = logistic(features[~test], y[~test], features[test])
            return float(np.mean((p-y[test])**2))
        base, history = brier(x[:, :-1]), brier(x)
        metrics[s] = dict(brier_base=base, brier_history=history, brier_gain=base-history)
    return metrics


def cells(rows):
    counts = Counter((r["state"], r["final"]) for r in rows)
    return {s+"_"+k: counts[s, k] for s in STATES for k in CODES}


def describe(rows):
    require(all(r["state"] == state(r["first"], r["pivot"]) and r["final"] in tuple(CODES)
                and r["band"] in BANDS and r["seed"] in DEV.seeds and r["later_steps"] >= 0
                for r in rows), "Unknown state, risk or seed")
    require(len(set((r["seed"], r["pair"]) for r in rows)) == len(rows), "Repeated pair")
    prediction = predictions(rows)
    strata, seed_rows = [], []
    for s in DEV.seeds:
        batch = [r for r in rows if r["seed"] == s]
        by_band = []
        for b in BANDS:
            band = [r for r in batch if r["band"] == b]
            ids = [r["pair"] for r in band]
            visits = [r for r in band if r["later_steps"]]
            require(ids == sorted(ids) and visits == band[:len(visits)], "Different within-band order")
            order = selections(ids, [r["state"] for r in band], len(visits))
            by_band.append(dict(seed=s, band=b, cases=len(band), **cells(band), **order))
        strata.extend(by_band)
        raw, _, _ = adjusted(batch, ())
        risk, no_fa, no_aa = adjusted(batch, ("band",))
        fine, fine_fa, fine_aa = adjusted(batch, ("band", "train_success"))
        stats = {k: sum(v[k] for v in by_band)
                 for k in ("slots", "success_slots", "before", "after", "entered", "moved", "random_expected")}
        stats["space"] = int(sum(r["state"] == "FA" for r in batch) >= 5 and
                             stats["slots"] > 0 and stats["entered"]*10 >= stats["slots"])
        seed_rows.append(dict(seed=s, cases=len(batch), **cells(batch), raw_pp=raw, risk_pp=risk,
                              risk_drop_fa=no_fa, risk_drop_aa=no_aa, fine_pp=fine, fine_drop_fa=fine_fa,
                              fine_drop_aa=fine_aa, **prediction[s], **stats))
    return seed_rows, strata


def distribution(seed_rows, field):
    lookup = {r["seed"]: r[field] for r in seed_rows}
    DEV.check_seeds(list(lookup))
    values = [lookup[s] for s in ORDER if lookup[s] is not None]
    result = dict(n=len(values), wins=sum(x > 0 for x in values),
                  mean=mean(values) if values else None, interval=None)
    if len(values) == len(DEV.seeds):
        idx = np.random.default_rng(46001).integers(8, size=(10000, 8))
        result["interval"] = np.quantile(np.array(values)[idx].mean(axis=1), [.025, .975]).tolist()
    return result


def summary(rows, seed_rows, strata):
    result = {k: distribution(seed_rows, k) for k in ("raw_pp", "risk_pp", "fine_pp", "brier_gain")}
    risk, fine = result["risk_pp"], result["fine_pp"]
    result["signal"] = bool(risk["interval"] and risk["interval"][0] > 0 and risk["wins"] >= 5
                            and fine["n"] and fine["mean"] > 0 and result["brier_gain"]["mean"] > 0)
    result["entered_by_band"] = {b: sum(r["entered"] for r in strata if r["band"] == b) for b in BANDS}
    result["totals"] = {k: sum(v[k] for v in seed_rows) for k in (
        "slots", "success_slots", "before", "after", "entered", "moved", "random_expected", "space",
        "risk_drop_fa", "risk_drop_aa", "fine_drop_fa", "fine_drop_aa")}
    result["space"] = all(result["entered_by_band"].values()) and result["totals"]["space"] >= 6
    result["both_checks"] = result["signal"] and result["space"]
    result["outcomes"] = cells(rows)
    for visited in (0, 1):
        result[("unused", "visited")[visited]] = cells([r for r in rows if bool(r["later_steps"]) == visited])
    return result
