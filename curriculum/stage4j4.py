"""Exploratory traffic slices and two-way held-out selection checks for 4J.4."""

import csv
import json

import numpy as np

from .j_panel import (ARMS, CASES, DEV, OUT, count, read, require, run, table, write_json)

FEATURES = "stage-4j4-features.csv"
SETTINGS = dict(delay_steps=30, gap_m=15, draws=5000, minimum_other_seeds=5,
                minimum_other_cases=10, seed=49004, risk="frozen-4h1-training-tertiles")


def received_age(draws):
    """Newest delivered timestamp, matching the wrapper's last-observation fallback."""
    delivery = {}
    latest = 0
    age = []
    for i, delay in enumerate(draws, 1):
        delivery[i+delay] = i
        latest = max(latest, delivery.get(i, 0))
        age.append(i-latest)
    return age


def source(directory, fingerprints):
    if directory is None:
        with (OUT / FEATURES).open(encoding="utf8") as f:
            return [dict(case=int(r.pop("case")), **r) for r in csv.DictReader(f)]
    from . import initial_risk, stage4h1, stage4h4a
    from .stage4i1 import sources
    paths = sources()
    cfg = stage4h4a.configuration(paths[0], 1)
    meta = read(directory/"run.json")
    require(meta["config"]["scenario_file_hashes"] == cfg["scenarios"], "Different traffic files")
    path = directory/"resets.json"
    if not path.exists():
        require(meta["status"] == "running", "Missing historical resets")
        write_json(path, stage4h1.reset_batch(directory, CASES))
    batch = read(path)
    require([r["case"] for r in batch] == CASES and all(r["steps"] == 101 and
            r["observation"] == fingerprints[r["case"]["sumo"]] for r in batch), "Reset mismatch")
    # Check that all policies actually saw the same observation prefix length.
    for p in (paths[3], paths[7]):
        for name in read(p/"run.json")["config"]["ledgers"]:
            if "-unseen-" in name:
                require(all(json.loads(line)["steps"] > SETTINGS["delay_steps"]
                            for line in (p/name/"episodes-473.jsonl").read_text().splitlines()), "Short episode")
    scores = initial_risk.predict(cfg["model"], [r["features"] for r in batch])
    result = []
    for i, (entry, score) in enumerate(zip(batch, scores)):
        f = entry["features"]
        draws = np.random.RandomState(CASES[i]["delay"]).randint(0, 21, SETTINGS["delay_steps"])
        band = np.searchsorted(cfg["threshold"], score, side="right")
        row = dict(case=i, sumo=CASES[i]["sumo"], visible=f["visible"], target=f["target_count"],
                   age_sum=sum(received_age(draws)), risk=round(float(score), 9), band=stage4h4a.BANDS[band])
        for side in ("front", "rear"):
            k = "target_"+side
            for key in ("dx", "dv"):
                row[side+"_"+key] = round(f[k+"_"+key], 6) if f[k+"_seen"] else ""
        result.append(row)
    return result


def state(r):
    return {(True, True): "stable", (False, True): "new", (True, False): "lost",
            (False, False): "missed"}[r["early"] == "A", r["base"] == "A"]


def labels(rows, features):
    require(len(features) == DEV.cases and all(r["case"] == i and int(r["sumo"]) == CASES[i]["sumo"]
            for i, r in enumerate(features)), "Different feature panel")
    # Unsupervised medians use only reset features, never the outcome or episode length.
    cuts = {k: float(np.median([float(f[k]) for f in features])) for k in ("visible", "target", "age_sum")}
    result = []
    for r in rows:
        f = features[r["case"]]
        bins = {k: "lower" if float(f[k]) <= v else "upper" for k, v in cuts.items()}
        bins.update(risk=f["band"], history=state(r), baseline=r["base"])
        for side in ("front", "rear"):
            d, v = f[side+"_dx"], f[side+"_dv"]
            bins[side] = "absent" if d == "" else ("near" if float(d) < SETTINGS["gap_m"] else "far")
            sign = 1 if side == "rear" else -1
            bins[side+"_speed"] = "absent" if v == "" else (
                "closing" if float(v)*sign > 0 else "nonclosing")
        bins["risk_history"] = bins["risk"]+"_"+bins["history"]
        result.append(bins)
    return result, cuts



def leave_out(mask, values):
    """For each cell exclude its whole seed and whole traffic ID before any choice."""
    x = values*mask[:, :, None]
    return x.sum((0, 1)) - x.sum(0)[None, :, :] - x.sum(1)[:, None, :] + x


def compare(values, mask, seed_weights, case_weights):
    """Jointly resample seed rows and traffic columns, preserving method pairing."""
    score = values*mask
    def weighted(x):
        return ((seed_weights @ x)*case_weights).sum(1)

    n = weighted(mask)
    per_seed = score.sum(1)
    valid = n > 0
    require(valid.any(), "Empty subgroup")
    boot = 12.5 * weighted(score)[valid] / n[valid]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(delta=float(12.5*score.sum()/mask.sum()), low=float(lo), high=float(hi), wins=int((per_seed > 0).sum()),
                losses=int((per_seed < 0).sum()), eligible=int(mask.any(1).sum()), valid=int(valid.sum()))


def select(mask, values):
    """Fallback to Hard when thin. Resolve ties in the fixed ARMS order."""
    totals = leave_out(mask, values)
    other_cases = mask.sum(0)[None, :] - mask
    other_seeds = mask.sum(1)[:, None] - mask
    enough = (((other_cases > 0).sum(1)[:, None] - (other_cases > 0).astype(int)
               >= SETTINGS["minimum_other_cases"]) &
              ((other_seeds > 0).sum(0)[None, :] - (other_seeds > 0).astype(int)
               >= SETTINGS["minimum_other_seeds"]))
    best = totals.argmax(2)
    return np.where(enough, best, 0), enough


def compute(rows, features, classifier=labels):
    buckets, cuts = classifier(rows, features)
    shape = (len(DEV.seeds), DEV.cases)
    rng = np.random.default_rng(SETTINGS["seed"])
    sw, cw = [rng.multinomial(n, np.full(n, 1/n), size=SETTINGS["draws"]) for n in shape]
    y = np.array([[2*(r[a+"15"] == "A") + (r[a+"20"] == "A") for a in ARMS]
                  for r in rows]).reshape(*shape, len(ARMS))
    slices, contrasts, checks = [], [], []
    for name in buckets[0]:
        choices = np.zeros(shape, dtype=int)
        support = 0
        for level in sorted({b[name] for b in buckets}):
            mask = np.array([b[name] == level for b in buckets]).reshape(shape)
            group = [r for r, take in zip(rows, mask.flat) if take]
            info = dict(feature=name, level=level, pairs=len(group), cases=int(mask.any(0).sum()))
            for i, a in enumerate(ARMS):
                curve = [count(group, k) for k in ("start", "early", "base", a+"15", a+"20")]
                auc = 12.5*(2*sum(curve)-curve[0]-curve[-1])/len(group)
                slices.append(dict(**info, arm=a, auc=auc, mid=curve[3], end=curve[4],
                                   collision=count(group, a+"20", "C"), stop=count(group, a+"20", "E")))
                for j in range(i):
                    contrasts.append(dict(**info, arm=a, ref=ARMS[j],
                                          **compare(y[:, :, i]-y[:, :, j], mask, sw, cw)))
            candidate, enough = select(mask, y)
            choices[mask] = candidate[mask]
            support += int((enough & mask).sum())
        picked = np.take_along_axis(y, choices[:, :, None], axis=2)[:, :, 0]
        end = [r[ARMS[i]+"20"] for i, r in zip(choices.flat, rows)]
        row = dict(feature=name, support=support, **{a: int((choices == i).sum()) for i, a in enumerate(ARMS)},
                   arrivals=end.count("A"), collisions=end.count("C"))
        for i, a in enumerate(ARMS):
            delta = picked-y[:, :, i]
            row["vs_"+a] = float(12.5*delta.mean())
            row["wins_"+a] = int((delta.sum(1) > 0).sum())
        checks.append(row)
    return dict(cuts=cuts, slices=slices, contrasts=contrasts, selection=checks), {
        FEATURES: table(features), "stage-4j4-slices.csv": table(slices),
        "stage-4j4-contrasts.csv": table(contrasts), "stage-4j4-selection.csv": table(checks)}


if __name__ == "__main__":
    run(4, compute, feature_source=source, settings=SETTINGS)
