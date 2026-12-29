"""Natural rehearsal, late losses and exhaustive five-seed sensitivity."""

from itertools import combinations

from .j_panel import DEV, auc_delta, count, matrix, run, subset, table


def sensitivity(deltas):
    return [dict(seeds="-".join(map(str, group)), auc_pp=sum(deltas[s] for s in group)/5)
            for group in combinations(sorted(deltas), 5)]


def diagnose(rows, seed):
    d = dict(seed=seed, auc_pp=auc_delta(rows, "natural"))
    for t in ("15", "20"):
        for arm in ("hard", "natural"):
            col = arm+t
            d[col] = count(rows, col)
            d[col+"_keep"] = sum(r["base"] == r[col] == "A" for r in rows)
            d[col+"_recover"] = d[col]-d[col+"_keep"]
            d[col+"_collision"] = count(rows, col, "C")
            d[col+"_stop"] = count(rows, col, "E")
    m = matrix(rows, "natural15", "natural20")
    d.update({k: m[k] for k in ("AC", "CA", "AE", "EA", "CE", "EC")})
    for e in ("C", "E"):
        lost = [r for r in rows if r["natural15"] == "A" and r["natural20"] == e]
        d["both_arrive_"+e] = sum(r["hard20"] == r["fresh20"] == "A" for r in lost)
        d["both_stable_"+e] = sum(r["hard15"] == r["hard20"] == r["fresh15"] == r["fresh20"] == "A"
                                  for r in lost)
    return d


def compute(rows, _):
    result = [diagnose(subset(rows, s), s) for s in (0, *DEV.seeds)]
    groups = sensitivity({r["seed"]: r["auc_pp"] for r in result[1:]})
    late = []
    for arm in ("hard", "natural", "replay", "fresh"):
        for s in (0, *DEV.seeds):
            cases = subset(rows, s)
            missed = [r for r in cases if r["base"] != "A" and r[arm+"15"] != "A"]
            restored = [r for r in cases if r["base"] != "A" and r[arm+"15"] == "A"]
            common = [r for r in cases if r["base"] != "A" and r["hard15"] != "A" and r["natural15"] != "A"]
            late.append(dict(seed=s, arm=arm, missed=len(missed), new=count(missed, arm+"20"),
                             restored=len(restored), retained=count(restored, arm+"20"),
                             common_missed=len(common), common_new=count(common, arm+"20")))
    return dict(diagnosis=result, combinations=groups, late=late), {
        "stage-4j2.csv": table(result), "stage-4j2-five.csv": table(groups), "stage-4j2-late.csv": table(late)}


if __name__ == "__main__":
    run(2, compute)
