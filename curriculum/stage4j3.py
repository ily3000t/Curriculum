"""All matched flow transitions. Never count a repeated flow as a new training seed."""

from collections import Counter
from itertools import combinations

from .j_panel import ARMS, DEV, matrix, run, subset, table


def pattern(r, t):
    return "".join(a[0].upper() if r[a+t] == "A" else "-" for a in ARMS)


def failures(rows, t):
    failed = [r for r in rows if r["fresh"+t] != "A" and r["natural"+t] != "A"]
    return dict(both_fail=len(failed), hard_saves=sum(r["hard"+t] == "A" for r in failed),
                replay_saves=sum(r["replay"+t] == "A" for r in failed),
                all_fail=sum(pattern(r, t) == "----" for r in failed),
                both_collision=sum(r["fresh"+t] == r["natural"+t] == "C" for r in failed))


def compute(rows, _):
    transitions, patterns, traffic = [], [], []
    within = [(x, y) for a in ARMS for x, y in
              (("base", a+"15"), ("base", a+"20"), (a+"15", a+"20"))]
    between = [(a+t, b+t) for a, b in combinations(ARMS, 2) for t in ("15", "20")]
    for s in (0, *DEV.seeds):
        group = subset(rows, s)
        for x, y in within + between:
            transitions.append(dict(seed=s, source=x, target=y, **matrix(group, x, y)))
        for t in ("15", "20"):
            counts = Counter(pattern(r, t) for r in group)
            p = dict(seed=s, step=int(t)*10000, **failures(group, t))
            for i in range(16):
                key = "".join(a[0].upper() if i & (1 << j) else "-" for j, a in enumerate(ARMS))
                p[key] = counts[key]
            patterns.append(p)
    for t in ("15", "20"):
        for i in range(DEV.cases):
            group = [r for r in rows if r["case"] == i]
            codes = Counter(pattern(r, t) for r in group)
            traffic.append(dict(case=i, sumo=group[0]["sumo"], step=int(t)*10000,
                                **{a: sum(r[a+t] == "A" for r in group) for a in ARMS},
                                fresh_only=codes["--F-"], natural_only=codes["---N"],
                                **failures(group, t)))
    return dict(transitions=transitions, overlaps=patterns, traffic=traffic), {
        "stage-4j3-matrices.csv": table(transitions), "stage-4j3-overlap.csv": table(patterns),
        "stage-4j3-traffic.csv": table(traffic)}


if __name__ == "__main__":
    run(3, compute)
