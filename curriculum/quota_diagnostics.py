"""Pure paired summaries for a fixed validation panel and a single screening cut."""

from collections import Counter
from itertools import product
from statistics import mean

import numpy as np

from .audit import require
from .stage4c import rate

EVENTS = ("Arrived", "Collision", "Emergency Stopping", "Max Steps")
A = EVENTS[0]
SEED = 47101
DRAWS = 10000


def matrix(before, after):
    """Rows are the source, columns the destination. Never pair by outcome."""
    require(len(before) == len(after), "Mismatched panel lengths")
    counts = Counter()
    dual = []
    for x, y in zip(before, after):
        require(all(x[k] == y[k] for k in ("split", "seed", "index", "sumo", "behavior", "delay", "level")),
                "Unpaired scenario")
        u, v = x["outcome"], y["outcome"]
        require(u in EVENTS and v in EVENTS, "Unknown terminal event")
        counts[u, v] += 1
        if u == v == A:
            dual.append((x, y))
    gained = sum(counts[u, A] for u in EVENTS if u != A)
    lost = sum(counts[A, v] for v in EVENTS if v != A)
    return dict(cells=[[counts[u, v] for v in EVENTS] for u in EVENTS],
                gained=gained, lost=lost, net=gained - lost,
                both=len(dual),
                paired_seconds=mean((y["steps"] - x["steps"]) * .1 for x, y in dual) if dual else None,
                paired_jerk=mean(y["absolute_jerk"] - x["absolute_jerk"] for x, y in dual) if dual else None)


def paths(grid):
    """Three aligned checkpoints, with common support fixed at the first."""
    require(len(grid) == 3 and grid[0] and len(set(map(len, grid))) == 1, "Expected three aligned checkpoints")
    transitions = [matrix(grid[i], grid[i+1]) for i in (0, 1)]
    trace = Counter("".join("A" if r["outcome"] == A else "F" for r in seq) for seq in zip(*grid))
    counts = {key: trace[key] for key in map("".join, product("AF", repeat=3))}
    baseline = sum(v for k, v in counts.items() if k[0] == "A")
    dropped = counts["AFA"] + counts["AFF"]
    require(counts["AFA"] + counts["FFA"] == transitions[1]["gained"] and
            counts["AAF"] + counts["FAF"] == transitions[1]["lost"], "Endpoint balance mismatch")
    return dict(counts=counts, transitions=transitions, baseline=baseline, dropped=dropped,
                maintained=rate(counts["AAA"], baseline), recovery=rate(counts["AFA"], dropped))


def common_support(reference, candidate):
    """Final contrasts on identical subsets, defined using earlier outcomes only."""
    require(len(reference) == len(candidate) == 3, "Expected three checkpoints per method")
    for u, v in zip(reference, candidate):
        matrix(u, v)
    require(reference[0] == candidate[0], "Different fork validation")
    groups = {}
    for label, start, middle in (("previous_success", True, None), ("previous_failure", False, None),
                                 ("both_dropped", True, False), ("both_retained", True, True),
                                 ("neither_solved", False, False)):
        indices = [i for i, row in enumerate(reference[0]) if (row["outcome"] == A) == start and
                   (middle is None or all((g[1][i]["outcome"] == A) == middle for g in (reference, candidate)))]
        groups[label] = matrix(*[[g[2][i] for i in indices] for g in (reference, candidate)])
        groups[label]["n"] = len(indices)
    return groups


def decompose(arrivals):
    """Telescope the gap at each budget. Preserve ties when counting crossings."""
    keys = ("hard", "d0", "d1", "d2")
    result = {}
    for u, v in zip(keys, keys[1:]):
        result[v+"-"+u] = [b-a for a, b in zip(arrivals[u], arrivals[v], strict=True)]
    gap = [b-a for a, b in zip(arrivals["hard"], arrivals["d2"], strict=True)]
    require(len(gap) == 2 and gap == list(map(sum, zip(*result.values()))), "Gap mismatch")
    return dict(parts=result, gap=gap, crossed=gap[0] < 0 < gap[1])


def repeated(ledger, training_steps, charge):
    """Use actual episode lengths. A post-screen action costs its training index plus the screen."""
    trace, through = [], 0
    for i, row in enumerate(ledger[::2]):
        case = row["case"]
        end = ledger[2*i+1] if 2*i+1 < len(ledger) else None
        duration = end["steps"] if end else training_steps-through
        require(duration >= 0, "Negative episode duration")
        if "rehearsal" in case:
            require(through >= 100000 and case["cut"] == 100000 and end is not None,
                    "Unexpected open or early rehearsal")
            start = through + charge
            trace.append(dict(index=case["index"], regression=case["regression"], start=start,
                              end=start+duration, steps=duration, outcome=end["outcome"]))
        through += duration
    require(through == training_steps, "Training budget mismatch")
    return trace


def resources(trace, boundary=150000):
    def bucket(rows):
        early = sum(max(0, min(boundary, r["end"])-r["start"]) for r in rows)
        total = sum(r["steps"] for r in rows)
        require(all(0 < r["steps"] == r["end"]-r["start"] for r in rows), "Bad rehearsal duration")
        return dict(count=len(rows), steps=total, early_steps=early, late_steps=total-early,
                    early_completed=sum(r["end"] <= boundary for r in rows),
                    outcomes=dict(Counter(r["outcome"] for r in rows)))
    return dict(total=bucket(trace), regression=bucket([r for r in trace if r["regression"]]),
                ordinary=bucket([r for r in trace if not r["regression"]]),
                last=trace[-1]["end"] if trace else None)


def divergence(left, right, k):
    require(len(left) == len(right) == 2*k, "Unequal completed slots")
    require(left[:k] == right[:k], "Different first-pass training")
    switches = [i for i, (x, y) in enumerate(zip(left, right)) if x["index"] != y["index"]]
    at = switches[0] if switches else None
    if at is not None:
        require(left[:at] == right[:at] and left[at]["start"] == right[at]["start"],
                "Different histories before first changed choice")
    else:
        require(left == right, "Different outcomes with identical choices")
    return dict(changed_slots=len(switches), first_slot=at+1 if at is not None else None,
                first_budget=left[at]["start"]+1 if at is not None else None)


def case_metrics(grid):
    """Per-scenario values, whose average equals the predeclared panel metrics."""
    require(len(grid) == 5 and grid[0], "Expected five checkpoints")
    for block in grid[1:]:
        matrix(grid[0], block)
    outcomes = np.asarray([[r["outcome"] for r in block] for block in grid])
    area = np.average(outcomes == A, axis=0, weights=[1, 2, 2, 2, 1])
    return np.column_stack([area, *(outcomes[-1] == e for e in EVENTS)])


def crossed_intervals(differences, draws=DRAWS):
    """Cross two resampled axes. All policies share the same traffic draw within a replicate."""
    data = np.asarray(differences, dtype=float)
    n, m, size = data.shape
    require(size == 5 and min(n, m, draws) > 0, "Invalid paired data")
    rng = np.random.default_rng(SEED)
    seeds = rng.integers(n, size=(draws, n))
    cases = rng.integers(m, size=(draws, m))

    # Count multiplicities instead of allocating draws x seeds x cases x metrics.
    def weights(ids, width):
        return np.stack([np.bincount(row, minlength=width) for row in ids])/width

    samples = np.einsum("bi,bj,ijk->bk", weights(seeds, n), weights(cases, m), data, optimize=True)
    return {k: dict(delta=float(data[:, :, i].mean()), ci95=np.quantile(samples[:, i], [.025, .975]).tolist())
            for i, k in enumerate(("auc", "arrival", "collision", "emergency", "timeout"))}
