"""Diagnose distinct failure transitions on the frozen panel, without changing training."""

from collections import Counter

import numpy as np

from .audit import require
from .confidence import BEFORE, CUT, NEW, SEEDS, cells, cli, cohorts, event, rate, slices
from .darom import TERMINALS

SEED = 45201
FAILURES = ("Collision", "Emergency Stopping", "Max Steps")
RULE = dict(min_cases=5, min_seeds=2, trigger="matching training outcome",
            interval="stratified traffic bootstrap, lower 95% endpoint above zero")


def transitions(group, streams):
    counts = Counter((c[BEFORE, r]["outcome"], c[CUT, r]["outcome"]) for c in group for r in streams)
    require(all(a in TERMINALS and b in TERMINALS for a, b in counts), "Non-natural endpoint")
    return {a: {b: counts[a, b] for b in TERMINALS} for a in TERMINALS}


def diagnose(group, endpoint, rng):
    candidates = [c for c in group if event(c, endpoint, 0)]
    triggered = [c for c in group if c[CUT, 0]["train_outcome"] == endpoint]
    origin = Counter(c[CUT, 0]["train_outcome"] for c in candidates)
    # Only an earlier arrival under the new delay can be followed by a regression.
    outcomes = transitions(candidates, NEW)["Arrived"]
    exact = outcomes[endpoint]
    lost = sum(outcomes[k] for k in FAILURES)
    trials = len(candidates)*len(NEW)
    return dict(candidates=len(candidates), training_sources={k: origin[k] for k in TERMINALS},
                recall=rate(origin[endpoint], len(candidates)), trials=trials,
                no_previous_success=trials-sum(outcomes.values()), still_arrived=outcomes["Arrived"],
                new_failures={k: outcomes[k] for k in FAILURES}, exact=exact, any_loss=lost,
                other_loss=lost-exact, full=cohorts(group, endpoint, rng),
                triggered=cohorts(triggered, endpoint, rng))


def eligibility(reports):
    supported = []
    positive = []
    for s in SEEDS:
        comp = reports[str(s)]["triggered"]["reproduction"]
        if min(comp["left"]["cases"], comp["right"]["cases"]) >= RULE["min_cases"]:
            supported.append(s)
            if comp["difference"] > 0:
                positive.append(s)
    interval = reports["all"]["triggered"]["reproduction"]["interval95"]
    enough = len(supported) >= RULE["min_seeds"]
    credible = interval is not None and interval[0] > 0
    return dict(supported=supported, positive=positive, positive_lower_bound=credible,
                eligible_for_ablation=enough and supported == positive and credible)


def analyze(rows):
    rng = np.random.default_rng(SEED)
    groups = slices(cells(rows))
    tables = {key: dict(records=len(group), original=transitions(group, (0,)),
                        new=transitions(group, NEW)) for key, group in groups.items()}
    results, decisions = {}, {}
    for endpoint in FAILURES:
        reports = {key: diagnose(group, endpoint, rng) for key, group in groups.items()}
        results[endpoint] = reports
        if endpoint != "Collision":
            decisions[endpoint] = eligibility(reports)
    return dict(tables=tables, endpoints=results, decisions=decisions)


if __name__ == "__main__":
    cli("stage4e2-endpoints", analyze, SEED, RULE)
