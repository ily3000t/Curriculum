"""Training-only collision screening and bounded Hard scenario rehearsal."""

import numpy as np

from . import step_budget
from .darom import TERMINALS
from .records import scenario
from .schedule import Schedule

RETENTION = ("m1", "m2")
MATCHED = ("d0", "d1", "d2", "d3")
CONFIRMED = ("e1", "e2", "e3")
STEP_METHODS = ("e0", *CONFIRMED)
BRANCHABLE = MATCHED + STEP_METHODS
SCREENED = RETENTION + BRANCHABLE
SEVERITY = {"Arrived": 0, "Max Steps": 1, "Emergency Stopping": 1, "Collision": 2}


def protocol(method, steps, interval):
    if method not in SCREENED or steps != 4 * interval or interval <= 100:
        raise ValueError("Retention requires four equal intervals longer than SAC warmup")
    # Even in a scaled smoke run the second window must not reuse the first.
    spec = dict(cuts=[2 * interval, 3 * interval], window=min(interval - steps // 20, 10_000),
                allowance=steps // 20, every=10, slots_per_case=2, max_uses=4,
                regression_weight=2 if method in ("m2", "d2", "d3", *STEP_METHODS) else 1)
    if method in BRANCHABLE:
        spec.update(cuts=[2 * interval], slots_per_case=0 if method == "d0" else 2,
                    feedback=dict(SEVERITY) if method == "d3" else None)
    if method in STEP_METHODS:
        spec.update(step_unit=step_budget.UNIT, step_cap=steps // 40)
    if method in CONFIRMED:
        spec.update(confirm_cap=steps // 40, confirm_root=45401, confirm_rounds=2,
                    use_confidence=method in ("e2", "e3"), use_recovery=method == "e3")
    return spec


def regression_quota(spec, size, regressions):
    """Round the weighted target half-up, reserving one visit for each case."""
    if not 0 <= regressions <= size:
        raise ValueError("Invalid regression count")
    slots = spec["slots_per_case"] * size
    if not slots:
        return 0
    weight = spec["regression_weight"] * regressions
    ordinary = size - regressions
    denom = weight + ordinary
    target = (2 * slots * weight + denom) // (2 * denom)
    return min(target, slots - ordinary, spec["max_uses"] * regressions)


def collisions(ledger, seed, through, window):
    """Read completed fresh episodes by training step, excluding the open reset."""
    end = 0
    result = []
    for i, (start, terminal) in enumerate(zip(ledger[::2], ledger[1::2])):
        case = start["case"]
        if terminal["index"] != i or terminal["outcome"] not in TERMINALS or terminal["steps"] <= 0:
            raise ValueError("Invalid training episode")
        end += terminal["steps"]
        if end > through:
            break
        if end <= through - window or "rehearsal" in case:
            continue
        if case != scenario("train", seed, "hard", case["index"]):
            raise ValueError("Screening requires original Hard training cases")
        if terminal["outcome"] == "Collision":
            result.append(case)
    return result


def _pass(cfg, cut, cases, evaluate, allowance, stream=0):
    """Run a current-first pass. Only the last attempted pair can be incomplete."""
    spec = cfg["retention"]
    if cut not in spec["cuts"] or len({c["sumo"] for c in cases}) != len(cases):
        raise ValueError("Invalid screening round")
    pool = []
    spent = simulation = calls = attempted = incomplete = 0
    for case in cases:
        if spent == allowance:
            break
        if case != scenario("train", cfg["seed"], "hard", case["index"]):
            raise ValueError("Invalid training source")
        if stream:
            key = [spec["confirm_root"], cfg["seed"], case["index"], stream]
            delay = int(np.random.SeedSequence(key).generate_state(1)[0])
            case = dict(case, delay=delay, confirmation_stream=stream)
        attempted += 1
        for checkpoint in (cut, cut - cfg["interval"]):
            remaining = allowance - spent
            if not remaining:
                incomplete += 1
                break
            request = dict(case, phase="stage4b", cut=cut, checkpoint=checkpoint, limit=remaining)
            row = evaluate(request)
            outcome = row["outcome"]
            if (not 0 < row["steps"] <= min(remaining, row["sim_steps"]) or
                    (outcome not in TERMINALS and
                     (outcome != "Probe Horizon" or row["steps"] != remaining))):
                raise ValueError("Invalid screening charge or outcome")
            spent += row["steps"]
            simulation += row["sim_steps"]
            calls += 1
            if outcome == "Probe Horizon":
                incomplete += 1
                break
            if checkpoint == cut:
                if outcome != "Collision":
                    break
            else:
                pool.append(dict(index=case["index"], previous=outcome))
    return dict(cut=cut, available=len(cases), attempted=attempted, incomplete=incomplete,
                episodes=calls, steps=spent, simulation_steps=simulation, pool=pool)


def screen(cfg, cut, cases, evaluate):
    """Use the same causal, budget-limited procedure for live and audited decisions."""
    spec = cfg["retention"]
    result = _pass(cfg, cut, cases, evaluate, spec["allowance"])
    if "confirm_cap" not in spec:
        return result
    targets = [scenario("train", cfg["seed"], "hard", p["index"])
               for p in result["pool"] if p["previous"] == "Arrived"]
    evidence = [dict(index=c["index"], trials=0, hits=0) for c in targets]
    rounds = []
    remaining = spec["confirm_cap"]
    for stream in range(1, spec["confirm_rounds"] + 1):
        report = _pass(cfg, cut, targets, evaluate, remaining, stream)
        rounds.append(report)
        remaining -= report["steps"]
        hits = {p["index"] for p in report["pool"] if p["previous"] == "Arrived"}
        for record in evidence[:report["attempted"] - report["incomplete"]]:
            record["trials"] += 1
            record["hits"] += int(record["index"] in hits)
        for key in ("steps", "episodes", "simulation_steps"):
            result[key] += report[key]
    result["confirmation"] = dict(steps=spec["confirm_cap"] - remaining, rounds=rounds,
                                  evidence=evidence, complete=all(e["trials"] == spec["confirm_rounds"]
                                                                  for e in evidence))
    return result


class Retention(Schedule):
    """Keep new traffic on the B0 sequence. Rehearsal uses a separate episode ID."""

    def __init__(self, cfg):
        super().__init__("hard", cfg["curriculum_seed"], cfg["steps"])
        self.spec = cfg["retention"]
        self.matched = cfg["method"] in BRANCHABLE
        self.by_step = cfg["method"] in STEP_METHODS
        if self.spec != protocol(cfg["method"], cfg["steps"], cfg["interval"]):
            raise ValueError("Incompatible retention protocol")
        self.memory = dict(cut=None, since=0, fresh=0, rehearsals=0, regressions=0,
                           rehearsal_steps=0, remaining=0, pool=[])

    def refresh(self, report):
        m = self.memory
        cuts = self.spec["cuts"]
        index = 0 if m["cut"] is None else cuts.index(m["cut"]) + 1
        if (index >= len(cuts) or report["cut"] != cuts[index] or
                not 0 <= report["steps"] <= self.spec["allowance"] + self.spec.get("confirm_cap", 0)):
            raise ValueError("Out-of-order or over-budget screening")
        pool = report["pool"]
        if (len({p["index"] for p in pool}) != len(pool) or
                any(not 0 <= p["index"] < m["fresh"] or p["previous"] not in TERMINALS for p in pool)):
            raise ValueError("Unknown or duplicate training source")
        self.probe_steps += report["steps"]
        m.update(cut=cuts[index], since=0, remaining=len(pool) * self.spec["slots_per_case"],
                 pool=[dict(p, uses=0) for p in pool])
        if self.by_step:
            self.rng.shuffle(m["pool"])
            for entry in m["pool"]:
                entry.update(used=0, completed=0, natural=0, arrivals=0, confidence=1.0)
            if "confirm_cap" in self.spec:
                step_budget.assign_confidence(self.spec, m["pool"], report)
            count = sum(step_budget.category(p) for p in pool)
            target = regression_quota(self.spec, len(pool), count)
            m["step_budget"] = step_budget.allocation(self.spec, len(pool), target)
            m["remaining"] = sum(m["step_budget"]["target"])
        elif self.matched and m["remaining"]:
            self.rng.shuffle(m["pool"])
            for entry in m["pool"]:
                entry.update(completed=0, severity=0)
            count = sum(p["previous"] == "Arrived" for p in pool)
            extra = regression_quota(self.spec, len(pool), count) - count
            m["second_pass"] = [True] * extra + [False] * (len(pool) - extra)
            self.rng.shuffle(m["second_pass"])

    def distribution(self):
        if self.matched:
            raise ValueError("Matched methods use fixed quotas")
        active = [p for p in self.memory["pool"] if p["uses"] < self.spec["max_uses"]]
        weights = [self.spec["regression_weight"] if p["previous"] == "Arrived" else 1 for p in active]
        total = sum(weights)
        return active, [w / total for w in weights]

    def _choose(self):
        if self.by_step:
            return step_budget.choose(self.spec, self.memory)
        if not self.matched:
            active, probabilities = self.distribution()
            return active[int(self.rng.choice(len(active), p=probabilities))]
        m = self.memory
        pool, i = m["pool"], m["rehearsals"]
        if i < len(pool):
            return pool[i]
        regression = m["second_pass"][i - len(pool)]
        active = [p for p in pool if (p["previous"] == "Arrived") == regression
                  and p["uses"] < self.spec["max_uses"]]

        def priority(entry):
            severity = 0
            if regression and self.spec["feedback"]:
                severity = entry["severity"] / entry["completed"]
            return -severity, entry["uses"]

        return min(active, key=priority)

    def charge_rehearsal(self, case, steps):
        if self.by_step:
            step_budget.charge(self.spec, self.memory, case, steps)
        self.memory["rehearsal_steps"] += steps

    def finish_rehearsal(self, case, outcome):
        if not self.matched:
            return
        m = self.memory
        entry = next((p for p in m["pool"] if p["index"] == case["index"]), None)
        if (not entry or case["cut"] != m["cut"] or entry["completed"] + 1 != entry["uses"]
                or (outcome not in TERMINALS and not (self.by_step and outcome == step_budget.LIMIT))):
            raise ValueError("Invalid rehearsal result")
        if outcome == step_budget.LIMIT:
            if step_budget.remaining(self.spec, m["step_budget"], entry) != 0:
                raise ValueError("Premature budget truncation")
            m["step_budget"]["truncated"][step_budget.category(entry)] += 1
        entry["completed"] += 1
        if self.by_step and outcome != step_budget.LIMIT:
            entry["natural"] += 1
            entry["arrivals"] += int(outcome == "Arrived")
        if self.spec["feedback"]:
            entry["severity"] += self.spec["feedback"][outcome]

    def next_case(self, seed, episode):
        m = self.memory
        self.next_level()
        m["since"] += 1
        if m["remaining"] and m["since"] % self.spec["every"] == 0:
            entry = self._choose()
            entry["uses"] += 1
            if not self.by_step:
                m["remaining"] -= 1
            m["rehearsals"] += 1
            regression = entry["previous"] == "Arrived"
            m["regressions"] += int(regression)
            case = dict(scenario("train", seed, "hard", entry["index"]),
                        rehearsal=episode, cut=m["cut"], regression=regression)
            if self.by_step:
                case["rehearsal_limit"] = step_budget.remaining(self.spec, m["step_budget"], entry)
            return case
        case = scenario("train", seed, "hard", m["fresh"])
        m["fresh"] += 1
        return case

    def exposure(self):
        m = self.memory
        return {k: m[k] for k in ("fresh", "rehearsals", "regressions", "rehearsal_steps")}
