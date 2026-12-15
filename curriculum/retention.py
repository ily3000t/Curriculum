"""Training-only collision screening and bounded Hard scenario rehearsal."""

from .darom import TERMINALS
from .records import scenario
from .schedule import Schedule

RETENTION = ("m1", "m2")


def protocol(method, steps, interval):
    if method not in RETENTION or steps != 4 * interval or interval <= 100:
        raise ValueError("Retention requires four equal intervals longer than SAC warmup")
    # Even in a scaled smoke run the second window must not reuse the first.
    return dict(cuts=[2 * interval, 3 * interval], window=min(interval - steps // 20, 10_000),
                allowance=steps // 20, every=10, slots_per_case=2, max_uses=4,
                regression_weight=2 if method == "m2" else 1)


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


def screen(cfg, cut, cases, evaluate):
    """Use the same causal, budget-limited procedure for live and audited decisions."""
    spec = cfg["retention"]
    if cut not in spec["cuts"] or len({c["sumo"] for c in cases}) != len(cases):
        raise ValueError("Invalid screening round")
    pool = []
    spent = simulation = calls = attempted = incomplete = 0
    for case in cases:
        if spent == spec["allowance"]:
            break
        if case != scenario("train", cfg["seed"], "hard", case["index"]):
            raise ValueError("Invalid training source")
        attempted += 1
        for checkpoint in (cut, cut - cfg["interval"]):
            remaining = spec["allowance"] - spent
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


class Retention(Schedule):
    """Keep new traffic on the B0 sequence. Rehearsal uses a separate episode ID."""

    def __init__(self, cfg):
        super().__init__("hard", cfg["curriculum_seed"], cfg["steps"])
        self.spec = cfg["retention"]
        if self.spec != protocol(cfg["method"], cfg["steps"], cfg["interval"]):
            raise ValueError("Incompatible retention protocol")
        self.memory = dict(cut=None, since=0, fresh=0, rehearsals=0, regressions=0,
                           rehearsal_steps=0, remaining=0, pool=[])

    def refresh(self, report):
        m = self.memory
        expected = self.spec["cuts"][0] if m["cut"] is None else self.spec["cuts"][1]
        if (report["cut"] != expected or m["cut"] == expected or
                not 0 <= report["steps"] <= self.spec["allowance"]):
            raise ValueError("Out-of-order or over-budget screening")
        pool = report["pool"]
        if (len({p["index"] for p in pool}) != len(pool) or
                any(not 0 <= p["index"] < m["fresh"] or p["previous"] not in TERMINALS for p in pool)):
            raise ValueError("Unknown or duplicate training source")
        self.probe_steps += report["steps"]
        m.update(cut=expected, since=0, remaining=len(pool) * self.spec["slots_per_case"],
                 pool=[dict(p, uses=0) for p in pool])

    def distribution(self):
        active = [p for p in self.memory["pool"] if p["uses"] < self.spec["max_uses"]]
        weights = [self.spec["regression_weight"] if p["previous"] == "Arrived" else 1 for p in active]
        total = sum(weights)
        return active, [w / total for w in weights]

    def next_case(self, seed, episode):
        m = self.memory
        self.next_level()
        m["since"] += 1
        if m["remaining"] and m["since"] % self.spec["every"] == 0:
            active, probabilities = self.distribution()
            entry = active[int(self.rng.choice(len(active), p=probabilities))]
            entry["uses"] += 1
            m["remaining"] -= 1
            m["rehearsals"] += 1
            regression = entry["previous"] == "Arrived"
            m["regressions"] += int(regression)
            return dict(scenario("train", seed, "hard", entry["index"]),
                        rehearsal=episode, cut=m["cut"], regression=regression)
        case = scenario("train", seed, "hard", m["fresh"])
        m["fresh"] += 1
        return case

    def exposure(self):
        m = self.memory
        return {k: m[k] for k in ("fresh", "rehearsals", "regressions", "rehearsal_steps")}
