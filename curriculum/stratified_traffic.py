"""Natural-risk quotas for the controlled second encounter in 4H.4C."""

from .audit import require
from .matched_traffic import ARMS, CheckedEpisodes, select_pairs
from .records import scenario
from .schedule import Schedule
from .stage4h4a import BANDS, START, analyze_pool


def apportion(total, weights):
    """Largest remainder, with ties resolved in the frozen BANDS order."""
    require(set(weights) == set(BANDS) and min(weights.values()) > 0 and total > 0,
            "Missing risk stratum or empty quota")
    mass = sum(weights.values())
    counts = {b: total * weights[b] // mass for b in BANDS}
    order = sorted(BANDS, key=lambda b: total * weights[b] % mass, reverse=True)
    for b in order[:total - sum(counts.values())]:
        counts[b] += 1
    require(min(counts.values()) > 0, "A risk stratum would receive no exposure")
    return counts


def design(cfg, rows):
    pool, report = analyze_pool(rows, cfg["matching"], cfg["seed"])
    require(report["passed"], "Insufficient matching coverage")
    weights = {b: report["groups"][b]["candidates"] for b in BANDS}
    counts = apportion(cfg["first_cases"], weights)
    limits = apportion(cfg["second_steps"], weights)
    queues = {b: [p for p in pool["pairs"] if p["band"] == b] for b in BANDS}
    require(all(len(queues[b]) >= counts[b] for b in BANDS), "Insufficient pairs in a stratum")
    # Keep the frozen shuffle inside each band. Every first round visits all bands.
    selected = [queues[b][i] for i in range(max(counts.values())) for b in BANDS if i < counts[b]]
    pairs = select_pairs(dict(pool, pairs=selected), rows, len(selected))
    return dict(first_by_band=counts, second_by_band=limits, pairs=pairs, pool=report)


class StratifiedSchedule(Schedule):
    """Charge actual transitions per band. No borrowing or resampling when a band runs out."""

    def __init__(self, arm, cfg):
        super().__init__("hard", cfg["curriculum_seed"], cfg["steps"])
        self.arm, self.cfg, self.pairs = arm, cfg, cfg["pairs"]
        self.queues = {b: [i for i, p in enumerate(self.pairs) if p["band"] == b] for b in BANDS}
        limits = cfg["second_by_band"]
        require(arm in ARMS and 0 < cfg["prefix"] < self.budget - cfg["second_steps"]
                and len(self.pairs) == cfg["first_cases"] and sum(limits.values()) == cfg["second_steps"]
                and all(len(self.queues[b]) == cfg["first_by_band"][b] > 0 and limits[b] > 0
                        for b in BANDS), "Invalid stratified intervention")
        self.memory = dict(background=0, first=0, cursor=0, active=None,
                           used=dict.fromkeys(BANDS, 0), finished=dict.fromkeys(BANDS, 0))

    def next_case(self, seed, episode):
        state = self.memory
        require(seed == self.cfg["seed"] and episode == self.episodes["hard"]
                and state["active"] is None, "Unexpected reset")
        self.episodes["hard"] += 1
        if self.arm != "hard" and self.spent >= self.cfg["prefix"]:
            i = state["first"]
            if i < len(self.pairs):
                state["first"] += 1
                return dict(self.pairs[i]["a"], role="first", pair=i)
            for _ in BANDS:
                b = BANDS[state["cursor"]]
                state["cursor"] = (state["cursor"] + 1) % len(BANDS)
                left = self.cfg["second_by_band"][b] - state["used"][b]
                if left:
                    pos = state["finished"][b]
                    require(pos < len(self.queues[b]), "Second exposure exhausted in "+b)
                    i = state["active"] = self.queues[b][pos]
                    pair = self.pairs[i]
                    traffic = pair["a" if self.arm == "replay" else "b"]
                    return dict(traffic, role="second", pair=i, delay=pair["a"]["delay"],
                                rehearsal=1, rehearsal_limit=left)
        i = state["background"]
        require(i < START, "Background entered the matching pool")
        state["background"] += 1
        return dict(scenario("train", seed, "hard", i), role="background")

    def charge_rehearsal(self, case, steps):
        b = self.pairs[case["pair"]]["band"]
        used = self.memory["used"]
        require(self.memory["active"] == case["pair"] and
                0 < steps <= self.cfg["second_by_band"][b] - used[b], "Second step overrun")
        used[b] += steps

    def finish_rehearsal(self, case, outcome):
        require(self.memory["active"] == case["pair"], "Unexpected second exposure end")
        self.memory["finished"][self.pairs[case["pair"]]["band"]] += 1
        self.memory["active"] = None


class MeteredEpisodes(CheckedEpisodes):
    """Validate the SUMO accounting assumptions at each reset and action, including restore."""

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        require(self.env.session.steps == self.schedule.cfg["reset_steps"], "Changed reset cost")
        return result

    def step(self, action):
        before = self.env.session.steps
        result = super().step(action)
        require(self.env.session.steps == before + 1, "Unexpected simulator cost per action")
        return result
