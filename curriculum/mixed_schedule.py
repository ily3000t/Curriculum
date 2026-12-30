"""Schedule fixed source budgets at episode boundaries, without using the learner RNG."""

from .audit import require
from .scenario_pools import ScenarioPool, Source
from .stage4h4a import BANDS
from .stage5a1 import MAX_EPISODE, MODES
from .stratified_traffic import StratifiedSchedule, apportion


def needs_practice(mode, t, start, pivot, end, used, total, bound=MAX_EPISODE):
    """Exact integer comparison against the target cumulative curve at this reset."""
    require(mode in MODES and start < pivot < end and start <= t <= end
            and 0 <= used <= total and 0 <= t-start-used <= end-start-total,
            "Infeasible training counters")
    if used == total:
        return False
    if end-t-(total-used) < bound:
        return True  # avoid interrupting a new background episode at the training limit
    half = total//2
    if mode == "cycle":
        return used < half or t >= pivot
    if mode == "continuous":
        return used*(end-start) < total*(t-start)
    if t < pivot:
        return used*(pivot-start) < half*(t-start)
    return (used-half)*(end-pivot) < (total-half)*(t-pivot)


def next_source(h, paired, h_limit, pair_limit, paired_source):
    require(paired_source in (Source.TRANSFER, Source.REPEAT) and 0 <= h <= h_limit
            and 0 <= paired <= pair_limit and h+paired < h_limit+pair_limit, "Exhausted dose")
    if h < h_limit and (paired == pair_limit or h*pair_limit <= paired*h_limit):
        return Source.HISTORY
    return paired_source


class MixedSchedule(StratifiedSchedule):
    """TrainingEpisodes-compatible scheduler. Mutable cursors live entirely in recovery.memory."""

    def __init__(self, mode, cfg, *, history_steps=None, paired_source=Source.TRANSFER):
        require(mode in MODES and isinstance(paired_source, Source)
                and paired_source in (Source.TRANSFER, Source.REPEAT), "Unknown schedule or partner")
        super().__init__("fresh" if paired_source is Source.TRANSFER else "replay", cfg)
        self.mode, self.partner = mode, paired_source
        self.pool = ScenarioPool.from_config(cfg)
        self.queues = self.pool.queues()
        self.total = cfg["second_steps"]
        self.h_limit = self.total//2 if history_steps is None else history_steps
        require(type(self.h_limit) is int and 0 <= self.h_limit <= self.total
                and cfg["prefix"] < cfg["pivot"] < self.budget, "Invalid mixture")
        self.p_limit = self.total-self.h_limit
        self.limits = (apportion(self.p_limit, cfg["second_by_band"])
                       if self.p_limit else dict.fromkeys(BANDS, 0))

    def next_case(self, seed, episode):
        state = self.memory
        require(seed == self.cfg["seed"] and episode == self.episodes["hard"] and
                state["active"] is None, "Unexpected episode reset")
        if state["first"] < len(self.pairs):
            # Leave the Hard fork unchanged and match the 4K first round byte for byte.
            case = super().next_case(seed, episode)
            if case["role"] == "first":
                i = state["first"]-1
                require(case == self.pool.case(Source.FIRST, i, completed=i), "Changed first encounter")
            return case
        if "mix" not in state:
            require(state["background"] == self.pool.background_start and
                    self.spent+self.total < self.budget and self.spent < self.cfg["pivot"]
                    and not any(state["used"].values()) and not any(state["finished"].values()),
                    "Invalid end of the common prefix")
            state["mix"] = dict(start=self.spent, history_used=0, history_count=0,
                                rule=[self.mode, self.h_limit, self.partner.value])
        mix = state["mix"]
        require(mix["rule"] == [self.mode, self.h_limit, self.partner.value], "Changed mixture on restore")
        h, p = mix["history_used"], sum(state["used"].values())
        if not needs_practice(self.mode, self.spent, mix["start"], self.cfg["pivot"],
                              self.budget, h+p, self.total):
            case = self.pool.case(Source.NEW, state["background"])
            state["background"] += 1
        else:
            source = next_source(h, p, self.h_limit, self.p_limit, self.partner)
            if source is Source.HISTORY:
                pos, left = mix["history_count"], self.h_limit-h
            else:
                for _ in BANDS:
                    band = BANDS[state["cursor"]]
                    state["cursor"] = (state["cursor"]+1) % len(BANDS)
                    left = self.limits[band]-state["used"][band]
                    if left > 0:
                        rank = state["finished"][band]
                        require(rank < len(self.queues[band]), "Pair queue exhausted in "+band)
                        pos = self.queues[band][rank]
                        break
                else:
                    raise ValueError("Band quotas exhausted before total")
            case = self.pool.case(source, pos, completed=state["first"], limit=left)
            state["active"] = dict(case)
        self.episodes["hard"] += 1
        return case

    def charge_rehearsal(self, case, steps):
        state = self.memory
        require(case == state["active"] and type(steps) is int and steps > 0, "Unexpected charge")
        if case["role"] == "natural":
            target, key, cap = state["mix"], "history_used", self.h_limit
        else:
            key = self.pool.pairs[case["pair"]].band
            target, cap = state["used"], self.limits[key]
        require(target[key]+steps <= cap, "Rehearsal quota exceeded")
        target[key] += steps

    def finish_rehearsal(self, case, outcome):
        state = self.memory
        require(state["active"] == case, "Mismatched episode end")
        if case["role"] == "natural":
            state["mix"]["history_count"] += 1
        else:
            state["finished"][self.pool.pairs[case["pair"]].band] += 1
        state["active"] = None
