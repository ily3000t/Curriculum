"""Exercise the frozen Cycle scheduler against recorded episodes without changing SAC or SUMO."""

from collections import Counter

from .audit import require
from .cycle_audit import episodes
from .mixed_schedule import MixedSchedule
from .stage4h4a import BANDS
from .stage5a1 import MAX_EPISODE
from .stage5a3 import identity
from .step_budget import LIMIT


def replay(cfg, records, history_steps, cumulative):
    """One dispatch per actual reset. Include the final, possibly empty open background episode."""
    s = MixedSchedule("cycle", cfg, history_steps=history_steps)
    usage, visits = Counter(), {b: [] for b in BANDS}
    first, h, windows = [], [], []
    reads = cuts = middle = 0
    for i, case, t, n, outcome in records:
        require(t == s.spent and case == s.next_case(cfg["seed"], i), "Changed timing, source or identity")
        require(0 <= n <= MAX_EPISODE and t+n <= cfg["steps"] and (outcome or t+n == cfg["steps"]),
                "Invalid recorded duration")
        role = case["role"]
        if role == "first":
            first.append(case["pair"])
        if role == "background" and t >= cfg["prefix"]:
            usage["E"] += n
        if case.get("rehearsal"):
            require(outcome and 0 < n <= case["rehearsal_limit"] and
                    (outcome != LIMIT or n == case["rehearsal_limit"]), "Unfinished or invalid rehearsal")
            if role == "second":
                pos = case["pair"]
                visits[s.pool.pairs[pos].band].append(pos)
                usage["B"] += n
            else:
                h.append(case["index"])
                usage["H"] += n
            if not windows or windows[-1][1] != t:
                windows.append([t, t])
            windows[-1][1] += n
            middle += max(0, min(t+n, cfg["pivot"])-t)
            cuts += int(outcome == LIMIT)
            reads += int(cumulative[t+n]-cumulative[t])
            s.charge_rehearsal(case, n)
            s.finish_rehearsal(case, outcome)
        s.control["hard"] += n
    require(s.spent == cfg["steps"] and first == list(range(cfg["first_cases"])) and
            s.memory["active"] is None and s.memory["used"] == s.limits
            and usage["H"] == s.h_limit and usage["B"] == s.p_limit
            and len(windows) == 2 and windows[0][0] == s.memory["mix"]["start"]
            and windows[0][1] < cfg["pivot"] <= windows[1][0]
            and s.total//2 <= middle < s.total//2+MAX_EPISODE
            and usage["E"] == cfg["steps"]-windows[0][0]-s.total, "Invalid cycle or dose")
    return dict(first_end=windows[0][0], first_stop=windows[0][1], restart=windows[1][0],
                last=windows[1][1], pivot=middle, E=usage["E"], H=usage["H"], B=usage["B"],
                H_cases=len(h), B_cases=sum(map(len, visits.values())), cuts=cuts, reads=reads,
                reads_per_slot=round(reads/s.total, 6)), visits, h


def history_projection(cfg, common, natural):
    """Use old Natural-Cycle lengths only as a capacity check after the common A round."""
    count = cfg["background_start"]+cfg["first_cases"]
    prefix = common[:count]
    require(len(prefix) == count and prefix[-1][1]["role"] == "first" and prefix[-1][-1],
            "Incomplete first round")
    require(not any(c["role"] == "first" for _, c, *_ in natural), "Unexpected first round in Natural-Cycle")
    old = {identity(c): (c, n, outcome) for _, c, _, n, outcome in natural[cfg["background_start"]:] if outcome}
    require(len(old) == len(natural)-cfg["background_start"]-1, "Repeated or incomplete historical case")
    s = MixedSchedule("cycle", cfg, history_steps=cfg["second_steps"])
    for i, case, t, n, outcome in prefix:
        require(case == s.next_case(cfg["seed"], i) and t == s.spent, "Changed common observations")
        s.control["hard"] += n
    result = list(prefix)
    while s.spent < cfg["steps"]:
        t, i = s.spent, s.episodes["hard"]
        c = s.next_case(cfg["seed"], i)
        require(identity(c) in old, "Missing recorded duration")
        source, n, outcome = old[identity(c)]
        # A censored H duration is usable only if exactly the same total quota ends there.
        require(source == c and (outcome != LIMIT or n == c.get("rehearsal_limit")),
                "Cannot extrapolate a censored history duration")
        if c["role"] == "natural":
            s.charge_rehearsal(c, n)
            s.finish_rehearsal(c, outcome)
        elif t+n > cfg["steps"]:
            n, outcome = cfg["steps"]-t, None
        require(n > 0, "Zero-duration projection")
        result.append((i, c, t, n, outcome))
        s.control["hard"] += n
    return result


def journal(rows, pointer):
    require(len(rows) % 2 and rows[-1]["case"]["role"] == "background", "Missing final background")
    return list(episodes(rows, pointer["active"]))
