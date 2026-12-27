"""Paired second exposures with a shared natural Hard prefix and an action cap."""

import hashlib

import numpy as np

from .audit import require
from .records import scenario
from .schedule import Schedule
from .stage4h4a import START, TOLERANCE
from .train import TrainingEpisodes

ARMS = ("hard", "replay", "fresh")


class ExposureSchedule(Schedule):
    """Only choose a new case at reset. An open prefix episode can finish naturally."""

    def __init__(self, arm, cfg, pairs):
        super().__init__("hard", cfg["curriculum_seed"], cfg["steps"])
        require(arm in ARMS and 0 < cfg["prefix"] < self.budget and
                0 < cfg["second_steps"] < self.budget - cfg["prefix"], "Invalid exposure budget")
        require(len(pairs) == cfg["first_cases"] > 0, "Incomplete first pass")
        self.arm, self.pairs, self.cfg = arm, pairs, cfg
        self.memory = dict(background=0, first=0, second=0, used=0, finished=0)

    def next_case(self, seed, episode):
        state = self.memory
        require(seed == self.cfg["seed"] and episode == self.episodes["hard"], "Seed or episode drift")
        self.episodes["hard"] += 1
        if self.spent >= self.cfg["prefix"] and self.arm != "hard":
            if state["first"] < len(self.pairs):
                i = state["first"]
                state["first"] += 1
                return dict(self.pairs[i]["a"], role="first", pair=i)
            left = self.cfg["second_steps"] - state["used"]
            if left > 0:
                i = state["second"]
                require(i < len(self.pairs), "Second exposure pool exhausted before step cap")
                pair = self.pairs[i]
                state["second"] += 1
                # Keep A's complete delay stream in both arms. Only traffic/behavior change.
                case = pair["a" if self.arm == "replay" else "b"]
                return dict(case, delay=pair["a"]["delay"], role="second", pair=i,
                            rehearsal=1, rehearsal_limit=left)
        i = state["background"]
        require(i < START, "Background entered the matching pool")
        state["background"] += 1
        return dict(scenario("train", seed, "hard", i), role="background")

    def charge_rehearsal(self, case, steps):
        require(case["pair"] == self.memory["second"]-1 and
                0 < steps <= self.cfg["second_steps"] - self.memory["used"], "Second step overrun")
        self.memory["used"] += steps

    def finish_rehearsal(self, case, outcome):
        require(case["pair"] == self.memory["finished"], "Out-of-order second exposure")
        self.memory["finished"] += 1


def select_pairs(pool, records, count):
    """Materialize only the first shuffled pairs. Keep native seeds for auditing."""
    selected = []
    for pair in pool["pairs"][:count]:
        a, b = pair["a"], pair["b"]
        gap = abs(pool["scores"][a] - pool["scores"][b])
        require(gap <= TOLERANCE and records[a]["observation"] != records[b]["observation"],
                "Changed score or identical observation")
        selected.append(dict(a=records[a]["case"], b=records[b]["case"],
                             band=pair["band"], gap=gap, first_hash=records[a]["observation"],
                             fresh_hash=records[b]["observation"]))
    require(len({p[k]["sumo"] for p in selected for k in ("a", "b")}) == 2*count, "Reused candidate")
    return selected


class CheckedEpisodes(TrainingEpisodes):
    """Check reset identity and the actual sampled delay prefix during training and restore."""

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.case["role"] == "natural":
            require(hashlib.sha256(obs.tobytes()).hexdigest() == self.case["first_hash"],
                    "Changed natural replay observation")
        elif self.case["role"] != "background":
            pair = self.schedule.pairs[self.case["pair"]]
            field = "first_hash" if self.case["sumo"] == pair["a"]["sumo"] else "fresh_hash"
            require(hashlib.sha256(obs.tobytes()).hexdigest() == pair[field], "Different first observation")
        self.delays = np.random.RandomState(self.case["delay"])
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        require(info["sampled_delay"] == self.delays.randint(0, 21) and not info["intervened"],
                "Delay drift or controller intervention")
        return obs, reward, done, truncated, info
