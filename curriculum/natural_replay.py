"""Replay recent completed background traffic without screening or future labels."""

import hashlib

import numpy as np

from .audit import require
from .darom import TERMINALS
from .records import scenario
from .schedule import Schedule
from .stage4h4a import START

ARMS = ("hard", "natural")


def plan(cfg, journal, state):
    """Use only the audited shared fork. Observation hashes check identity, not rank."""
    seed, size = cfg["seed"], cfg["window"]
    n = len(journal)//2
    require(len(journal) == 2*n+1 and 0 < size <= n < START and
            state["steps"] == cfg["prefix"] and journal[-1]["case"] == state["active_case"] ==
            dict(scenario("train", seed, "hard", n), role="background"), "Invalid history or active episode")
    obs = state["buffer"]["observations"]
    starts, offset = [], 0
    for i, (row, end) in enumerate(zip(journal[:-1:2], journal[1::2], strict=True)):
        require(row["case"] == dict(scenario("train", seed, "hard", i), role="background")
                and end["index"] == i and end["outcome"] in TERMINALS and end["steps"] > 0,
                "Invalid completed background episode")
        starts.append(offset)
        offset += end["steps"]
    require(offset + len(state["actions"]) == len(obs) == cfg["prefix"], "Fork action mismatch")
    order = np.random.default_rng([cfg["order_seed"], seed]).permutation(size)
    result = []
    for j in order:
        i = n-size+int(j)
        first = obs[starts[i]].numpy().tobytes()
        result.append(dict(index=i, start=starts[i], first_hash=hashlib.sha256(first).hexdigest()))
    return result


class NaturalSchedule(Schedule):
    """Finish the active episode, spend an exact replay allocation, resume the new-case stream."""

    def __init__(self, arm, cfg):
        super().__init__("hard", cfg["curriculum_seed"], cfg["steps"])
        self.cfg, self.arm = cfg, arm
        self.history = cfg.get("history", [])
        require(arm in ARMS and 0 < cfg["prefix"] < self.budget-cfg["replay_steps"]
                and cfg["replay_steps"] > 0, "Invalid natural replay budget")
        if arm == "natural":
            require(len(self.history) == len({x["index"] for x in self.history}) == cfg["window"] > 0,
                    "Incomplete or repeated history")
        self.memory = dict(background=0, finished=0, active=None, used=0)

    def next_case(self, seed, episode):
        state = self.memory
        require(seed == self.cfg["seed"] and episode == self.episodes["hard"] and state["active"] is None,
                "Unexpected episode or unfinished replay")
        self.episodes["hard"] += 1
        left = self.cfg["replay_steps"]-state["used"]
        if self.arm == "natural" and self.spent >= self.cfg["prefix"] and left:
            pos = state["finished"]
            require(pos < len(self.history), "Replay budget exceeds available history")
            entry = self.history[pos]
            i = entry["index"]
            require(state["background"]-1-self.cfg["window"] <= i < state["background"]-1,
                    "Replay outside the completed fork window")
            state["active"] = i
            return dict(scenario("train", seed, "hard", i), role="natural", rehearsal=1,
                        first_hash=entry["first_hash"], rehearsal_limit=left)
        i = state["background"]
        require(i < START, "Background exceeded natural traffic range")
        state["background"] += 1
        return dict(scenario("train", seed, "hard", i), role="background")

    def charge_rehearsal(self, case, steps):
        state = self.memory
        require(state["active"] == case["index"] and 0 < steps <= self.cfg["replay_steps"]-state["used"],
                "Natural replay exceeded the remaining budget")
        state["used"] += steps

    def finish_rehearsal(self, case, outcome):
        require(self.memory["active"] == case["index"], "Unexpected replay termination")
        self.memory["finished"] += 1
        self.memory["active"] = None


def check_unused_strata(memory, background):
    zero = dict(low=0, middle=0, high=0)
    require(memory == dict(background=background, first=0, cursor=0, active=None,
                           used=zero, finished=zero), "Expected a pristine Hard fork before intervention")


class HistoricalNaturalSchedule(NaturalSchedule):
    """Keep the original fork intact through restore and convert only its unused counters."""

    def next_case(self, seed, episode):
        if "first" in self.memory:
            check_unused_strata(self.memory, episode)
            require(self.arm == "natural" and self.spent > self.cfg["prefix"],
                    "Finish the fork's open episode before changing schedules")
            self.memory = dict(background=episode, finished=0, active=None, used=0)
        return super().next_case(seed, episode)
