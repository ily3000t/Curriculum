"""Pause after a completed episode, without restarting the queue or the layer cursor."""

import argparse
from pathlib import Path

from . import stage4k1 as k1
from .audit import lines, require
from .natural_replay import NaturalSchedule, check_unused_strata
from .records import ROOT, digest, experiment, scenario, write_json
from .stage4h4a import START
from .stratified_traffic import StratifiedSchedule


def waiting(cfg, spent, used):
    return cfg["half"] <= used < cfg["second_steps"] and spent < cfg["pivot"]


def background(schedule, seed):
    idx = schedule.memory["background"]
    require(idx < START, "Entered candidate stream")
    schedule.memory["background"] += 1
    schedule.episodes["hard"] += 1
    return dict(scenario("train", seed, "hard", idx), role="background")


class PairedCycle(StratifiedSchedule):
    def next_case(self, seed, episode):
        state = self.memory
        if waiting(self.cfg, self.spent, sum(state["used"].values())):
            require(seed == self.cfg["seed"] and episode == self.episodes["hard"]
                    and state["active"] is None, "Invalid pause")
            return background(self, seed)
        return super().next_case(seed, episode)


class NaturalCycle(NaturalSchedule):
    def next_case(self, seed, episode):
        state, cfg = self.memory, self.cfg
        if "first" in state:
            check_unused_strata(state, episode)
            require(self.spent > cfg["prefix"], "Open fork episode not completed")
            state = self.memory = dict(background=episode, finished=0, active=None, used=0)
        require(seed == cfg["seed"] and episode == self.episodes["hard"]
                and state["active"] is None, "Invalid reset")
        left = cfg["replay_steps"]-state["used"]
        if self.spent < cfg["prefix"] or not left or waiting(cfg, self.spent, state["used"]):
            return background(self, seed)
        require(state["finished"] < len(self.history), "History exhausted")
        entry = self.history[state["finished"]]
        i = entry["index"]
        last = cfg["background_start"]-1
        require(last-cfg["window"] <= i < last, "Outside frozen history")
        state["active"] = i
        self.episodes["hard"] += 1
        return dict(scenario("train", seed, "hard", i), role="natural", rehearsal=1,
                    first_hash=entry["first_hash"], rehearsal_limit=left)


def schedule(arm, cfg):
    require(arm in k1.ARMS, "Unregistered arm")
    return (NaturalCycle if arm == "natural" else PairedCycle)(arm, cfg)


def historical(cfg, arm):
    if arm == "natural" and cfg["pilot"]:
        return ROOT/"runs"/cfg["source"]/"hard"
    return ROOT/"runs"/cfg["natural_source" if arm == "natural" else "source"]/arm


def dry_run(cfg, arm):
    """Insert a synthetic gap only. All episode costs and identities come from original journals."""
    old = lines(historical(cfg, arm)/"training.jsonl")
    s = schedule(arm, cfg)
    phases = [{}, {}]
    offset = 0
    for i, (start, end) in enumerate(zip(old[::2], old[1::2])):
        case = s.next_case(cfg["seed"], i+offset)
        if case["role"] == "background" and start["case"]["role"] != "background":
            require(not offset and s.spent < cfg["pivot"], "Multiple or late pauses")
            pause = s.spent
            s.control["hard"] += cfg["pivot"]+1-s.spent
            offset += 1
            case = s.next_case(cfg["seed"], i+offset)
        require(case == start["case"], "Different ordering, dose, delay or identity")
        if case.get("rehearsal"):
            key = "history" if arm == "natural" else cfg["pairs"][case["pair"]]["band"]
            phase = phases[offset]
            phase[key] = phase.get(key, 0)+end["steps"]
            s.charge_rehearsal(case, end["steps"])
            s.finish_rehearsal(case, end["outcome"])
        s.control["hard"] += end["steps"]
        if sum(sum(p.values()) for p in phases) == cfg["second_steps"]:
            break
    target = {"history": cfg["second_steps"]} if arm == "natural" else cfg["second_by_band"]
    require(offset and cfg["half"] <= sum(phases[0].values()) < cfg["second_steps"]
            and s.spent < cfg["steps"] and all(set(p) == set(target) for p in phases)
            and all(sum(p[b] for p in phases) == target[b] for b in target), "Incomplete two periods")
    return dict(block1_end=pause, counts=phases)


def run(reg):
    bank = k1.registered(reg)
    with experiment("stage4k3-order", dict(k1.plan(), registration=digest(reg/"run.json")),
                    k1.previous.panel.panel(), deviations=[
                        "Journal replay with a synthetic hiatus to pivot+1. No learning or prediction."
                    ]) as (d, meta):
        meta["command"]["simulation_argv"] = []
        write_json(d/"run.json", meta)
        out = {f"{s}-{a}": dry_run(bank[str(s)]["config"], a)
               for s in k1.DEV.seeds for a in k1.ARMS}
        write_json(d/"summary.json", out)
        for arm in k1.ARMS:
            x = [sum(r["counts"][0].values()) for k, r in out.items() if k.endswith(arm)]
            print(arm, len(x), min(x), max(x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration", type=Path)
    run(parser.parse_args().registration)
