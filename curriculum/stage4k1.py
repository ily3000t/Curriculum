"""Freeze the 4K development comparisons and bind every fork, pair and historical order."""

import argparse
from pathlib import Path

from . import stage4i1 as previous, stage4h4c, natural_replay
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .matched_audit import load_state
from .provenance import audit
from .records import ROOT, digest, experiment, write_json

ARMS = ("natural", "replay", "fresh")
PILOT = 617
PURPOSE = "stage4k1-registration"
PILOT_DIR = ROOT/"runs/20261224T123950.112430Z-stage4h4c-trial"
HISTORY = ROOT/"runs/20261228T170241.704462Z-stage4i5-analysis"
DOC = ROOT/"docs/stage-4k.md"


def plan():
    require(digest(HISTORY/"run.json") == "639826a04d9fad41745a9f72488286e35f686f91d7cf9aee4947a055d8a41ffe"
            and audit(HISTORY) == DEV.cases and read(HISTORY/"scenarios.json") == previous.panel.panel()
            and (HISTORY/"paired.csv").read_text() == (ROOT/"summaries/stage-4i5.csv").read_text(),
            "Changed 4I reference")
    rules = previous.configuration()["rules"]
    rules.update(primary=[a+"_cycle-"+a for a in ARMS], comparators=[
        "fresh_cycle-replay_cycle", *[a+"_cycle-hard" for a in ARMS]],
        interaction="(fresh_cycle-replay_cycle)-(fresh-replay)")
    return dict(seed=rules["bootstrap_seed"], device="cpu", evaluation=rules, protocol=digest(DOC),
                seeds=list(DEV.seeds), jobs=[f"{s}-{a}" for s in DEV.seeds for a in ARMS],
                grid=list(DEV.grid), extra=["block1", "block2", "175000", "paired-first-A"],
                prefix=DEV.fork, new_controls=2400000, pilot=PILOT, order_seed=DEV.order_seed,
                history=digest(HISTORY/"run.json"), sources=read(previous.INDEX))


def bind(seed, verify=True):
    paths = previous.sources()
    key = str(seed)
    if seed == PILOT:
        d = PILOT_DIR
        expected = "2528197e0877bde29cb9fb37fd550c6febbf11c43cb47be1c785c334f3f4da27"
    else:
        require(seed in DEV.seeds, "Unregistered seed")
        q = read(paths[2]/"queue.json")
        d = ROOT/"runs"/q["runs"][key]
        expected = q["evidence"][key]["manifest_sha256"]
    m = read(d/"run.json")
    require(digest(d/"run.json") == expected and audit(d) > 0, "Different fork source")
    original = m["config"]["resolved"]
    if seed != PILOT:
        DEV.check_trial(original)
    if verify:
        require(stage4h4c.prepare({k: v for k, v in original.items()
                if k not in ("first_by_band", "second_by_band", "pairs", "pool")},
                read(d/"resets.json")) == original and
                digest(d/"resets.json") == m["config"]["resets_sha256"], "Pairing drift")
    cfg = {k: original[k] for k in ("seed", "steps", "prefix", "curriculum_seed", "grid",
           "save_every", "reset_steps", "sac", "gru", "delay_mode", "max_delay", "device", "backend",
           "safety", "pairs", "first_cases", "second_steps", "first_by_band", "second_by_band", "min_common")}
    cfg.update(window=cfg["first_cases"], order_seed=DEV.order_seed, replay_steps=cfg["second_steps"],
               half=cfg["second_steps"]//2, pivot=cfg["grid"][3],
               late=(cfg["grid"][3]+cfg["steps"])//2, source=d.name, pilot=seed == PILOT)
    ptr = m["jobs"]["hard"]["fork"]
    state = load_state(d/"hard", "fork", ptr)
    journal = lines(d/"hard"/"fork.jsonl")
    natural_replay.check_unused_strata(state["memory"], len(journal)//2+1)
    cfg["history"] = natural_replay.plan(cfg, journal, state)
    cfg["background_start"] = len(journal)//2+1
    require(cfg["seed"] == seed and len(cfg["pairs"]) == cfg["window"] and
            sum(cfg["second_by_band"].values()) == cfg["replay_steps"], "Changed budget")
    if seed != PILOT:
        natural = read(paths[6]/"queue.json")["verified"][key]
        f = ROOT/"runs"/natural["run"]
        require(digest(f/"run.json") == natural["sha256"] and
                read(f/"run.json")["config"]["resolved"]["order"] == cfg["history"],
                "Changed natural order")
        cfg["natural_source"] = f.name
    return dict(config=cfg, fork=ptr, manifest=expected, packages=digest(d/"requirements.txt"),
                environment=m["environment"], scenarios=m["config"]["scenario_file_hashes"])


def registered(path, full=False):
    m = read(path/"run.json")
    require(audit(path) == DEV.cases and m["purpose"] == PURPOSE and m["config"]["resolved"] == plan()
            and read(path/"scenarios.json") == previous.panel.panel(), "Registration changed")
    bank = read(path/"summary.json")
    if full:
        require(bank == {str(s): bind(s) for s in (PILOT, *DEV.seeds)}, "Source data changed")
    return bank


def run():
    with experiment(PURPOSE, plan(), previous.panel.panel(), deviations=[
            "Offline development registration only. Historical outcomes already inspected."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel, pilot=PILOT)
        write_json(directory/"run.json", meta)
        bank = {str(s): bind(s) for s in (PILOT, *DEV.seeds)}
        write_json(directory/"summary.json", bank)
        print("Bound 8 full forks and a disjoint engineering fork.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print("Verified", list(registered(args.verify, full=True)))
    else:
        run()
