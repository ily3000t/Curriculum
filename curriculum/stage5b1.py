"""5B.1. Frozen Fresh-Cycle probes on training A with unused B at the pivot."""

import argparse
from pathlib import Path

import numpy as np

from . import stage4h4d as evaluator, stage4k1, stage5a2 as pools, stage5a3 as schedules
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .initial_risk import predict
from .model import checkpoint_info
from .provenance import audit
from .records import ROOT, digest
from .source_controls import journal, replay
from .stage4h4a import BANDS, START
from .stage5a7 import queue

PURPOSE = "stage5b1-training-probes"
ARM = "fresh_cycle"
PLAN = ROOT/"docs/stage-5b1.md"
FEATURES = ("visible", "target_count", "target_front_seen", "target_front_dx",
            "target_rear_seen", "target_rear_dx")


def candidates(pairs, completed, used):
    """The suffix is unknown at selection time. Keep the original order within each band."""
    require(list(completed) == list(range(len(pairs))) and len(set(used)) == len(used)
            and set(used) <= set(completed), "Invalid first round or repeated B")
    for b in BANDS:
        taken = [i for i in used if pairs[i]["band"] == b]
        require(taken == [i for i, p in enumerate(pairs) if p["band"] == b][:len(taken)],
                "Reordered B within a risk band")
    return [i for i in completed if i not in used]


def inputs(seed, src, entry):
    d = pools.RUNS/entry["run"]
    m = read(d/"run.json")
    cfg = src["config"]
    trial, job = m["config"]["resolved"], m["job"]
    path = d/ARM
    require(audit(d) > 0 and digest(d/"run.json") == entry["sha256"] and trial["arm"] == "fresh"
            and all(trial[k] == v for k, v in cfg.items()) and cfg["seed"] == seed
            and trial["source_sha256"] == src["manifest"] and trial["fork"] == src["fork"]
            and digest(path/"training.jsonl") == job["end"]["ledger"], "Wrong Fresh-Cycle trial")
    records = journal(lines(path/"training.jsonl"), job["end"])
    # Audit the complete old schedule. Eligibility below uses only the pre-pivot prefix.
    ref, _, _ = replay(cfg, records, 0, range(cfg["steps"]+1))
    events = job["events"]
    require([ref[k] for k in ("first_end", "first_stop", "restart", "last")] ==
            [events[k] for k in ("begin1", "block1", "begin2", "block2")], "Changed cycle windows")
    first = {c["pair"]: out for _, c, t, _, out in records if c["role"] == "first" and t < cfg["pivot"]}
    prior = [c["pair"] for _, c, t, _, _ in records if c["role"] == "second" and t < cfg["pivot"]]
    later = {c["pair"]: n for _, c, t, n, _ in records if c["role"] == "second" and t >= cfg["pivot"]}
    pairs = cfg["pairs"]
    selected = candidates(pairs, first, prior)
    require(set(later) <= set(selected) and sum(later.values()) == DEV.replay_steps-ref["pivot"],
            "Changed second practice")
    original = pools.RUNS/cfg["source"]
    old = read(original/"run.json")
    require(digest(original/"run.json") == src["manifest"] and
            digest(original/"resets.json") == old["config"]["resets_sha256"], "Changed reset features")
    matching = old["config"]["resolved"]["matching"]
    resets = read(original/"resets.json")
    risk = predict(matching["model"], [r["features"] for r in resets])
    info, cases = [], []
    for i in selected:
        p = pairs[i]
        j = p["a"]["index"]-START
        row = resets[j]
        require(row["case"] == p["a"] and p["a"]["split"] == "train" and row["observation"] == p["first_hash"]
                and BANDS[np.searchsorted(matching["threshold"], risk[j], side="right")] == p["band"],
                "Different training A or risk band")
        cases.append(dict(p["a"], phase="stage5b1", pair=i))
        info.append(dict(seed=seed, pair=i, band=p["band"], risk=float(risk[j]),
                         train_success=int(first[i] == "Arrived"), later_steps=later.get(i, 0),
                         **{k: row["features"][k] for k in FEATURES}))
    return m, cases, info


def prepare():
    require(digest(pools.REG/"run.json") == pools.REG_SHA, "Changed registry")
    registry = stage4k1.registered(pools.REG)
    trials = queue(schedules.QUEUE, schedules.QUEUE_SHA)
    jobs, training, groups, initial, data = {}, {}, {}, {}, {}
    for seed in DEV.seeds:
        key = str(seed)
        src, entry = registry[key], trials[key+"-fresh"]
        meta, cases, data[seed] = inputs(seed, src, entry)
        group = "eligible-"+key
        groups[group] = cases
        for case in cases:
            initial[str(case["sumo"])] = src["config"]["pairs"][case["pair"]]["first_hash"]
        training[key] = dict(**entry, scenarios=meta["config"]["scenario_file_hashes"])
        job = meta["job"]
        for event, step in (("first", job["events"]["begin1"]), ("pivot", DEV.grid[-2]), ("final", DEV.grid[-1])):
            item = job["checkpoints"][str(step)]
            file = pools.RUNS/entry["run"]/ARM/f"budget-{step}.zip"
            head = checkpoint_info(file)
            require(digest(file) == item["sha256"] and head["num_timesteps"] == step and head["seed"] == seed,
                    "Wrong frozen policy")
            name = evaluator.job_key(seed, group, ARM, step)
            jobs[name] = dict(seed=seed, group=group, arm=ARM, event=event, step=step, **item)
    require(sum(map(len, groups.values())) == len(initial) == 1170 and len(jobs) == 24,
            "Incomplete or duplicated training traffic")
    return dict(seed=DEV.order_seed, backend="libsumo", device="cpu", safety=False, delay_mode="uniform",
                deterministic=True, max_delay=20, training=training, jobs=jobs, groups=groups, initial=initial,
                registry=pools.REG_SHA, queue=schedules.QUEUE_SHA, protocol=digest(PLAN), updates=0), data


def verify(folder):
    cfg, data = prepare()
    require(audit(folder) == 1170, "Missing training cases")
    rows = evaluator.verify_evaluation(folder, PURPOSE, cfg)
    results = {(job["seed"], job["event"]): rows[name] for name, job in cfg["jobs"].items()}
    require(len(results) == 24 and all(r["sim_steps"] == r["steps"]+101
            for batch in results.values() for r in batch), "Incomplete policies or changed reset cost")
    return data, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--preflight", action="store_true")
    action.add_argument("--evaluate", action="store_true")
    action.add_argument("--verify", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.verify:
        print("Verified", sum(map(len, verify(args.verify)[1].values())), "episodes")
    else:
        design, panels = prepare()
        for s, p in panels.items():
            print(s, len(p), [sum(c["band"] == b for c in p) for b in BANDS], flush=True)
        if args.evaluate:
            evaluator.evaluate(schedules.QUEUE, design, PURPOSE, args.workers, training_only=True)
