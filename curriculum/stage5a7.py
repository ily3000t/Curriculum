"""5A.7. Verify an existing B-only control and measure replacing half its dose with history."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import stage4k1 as k1, stage5a1 as plan, stage5a2 as pools, stage5a3 as offline
from . import stage5a6 as panel, stage5a6_analysis as scores
from .audit import lines, read, require
from .development import DEVELOPMENT as DEV
from .matched_audit import check_shared_transitions, load_state
from .mixed_training import SHARED
from .provenance import audit
from .records import digest, experiment, write_json
from .source_controls import history_projection, journal, replay
from .stage4h4a import BANDS
from .stage4h6c import check_environment
from .stage4k2 import Draws
from .stage5a4_audit import clean_log
from .stage5a6_failures import ANALYSIS_SHA

PURPOSE = "stage5a7-source-controls"
RESULTS = pools.RUNS/"20261231T012653.367044Z-stage5a6-comparison"
CONTRAST = "cycle-fresh_cycle"


def queue(d, sha):
    m = read(d/"run.json")
    q = read(d/"queue.json")
    require(digest(d/"run.json") == sha and audit(d) == len(DEV.seeds) and q["status"] == "completed"
            and digest(d/"queue.json") == m["config"]["queue_sha256"], "Wrong source queue")
    return q["verified"]


def trial(entry, src, mode):
    d = pools.RUNS/entry["run"]
    m = read(d/"run.json")
    cfg, actual = src["config"], m["config"]["resolved"]
    require(digest(d/"run.json") == entry["sha256"] and audit(d) > 0 and
            all(actual[k] == v for k, v in cfg.items()) and actual["fork"] == src["fork"]
            and actual["source_sha256"] == src["manifest"]
            and actual.get("phase", actual.get("arm")) == mode, "Changed trial or task definition")
    check_environment(d, m, src)
    legacy = mode in ("fresh", "natural")
    folder = d/(mode+"_cycle" if legacy else mode)
    key = "shared" if mode == "shared" else "end"
    job = m["job"]
    entry = dict(pointer=job["end"], draws=job["draws"]) if legacy else job["states"][key]
    ptr = entry["pointer"]
    require(digest(folder/"training.jsonl") == ptr["ledger"] and ptr["steps"] ==
            (SHARED if mode == "shared" else cfg["steps"]) and ptr["updates"] ==
            ptr["steps"]-cfg["sac"]["learning_starts"], "Wrong control or update count")
    meter = Draws(cfg).load(folder/(key+".npz"), entry["draws"])
    require(meter.t == ptr["steps"] and meter.count.sum() == meter.width*(meter.t-cfg["prefix"]),
            "Different replay budget")
    return folder, m, meter, ptr


def check_seed(src, past, current):
    cfg = src["config"]
    seed = str(cfg["seed"])
    f, fm, fd, fp = trial(past[seed+"-fresh"], src, "fresh")
    c, cm, cd, cp = trial(current[seed+"-cycle"], src, "cycle")
    n, nm, _, nptr = trial(past[seed+"-natural"], src, "natural")
    d, _, _, ptr = trial(current[seed+"-shared"], src, "shared")
    require(cm["config"]["resolved"]["shared"] == current[seed+"-shared"]
            and cm["config"]["resolved"]["reference"] == past[seed+"-fresh"]
            and digest(d/"shared.pt") == ptr["sha256"], "Wrong shared recovery point")
    fd.check(cd)
    cumulative = np.r_[0, fd.count.sum(axis=0).cumsum()]
    fresh, mixed = clean_log(f/"training.jsonl"), clean_log(c/"training.jsonl")
    count = cfg["background_start"]+cfg["first_cases"]
    require(cfg["first_cases"] == DEV.window and fresh[:2*count] == mixed[:2*count], "Changed prefix")
    fr, cr = journal(fresh, fp), journal(mixed, cp)
    natural = journal(lines(n/"training.jsonl"), nptr)
    total = cfg["second_steps"]
    require(total == DEV.replay_steps and cfg["pivot"] == DEV.grid[-2] and cfg["steps"] == DEV.grid[-1],
            "Different study budget")
    ref, full, _ = replay(cfg, fr, 0, cumulative)
    mix, partial, hist = replay(cfg, cr, total//2, cumulative)
    start = ref["first_end"]
    require(start == mix["first_end"] == fm["job"]["events"]["begin1"] == cm["job"]["events"]["first_end"]
            and fm["job"]["checkpoints"][str(start)]["policy"] == cm["job"]["checkpoints"][str(start)]["policy"],
            "Changed first policy")
    check_shared_transitions(load_state(f, "end", fp)["buffer"], load_state(c, "end", cp)["buffer"], start)
    common = {}
    for band in BANDS:
        ids = partial[band]
        require(ids == full[band][:len(ids)] and len(ids) >= cfg["min_common"] == 8,
                "Changed pairing within risk band")
        common["shared_"+band] = len(ids)
    require(natural[cfg["background_start"]][1]["role"] == "natural"
            and cfg["prefix"] < nm["job"]["events"]["begin1"] < start, "Unexpected natural schedule")
    projected = history_projection(cfg, fr, natural)
    proxy, _, order = replay(cfg, projected, total, cumulative)
    require(hist == order[:len(hist)] and ref["E"] == mix["E"] == proxy["E"]
            and len(order) <= cfg["window"], "History window or E traffic changed")
    rows = [dict(seed=int(seed), schedule=name, measured=observed, **r) for name, observed, r in
            (("fresh_cycle", 1, ref), ("cycle", 1, mix), ("history_projection", 0, proxy))]
    design = dict(seed=int(seed), natural_start=nm["job"]["events"]["begin1"], common_end=start,
                  **common, unused_history=cfg["window"]-len(order), controls_if_trained=cfg["steps"]-ptr["steps"],
                  prior_suffix_seconds=round(cm["elapsed_seconds"], 2), shared_policy=ptr["policy"],
                  first_policy=cm["job"]["checkpoints"][str(start)]["policy"], draws_sha=fd.chain.hex())
    return rows, design


def table(d, name):
    m = read(d/"run.json")
    file = d/(name+".csv")
    require(digest(file) == m["files"][name], "Altered outcome data")
    return list(csv.DictReader(io.StringIO(file.read_text(encoding="utf8"))))


def late_partition(row):
    """Compute retention across 150k and 200k without mixing in either diagnostic policy."""
    kept = int(row["AA"])
    gained = sum(int(row[k+"A"]) for k in "CET")
    lost = sum(int(row["A"+k]) for k in "CET")
    return kept, gained, lost


def outcomes(design):
    metrics = table(RESULTS, "metrics")
    lookup = {(int(r["seed"]), r["arm"]): r for r in metrics}
    tr = {(int(r["seed"]), r["arm"]): r for r in table(RESULTS, "transitions")
          if (r["start"], r["end"]) == ("150000", "200000")}
    points = {(int(r["seed"]), r["arm"], r["event"]): r for d in (RESULTS, panel.HISTORY)
              for r in table(d, "checkpoints")}
    results, _ = scores.contrasts(metrics, plan.protocol()["evaluation"])
    contrast = next(r for r in results if r["comparison"] == CONTRAST)
    expected = next(r for r in table(RESULTS, "contrasts") if r["comparison"] == CONTRAST)
    require({k: str(v) for k, v in contrast.items()} == expected and contrast["kind"] == "history",
            "Changed exploratory contrast")
    paired = []
    for d in design:
        seed = d["seed"]
        record = dict(seed=seed)
        for mode in ("fresh_cycle", "cycle"):
            row = lookup[seed, mode]
            first = points[seed, mode, "first"]
            require(int(first["step"]) == d["common_end"] and
                    all(first[k] == points[seed, "cycle", "first"][k]
                        for k in ("arrived", "collision", "emergency", "timeout")), "Changed initial score")
            kept, gained, lost = late_partition(tr[seed, mode])
            require(kept+gained == int(row["a200"]) and kept+lost == int(row["a150"]),
                    "Wrong late transfer counts")
            record.update({mode+"_"+k: int(row[k]) for k in
                           ("a150", "a200", "collision", "emergency", "timeout")})
            record[mode+"_a175"] = int(points[seed, mode, "late"]["arrived"])
            record[mode+"_late_kept"] = kept
            record[mode+"_late_gained"] = gained
            record[mode+"_late_lost"] = lost
        for k in ("a150", "a175", "a200", "collision", "emergency", "timeout"):
            record["delta_"+k] = record["cycle_"+k]-record["fresh_cycle_"+k]
        record["delta_auc"] = (2*record["delta_a150"]+record["delta_a200"])/8
        require(record["delta_auc"] == float(lookup[seed, "cycle"]["auc"])-float(lookup[seed, "fresh_cycle"]["auc"]),
                "Changed common-fork curve")
        paired.append(record)
    require(sum(r["delta_auc"] for r in paired)/len(paired) == contrast["auc"], "Different paired result")
    return paired, contrast


def grouped_finals(seed, fresh_mid, mixed_mid, fresh_end, mixed_end):
    """Condition on the two observed pivot outcomes, keeping each traffic identity paired."""
    scores.cells(fresh_mid, mixed_mid)
    scores.cells(fresh_end, mixed_end)
    scores.cells(fresh_mid, fresh_end)
    groups = {(True, True): "both", (True, False): "fresh_only",
              (False, True): "mixed_only", (False, False): "neither"}
    rows = []
    for flags, label in groups.items():
        pairs = [(x, y) for f, m, x, y in zip(fresh_mid, mixed_mid, fresh_end, mixed_end, strict=True)
                 if (f["outcome"] == "Arrived", m["outcome"] == "Arrived") == flags]
        cells = scores.cells([x for x, _ in pairs], [y for _, y in pairs])
        rows.append(dict(seed=seed, pivot=label, cases=len(pairs), **cells))
    return rows


def paired_traffic(driving):
    refs = read(RESULTS/"run.json")["config"]["resolved"]["evaluations"]
    folder, = [pools.RUNS/k for k in refs if k.endswith("-"+panel.purpose("cycle"))]
    reference = panel.historical_inputs()[-1]
    require(digest(folder/"run.json") == refs[folder.name] and audit(folder) == DEV.cases,
            "Changed Cycle evaluation")
    fresh = panel.shared.checked_rows(reference, read(reference/"run.json"))
    mixed = panel.shared.checked_rows(folder, read(folder/"run.json"))
    rows = []
    for r in driving:
        seed = r["seed"]
        panels = [data[panel.shared.job_key(seed, "unseen", name, step)]
                  for step in DEV.grid[-2:] for data, name in ((fresh, "fresh_cycle"), (mixed, "cycle"))]
        require(all(len(batch) == DEV.cases for batch in panels), "Incomplete traffic panel")
        for i, arm in enumerate(("fresh_cycle", "cycle")):
            cells = scores.cells(panels[i], panels[i+2])
            require(late_partition(cells) == tuple(r[arm+"_late_"+k] for k in ("kept", "gained", "lost")),
                    "Changed retention or recovery")
        rows.extend(grouped_finals(seed, *panels))
    return rows


def compute():
    require(digest(RESULTS/"run.json") == ANALYSIS_SHA and audit(RESULTS) == DEV.cases
            and digest(panel.HISTORY/"run.json") == panel.HISTORY_SHA and audit(panel.HISTORY) == DEV.cases
            and digest(pools.REG/"run.json") == pools.REG_SHA, "Unregistered results")
    past, current = queue(offline.QUEUE, offline.QUEUE_SHA), queue(panel.QUEUE, panel.QUEUE_SHA)
    bank = k1.registered(pools.REG, full=True)
    rows, checks = [], []
    for seed in DEV.seeds:
        schedules, design = check_seed(bank[str(seed)], past, current)
        rows.extend(schedules)
        checks.append(design)
        print("Matched", seed, "B only and mixed. H only projected.", flush=True)
    driving, comparison = outcomes(checks)
    summary = dict(contrast=comparison, real_training_controls=0, new_evaluations=0,
                   controls_if_history_trained=sum(r["controls_if_trained"] for r in checks),
                   previous_suffix_hours=sum(r["prior_suffix_seconds"] for r in checks)/3600)
    return summary, dict(schedules=rows, checks=checks, driving=driving, traffic=paired_traffic(driving))


def run(verify):
    cfg = dict(seed=DEV.order_seed, device="cpu", fork=DEV.fork, shared=SHARED,
               modes=["fresh_cycle", "cycle"], contrast=CONTRAST, timing="cycle",
               history_steps=[0, 7500], history_projection=15000, cases=DEV.cases,
               analysis=ANALYSIS_SHA, cycle_queue=offline.QUEUE_SHA, mixed_queue=panel.QUEUE_SHA,
               registration=pools.REG_SHA, historical=panel.HISTORY_SHA,
               rules=plan.protocol()["evaluation"], traffic_steps=list(DEV.grid[-2:]), post_hoc=True)
    cases = plan.cases()
    if verify:
        m = read(verify/"run.json")
        require(audit(verify) == len(DEV.seeds) and m["purpose"] == PURPOSE and m["config"]["resolved"] == cfg
                and read(verify/"scenarios.json") == cases, "Different analysis design")
        result, tables = compute()
        require(result == read(verify/"summary.json") and all(
            digest(verify/(name+".csv")) == m["files"][name] and
            (verify/(name+".csv")).read_text(encoding="utf8") == plan.csv_text(rows)
            for name, rows in tables.items()), "Changed evidence")
        print("Verified all eight source comparisons")
        return
    with experiment(PURPOSE, cfg, cases, deviations=[
        "Post-hoc reanalysis of development runs. No model updates or simulator steps.",
        "H-only projection uses Natural-Cycle durations after a common first round. No policy or driving scores."
    ]) as (d, m):
        m["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel, ordering=DEV.order_seed,
                          matching=48401, bootstrap=cfg["rules"]["bootstrap_seed"])
        m["command"]["simulation_argv"] = []
        write_json(d/"run.json", m)
        result, tables = compute()
        m["files"] = {}
        for name, rows in tables.items():
            file = d/(name+".csv")
            file.write_text(plan.csv_text(rows), encoding="utf8", newline="")
            m["files"][name] = digest(file)
        write_json(d/"summary.json", result)
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    run(parser.parse_args().verify)
