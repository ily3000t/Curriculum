"""Register the seven-arm development comparison and verify all reusable evidence."""

import argparse
import hashlib
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

from . import stage4h5a as panel, stage4h6d_analysis as previous
from .audit import lines, read, require
from .baseline import probe_cases
from .development import DEVELOPMENT as DEV
from .model import GRU
from .provenance import audit
from .records import LEVELS, ROOT, digest, experiment, scenario, write_json
from .train import SAC_PARAMS

PURPOSE = "stage4i1-registration"
NEW = ("sfl", "uniform", "staged")
EXISTING = previous.ARMS
ARMS = (*EXISTING, *NEW)
PILOT = 631
DOC = ROOT / "docs/stage-4i.md"
INDEX = ROOT / "configs/stage4i.json"
GROUPS = ("sumo", "behavior", "delay")


def sources():
    index = read(INDEX)
    folders = [ROOT / "runs" / name for name in index["sources"]]
    hashes = [digest(p / ("queue.json" if i == 2 else "run.json")) for i, p in enumerate(folders)]
    require(len(folders) == 9 and hashlib.sha256("".join(hashes).encode()).hexdigest() ==
            index["manifest_set_sha256"], "Historical manifest changed")
    return folders


def trial(seed, method, *, pilot=False):
    require(method in NEW and type(seed) is int and seed in ((PILOT,) if pilot else DEV.seeds),
            "Not a registered training job")
    steps = 4000 if pilot else DEV.grid[-1]
    interval = steps // 4
    return dict(seed=seed, curriculum_seed=10000+seed, method=method, pilot=pilot,
                steps=steps, interval=interval, grid=list(range(0, steps+1, interval)),
                save_every=1000 if pilot else 10000, updates=steps-SAC_PARAMS["learning_starts"],
                probe_episodes=10, probe_horizon=1500, random_fraction=0.2,
                backend="libsumo", safety=False, delay_mode="uniform", max_delay=20,
                reset_steps=101, sac=SAC_PARAMS, gru=GRU, device="cuda")


def probes(cfg):
    if cfg["method"] != "sfl":
        return {}
    return {t: probe_cases(cfg, i) for i, t in enumerate(cfg["grid"][1:-1])}


def inputs():
    return panel.panel() + [c for s in DEV.seeds for batch in probes(trial(s, "sfl")).values() for c in batch]


def configuration():
    DEV.check_seeds(panel.SEEDS)
    require(PILOT not in (*DEV.seeds, *panel.RESERVED, *panel.PREVIOUS) and
            trial(DEV.seeds[0], "sfl")["grid"] == list(DEV.grid), "Invalid pilot or evaluation grid")
    rules = dict(panel.EVALUATION, primary="normalized_arrival_auc_fresh_minus_sfl",
                 comparators=["fresh-"+a for a in ARMS if a not in ("fresh", "sfl")])
    return dict(seed=rules["bootstrap_seed"], device="cpu", rules=rules, seeds=list(DEV.seeds),
                bootstrap_order=list(panel.SEEDS), arms=list(ARMS), existing=list(EXISTING),
                jobs=[trial(s, a) for s in DEV.seeds for a in NEW], sources=read(INDEX),
                protocol_sha256=digest(DOC), config_sha256=digest(INDEX),
                training_steps=4800000, updates_per_job=DEV.updates, probe_episodes=720,
                pilot_jobs=[trial(PILOT, a, pilot=True) for a in NEW])


def check_streams(cases, protected):
    reserved = {k: {c[k] for c in protected} for k in GROUPS}
    require(all(len(reserved[k]) == len(protected) for k in GROUPS), "Repeated protected stream")
    count = 0
    for c in cases:
        require(c["split"] == "train" and c["seed"] in DEV.seeds and
                all(c[k] not in reserved[k] for k in GROUPS), "Training/diagnostic or probe overlap")
        count += 1
    return count


def costs(rows, grid, reset, *, pool=0, probe=None):
    """Charge the automatic reset on a terminal step. Probes follow the saved policy."""
    require(len(rows) % 2 == 1 and "case" in rows[-1], "Missing open episode")
    ends = list(accumulate(row["steps"] for row in rows[1::2]))
    require(not ends or ends[-1] <= grid[-1], "Past training cap")
    return [0] + [t + reset*(1 + bisect_right(ends, t)) + (pool if t > grid[2] else 0)
                  + sum(v for cut, v in (probe or {}).items() if cut < t) for t in grid[1:]]


def historical(folders):
    previous.run(folders[:7], folders[7], verify=folders[8])
    audit(folders[8])
    h5, h6 = (read(folders[i] / "queue.json") for i in (2, 6))
    resolved = read(folders[8] / "run.json")["config"]["resolved"]
    require(resolved["evaluation"]["seed"] == DEV.panel and
            read(folders[8] / "scenarios.json") == panel.panel(), "Different historical panel")
    profiles, initial, charges = [], {}, {}
    for seed in DEV.seeds:
        k = str(seed)
        base = folders[2].parent / h5["runs"][k]
        natural = folders[6].parent / h6["verified"][k]["run"]
        meta = read(base / "run.json")
        initial[k] = meta["jobs"]["hard"]["initial"]
        charges[k] = {}
        for directory in (base, natural):
            audit(directory)
            record = read(directory / "run.json")
            cfg = record["config"]["resolved"]
            common = trial(seed, "uniform")
            require(all(cfg[key] == common[key] for key in (
                "seed", "curriculum_seed", "steps", "grid", "save_every", "reset_steps", "backend",
                "device", "delay_mode", "max_delay", "safety", "sac", "gru")), "Different training settings")
            profiles.append(dict(environment=record["environment"], lock=digest(directory/"requirements.txt"),
                                 scenarios=record["config"]["scenario_file_hashes"]))
        for arm in EXISTING:
            folder = natural if arm == "natural" else base
            report = read(folder / "summary.json")
            evidence = report["natural"] if arm == "natural" else report["arms"][arm]
            grid = costs(lines(folder / arm / "training.jsonl"), DEV.grid, common["reset_steps"],
                         pool=evidence.get("pool_steps", 0))
            require(evidence["controls"] == DEV.grid[-1] and evidence["updates"] == DEV.updates
                    and grid[-1] == evidence["logical_sim_steps"], "Different training costs")
            charges[k][arm] = grid
    require(all(p == profiles[0] for p in profiles), "Different training environment")
    return dict(profile=profiles[0], initial=initial, costs=charges)


def inspect(cfg, cases):
    require(cfg == configuration() and cases == inputs(), "Changed benchmark plan")
    jobs = cfg["jobs"]
    require(len(jobs) == 24 and sum(t["steps"] for t in jobs) == cfg["training_steps"]
            and all(t["updates"] == DEV.updates for t in jobs)
            and len(cases) == DEV.cases + cfg["probe_episodes"], "Incomplete training grid")
    evidence = historical(sources())
    protected = cases + [scenario("diagnostic", s, "hard", i) for s in (470, 471, 472) for i in range(100)]
    protected += [scenario("validation", 84, "hard", i) for i in range(51)]
    streams = (scenario("train", s, level, i) for s in DEV.seeds for level in LEVELS for i in range(100000))
    checked = check_streams(streams, protected)
    return dict(passed=True, training_streams=checked, protected=len(protected), reused=32,
                added=len(jobs), new_evaluations=len(jobs)*(len(DEV.grid)-1)*DEV.cases, **evidence)


def registered(directory, *, full=False):
    cfg, cases = configuration(), inputs()
    meta = read(directory/"run.json")
    require(audit(directory) == len(cases) and meta["purpose"] == PURPOSE and
            meta["config"]["resolved"] == cfg and read(directory/"scenarios.json") == cases and
            meta["command"]["simulation_argv"] == [] and meta["seeds"]["training"] == list(DEV.seeds)
            and meta["seeds"]["diagnostic"] == DEV.panel, "Changed registration")
    report = read(directory/"summary.json")
    require(report["passed"] and report["profile"]["scenarios"] == meta["config"]["scenario_file_hashes"],
            "Invalid simulation inputs")
    if full:
        require(report == inspect(cfg, cases), "Changed reuse evidence")
    return cfg, report


def run():
    cfg, cases = configuration(), inputs()
    with experiment(PURPOSE, cfg, cases, deviations=[
            "Offline development registration. Prior results were inspected. No training or final testing."
    ]) as (directory, meta):
        meta["command"]["simulation_argv"] = []
        meta["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel, bootstrap=cfg["seed"])
        write_json(directory/"run.json", meta)
        report = inspect(cfg, cases)
        require(report["profile"]["scenarios"] == meta["config"]["scenario_file_hashes"], "SUMO files changed")
        write_json(directory/"summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    result = registered(args.verify, full=True)[1] if args.verify else run()
    print({k: v for k, v in result.items() if k not in ("profile", "initial", "costs")})
