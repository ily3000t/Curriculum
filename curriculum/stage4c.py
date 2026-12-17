"""Audit paired B0/M1/M2 validation trajectories and report retention contrasts."""

import argparse
import json
from itertools import zip_longest
from pathlib import Path
from statistics import mean

from .audit import audit, lines, read, require
from .records import digest
from .retention import RETENTION, SCREENED, protocol

ARMS = ("hard", *RETENTION)
PAIRS = (("m2", "hard"), ("m2", "m1"), ("m1", "hard"))


def rate(n, d):
    return n / d if d else None


def transitions(pairs):
    eligible = [after for before, after in pairs if before == "Arrived"]
    n = len(eligible)
    collisions = eligible.count("Collision")
    losses = n - eligible.count("Arrived")
    return dict(eligible=n, collisions=collisions, lost=losses,
                fr=rate(collisions, n), loss_rate=rate(losses, n))


def regressions(outcomes, methods=ARMS):
    """Use positions only after audit has verified every ordered validation case."""
    require(set(outcomes) == set(methods) and all(len(v) == 3 for v in outcomes.values()),
            "Expected all arms with three post-warmup validation points")
    sizes = {len(block) for grid in outcomes.values() for block in grid}
    require(len(sizes) == 1 and min(sizes) > 0, "Unpaired validation outcomes")
    result = {}
    common = [[all(outcomes[m][t][i] == "Arrived" for m in methods) for i in range(min(sizes))]
              for t in (0, 1)]
    for method, grid in outcomes.items():
        windows = [list(zip(grid[t], grid[t+1])) for t in (0, 1)]
        shared = [[p for p, include in zip(window, mask) if include]
                  for window, mask in zip(windows, common)]
        result[method] = dict(windows=list(map(transitions, windows)),
                              combined=transitions(windows[0] + windows[1]),
                              common_windows=list(map(transitions, shared)),
                              common=transitions(shared[0] + shared[1]))
    return result


def paired_change(current, reference, event):
    require(len(current) == len(reference), "Unequal validation counts")
    return dict(gained=sum(x == event and y != event for x, y in zip(current, reference)),
                lost=sum(x != event and y == event for x, y in zip(current, reference)))


def rehearsal(path, summary, curve):
    records = lines(path / "training.jsonl")
    cases = [r["case"] for r in records[::2]]
    completed = [r["steps"] for r in records[1::2]]
    lengths = completed + [summary["training_steps"] - sum(completed)]
    rounds = []
    for point in curve:
        if "screen" not in point:
            continue
        screen = point["screen"]
        used = [(c, steps) for c, steps in zip(cases, lengths) if c.get("cut") == point["budget"]]
        pool = screen["pool"]
        rounds.append(dict(cut=point["budget"], available=screen["available"], screened=screen["attempted"],
                           incomplete=screen["incomplete"], charge=screen["steps"], candidates=len(pool),
                           regressions=sum(x["previous"] == "Arrived" for x in pool),
                           starts=len(used), unique=len({c["sumo"] for c, _ in used}),
                           regression_starts=sum(c["regression"] for c, _ in used),
                           steps=sum(n for _, n in used),
                           regression_steps=sum(n for c, n in used if c["regression"])))
    return [c["sumo"] for c in cases], rounds


def compare(paths, *, methods=ARMS, pairs=PAIRS, independent=()):
    """Pair validation across all methods. Only Hard arms share the first half."""
    reference = None
    arms, outcomes, starts, prefixes, first = {}, {}, {}, {}, {}
    for path in paths:
        shared, summary = audit(path)
        method = summary["method"]
        require(method in methods and method not in arms, "Unexpected or duplicate retention arm")
        cfg = shared["settings"].copy()
        spec = cfg.pop("retention", None)
        require(cfg["steps"] == 4 * cfg["interval"] and cfg["validation_seed"] == 84
                and not cfg["safety"] and cfg["delay_mode"] == "uniform" and cfg["max_delay"] == 20
                and (method in independent or summary["steps_per_level"] == {"hard": summary["training_steps"]}),
                "Incompatible Hard protocol")
        expected = protocol(method, cfg["steps"], cfg["interval"]) if method in SCREENED else None
        require(spec == expected, "Screening settings differ from protocol")
        if independent:
            # Probe settings belong exclusively to the SFL arm in a mixed study.
            for key in ("probe_horizon", "probe_episodes"):
                cfg.pop(key)
        identity = dict(shared, settings=cfg)
        if reference is None:
            reference = identity
        require(reference == identity, "Mismatched software, initialization, settings or validation scenarios")
        curve = read(path / "curve.json")
        files = [path / f"validation-{point['budget']}" / "episodes-84.jsonl" for point in curve]
        prefixes[method] = [(p["policy_sha256"], digest(f)) for p, f in zip(curve[:3], files[:3])]
        if method in SCREENED:
            first[method] = curve[2]["screen"]
        rows = [lines(f) for f in files[2:]]
        require(all(r["interventions"] == 0 for batch in rows for r in batch), "Assisted validation")
        outcomes[method] = [[r["outcome"] for r in batch] for batch in rows]
        starts[method], rounds = rehearsal(path, summary, curve)
        final = summary["final_validation"]["outcomes"]
        arms[method] = dict(run_id=path.name, curve=summary["validation_curve"],
                            final={event: v["count"] for event, v in final.items()},
                            training_steps=summary["training_steps"], probe_steps=summary["probe_steps"],
                            updates=summary["updates"], simulation_steps=summary["simulation_steps"],
                            starts=len(starts[method]), rounds=rounds,
                            metrics=dict(auc=summary["validation_auc"], arrival=final["Arrived"]["fraction"],
                                         collision=final["Collision"]["fraction"],
                                         emergency=final["Emergency Stopping"]["fraction"],
                                         timeout=final["Max Steps"]["fraction"]))
    require(set(arms) == set(methods), "Need one run per retention arm")
    stats = regressions(outcomes, methods)
    for method, arm in arms.items():
        detail = arm["regression"] = stats[method]
        arm["metrics"].update(fr=detail["combined"]["fr"], loss_rate=detail["combined"]["loss_rate"],
                              common_fr=detail["common"]["fr"])
    differences = {}
    for a, b in pairs:
        left, right = arms[a]["metrics"], arms[b]["metrics"]
        delta = {k: None if None in (left[k], right[k]) else left[k] - right[k] for k in left}
        choices = zip_longest(starts[a], starts[b])
        different = next((i for i, (x, y) in enumerate(choices, 1) if x != y), None)
        changes = {e: paired_change(outcomes[a][-1], outcomes[b][-1], e) for e in ("Arrived", "Collision")}
        differences[f"{a}-{b}"] = dict(delta=delta, paired=changes, first_different_start=different)
    require(all(p[0] == prefixes["hard"][0] for p in prefixes.values()),
            "Mismatched initial policies or zero-step validation")
    return dict(seed=reference["settings"]["seed"], arms=arms, contrasts=differences,
                matching_prefix=all(p == prefixes["hard"] for m, p in prefixes.items() if m not in independent),
                matching_first_screen=all(r == next(iter(first.values())) for r in first.values()))


def aggregate(results):
    """Equal weight per training seed. An undefined rate remains undefined."""
    def average(rows):
        return {key: None if any(r[key] is None for r in rows) else mean(r[key] for r in rows)
                for key in rows[0]}

    entries = list(results.values())
    require(entries and all(k == str(v["seed"]) for k, v in results.items()), "Invalid seed results")
    methods = entries[0]["arms"].keys()
    pairs = entries[0]["contrasts"].keys()
    require(all(s["arms"].keys() == methods and s["contrasts"].keys() == pairs for s in entries),
            "Different methods or contrasts across seeds")
    return dict(seeds=results,
                means={m: average([s["arms"][m]["metrics"] for s in entries]) for m in methods},
                differences={k: average([s["contrasts"][k]["delta"] for s in entries]) for k in pairs})


def verify(directory, *, study="stage4c", methods=ARMS, analyze=compare, summarize=aggregate,
           method_settings=None):
    batch = read(directory / "queue.json")
    cfg = batch["config"]
    require(cfg.get("study") == study and batch["status"] == "completed", f"Expected completed {study} queue")
    expected = [(s, m) for s in cfg["seeds"] for m in methods]
    require([(j["seed"], j["method"]) for j in batch["jobs"]] == expected, "Invalid job list")
    results = {}
    for seed in cfg["seeds"]:
        paths = []
        for job in (j for j in batch["jobs"] if j["seed"] == seed):
            path = directory.parent / job["run_id"]
            meta = read(path / "run.json")
            settings = meta["config"]["resolved"]
            expected_cfg = (method_settings(cfg, job["method"]) if method_settings else
                            {k: v for k, v in cfg.items() if k not in ("study", "seeds")})
            require(job["status"] == "completed" and meta["git"]["commit_sha"] == batch["sha"]
                    and meta["git"]["upstream_sha"] == batch["upstream_sha"] and not meta["git"]["dirty"]
                    and digest(path / "requirements.txt") == batch["packages"]
                    and settings["method"] == job["method"] and settings["seed"] == seed
                    and all(settings[k] == v for k, v in expected_cfg.items()),
                    "Training run does not match queue")
            paths.append(path)
        results[str(seed)] = analyze(paths)
    result = summarize(results)
    require(result == read(directory / "summary.json"), "Queue summary changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = verify(parser.parse_args().directory.resolve(strict=True))
    print(json.dumps(result, indent=2, allow_nan=False))
