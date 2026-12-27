"""Re-evaluate the last completed natural Hard episodes at the 4H.5 fork. No training."""

import argparse
from pathlib import Path

from . import stage4g3, stage4h4d as replay, stage4h5b
from .audit import lines, read, require
from .darom import TERMINALS
from .records import ROOT, digest, scenario
from .stage4h4a import START
from .stage4h5a import SEEDS

PURPOSE = "stage4h6a-natural"
PROTOCOL = ROOT / "docs" / "stage-4h6a.md"
SIZE, FORK, GRID = 192, 100000, (100000, 150000, 200000)
ORDER_SEED, ORDERS, BUDGET = 48601, 1000, 15000


def history(seed, journal, active):
    """Read only the shared prefix. An active episode has no terminal label."""
    require(len(journal) % 2 == 1 and SIZE <= len(journal)//2 < START, "Invalid fork journal")
    complete = []
    for i, row in enumerate(journal[::2]):
        case = scenario("train", seed, "hard", i)
        require(row["case"] == dict(case, role="background"), "Unexpected natural traffic")
        if 2*i + 1 == len(journal):
            break
        end = journal[2*i+1]
        require(end["index"] == i and end["outcome"] in TERMINALS and end["steps"] > 0,
                "Invalid episode in fork")
        complete.append(dict(case=dict(case, phase="stage4h6a"), outcome=end["outcome"], steps=end["steps"]))
    require(active >= 0 and sum(r["steps"] for r in complete)+active == FORK, "Wrong fork boundary")
    return complete[-SIZE:]


def sources(ranking, registration, queue):
    sha = digest(queue / "queue.json")
    stage4h5b.verify(ranking, registration, queue)
    state = read(queue / "queue.json")
    groups, jobs, training = {}, {}, {}
    for seed in SEEDS:
        key = str(seed)
        folder = queue.parent / state["runs"][key]
        meta = read(folder / "run.json")
        fork = meta["jobs"]["hard"]["fork"]
        path = folder / "hard" / "fork.jsonl"
        require(digest(folder / "run.json") == state["evidence"][key]["manifest_sha256"]
                and fork["steps"] == FORK and digest(path) == fork["ledger"], "Changed training source")
        journal = lines(path)
        require(all(lines(folder / a / "training.jsonl")[:len(journal)] == journal for a in replay.ARMS),
                "Natural training histories do not match")
        records = history(seed, journal, fork["active"])
        group = f"natural-{seed}"
        groups[group] = [r["case"] for r in records]
        training[key] = dict(run=folder.name, sha256=digest(folder / "run.json"), fork=fork["ledger"],
                             scenarios=meta["config"]["scenario_file_hashes"], records=records)
        for t in GRID:
            for a in (("hard",) if t == FORK else replay.ARMS):
                item = meta["jobs"][a]["checkpoints"][str(t)]
                require(digest(folder / a / f"budget-{t}.zip") == item["sha256"], "Changed policy")
                jobs[replay.job_key(seed, group, a, t)] = dict(
                    seed=seed, group=group, arm=a, step=t, policy=item["policy"], sha256=item["sha256"])
    require(sha == digest(queue / "queue.json") and len(jobs) == 7*len(SEEDS), "Changed training queue")
    return dict(seed=ORDER_SEED, device="cpu", backend="libsumo", safety=False, delay_mode="uniform",
                max_delay=20, deterministic=True, training=training, groups=groups, initial={}, jobs=jobs,
                queue=queue.name, queue_sha256=sha, registration=state["registration"],
                protocol=digest(PROTOCOL), grid=list(GRID), count=SIZE)


def verify(ranking, registration, queue, directory):
    cfg = sources(ranking, registration, queue)
    return cfg, replay.verify_evaluation(directory, PURPOSE, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ranking", "registration", "queue"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.verify:
        print(stage4g3.totals(verify(args.ranking, args.registration, args.queue, args.verify)[1]))
    else:
        design = sources(args.ranking, args.registration, args.queue)
        replay.evaluate(args.queue, design, PURPOSE, args.workers, training_only=True)
