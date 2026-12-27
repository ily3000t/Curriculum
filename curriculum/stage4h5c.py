"""Replay all eight independently trained triplets on the frozen diagnostic 473 panel."""

import argparse
from pathlib import Path

from . import stage4g3, stage4h4d as evaluation, stage4h5a as protocol, stage4h5b
from .audit import read, require
from .records import digest


PURPOSE = "stage4h5c-transfer"


def sources(ranking, registration, queue):
    source = digest(queue / "queue.json")
    stage4h5b.verify(ranking, registration, queue)
    state = read(queue / "queue.json")
    reports = {}
    for seed in protocol.SEEDS:
        key = str(seed)
        folder = queue.parent / state["runs"][key]
        manifest = read(folder / "run.json")
        require(digest(folder / "run.json") == state["evidence"][key]["manifest_sha256"]
                and digest(folder / "summary.json") == manifest["config"]["summary_sha256"],
                "Training inputs changed during verification")
        reports[seed] = read(folder / "summary.json")
    cfg = evaluation.paired_sources(queue, state, reports, protocol.EVALUATION, protocol.panel(), "stage4h5c")
    require(cfg["queue_sha256"] == source and len(cfg["jobs"]) == len(protocol.SEEDS)*9*2,
            "Changed queue or incomplete evaluation grid")
    return dict(cfg, registration=state["registration"])


def verify(ranking, registration, queue, directory):
    return evaluation.verify_evaluation(directory, PURPOSE, sources(ranking, registration, queue))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("registration", type=Path)
    parser.add_argument("queue", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    if args.verify:
        print(stage4g3.totals(verify(args.ranking, args.registration, args.queue, args.verify)))
    else:
        cfg = sources(args.ranking, args.registration, args.queue)
        evaluation.evaluate(args.queue, cfg, PURPOSE, args.workers)
