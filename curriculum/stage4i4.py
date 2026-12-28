"""Evaluate only new policies. All three methods share their matching historical zero-step block."""

import argparse
from pathlib import Path

from . import stage4h4d as shared, stage4h5a as panel, stage4h6d as historical
from . import stage4i1 as plan, stage4i3 as queue
from .audit import read, require
from .development import DEVELOPMENT as DEV
from .provenance import audit
from .records import digest


def block(seed, arm, step):
    """Only the historical interventions actually share the first 100k steps."""
    if arm in plan.NEW and step:
        return f"{seed}-unseen-{arm}-{step}"
    return shared.job_key(seed, "unseen", arm, step)


def purpose(arm):
    require(arm in plan.NEW, "Not a new baseline")
    return "stage4i4-"+arm


def design(arm, state, folder, first, registration, gate):
    purpose(arm)
    cases = panel.panel()
    require(len(first) == len(cases) == DEV.cases, "Incomplete reference panel")
    initial = {str(r["sumo"]): r["initial_observation"] for r in first}
    require(set(initial) == {str(c["sumo"]) for c in cases}, "Incomplete initial traffic")
    jobs, training = {}, {}
    for s in DEV.seeds:
        item = state["verified"][f"{s}-{arm}"]
        directory = folder.parent/item["run"]
        meta = read(directory/"run.json")
        require(digest(directory/"run.json") == item["sha256"] and
                meta["config"]["resolved"] == plan.trial(s, arm), "Changed training reference")
        training[str(s)] = dict(run=directory.name, sha256=item["sha256"],
                                scenarios=meta["config"]["scenario_file_hashes"])
        for t in DEV.grid[1:]:
            weights = meta["job"]["checkpoints"][str(t)]
            name = block(s, arm, t)
            jobs[name] = dict(group="unseen", seed=s, arm=arm, step=t, sha256=weights["sha256"],
                              policy=weights["policy"])
    return dict(seed=DEV.panel, device="cpu", evaluation=plan.configuration()["rules"], backend="libsumo",
                safety=False, delay_mode="uniform", groups={"unseen": cases}, training=training, initial=initial,
                jobs=jobs, queue=folder.name, queue_sha256=digest(folder/"queue.json"),
                registration=digest(registration/"run.json"), gate=digest(gate/"run.json"))


def prepare(registration, gate, folder):
    queue.verify(registration, gate, folder)
    state = read(folder/"queue.json")
    paths = plan.sources()
    old, extension = historical.verify(paths[:7], paths[7])
    rows = old | extension
    first = rows[shared.job_key(DEV.seeds[0], "unseen", "hard", 0)]
    for s in DEV.seeds:
        reference = read(paths[3]/"run.json")["config"]["resolved"]["jobs"][
            shared.job_key(s, "unseen", "hard", 0)]["policy"]
        require(all(state["verified"][f"{s}-{a}"]["initial"] == reference for a in plan.NEW),
                "Cannot share zero-step weights")
    configs = {a: design(a, state, folder, first, registration, gate) for a in plan.NEW}
    return configs, rows


def verify_arm(arm, directory, cfg):
    old = plan.sources()[3]
    require(audit(directory) == DEV.cases and
            read(directory/"run.json")["environment"] == read(old/"run.json")["environment"] and
            digest(directory/"requirements.txt") == digest(old/"requirements.txt"),
            "Different evaluation environment")
    return shared.verify_evaluation(directory, purpose(arm), cfg)


def verify(registration, gate, folder, directories):
    configs, rows = prepare(registration, gate, folder)
    require(len(directories) == len(plan.NEW), "Missing evaluation arm")
    for arm, directory in zip(plan.NEW, directories):
        new = verify_arm(arm, directory, configs[arm])
        require(len(new) == 32 and not rows.keys() & new.keys(), "Overlapping or missing evaluation job")
        rows.update(new)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "pilot", "queue"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--verify", nargs=3, type=Path)
    parser.add_argument("--workers", default=16, type=int)
    args = parser.parse_args()
    if args.verify:
        verify(args.registration, args.pilot, args.queue, args.verify)
        print("Verified new 96 policy blocks on 100 common cases.")
    else:
        configs, _ = prepare(args.registration, args.pilot, args.queue)
        for arm, cfg in configs.items():
            shared.evaluate(args.queue, cfg, purpose(arm), args.workers, notes=[
                "Fixed development panel only. No training or final testing.",
                "Only the zero-step evaluation is shared. Each baseline has four independent checkpoints."])
