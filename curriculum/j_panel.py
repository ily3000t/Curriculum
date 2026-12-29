"""Read-only 4J development panel. No policy selection, training or final testing."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path

from .development import DEVELOPMENT as DEV
from .provenance import audit, require
from .records import ROOT, digest, experiment, scenario, write_json

ARMS = ("hard", "replay", "fresh", "natural")
EVENTS = dict(zip(("Arrived", "Collision", "Emergency Stopping", "Max Steps"), "ACET"))
CASES = [scenario("diagnostic", DEV.panel, "hard", i) for i in range(DEV.cases)]
OUT = ROOT / "summaries"
TABLE = "stage-4j-panel.csv"
COLUMNS = ["seed", "case", "sumo", "start", "early", "base",
           *[a + t for a in ARMS for t in ("15", "20")]]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def validate(rows):
    expected = [(s, c["index"], c["sumo"]) for s in DEV.seeds for c in CASES]
    require([(r["seed"], r["case"], r["sumo"]) for r in rows] == expected, "Panel order or identity changed")
    require(all(list(r) == COLUMNS and all(r[k] in EVENTS.values() for k in COLUMNS[3:]) for r in rows),
            "Incomplete outcomes")
    with (OUT / "stage-4i5.csv").open(encoding="utf8") as stream:
        ref = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(stream)}
    for s in DEV.seeds:
        group = subset(rows, s)
        for a in ARMS:
            for t, col in zip(DEV.grid, ["start", "early", "base", a+"15", a+"20"]):
                hits = Counter(r[col] for r in group)
                for k, e in zip(("arrived", "collision", "emergency", "timeout"), "ACET"):
                    require(hits[e] == int(ref[s, a][f"{k}_{t}"]), "Disagreement with 4I.5")
    return rows


def public():
    with (OUT / TABLE).open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in COLUMNS[:3]:
            r[k] = int(r[k])
    return validate(rows)


def original():
    from .stage4a import validate_block
    from .stage4i1 import sources

    files = sources()
    batches, hashes, fingerprints = {}, {}, {}
    for directory, arms in [(files[3], ARMS[:3]), (files[7], ARMS[3:])]:
        audit(directory)
        hashes[directory.name] = digest(directory/"run.json")
        cfg = read(directory/"run.json")["config"]
        for s in DEV.seeds:
            for arm in arms:
                for step in DEV.grid if arm == "hard" else DEV.grid[-2:]:
                    name = f"{s}-unseen-{arm}-{step}"
                    job = cfg["resolved"]["jobs"][name]
                    path = directory / name / "episodes-473.jsonl"
                    require((job["seed"], job["arm"], job["step"], job["group"]) == (s, arm, step, "unseen")
                            and digest(path) == cfg["ledgers"][name], "Changed evaluation block")
                    data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
                    validate_block(CASES, data, fingerprints)
                    batches[s, arm, step] = [EVENTS[r["outcome"]] for r in data]
    require(len(batches) == 88 and len(fingerprints) == DEV.cases, "Incomplete evidence")
    rows = []
    for s in DEV.seeds:
        for i, c in enumerate(CASES):
            before = [batches[s, "hard", t][i] for t in DEV.grid[:3]]
            after = [batches[s, a, t][i] for a in ARMS for t in DEV.grid[-2:]]
            rows.append(dict(zip(COLUMNS, [s, i, c["sumo"], *before, *after])))
    return validate(rows), hashes, fingerprints


def subset(rows, seed):
    return [r for r in rows if seed == 0 or r["seed"] == seed]


def matrix(rows, source, target):
    hits = Counter(r[source]+r[target] for r in rows)
    return {a+b: hits[a+b] for a in "ACET" for b in "ACET"}


def count(rows, field, event="A"):
    return sum(r[field] == event for r in rows)


def auc_delta(rows, arm, ref="hard"):
    """Percentage points. All four arms share the first three policies."""
    return 100 * sum(w*(count(rows, arm+t)-count(rows, ref+t))
                     for t, w in (("15", 2), ("20", 1))) / (8*len(rows))


def run(stage, compute, *, feature_source=None, settings=None):
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", type=Path)
    modes.add_argument("--public", action="store_true")
    args = parser.parse_args()
    if args.public:
        features = feature_source(None, None) if feature_source else None
        result, exports = compute(public(), features)
        for name, content in exports.items():
            require((OUT/name).read_text(encoding="utf8") == content, "Changed table " + name)
        print(json.dumps(result, ensure_ascii=False))
        return
    purpose = f"stage4j{stage}-analysis"
    rows, hashes, prints = original()
    if stage > 1:
        require(public() == rows, "Published outcomes differ from original ledgers")
    cfg = dict(seed=49000+stage, device="cpu", training=list(DEV.seeds), diagnostic=DEV.panel,
               sources=hashes, reference=digest(OUT/"stage-4i5.csv"), events=EVENTS,
               settings=settings or {}, grid=list(DEV.grid), arms=list(ARMS))

    def calculate(folder):
        features = feature_source(folder, prints) if feature_source else None
        data, exports = compute(rows, features)
        if stage == 1:
            exports[TABLE] = table(rows)
        return data, exports

    if args.verify:
        p = args.verify
        record = read(p/"run.json")
        require(audit(p) == DEV.cases and record["purpose"] == purpose and record["config"]["resolved"] == cfg
                and read(p/"scenarios.json") == CASES and record["seeds"]["training"] == list(DEV.seeds)
                and record["seeds"]["diagnostic"] == DEV.panel, "Different analysis inputs")
        data, exports = calculate(p)
        require(read(p/"summary.json") == data, "Different analysis")
        for name, content in exports.items():
            require((p/name).read_text(encoding="utf8") == (OUT/name).read_text(encoding="utf8") == content,
                    "Different export " + name)
        print("Verified", purpose, "8 seeds / 100 fixed cases / 88 ledgers", list(exports))
        return
    with experiment(purpose, cfg, CASES, deviations=[
            "Exploratory reuse of panel 473. No independent replication or training.",
            "Only stage 4J.4 reconstructs reset observations. No policy actions."
    ]) as (folder, meta):
        meta["seeds"].update(training=list(DEV.seeds), diagnostic=DEV.panel)
        if not feature_source:
            meta["command"]["simulation_argv"] = []
        write_json(folder/"run.json", meta)
        data, exports = calculate(folder)
        for name, content in exports.items():
            (folder/name).write_text(content, encoding="utf8", newline="")
        write_json(folder/"summary.json", data)
        print(folder.name, list(exports))
