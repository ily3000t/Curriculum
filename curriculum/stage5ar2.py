"""5A-R.2. Pair membership, positions and actual SAC reads across historical orders."""

import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from .audit import read, require, lines
from .records import ROOT, digest
from .stage5a7 import queue, panel, offline, journal, Draws, BANDS
from .stage5ar1 import checked, runs, dev, keys, offline_report

pilot = {
    "20261224T124740.031055Z-stage4h4c-trial": "a1623c2ba51a6211a3ca9e074a968788d7d340dbcd233c934626a29b4d5898b6",
    "20261224T145843.201309Z-stage4h4c-trial": "bf978fb03be7ecdd39fa77d6f42966a9af3ca1179f012a481d5177d201a39b26",
}


def training():
    prior = queue(offline.QUEUE, offline.QUEUE_SHA)
    current = queue(panel.QUEUE, panel.QUEUE_SHA)
    counts, exposure, bands, common, screen = [], [], [], [], []
    seed_groups = {}

    def ledger(dr, arm, cfg, ptr, draws=None):
        s = cfg["seed"]
        pairs = cfg["pairs"]
        require(
            len(pairs) == 192
            and digest(dr / "training.jsonl") == ptr["ledger"]
            and ptr["steps"] == 200000
            and ptr["updates"] == 199900,
            "training budget",
        )
        episodes = journal(lines(dr / "training.jsonl"), ptr)
        require(episodes[-1][2] + episodes[-1][3] == 200000, "timeline")
        if draws is not None:
            meter = Draws(cfg).load(dr / "end.npz", draws)
            require(
                meter.t == 200000 and meter.count.sum(axis=1).tolist() == [25600000, 12800000, 12800000],
                "draws",
            )
            require(seed_groups.setdefault(s, meter.chain) == meter.chain, "rng")
            arr = np.pad(meter.count.cumsum(axis=1), ((0, 0), (1, 0)))
        specials = {}
        first = {}
        roles = Counter()

        def reads(t, n):
            return [int(x) for x in arr[:, t + n] - arr[:, t]] if draws else [0, 0, 0]

        def charge(kind, t, n):
            roles[kind + "_steps"] += n
            for j, z in enumerate(reads(t, n)):
                roles[kind + "_" + str(j)] += z
                roles[kind + "_reads"] += z

        for _, c, t, n, result in episodes:
            kind = c["role"]
            if kind == "background":
                if t < 100000:
                    charge("prefix", t, min(100000 - t, n))
                    if t + n > 100000:
                        charge("new", 100000, t + n - 100000)
                else:
                    charge("new", t, n)
                continue
            if kind == "natural":
                charge("history", t, n)
                continue
            i = c["pair"]
            pair = pairs[i]
            a = pair["a"]
            expected = pair["b"] if kind == "second" and not arm.startswith("replay") else a
            require(
                all(c[k] == v for k, v in dict(expected, delay=a["delay"]).items()), "changed pair or delay"
            )
            target = first if kind == "first" else specials
            require(kind in ("first", "second") and i not in target, "duplicate visit")
            target[i] = (t, n, sum(reads(t, n)), result)
            charge(kind + ("1" if i < 96 else "2"), t, n)
        require(list(first) == (list(range(192)) if arm != "natural_cycle" else []), "wrong first order")
        if draws:
            row = dict(arm=arm, seed=s)
            for role in ("prefix", "first1", "first2", "second1", "second2", "history", "new"):
                for suffix in ("steps", "reads", "0", "1", "2"):
                    k = role + "_" + suffix
                    row[k] = roles[k]
            for suffix in ("steps", "reads", "0", "1", "2"):
                row["special_" + suffix] = sum(
                    row[k + "_" + suffix] for k in ("second1", "second2", "history")
                )
            require(
                sum(v for k, v in roles.items() if k.endswith("_reads")) == 51200000
                and sum(v for k, v in roles.items() if k.endswith("_steps")) == 200000
                and row["special_steps"] == 15000,
                "unbalanced",
            )
            exposure.append(row)
        if not first:
            return
        expected = 0
        for band in BANDS:
            base = [i for i in first if pairs[i]["band"] == band]
            ids = [i for i in specials if pairs[i]["band"] == band]
            require(ids == base[: len(ids)], "not a prefix in " + arm)
            random_n = len(ids) * sum(i < 96 for i in base) / len(base)
            expected += random_n
            bands.append(
                dict(
                    arm=arm,
                    seed=s,
                    band=band,
                    population=len(base),
                    selected=len(ids),
                    early=sum(i < 96 for i in ids),
                    expected_early_if_uniform=random_n,
                    early_steps=sum(specials[i][1] for i in ids if i < 96),
                    steps=sum(specials[i][1] for i in ids),
                )
            )
        counts.append(
            dict(
                arm=arm,
                seed=s,
                visits=len(specials),
                early=sum(i < 96 for i in specials),
                expected_early_if_uniform=expected,
                early_steps=roles["second1_steps"],
                steps=roles["second1_steps"] + roles["second2_steps"],
                early_reads=roles["second1_reads"] if draws else "",
                reads=(roles["second1_reads"] + roles["second2_reads"]) if draws else "",
                first1_success=sum(first[i][3] == "Arrived" for i in range(96)),
                first2_success=sum(first[i][3] == "Arrived" for i in range(96, 192)),
                first_controls=sum(x[1] for x in first.values()),
                q1=sum(i < 48 for i in specials),
                q2=sum(48 <= i < 96 for i in specials),
                q3=sum(96 <= i < 144 for i in specials),
                q4=sum(i >= 144 for i in specials),
            )
        )
        return first, specials

    def old(d, m, tag):
        cfg = m["config"]["resolved"]
        for key in ("fresh", "replay"):
            ledger(d / key, key + "_" + tag, cfg, m["jobs"][key]["end"])

    for name, sha in pilot.items():
        old(runs / name, checked(runs / name, sha), "4h4c")
    source5b = runs / "20261231T033220.357161Z-stage5b1-analysis"
    checked(source5b, "b87f1cd41b60c2e225ba58a4b9fee4b1a39084a97e999f5a2384bfc8f02dffbe")
    path = source5b / "panel.csv"
    require(
        path.read_text(encoding="utf8")
        == (ROOT / "summaries/stage-5b1-panel.csv").read_text(encoding="utf8"),
        "panel",
    )
    rows = list(csv.DictReader(path.open(encoding="utf8")))
    for s in dev.seeds:
        shared = None
        for arm in keys:
            prev = arm.endswith("_cycle")
            key = arm.removesuffix("_cycle") if prev else arm
            item = (prior if prev else current)[f"{s}-{key}"]
            dr = runs / item["run"]
            m = checked(dr, item["sha256"])
            cfg = m["config"]["resolved"]
            require(cfg["seed"] == s, "training seed")
            job = m["job"]
            ptr = job if prev else job["states"]["end"]
            data = ledger(dr / arm, arm, cfg, ptr["end" if prev else "pointer"], ptr["draws"])
            if arm == "natural_cycle":
                continue
            fst, sec = data
            if shared is None:
                shared = (fst, cfg["pairs"])
            require(shared == (fst, cfg["pairs"]), "inconsistent A")
            if arm == "fresh_cycle":
                src = runs / cfg["source"]
                orig = checked(src, cfg["source_sha256"])
                require(orig["config"]["resolved"]["pairs"] == cfg["pairs"], "4H.5 pairs")
                old(src, orig, "4h5")
                full = sec
                p = {int(r["pair"]): r for r in rows if int(r["seed"]) == s}
                require(
                    set(p) == set(range(192)) - {i for i, v in sec.items() if v[0] < 150000}, "screen pool"
                )
                for i, r in p.items():
                    require(int(r["later_steps"]) == (sec[i][1] if i in sec else 0), "screen dose")
                for half in (1, 2):
                    pts = [r for i, r in p.items() if 1 + i // 96 == half]
                    screen.append(
                        dict(
                            seed=s,
                            half=half,
                            remaining=len(pts),
                            later=sum(int(r["later_steps"]) > 0 for r in pts),
                            pivot_ok=sum(r["pivot"] == "A" for r in pts),
                            lost=sum(r["pivot"] == "A" and r["final"] != "A" for r in pts),
                        )
                    )
            if arm == "cycle":
                require(set(sec) <= set(full), "not nested")
                for label, dic, ids in (
                    ("common_F", full, set(sec)),
                    ("extra_F", full, set(full) - set(sec)),
                    ("common_C", sec, set(sec)),
                ):
                    common.append(
                        dict(
                            seed=s,
                            group=label,
                            visits=len(ids),
                            steps=sum(dic[i][1] for i in ids),
                            reads=sum(dic[i][2] for i in ids),
                            before150=sum(dic[i][0] < 150000 for i in ids),
                        )
                    )
    return dict(order=counts, bands=bands, exposure=exposure, common=common, screen=screen)


def rollup(rows, by, fields=None):
    result = {}
    fields = fields or [k for k in rows[0] if k not in (by, "seed")]
    for k in dict.fromkeys(r[by] for r in rows):
        data = [r for r in rows if r[by] == k]
        result[k] = {key: sum(r[key] for r in data) for key in fields if all(r[key] != "" for r in data)}
    return result


def compute():
    data = training()
    require(
        len(data["bands"]) == 180 and len(data["exposure"]) == 48 and len(data["screen"]) == 16,
        "missing cells",
    )
    summary = {
        k: rollup(data[k], group) for k, group in (("order", "arm"), ("exposure", "arm"), ("common", "group"))
    }
    require(
        all(
            r["steps"] == 120000
            for k, r in summary["order"].items()
            if k.endswith("_cycle") or k.endswith("_4h5")
        ),
        "second dose",
    )
    summary.update(training_controls=0, simulation_steps=0)
    return data, summary


def verify_run(path=None):
    cfg = dict(
        seed=46001,
        device="cpu",
        training_seeds=list(dev.seeds),
        early="ordinal <= 96",
        read_range=[100001, 200000],
        sources=[offline.QUEUE_SHA, panel.QUEUE_SHA, pilot],
    )
    return offline_report("stage5ar2-exposure", cfg, compute, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", type=Path)
    result = verify_run(parser.parse_args().verify)
    print({arm: (r["early"], r["visits"]) for arm, r in result["order"].items()})
