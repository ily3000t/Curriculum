"""Fresh compared with continued Hard training and replaying the original traffic."""

from .j_panel import DEV, auc_delta, count, matrix, run, subset, table


def compare(rows, arm, ref):
    m = matrix(rows, ref+"20", arm+"20")
    kept = sum((r["base"] == "A")*((r[arm+"20"] == "A")-(r[ref+"20"] == "A")) for r in rows)
    end = count(rows, arm+"20")-count(rows, ref+"20")
    return dict(n=len(rows), auc_pp=auc_delta(rows, arm, ref),
                mid=count(rows, arm+"15")-count(rows, ref+"15"), end=end,
                collision=count(rows, arm+"20", "C")-count(rows, ref+"20", "C"),
                emergency=count(rows, arm+"20", "E")-count(rows, ref+"20", "E"),
                kept=kept, recovered=end-kept, C_to_A=m["CA"], A_to_C=m["AC"],
                E_to_A=m["EA"], A_to_E=m["AE"], C_to_E=m["CE"], E_to_C=m["EC"])


def compute(rows, _):
    results = [dict(seed=s, reference=ref, **compare(subset(rows, s), "fresh", ref))
               for s in (0, *DEV.seeds) for ref in ("hard", "replay")]
    return dict(comparisons=results), {"stage-4j1.csv": table(results)}


if __name__ == "__main__":
    run(1, compute)
