"""Post-hoc relative speed bands when all visible neighbours are faster."""

import hashlib

import numpy as np

from . import stage4j4 as scene
from .j_panel import OUT, run


def speed_labels(rows, features):
    # Compute cutoffs on visible vehicles only. Preserve all missing-neighbour cases.
    cuts = {side: float(np.median([float(f[side+"_dv"]) for f in features if f[side+"_dv"] != ""]))
            for side in ("front", "rear")}
    bins = []
    for r in rows:
        f = features[r["case"]]
        item = {}
        for side, threshold in cuts.items():
            dv = f[side+"_dv"]
            item[side+"_dv"] = "absent" if dv == "" else ("lower" if float(dv) <= threshold else "upper")
        bins.append(item)
    return bins, cuts


def compute(rows, _):
    features = scene.source(None, None)
    scene.labels(rows, features)
    result, outputs = scene.compute(rows, features, classifier=speed_labels)
    return result, {name.replace("4j4-", "4j4-speed-"): value for name, value in outputs.items()
                    if name != scene.FEATURES}


if __name__ == "__main__":
    text = (OUT/scene.FEATURES).read_text(encoding="utf8")
    run(4, compute, settings=dict(scene.SETTINGS, extension="median_visible_speed",
                                  features=hashlib.sha256(text.encode()).hexdigest()))
