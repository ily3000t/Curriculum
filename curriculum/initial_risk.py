"""Rank Hard episodes from the initial delayed observation alone."""

import numpy as np

from .audit import require

SEED = 48101
DRAWS = 10000
PENALTY = .01


def features(observation):
    """Map coordinates and the first policy input, without scenario metadata."""
    obs = np.asarray(observation, dtype=float)
    require(obs.shape == (134,) and np.isfinite(obs).all() and not obs[93:].any(),
            "Expected the reset observation before the first action")
    ego, *others = obs[:93].reshape(31, 3)
    visible = [row for row in others if row.any()]
    result = dict(visible=len(visible), speed=float(ego[2]), remaining_x=float(386 - ego[0]),
                  delay=float(obs[-1]))
    for lane, center in (("target", -14.4), ("inner", -11.2)):
        cars = [row for row in visible if abs(ego[1] + row[1] - center) < 1.6]
        result[lane + "_count"] = len(cars)
        for direction in ("front", "rear"):
            key = lane + "_" + direction
            group = [row for row in cars if (row[0] >= 0) == (direction == "front")]
            closest = min(group, key=lambda row: abs(row[0])) if group else None
            result[key + "_seen"] = int(closest is not None)
            result[key + "_dx"] = float(abs(closest[0])) if closest is not None else 50.
            result[key + "_dv"] = float(closest[2]) if closest is not None else 0.
    return result


def fit(rows, labels):
    cols = list(rows[0])
    x = np.array([[row[c] for c in cols] for row in rows], dtype=float)
    y = np.asarray(labels, dtype=float)
    require(y.shape == (len(x),) and set(y) == {0., 1.}, "Need aligned binary training labels")
    mu, sd = x.mean(axis=0), x.std(axis=0)
    varying = np.ptp(x, axis=0) > 0
    scale = np.where(varying, sd, 1.)
    z = (x - mu) / scale
    z[:, ~varying] = 0.
    weights = np.linalg.solve(z.T @ z + len(x)*PENALTY*np.eye(len(cols)), z.T @ (y - y.mean()))
    return dict(intercept=float(y.mean()), columns=cols, center=mu.tolist(), scale=scale.tolist(),
                weights=weights.tolist(), constants=[k for k, v in zip(cols, varying) if not v])


def predict(model, rows):
    x = np.array([[r[c] for c in model["columns"]] for r in rows], dtype=float)
    return model["intercept"] + ((x - model["center"]) / model["scale"]) @ model["weights"]


def weighted_auc(scores, failed, weights):
    """AUROC per resampled panel with integer traffic multiplicities and half credit for ties."""
    order = np.argsort(scores)
    start = np.r_[0, np.flatnonzero(np.diff(np.asarray(scores)[order])) + 1]
    count = weights[:, order]
    pos = np.add.reduceat(count * failed[order], start, axis=1)
    neg = np.add.reduceat(count, start, axis=1) - pos
    numerator = (pos * (neg.cumsum(axis=1) - .5*neg)).sum(axis=1)
    denom = pos.sum(axis=1) * neg.sum(axis=1)
    return np.divide(numerator, denom, out=np.full(len(count), np.nan), where=denom > 0)


def evaluate(scores, outcomes, draws=DRAWS):
    """Share each traffic resample across every selected training seed."""
    rng = np.random.default_rng(SEED)
    n, m = len(outcomes), len(scores)
    seeds = rng.integers(n, size=(draws, n))
    weights = rng.multinomial(m, np.full(m, 1/m), size=draws)
    weights = np.vstack([np.ones(m, dtype=int), weights])
    values = np.array([weighted_auc(scores, np.asarray(y, dtype=bool), weights)
                       for y in outcomes.values()])
    point = values[:, 0]
    require(np.isfinite(point).all(), "Need failures and arrivals for each policy")
    sampled = values[seeds, np.arange(1, draws+1)[:, None]].mean(axis=1)
    valid = sampled[np.isfinite(sampled)]
    require(len(valid) > 0, "No two-class bootstrap resamples")
    return dict(mean=float(point.mean()), above_chance=int(sum(point > .5)),
                seeds=dict(zip(map(str, outcomes), point.tolist())),
                ci95=np.quantile(valid, [.025, .975]).tolist(), excluded=draws-len(valid))


def decision(early, final):
    return dict(mean=final["mean"] >= .55, interval=final["ci95"][0] > .5,
                majority=final["above_chance"] >= 5, earlier=early["mean"] > .5)
