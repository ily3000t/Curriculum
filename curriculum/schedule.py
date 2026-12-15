"""Curriculum choices made at episode boundaries using only training data."""

from collections import Counter

import numpy as np

from .records import LEVELS, scenario

METHODS = ("hard", "uniform", "staged", "sfl")


def learnability(p):
    if not 0 <= p <= 1:
        raise ValueError("Expected a success fraction in [0, 1]")
    return p * (1 - p)


class Schedule:
    def __init__(self, method, seed, budget, random_fraction=0.2):
        if method not in METHODS or budget <= 0 or not 0 <= random_fraction <= 1:
            raise ValueError("Invalid curriculum settings")
        self.method = method
        self.budget = budget
        self.random_fraction = random_fraction
        self.rng = np.random.default_rng(seed)
        self.top = LEVELS
        self.probe_steps = 0
        self.control = Counter()
        self.episodes = Counter()

    @property
    def spent(self):
        return self.probe_steps + sum(self.control.values())

    def next_level(self):
        if self.method == "hard":
            level = "hard"
        elif self.method == "staged":
            level = LEVELS[min(2, self.spent * 3 // self.budget)]
        else:
            choices = LEVELS
            if self.method == "sfl" and self.top != LEVELS and self.rng.random() >= self.random_fraction:
                choices = self.top
            level = choices[int(self.rng.integers(len(choices)))]
        self.episodes[level] += 1
        return level

    def next_case(self, seed, episode):
        return scenario("train", seed, self.next_level(), episode)

    def update(self, rows, n):
        """Only accept balanced, complete probe batches isolated from validation."""
        if self.method != "sfl" or n < 2:
            raise ValueError("SFL requires repeated probes")
        counts = Counter(row["level"] for row in rows)
        if counts != Counter({level: n for level in LEVELS}):
            raise ValueError("Unbalanced probe set")
        if any(row["split"] != "probe" for row in rows) or len({r["sumo"] for r in rows}) != len(rows):
            raise ValueError("Probes must be unique and use the probe split")
        successes = Counter(r["level"] for r in rows if r["outcome"] == "Arrived")
        scores = {level: learnability(successes[level]/n) for level in LEVELS}
        # Compare k(n-k) as integers to avoid breaking ties between p and 1-p.
        ranks = {level: successes[level] * (n - successes[level]) for level in LEVELS}
        self.top = tuple(level for level in LEVELS if ranks[level] == max(ranks.values()))
        self.probe_steps += sum(r["steps"] for r in rows)
        return dict(successes={k: successes[k] for k in LEVELS}, scores=scores, top=self.top,
                    probe_steps=self.probe_steps)


def normalized_area(points):
    """Trapezoidal area with actual charged steps on the horizontal axis."""
    if len(points) < 2 or points[0][0] != 0 or any(
            a[0] >= b[0] for a, b in zip(points, points[1:])):
        raise ValueError("Need increasing checkpoints starting at zero")
    area = sum((t1-t0)*(p1+p0)/2 for (t0, p0), (t1, p1) in zip(points, points[1:]))
    return area/points[-1][0]
