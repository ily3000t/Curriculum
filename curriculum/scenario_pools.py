"""Immutable train-only scenario sources. Ordering, timing and weights live outside the pool."""

from dataclasses import dataclass
from enum import Enum
from string import hexdigits

from .audit import require
from .records import scenario
from .stage4h4a import BANDS, SIZE, START, TOLERANCE

EMPTY = "Source exhausted or invalid position"


class Source(str, Enum):
    NEW = "E"
    HISTORY = "H"
    FIRST = "first"
    REPEAT = "A"
    TRANSFER = "B"


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    band: str
    first_hash: str
    fresh_hash: str


@dataclass(frozen=True)
class ScenarioPool:
    seed: int
    background_start: int
    history: tuple
    pairs: tuple

    @classmethod
    def from_config(cls, cfg):
        seed, start = cfg["seed"], cfg["background_start"]
        history = tuple((x["index"], x["first_hash"]) for x in cfg["history"])
        require(0 < len(history) == cfg["window"] < start < START and
                sorted(i for i, _ in history) == list(range(start-1-len(history), start-1)),
                "History must be the last completed episodes before the fork")
        pairs = []
        for p in cfg["pairs"]:
            a, b = p["a"], p["b"]
            for c in (a, b):
                require(START <= c["index"] < START+SIZE and c == scenario("train", seed, "hard", c["index"]),
                        "Non-canonical candidate")
            require(p["band"] in BANDS and 0 <= p["gap"] <= TOLERANCE and p["first_hash"] != p["fresh_hash"],
                    "Invalid risk match")
            pairs.append(Pair(a["index"], b["index"], p["band"], p["first_hash"], p["fresh_hash"]))
        require(len(pairs) == cfg["first_cases"] and
                len({i for p in pairs for i in (p.a, p.b)}) == 2*len(pairs) and
                all(sum(p.band == k for p in pairs) == cfg["first_by_band"][k] > 0 for k in BANDS),
                "Pair collision or missing band")
        hashes = [h for _, h in history]+[h for p in pairs for h in (p.first_hash, p.fresh_hash)]
        require(all(len(h) == 64 and all(c in hexdigits for c in h) for h in hashes), "Missing observation")
        return cls(seed, start, history, tuple(pairs))

    def queues(self):
        return {b: tuple(i for i, p in enumerate(self.pairs) if p.band == b) for b in BANDS}

    def case(self, source, pos, *, completed=0, limit=None):
        """Produce a fresh copy. pos is the absolute E index, H rank or immutable pair id."""
        require(isinstance(source, Source) and type(pos) is int and pos >= 0, EMPTY)
        if source is Source.NEW:
            require(self.background_start <= pos < START and limit is None, EMPTY)
            return dict(scenario("train", self.seed, "hard", pos), role="background")
        if source is Source.FIRST:
            require(pos == completed and pos < len(self.pairs) and limit is None, "First round reordered")
            return dict(scenario("train", self.seed, "hard", self.pairs[pos].a), role="first", pair=pos)
        require(completed == len(self.pairs) and type(limit) is int and limit > 0, "Ineligible rehearsal")
        if source is Source.HISTORY:
            require(pos < len(self.history), EMPTY)
            i, observation = self.history[pos]
            return dict(scenario("train", self.seed, "hard", i), role="natural", rehearsal=1,
                        first_hash=observation, rehearsal_limit=limit)
        require(pos < len(self.pairs), EMPTY)
        p = self.pairs[pos]
        a = scenario("train", self.seed, "hard", p.a)
        traffic = a if source is Source.REPEAT else scenario("train", self.seed, "hard", p.b)
        return dict(traffic, role="second", pair=pos, delay=a["delay"], rehearsal=1, rehearsal_limit=limit)
