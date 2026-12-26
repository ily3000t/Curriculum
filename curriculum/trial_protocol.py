"""Pre-specified pilot, two exploratory training seeds, and held-out 4H.4D panel."""

from . import stage4h4a
from .audit import require
from .matched_traffic import ARMS
from .model import GRU
from .records import ROOT, digest, scenario
from .train import SAC_PARAMS

PILOT = 617
SEEDS = (163, 113)
EVALUATION = dict(split="diagnostic", seed=472, level="hard", count=100, device="cpu",
                  deterministic=True, safety=False, delay_mode="uniform", max_delay=20,
                  primary="normalized_arrival_auc_fresh_minus_replay",
                  comparators=["fresh-hard", "replay-hard"], min_mean_delta=.01,
                  positive_seeds_required=2, max_mean_terminal_collision_increase=.01,
                  terminals=["Arrived", "Collision", "Emergency Stopping", "Max Steps"])


def panel():
    e = EVALUATION
    return [scenario(e["split"], e["seed"], e["level"], i) for i in range(e["count"])]


def check_split(cases):
    protected = panel() + [scenario("diagnostic", s, "hard", i)
                           for s in (470, 471) for i in range(100)]
    protected += [scenario("validation", 84, "hard", i) for i in range(51)]
    require(all(c["split"] == "train" and c["level"] == "hard" for c in cases),
            "Expected only Hard training traffic")
    for key in ("sumo", "behavior", "delay"):
        require({c[key] for c in protected}.isdisjoint(c[key] for c in cases),
                "Overlap with an evaluation stream")


def configuration(ranking, seed):
    require(seed in (PILOT, *SEEDS), "Unregistered training seed")
    return dict(training_settings(ranking, seed, pilot=seed == PILOT),
                formal_seeds=list(SEEDS), pilot_seed=PILOT, evaluation=EVALUATION,
                protocol_sha256=digest(ROOT / "docs" / "stage-4h4c.md"))


def training_settings(ranking, seed, *, pilot=False):
    """One definition for the matched training design, independent of the evaluation cohort."""
    steps = 10000 if pilot else 200000
    matching = dict(stage4h4a.configuration(ranking, 1), seeds=[seed])
    return dict(seed=seed, pilot=pilot, arms=list(ARMS),
                curriculum_seed=10000+seed, steps=steps, prefix=steps//2,
                first_cases=18 if pilot else 192, second_steps=steps*75//1000,
                min_common=1 if pilot else 8, reset_steps=101, matching=matching,
                allocation="candidate-count largest remainder; low/middle/high round robin",
                grid=list(range(0, steps+1, steps//4)), save_every=2500 if pilot else 10000,
                device="cuda", backend="libsumo", safety=False, delay_mode="uniform", max_delay=20,
                gru=GRU, sac=SAC_PARAMS)
