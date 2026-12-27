"""Shared development cohort. Historical registrations retain their original draw order."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DevelopmentProtocol:
    seeds: tuple[int, ...] = (304, 309, 329, 361, 363, 392, 426, 440)
    panel: int = 473
    cases: int = 100
    grid: tuple[int, ...] = (0, 50000, 100000, 150000, 200000)
    fork: int = 100000
    updates: int = 199900
    window: int = 192
    replay_steps: int = 15000
    order_seed: int = 48601

    def check_seeds(self, seeds):
        values = tuple(seeds)
        if any(type(s) is not int for s in values) or tuple(sorted(values)) != self.seeds:
            raise ValueError("Expected all eight fixed development seeds exactly once")

    def check_trial(self, trial):
        if (trial["seed"] not in self.seeds or trial["steps"] != self.grid[-1]
                or trial["prefix"] != self.fork or tuple(trial["grid"]) != self.grid
                or trial["steps"]-trial["sac"]["learning_starts"] != self.updates
                or trial["sac"]["train_freq"] != 1 or trial["sac"]["gradient_steps"] != 1
                or trial["evaluation"]["seed"] != self.panel or trial["evaluation"]["count"] != self.cases
                or trial["evaluation"]["split"] != "diagnostic" or trial["safety"]
                or trial["delay_mode"] != "uniform" or trial["max_delay"] != 20):
            raise ValueError("Changed development budget, updates, traffic or controller")


DEVELOPMENT = DevelopmentProtocol()
