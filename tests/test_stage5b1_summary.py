"""Reconcile the released summaries independently of the simulator and checkpoints."""

import csv
import unittest
from pathlib import Path
from statistics import mean

import numpy as np

from curriculum.development import DEVELOPMENT as DEV
from curriculum.stage5b1_analysis import public

ROOT = Path(__file__).resolve().parents[1]/"summaries"


def table(name):
    with (ROOT/f"stage-{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def independent_scores(panel, seed, history):
    # Refit by iteratively reweighted least squares with a ridge penalty via extra rows.
    rows = [r for r in panel if r["pivot"] == "A"]
    fit = np.array([int(r["seed"]) != seed for r in rows])
    fields = ("risk", "visible", "target_count", "target_front_seen", "target_front_dx",
              "target_rear_seen", "target_rear_dx", "train_success")
    matrix = np.array([[*(float(r[k]) for k in fields), *(r["band"] == b for b in ("low", "middle", "high")),
                        r["first"] != "A"] for r in rows], dtype=float)
    recent = matrix[~fit, -1] == 1
    if not history:
        matrix = matrix[:, :-1]
    x = (matrix-matrix[fit].mean(0))/matrix[fit].std(0)
    x = np.column_stack([x, np.ones(len(x))])
    y = np.array([float(r["final"] != "A") for r in rows])
    design = np.vstack([x[fit], np.eye(x.shape[1])[:-1]])
    eta = np.zeros(fit.sum())
    for _ in range(40):
        p = 1/(1+np.exp(-eta))
        w = p*(1-p)
        weights = np.sqrt(np.r_[w, np.ones(x.shape[1]-1)])
        target = np.r_[eta+(y[fit]-p)/w, np.zeros(x.shape[1]-1)]
        beta = np.linalg.lstsq(design*weights[:, None], target*weights, rcond=None)[0]
        updated = x[fit]@beta
        if np.max(np.abs(updated-eta)) < 1e-10:
            break
        eta = updated
    else:
        raise AssertionError("Independent logistic model did not converge")
    pred = 1/(1+np.exp(-(x[~fit]@beta)))
    return float(np.mean((pred-y[~fit])**2)), float(pred[recent].mean()), float(y[~fit][recent].mean())


class TrainingPoolEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = table("5b1-panel")
        cls.seeds = table("5b1-seeds")
        cls.result = public()

    def test_coverage_and_costs(self):
        self.assertEqual(tuple(int(r["seed"]) for r in self.seeds), DEV.seeds)
        old = {r["seed"]: r for r in table("5a7-schedules") if r["schedule"] == "fresh_cycle"}
        for sample in self.seeds:
            s = sample["seed"]
            batch = [r for r in self.panel if r["seed"] == s]
            self.assertEqual(len(batch), int(sample["cases"]))
            self.assertEqual(DEV.window-len(batch)+int(sample["slots"]), int(old[s]["B_cases"]))
            self.assertEqual(sum(int(r["later_steps"]) for r in batch), int(old[s]["last"])-int(old[s]["restart"]))
            self.assertEqual({r["band"] for r in batch}, {"low", "middle", "high"})
        self.assertEqual(self.result["probe_cost"]["sim"], 642879)
        self.assertEqual(self.result["check_cost"]["sim"], 314674)
        self.assertEqual(self.result["training_controls"], 0)

    def test_differences_from_cell_counts(self):
        for seed in self.seeds:
            strata = [r for r in table("5b1-strata") if r["seed"] == seed["seed"]]
            total, errors, expected = 0, 0, 0.
            for row in strata:
                n = sum(int(row["FA_"+c]) for c in "ACET")
                m = sum(int(row["AA_"+c]) for c in "ACET")
                if n and m:
                    total += n
                    errors += n-int(row["FA_A"])
                    expected += n*(1-int(row["AA_A"])/m)
            self.assertAlmostEqual(100*(errors-expected)/total, float(seed["risk_pp"]))
        self.assertEqual(self.result["risk_pp"]["wins"], 6)
        self.assertGreater(self.result["risk_pp"]["interval"][0], 0)

    def test_held_out_errors_and_decision(self):
        gains = []
        for r in self.seeds:
            seed = int(r["seed"])
            base, _, _ = independent_scores(self.panel, seed, False)
            hist, _, _ = independent_scores(self.panel, seed, True)
            self.assertAlmostEqual(base, float(r["brier_base"]), places=10)
            self.assertAlmostEqual(hist, float(r["brier_history"]), places=10)
            gains.append(base-hist)
        self.assertAlmostEqual(mean(gains), self.result["brier_gain"]["mean"], places=10)
        self.assertLess(mean(gains), 0)
        self.assertTrue(self.result["space"])
        self.assertFalse(self.result["signal"])
        self.assertFalse(self.result["both_checks"])


if __name__ == "__main__":
    print("Seed   FA baseline   FA with history   FA observed")
    for value in DEV.seeds:
        cases = table("5b1-panel")
        _, base, actual = independent_scores(cases, value, False)
        _, extended, _ = independent_scores(cases, value, True)
        print(f"{value} {base:13.2%} {extended:17.2%} {actual:13.2%}")
    unittest.main()
