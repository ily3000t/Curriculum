import unittest

from curriculum import stage4h6d as run
from curriculum.development import DEVELOPMENT as DEV


class FixedPanelTests(unittest.TestCase):
    def setUp(self):
        self.panel = run.historical.panel()
        self.initial = {str(c["sumo"]): "obs" for c in self.panel}
        self.weights = {s: {str(t): dict(sha256="sha", policy="policy") for t in DEV.grid[-2:]}
                        for s in DEV.seeds}

    def design(self):
        return run.design(self.panel, self.weights, self.initial, {}, {})

    def test_no_extra_training_or_early_evaluation(self):
        cfg = self.design()
        self.assertEqual(len(cfg["jobs"]), 16)
        self.assertEqual(list(cfg["groups"]), ["unseen"])
        self.assertEqual({(j["arm"], j["step"]) for j in cfg["jobs"].values()},
                         {("natural", 150000), ("natural", 200000)})
        self.assertTrue(all(c["split"] == "diagnostic" and c["seed"] == 473 for c in self.panel))
        self.assertEqual(cfg["evaluation"]["primary"], "normalized_arrival_auc_natural_minus_hard")

    def test_reordered_panel_or_missing_weights(self):
        self.panel.reverse()
        with self.assertRaises(ValueError):
            self.design()
        self.panel.reverse()
        self.weights[304].pop("150000")
        with self.assertRaises(ValueError):
            self.design()

    def test_missing_initial_state(self):
        self.initial.popitem()
        with self.assertRaises(ValueError):
            self.design()
