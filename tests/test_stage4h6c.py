import unittest
from unittest.mock import patch

from curriculum import stage4h6c as c
from curriculum.stage4h5a import EVALUATION


class FixedTrialTests(unittest.TestCase):
    def test_never_pass_evaluation_or_ranking_data_to_learner(self):
        old = dict(seed=304, pilot=False, prefix=100000, steps=200000, grid=list(c.DEV.grid),
                   curriculum_seed=10304, first_cases=192, second_steps=15000, reset_steps=101, save_every=10000,
                   sac=dict(learning_starts=100, train_freq=1, gradient_steps=1), gru={}, backend="libsumo",
                   device="cuda", safety=False, delay_mode="uniform", max_delay=20,
                   evaluation=EVALUATION, pairs=["private"], ranking="unused")
        cfg = c.settings(304, old)
        self.assertFalse({"evaluation", "pairs", "ranking"}.intersection(cfg))
        self.assertEqual(cfg["replay_steps"], 15000)
        with self.assertRaises(ValueError):
            c.settings(309, old)
        with self.assertRaises(ValueError):
            c.settings(304, dict(old, second_steps=15001))

    def test_partial_results_and_overruns_cannot_be_accepted(self):
        evidence = {str(seed): dict(physical=dict(controls=100000, training_resets=40000, candidate_resets=0,
                    reconstruction=180, total_sim_steps=140180), logical=280000, cases=79) for seed in c.DEV.seeds}
        self.assertEqual(c.totals(evidence)["physical"]["controls"], 800000)
        evidence["304"]["physical"]["controls"] += 1
        with self.assertRaisesRegex(ValueError, "budget"):
            c.totals(evidence)
        evidence.pop("304")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            c.totals(evidence)

    def test_failed_verification_or_missing_gpu_blocks_training(self):
        with patch.object(c.torch.cuda, "is_available", return_value=False), patch.object(c, "run_trial") as fn:
            with self.assertRaisesRegex(ValueError, "GPU required"):
                c.run(())
            fn.assert_not_called()
        with patch.object(c.torch.cuda, "is_available", return_value=True), patch.object(
                c.stage4h6b, "verify", side_effect=ValueError("invalid pilot")), patch.object(c, "run_trial") as fn:
            with self.assertRaisesRegex(ValueError, "invalid pilot"):
                c.run([None]*6)
            fn.assert_not_called()
