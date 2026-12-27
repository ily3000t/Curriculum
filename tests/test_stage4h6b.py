import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum import stage4h6b as pilot
from curriculum.records import scenario


class PilotTests(unittest.TestCase):
    def test_registered_engineering_design(self):
        cfg = pilot.configuration()
        self.assertEqual(cfg["arms"], ["hard", "natural"])
        self.assertEqual((cfg["window"], cfg["prefix"], cfg["replay_steps"]), (18, 5000, 750))
        self.assertEqual(cfg["steps"]-cfg["sac"]["learning_starts"], 9900)
        self.assertEqual(cfg["grid"], list(range(0, 10001, 2500)))
        self.assertNotIn("evaluation", cfg)
        self.assertNotIn("matching", cfg)

    def test_no_training_fallback_without_gpu(self):
        with patch.object(pilot.torch.cuda, "is_available", return_value=False), patch.object(pilot, "experiment") as run:
            with self.assertRaisesRegex(ValueError, "GPU required"):
                pilot.run()
            run.assert_not_called()

    def test_physical_inputs_count_the_copied_prefix_once_and_the_restore_once(self):
        def start(i):
            case = scenario("train", pilot.SEED, "hard", i)
            return dict(case=case, argv=["--seed", str(case["sumo"])])

        shared = [start(0), {}, start(1)]
        hard = shared + [{}, start(2), {}, start(3)]
        natural = shared + [{}, start(0), {}, start(2)]
        jobs = dict(natural=dict(restore_argv=start(1)["argv"]))
        with patch.object(pilot, "lines", side_effect=[shared, hard, natural]):
            cases, commands = pilot.physical_inputs(Path("run"), jobs)
        self.assertEqual([c["index"] for c in cases], [0, 1, 2, 3, 1, 0, 2])
        self.assertEqual(len(commands), 7)
        with patch.object(pilot, "lines", side_effect=[shared, hard, natural[2:]]):
            with self.assertRaisesRegex(ValueError, "shared history"):
                pilot.physical_inputs(Path("run"), jobs)
