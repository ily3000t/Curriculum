import unittest
from pathlib import Path

from curriculum import pilot, stage4g
from curriculum.audit import read
from curriculum.records import ROOT


class ReplicationTests(unittest.TestCase):
    def test_cuda_changes_only_device_and_keeps_the_shared_hard_prefix(self):
        cpu = read(ROOT / "configs/stage4g.json")
        cfg = read(ROOT / "configs/stage4g-cuda.json")
        self.assertEqual(cpu["device"], "cpu")
        self.assertEqual(cfg, dict(cpu, device="cuda"))
        self.assertEqual(pilot.plan(cfg), pilot.plan(cpu))
        for job in pilot.plan(cfg):
            hard = dict(seed=job["seed"], method="hard", prefix="new-gpu-prefix")
            args = pilot.matched_arguments(cfg, job, None, hard)
            self.assertEqual(args[args.index("--device") + 1], "cuda")
            self.assertNotIn("--resume", args)
            self.assertIn("--diagnostic-grid", args)
            if job["method"] == "hard":
                self.assertEqual(args[args.index("--pause-after") + 1], "100000")
            else:
                self.assertEqual(Path(args[args.index("--fork-hard") + 1]).name, hard["prefix"])

    def test_new_seeds_and_unchanged_methods(self):
        cfg = read(ROOT / "configs/stage4g.json")
        jobs = pilot.plan(cfg)
        self.assertEqual(len(jobs), 32)
        self.assertFalse(set(cfg["seeds"]) & {11, 23, 37, 59, 67, 79, 84, 101, 211, 307, 401, 503})
        for j in jobs:
            self.assertIn("--diagnostic-grid", pilot.arguments(cfg, j, None))
            self.assertNotIn("--diagnostic-grid", pilot.arguments(cfg, j, Path("resume")))
        for change in (dict(seeds=cfg["seeds"][:-1]), dict(validation_episodes=100), dict(save_every=5000)):
            with self.assertRaises(ValueError):
                pilot.plan(dict(cfg, **change))

    def test_realized_change_and_first_pass(self):
        a, b = (1, True), (2, False)
        arms = {m: dict(probe_steps=32, rounds=[dict(candidates=2)],
                        allocation=dict(completed=4, completed_regressions=2+(m=="d2")))
                for m in ("d0", "d1", "d2")}
        choices = dict(d0=[], d1=[a,b,b,a], d2=[a,b,a,a])
        self.assertEqual(stage4g.allocation(arms, choices),
                         dict(complete=True, extra_regressions=1, first_difference=3, changed=1))
        choices["d2"][0] = b
        with self.assertRaisesRegex(ValueError, "first pass"):
            stage4g.allocation(arms, choices)

    def test_grid_path_cannot_escape_run_store(self):
        with self.assertRaises(ValueError):
            stage4g.grid_file(Path("runs"), dict(run_id="..", training_steps=100))
