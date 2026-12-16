import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum.pilot import ROOT, arguments, exclusive, matched_arguments, plan, previous_run, read
from curriculum.schedule import METHODS


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.cfg = read(ROOT / "configs/pilot.json")

    def test_budget_and_order(self):
        jobs = plan(self.cfg)
        self.assertEqual([(j["seed"], j["method"]) for j in jobs],
                         [(s, m) for s in (11, 23) for m in METHODS])
        self.assertEqual(len(jobs) * self.cfg["steps"], 1600000)
        args = arguments(self.cfg, jobs[0], None)
        self.assertIn("--validation-episodes", args)
        self.assertEqual(args[-4:], ["--seed", "11", "--method", "hard"])
        self.assertEqual(arguments(self.cfg, jobs[0], "source")[-2:], ["--resume", "source"])

    def test_stage4c_has_separate_methods_and_no_sfl_overrides(self):
        cfg = read(ROOT / "configs/stage4c.json")
        jobs = plan(cfg)
        self.assertEqual([(j["seed"], j["method"]) for j in jobs],
                         [(s, m) for s in (11, 23) for m in ("hard", "m1", "m2")])
        self.assertEqual(len(jobs) * cfg["steps"], 1200000)
        for job in jobs:
            args = arguments(cfg, job, None)
            self.assertFalse(any(x.startswith("--probe") for x in args))
            self.assertNotIn("--study", args)
            self.assertEqual(args[-1], job["method"])
        self.assertEqual(len(plan(read(ROOT / "configs/stage4c-smoke.json"))), 3)
        for override in (dict(interval=10000), dict(probe_horizon=500),
                         dict(study="wrong"), dict(steps=400, interval=100)):
            with self.assertRaises(ValueError):
                plan(dict(cfg, **override))

    def test_invalid_seeds_and_probe_overrun(self):
        for override in (dict(seeds=[]), dict(seeds=[11, 11]), dict(interval=10000), dict(steps=50001)):
            with self.assertRaises(ValueError):
                plan(dict(self.cfg, **override))

    def test_matched_jobs_use_one_prefix_per_seed_and_resume_in_place(self):
        cfg = read(ROOT / "configs/stage4d.json")
        jobs = plan(cfg)
        self.assertEqual([(j["seed"], j["method"]) for j in jobs],
                         [(s, m) for s in (37, 59) for m in ("hard", "d0", "d1", "d2", "d3")])
        self.assertEqual(len(plan(read(ROOT / "configs/stage4d-smoke.json"))), 5)
        hard = jobs[0]
        self.assertEqual(matched_arguments(cfg, hard, None, hard)[-2:], ["--pause-after", "100000"])
        with self.assertRaises(ValueError):
            matched_arguments(cfg, jobs[1], None, hard)
        with patch("curriculum.pilot.read", return_value=dict(steps=100000)):
            prior = Path("prefix")
            self.assertEqual(matched_arguments(cfg, hard, prior, hard)[-2:], ["--resume", "prefix"])
        for job in jobs[1:5]:
            args = matched_arguments(cfg, job, None, hard)
            self.assertEqual(args[-2:], ["--fork-hard", str(ROOT / "runs" / "prefix")])
            self.assertEqual(matched_arguments(cfg, job, Path("child"), hard)[-2:], ["--resume", "child"])
        with self.assertRaises(ValueError):
            matched_arguments(cfg, jobs[6], None, hard)
        for change in (dict(probe_horizon=200), dict(steps=100000), dict(seeds=[37, 37])):
            with self.assertRaises(ValueError):
                plan(dict(cfg, **change))

    def test_batch_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pilot.lock"
            with exclusive(path):
                with self.assertRaises(OSError):
                    with exclusive(path):
                        self.fail("Two concurrent pilots")
            with exclusive(path):
                self.assertTrue(path.exists())

    def test_retry_prefers_latest_valid_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, patch("curriculum.pilot.RUNS", Path(tmp)):
            job = plan(self.cfg)[0]
            run = Path(tmp) / "paused"
            run.mkdir()
            meta = dict(purpose="baseline-hard", config=dict(resolved=dict(self.cfg, seed=11)),
                        status="paused")
            (run / "run.json").write_text(json.dumps(meta))
            job["attempts"] = [{"run_id": "paused"}, {}]
            self.assertIsNone(previous_run(job, self.cfg))
            (run / "resume.json").touch()
            self.assertEqual(previous_run(job, self.cfg), run)
            with self.assertRaises(ValueError):
                previous_run(dict(job, seed=23), self.cfg)
