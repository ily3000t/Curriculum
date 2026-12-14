import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum.pilot import ROOT, arguments, exclusive, plan, previous_run, read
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

    def test_invalid_seeds_and_probe_overrun(self):
        for override in (dict(seeds=[]), dict(seeds=[11, 11]), dict(interval=10000), dict(steps=50001)):
            with self.assertRaises(ValueError):
                plan(dict(self.cfg, **override))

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
