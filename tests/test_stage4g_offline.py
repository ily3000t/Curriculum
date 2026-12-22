"""The offline command must never accept a different study or a partial training result."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from curriculum import stage4g_offline as offline
from curriculum.audit import read
from curriculum.records import ROOT, REVISION, write_json


class OfflineInputs(unittest.TestCase):
    def test_independent_design_must_be_selected_explicitly(self):
        cfg = read(ROOT / "configs/stage4g-cuda.json")
        batch = dict(config=cfg, status="completed", sha=offline.REPLICATION_SHA, upstream_sha=REVISION)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            write_json(source / "summary.json", {})
            write_json(source / "queue.json", batch)
            self.assertEqual(offline.configuration(source, True)["design"], cfg)
            with self.assertRaises(ValueError):
                offline.configuration(source)
            for change in (dict(status="paused"), dict(config=dict(cfg, device="cpu")),
                           dict(sha=offline.TRAINING_SHA), dict(config=dict(cfg, seeds=cfg["seeds"][:-1]))):
                write_json(source / "queue.json", dict(batch, **change))
                with self.assertRaises(ValueError):
                    offline.configuration(source, True)

    def test_both_primary_criteria_are_strict_and_include_ties(self):
        base = dict(positive=5, negative=1, tied=2, ci95=[.001, .02])
        self.assertTrue(offline.decision(base)["replicated"])
        self.assertFalse(offline.decision(dict(base, ci95=[0, .02]))["replicated"])
        self.assertFalse(offline.decision(dict(base, positive=4, tied=3))["replicated"])
        with self.assertRaises(ValueError):
            offline.decision(dict(base, tied=0))

    def test_equal_action_check_reads_policy_payload_and_checks_logged_match(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            arms = {}
            for m in offline.MATCHED:
                (root / m).mkdir()
                grid = []
                for step in range(110000, 200000, 10000):
                    label = "different" if m == "d2" and step > 120000 else "same"
                    with ZipFile(root / m / f"train-{step}.zip", "w") as z:
                        z.writestr("policy.pth", label)
                        z.writestr("data", m)
                    grid.append(dict(run_id=m, training_steps=step, policy=label))
                arms[m] = dict(grid=grid)
            matches = offline.grid_matches(root, arms)
            self.assertEqual(len(matches["hard-d0"]), 9)
            self.assertEqual(matches["d1-d2"], [110000, 120000])
            arms["d2"]["grid"][-1]["policy"] = "same"
            with self.assertRaisesRegex(ValueError, "policy comparison"):
                offline.grid_matches(root, arms)
            arms["d2"]["grid"].pop()
            with self.assertRaisesRegex(ValueError, "training-step grid"):
                offline.grid_matches(root, arms)

    def test_pinned_historical_design(self):
        cfg = read(ROOT / "configs/stage4f.json")
        batch = dict(config=cfg, status="completed", sha=offline.TRAINING_SHA, upstream_sha=REVISION)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)
            write_json(source / "summary.json", {})
            write_json(source / "queue.json", batch)
            self.assertEqual(offline.configuration(source)["design"], cfg)
            for change in (dict(status="paused"), dict(config=dict(cfg, study="stage4g")),
                           dict(sha="foreign"), dict(upstream_sha="foreign")):
                write_json(source / "queue.json", dict(batch, **change))
                with self.assertRaises(ValueError):
                    offline.configuration(source)

    def test_accounting_requires_the_reported_control_steps(self):
        ledger = [dict(case={}), dict(steps=102000),
                  dict(case=dict(index=3, rehearsal=1, regression=False, cut=100000)),
                  dict(steps=100, outcome="Collision"), dict(case={})]
        report = dict(starts=1, steps=100, regression_starts=0, regression_steps=0)
        arm = dict(rounds=[report], probe_steps=3000, training_steps=197000)
        trace, _ = offline.checked_resources(ledger, arm)
        self.assertEqual(trace[0]["start"], 105000)
        report["steps"] = 101
        with self.assertRaises(ValueError):
            offline.checked_resources(ledger, arm)
