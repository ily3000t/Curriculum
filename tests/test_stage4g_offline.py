"""The offline command must never accept a different study or a partial training result."""

import tempfile
import unittest
from pathlib import Path

from curriculum import stage4g_offline as offline
from curriculum.audit import read
from curriculum.records import ROOT, REVISION, write_json


class OfflineInputs(unittest.TestCase):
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
