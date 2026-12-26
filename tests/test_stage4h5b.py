import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum import stage4h5b as trial


class IndependentQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.queue = Path(tmp.name)
        self.plan = dict(trials={str(s): dict(seed=s, pilot=False, arms=list(trial.ARMS))
                                 for s in trial.protocol.SEEDS})
        self.state = dict(status="running", commit_sha="sha", verified=[], evidence={})
        self.result = dict(environment=dict(device="cuda"), packages="version", physical=dict(controls=400000))

    def execute(self, *, pause=False, failure=None):
        with patch.object(trial.engine, "check_source"), \
                patch.object(trial.engine, "run_trial", return_value=None if pause else self.queue) as run, \
                patch.object(trial, "verify_seed", return_value=self.result, side_effect=failure):
            trial.execute(self.queue, self.state, self.plan)
            return [c.args[0]["seed"] for c in run.call_args_list]

    def test_all_eight_are_verified_in_order(self):
        self.assertEqual(self.execute(), trial.protocol.cohort())
        state = trial.read(self.queue / "queue.json")
        self.assertEqual(state["verified"], trial.protocol.cohort())
        self.assertEqual(state["status"], "completed")
        summary = trial.read(self.queue / "summary.json")
        self.assertEqual(summary["physical"]["controls"], 3200000)
        self.assertEqual(summary["jobs"], 24)

    def test_reordered_or_missing_registration_is_rejected(self):
        self.plan["trials"].pop("329")
        with self.assertRaisesRegex(ValueError, "registration"):
            self.execute()
        self.assertEqual(self.state["status"], "failed")

    def test_failure_keeps_previous_evidence(self):
        with self.assertRaisesRegex(ValueError, "ledger"):
            self.execute(failure=[self.result, ValueError("ledger mismatch")])
        self.assertEqual(self.state["verified"], [392])
        self.assertEqual(self.state["status"], "failed")
        self.assertTrue((self.queue / "failure.log").exists())
        self.assertFalse((self.queue / "summary.json").exists())

    def test_pause_never_counts_as_completed(self):
        self.assertEqual(self.execute(pause=True), [392])
        self.assertEqual(self.state["status"], "paused")
        self.assertEqual(self.state["verified"], [])
        (self.queue / "PAUSE").touch()
        self.assertEqual(self.execute(), [])

    def test_mixed_environments_stop_before_next_seed(self):
        changed = dict(self.result, packages="other")
        with self.assertRaisesRegex(ValueError, "environment"):
            self.execute(failure=[self.result, changed])
        self.assertEqual(self.state["verified"], [392])
