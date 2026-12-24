import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum import stage4h4c as trial
from curriculum.records import write_json


class QueueTests(unittest.TestCase):
    def exercise(self, auto=True, passed=True, pause=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def seed_job(ranking, seed, queue, state):
                if pause:
                    return None
                folder = root / str(seed)
                folder.mkdir()
                write_json(folder / "run.json", {})
                write_json(folder / "summary.json", {})
                return folder

            with patch.object(trial, "ROOT", root), patch.object(trial, "checkout", return_value="sha"), \
                    patch.object(trial, "check_source"), patch.object(trial.torch.cuda, "is_available", return_value=True), \
                    patch.object(trial, "run_seed", side_effect=seed_job) as run, \
                    patch.object(trial, "verify", return_value=dict(passed=passed, physical={})):
                if passed:
                    trial.run_queue(root, auto)
                else:
                    with self.assertRaisesRegex(ValueError, "audit failed"):
                        trial.run_queue(root, auto)
                state = trial.read(next(root.glob("runs/*/queue.json")))
                return state, [c.args[1] for c in run.call_args_list]

    def test_success_unlocks_only_registered_seeds(self):
        state, calls = self.exercise()
        self.assertEqual(calls, [617, 163, 113])
        self.assertEqual(state["verified"], calls)
        self.assertEqual(state["status"], "completed")
        self.assertTrue(state["gate"]["passed"])

    def test_failed_verification_stops_formal(self):
        state, calls = self.exercise(passed=False)
        self.assertEqual(calls, [617])
        self.assertEqual(state["status"], "failed")
        self.assertNotIn("gate", state)

    def test_pause_and_pilot_only(self):
        for options, expected in ((dict(pause=True), "paused"), (dict(auto=False), "completed")):
            state, calls = self.exercise(**options)
            self.assertEqual(calls, [617])
            self.assertEqual(state["status"], expected)
