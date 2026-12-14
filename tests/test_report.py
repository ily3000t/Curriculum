import json
import tempfile
import unittest
from pathlib import Path

from curriculum.report import render


class ReportTest(unittest.TestCase):
    def test_combines_logged_progress_with_completed_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("trial", "ongoing", "finished"):
                (root / name).mkdir()
            batch = dict(status="running", sha="abc", config=dict(steps=1000, validation_episodes=5),
                         jobs=[dict(method="hard", seed=11, status="completed", run_id="finished"),
                               dict(method="sfl", seed=11, status="running", attempts=[dict(run_id="ongoing")])])
            events = ("Arrived", "Collision", "Max Steps", "Emergency Stopping")
            outcomes = {k: {"count": n} for k, n in zip(events, [1, 2, 0, 2])}
            summary = dict(training_steps=1000, probe_steps=0, validation_auc=0.12,
                           final_validation=dict(outcomes=outcomes))
            (root / "finished/summary.json").write_text(json.dumps(summary))
            (root / "ongoing/progress.json").write_text(json.dumps(dict(training_steps=500, probe_steps=80)))
            report = render(root / "trial", batch)
            self.assertIn("1,580 / 2,000", report)
            self.assertIn("0.1200 | 1 | 2 | 0 | 2", report)
            self.assertIn("500 | 80 | —", report)
