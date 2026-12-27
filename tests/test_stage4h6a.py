import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum import stage4h6a as a
from curriculum.records import scenario


class NaturalTrafficTests(unittest.TestCase):
    def journal(self):
        rows = []
        for i in range(201):
            rows.append(dict(case=dict(scenario("train", 392, "hard", i), role="background")))
            if i < 200:
                rows.append(dict(index=i, outcome="Arrived" if i%2 else "Collision", steps=499))
        return rows

    def test_exact_recent_window_excludes_the_active_episode(self):
        rows = self.journal()
        result = a.history(392, rows, 200)
        self.assertEqual([r["case"]["index"] for r in result], list(range(8, 200)))
        self.assertEqual(result[0]["outcome"], "Collision")
        self.assertEqual(result[-1]["case"], dict(scenario("train", 392, "hard", 199), phase="stage4h6a"))
        with self.assertRaisesRegex(ValueError, "boundary"):
            a.history(392, rows, 199)
        with self.assertRaisesRegex(ValueError, "journal"):
            a.history(392, rows[:-1], 200)

    def test_changed_stream_or_administrative_end_fails(self):
        rows = self.journal()
        rows[4]["case"]["delay"] += 1
        with self.assertRaisesRegex(ValueError, "natural traffic"):
            a.history(392, rows, 200)
        rows = self.journal()
        rows[3]["outcome"] = "Budget"
        with self.assertRaisesRegex(ValueError, "episode"):
            a.history(392, rows, 200)

    def test_no_held_out_cases_in_training_diagnostic(self):
        design = dict(groups={"test": [scenario("test", 101, "hard", 0)]}, backend="libsumo",
                      delay_mode="uniform", safety=False, seed=48601)
        with patch.object(a.replay, "experiment") as runner:
            with self.assertRaisesRegex(ValueError, "training traffic"):
                a.replay.evaluate(Path("queue"), design, a.PURPOSE, 1, training_only=True)
            runner.assert_not_called()
