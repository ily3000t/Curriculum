import unittest

from curriculum.stage5a6 import FORMAL, points


class EvaluationPanel(unittest.TestCase):
    def test_exact_snapshot_grid(self):
        job = dict(events=dict(first_end=132000),
                   checkpoints=dict.fromkeys(map(str, (132000, 150000, 175000, 200000))))
        grid = points(job)
        self.assertEqual([grid[k] for k in FORMAL], [150000, 200000])
        for k in tuple(job["checkpoints"]):
            with self.assertRaises(ValueError):
                points(dict(job, checkpoints={t: None for t in job["checkpoints"] if t != k}))
        with self.assertRaises(ValueError):
            points(dict(job, events=dict(first_end=150000)))
