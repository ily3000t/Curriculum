import unittest
from types import SimpleNamespace

from curriculum.stage5ar7 import Monitor, allocation, points


class Training(unittest.TestCase):
    def test_approved_suffix_only(self):
        work = allocation()
        self.assertEqual(set(map(int, work)), {304, 309, 329, 361, 363, 392, 426, 440})
        self.assertEqual(set(work.values()), {50000})
        self.assertEqual(sum(work.values()), 400000)

    def test_checkpoints_at_fixed_and_variable_times(self):
        job = dict(events={}, checkpoints={})
        m = SimpleNamespace(job=job, model=SimpleNamespace(), env=SimpleNamespace())
        m.save_policy = lambda t: job["checkpoints"].update({str(t): True})
        for t, role, n in [
            (150000, "background", 5),
            (150012, "second", 0),
            (150151, "second", 0),
            (157591, "background", 0),
            (175000, "background", 131),
            (175120, "second", 0),
            (182541, "background", 0),
        ]:
            m.model.num_timesteps = t
            m.env.case = dict(role=role)
            m.env.length = n
            Monitor._on_rollout_start(m)
        m.save_policy(200000)
        self.assertEqual(job["events"], dict(begin1=150012, block1=157591, begin2=175120, block2=182541))
        self.assertEqual(points(job), dict(block1=157591, late=175000, block2=182541, final=200000))
        del job["checkpoints"]["175000"]
        with self.assertRaises(ValueError):
            points(job)
