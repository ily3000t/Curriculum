import unittest
from unittest.mock import patch

from curriculum import stage4i3 as queue
from curriculum.development import DEVELOPMENT as DEV


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.jobs = {}
        for s in DEV.seeds:
            for method in queue.plan.NEW:
                key = f"{s}-{method}"
                actions, resets = (900, 9090) if method == "sfl" else (0, 0)
                self.jobs[key] = dict(run=key, result=dict(training=200000, updates=199900,
                    training_resets=101000, reconstruction=0, probes=actions, probe_resets=resets,
                    costs=[0, 301000+actions+resets]))

    def test_totals(self):
        result = queue.totals(self.jobs)
        self.assertEqual(result["training"], 4800000)
        self.assertEqual(result["jobs"], 24)
        self.assertEqual(result["actual"], 301000*24+9990*8)

    def test_reject_incomplete_duplicate_and_extra(self):
        for bad in (dict(list(self.jobs.items())[:-1]),
                    dict(self.jobs, extra=self.jobs["304-sfl"]),
                    dict(self.jobs, **{"440-staged": self.jobs["304-uniform"]})):
            with self.assertRaises(ValueError):
                queue.totals(bad)

    def test_reject_probe_charged_as_training(self):
        self.jobs["304-sfl"]["result"]["training"] -= 900
        with self.assertRaises(ValueError):
            queue.totals(self.jobs)

    def test_reject_changed_probe_accounting(self):
        self.jobs["440-uniform"]["result"]["probes"] = 2
        with self.assertRaises(ValueError):
            queue.totals(self.jobs)

    @patch("curriculum.stage4i3.torch.cuda.is_available", return_value=False)
    def test_no_cpu_fallback(self, _):
        with self.assertRaises(ValueError):
            queue.run(None, None)
