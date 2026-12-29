import unittest

from curriculum.stage4k5 import settings, totals
from curriculum.stage4k1 import ARMS


class TrainingTests(unittest.TestCase):
    def test_no_partial_acceptance(self):
        for jobs in ({}, {"304-natural": {}}):
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                totals({"verified": jobs}, {})

    def test_same_source(self):
        src = dict(config=dict(seed=304), manifest="ref", fork={"steps": 100000})
        for arm in ARMS:
            item = settings(src, arm)
            self.assertEqual(item["arm"], arm)
            self.assertEqual(item["fork"]["steps"], 100000)
            self.assertEqual(item["source_sha256"], "ref")
        self.assertNotIn("arm", src["config"])
