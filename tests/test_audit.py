import unittest
from unittest.mock import patch

from curriculum.audit import compare
from curriculum.schedule import METHODS


def result(method, **overrides):
    shared = dict(initial_policy="alpha", settings={"seed": 11})
    shared.update(overrides)
    summary = dict(method=method, training_steps=1000, probe_steps=0, updates=900,
                   steps_per_level={"hard": 1000}, validation_curve=[[0, 0], [1000, 0]],
                   validation_auc=0)
    return shared, summary


class AuditTests(unittest.TestCase):
    def test_one_of_each_method(self):
        with patch("curriculum.audit.audit", side_effect=result):
            self.assertEqual(set(compare(METHODS)), set(METHODS))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                compare([*METHODS[:-1], "uniform"])
            with self.assertRaisesRegex(ValueError, "one run"):
                compare(METHODS[:-1])

    def test_mismatched_weights(self):
        inconsistent = [result(x) for x in METHODS]
        inconsistent[-1] = result("sfl", initial_policy="beta")
        with patch("curriculum.audit.audit", side_effect=inconsistent):
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                compare(METHODS)
