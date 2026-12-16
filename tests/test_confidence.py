import unittest

import numpy as np

from curriculum.confidence import BEFORE, CONFIRM, CUT, HOLDOUT, LATER, cells, cohorts


def example(sumo, first="Arrived", outcome="Collision", successes=(), seed=37):
    rows = []
    for r in (0, *CONFIRM, *HOLDOUT):
        old = first if r == 0 else "Arrived" if r in successes else "Collision"
        pair = [(BEFORE, old), (CUT, outcome)]
        if r in HOLDOUT:
            pair.append((LATER, "Arrived"))
        for t, end in pair:
            rows.append(dict(seed=seed, sumo=sumo, stream=r, checkpoint=t, steps=10,
                             train_outcome=outcome, outcome=end))
    return rows


class ConfidenceTests(unittest.TestCase):
    def test_no_confirmation_or_future_label_leakage(self):
        panel = cells(example(1, successes=[1]) + example(2, successes=[3, 4]) +
                      example(3, first="Collision", successes=[1, 4]))
        result = cohorts(panel, "Collision", np.random.default_rng(1))
        self.assertEqual(result["confirmation_steps"], 80)
        self.assertEqual(result["reproduction"]["left"]["events"], 3)
        self.assertEqual(result["reproduction"]["right"]["events"], 2)
        self.assertEqual(result["reproduction"]["left"]["same_endpoint"], 8)
        self.assertEqual(result["independent"]["difference"], -1)
        self.assertEqual(result["independent"]["right"]["later_arrivals"], 2)
        self.assertEqual(result["independent"]["interval95"], [-1, -1])

    def test_missing_contrast_and_design_mismatch(self):
        rows = example(1)
        for broken in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                cells(broken)
        result = cohorts(cells(rows), "Collision", np.random.default_rng(1))
        self.assertIsNone(result["reproduction"]["difference"])
        self.assertIsNone(result["independent"]["interval95"])
        self.assertIsNone(result["independent"]["left"]["rate"])
