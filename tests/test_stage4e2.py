import unittest

import numpy as np

from curriculum.confidence import BEFORE, CUT, LATER, SEEDS, cells
from curriculum.stage4e2 import diagnose, eligibility, transitions


def temp_stop():
    rows = []
    for stream, result in enumerate(("Emergency Stopping", "Max Steps", "Collision",
                                     "Emergency Stopping", "Emergency Stopping")):
        events = [(BEFORE, "Collision" if stream == 4 else "Arrived"), (CUT, result)]
        if stream in (3, 4):
            events.append((LATER, "Arrived"))
        for step, outcome in events:
            rows.append(dict(seed=37, sumo=1, stream=stream, checkpoint=step, steps=20,
                             train_outcome="Arrived", outcome=outcome))
    return cells(rows)


class EndpointTests(unittest.TestCase):
    def test_distinguish_failure_substitution_and_missing_previous_arrival(self):
        group = temp_stop()
        r = diagnose(group, "Emergency Stopping", np.random.default_rng(1))
        self.assertEqual((r["exact"], r["other_loss"], r["no_previous_success"]), (1, 2, 1))
        self.assertEqual(r["new_failures"]["Max Steps"], 1)
        self.assertEqual(r["triggered"]["records"], 0)
        self.assertEqual(r["recall"], 0)
        self.assertIsNone(diagnose(group, "Max Steps", np.random.default_rng(1))["recall"])
        self.assertEqual(transitions(group, (0,))["Arrived"]["Emergency Stopping"], 1)
        for artificial in ("Probe Horizon", "Rehearsal Budget"):
            group[0][CUT, 0]["outcome"] = artificial
            with self.assertRaises(ValueError):
                transitions(group, (0,))

    def test_support_and_interval_requirements_are_joint(self):
        def report(n, delta, ci):
            return dict(triggered=dict(reproduction=dict(
                left=dict(cases=n), right=dict(cases=n), difference=delta, interval95=ci)))

        values = {str(s): report(0, None, None) for s in SEEDS}
        values["all"] = report(10, .2, [.1, .3])
        values["11"] = report(5, .2, [0, .5])
        self.assertFalse(eligibility(values)["eligible_for_ablation"])
        values["37"] = report(5, -.1, [-.3, .5])
        self.assertFalse(eligibility(values)["eligible_for_ablation"])
        values["37"] = report(5, .1, [0, .5])
        self.assertTrue(eligibility(values)["eligible_for_ablation"])
        values["all"] = report(10, .2, [0, .4])
        self.assertFalse(eligibility(values)["eligible_for_ablation"])
