import unittest

from curriculum import stage4g3_analysis as analysis
from curriculum.quota_diagnostics import EVENTS
from curriculum.records import scenario


def block(labels, steps=5):
    return [dict(scenario("diagnostic", 470, "hard", i), steps=steps, absolute_jerk=0.5,
                 outcome=EVENTS["ACET".index(label)]) for i, label in enumerate(labels)]


class TrafficAnalysisTest(unittest.TestCase):
    def test_direction_and_conditional_costs(self):
        result = analysis.compare({11: (block("ACET"), block("CEAA")),
                                   23: (block("ACET"), block("AECT", steps=8))})
        self.assertEqual(result["cells"], [[1, 1, 0, 0], [0, 0, 2, 0],
                                          [1, 1, 0, 0], [1, 0, 0, 1]])
        self.assertEqual([result[k] for k in ("gained", "lost", "net", "both")], [2, 1, 1, 1])
        self.assertEqual([v["mean"] for v in result["rate_delta"].values()], [.125, 0, 0, -.125])
        self.assertIsNone(result["paired_seconds"])
        self.assertEqual(result["rate_delta"]["Arrived"]["tied"], 1)
        self.assertEqual(result["rate_delta"]["Max Steps"]["negative"], 1)

    def test_seed_weighted_not_success_weighted(self):
        pairs = {1: (block("AAA"), block("AAA", steps=6)), 2: (block("AAA"), block("ACC", steps=8))}
        result = analysis.compare(pairs)
        self.assertAlmostEqual(result["paired_seconds"]["mean"], .2)
        self.assertEqual(result["paired_jerk"]["mean"], 0.0)
        self.assertEqual(result["rate_delta"]["Arrived"]["ci95"], [-2/3, 0])
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            analysis.compare(dict(pairs, wrong=(block("AA"), block("AA"))))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            analysis.compare({1: (block("AA"), block("AA")[::-1])})

    def test_all_pair_and_time_contrasts(self):
        one = {("hard", 150000): block("ACC"), ("hard", 200000): block("AAC"),
               ("d2", 150000): block("CCC"), ("d2", 200000): block("AAA")}
        result = analysis.cohort({11: one}, ("hard", "d2"))
        self.assertEqual(result["over_time"]["d2"]["net"], 3)
        self.assertEqual(result["across_methods"]["150000"]["d2-hard"]["net"], -1)
        self.assertEqual(result["across_methods"]["200000"]["d2-hard"]["net"], 1)

    def test_recurrence_learns_bands_only_on_original(self):
        def hard(labels):
            return {("hard", 200000): block(labels)}
        original = {i: hard(x) for i, x in enumerate(["ACT", "AEC", "AAE", "AAA", "AAA", "AAA"])}
        new = {89: hard("AAE"), 113: hard("ACC")}
        result = analysis.persistence(original, new, 200000)
        self.assertEqual([v["traffic"] for v in result["bands"]], [1, 1, 1])
        self.assertEqual([v["failures"] for v in result["bands"]], [0, 1, 2])
        self.assertEqual(result["high_minus_zero"]["mean"], 1.0)
        original[2] = hard("AAA")
        self.assertIsNone(analysis.persistence(original, new, 200000)["high_minus_zero"])
