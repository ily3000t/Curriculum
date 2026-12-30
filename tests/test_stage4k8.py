import csv
import io
import unittest

from curriculum import stage4k8 as decision


class DecisionTests(unittest.TestCase):
    def test_consistency(self):
        text = (decision.OUT/"stage-4k7-metrics.csv").read_text()
        rows = list(csv.DictReader(io.StringIO(text)))
        rules = decision.RULES
        self.assertEqual(decision.gate(rows, rules), [])
        capped = decision.capped(rows)
        self.assertEqual(capped["natural_cycle"]["arrived"], 602)
        self.assertEqual(capped["fresh_cycle"]["steps"], [100]*8)
        rows[0]["a200"] = "200"
        with self.assertRaises((RuntimeError, AssertionError, ValueError)):
            decision.gate(rows, rules)

    def test_standalone_reader(self):
        tables = {name: (decision.OUT/f"stage-4k7-{name}.csv").read_text() for name in decision.NAMES}
        result = decision.compact(tables)
        self.assertEqual(result["natural_cycle-hard"]["wins"], 8)
        self.assertAlmostEqual(result["interaction"]["auc"]["mean"], .00359375)
        page = decision.render(tables, result)
        self.assertNotIn("__PAYLOAD__", page)
        self.assertNotIn("https://", page)
        self.assertIn("fresh_cycle", page)
