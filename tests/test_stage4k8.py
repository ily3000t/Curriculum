import csv
import io
import unittest

from curriculum import stage4k8 as decision


class DecisionTests(unittest.TestCase):
    def test_published_ranking(self):
        rows = list(csv.DictReader(io.StringIO((decision.OUT/"stage-4k7-metrics.csv").read_text())))
        doc = (decision.OUT/"stage-4k8.md").read_text(encoding="utf8")
        table = [[c.strip() for c in line.split("|")[1:-1]] for line in doc.splitlines()
                 if line.startswith("| ")][2:]
        self.assertEqual(len(table), 10)
        last = 100
        for name, *values in table:
            batch = [r for r in rows if r["arm"] == name.lower().replace("-", "_")]
            self.assertEqual(len(batch), 8)
            def total(k):
                return sum(float(r[k]) for r in batch)
            estimates = [total(k)/8 for k in ("auc", "a150", "a200", "collision", "emergency")]
            estimates.extend([100*total("kept")/total("a100"), 100*total("recovered")/(800-total("a100")),
                              total("sim")/80000])
            self.assertLessEqual(estimates[0], last)
            last = estimates[0]
            for i, (written, actual) in enumerate(zip(values, estimates, strict=True)):
                self.assertAlmostEqual(float(written), actual, delta=.000501 if i < 5 else .005001)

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
