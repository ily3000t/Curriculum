import json
import unittest

from curriculum import stage4j5 as report
from curriculum.j_panel import public


class SynthesisTests(unittest.TestCase):
    def test_all_facets_and_embedded_data(self):
        rows = public()
        result, files = report.compute(rows, None)
        self.assertEqual(len(result["checks"]), 13)
        for check in result["checks"]:
            g = [x for x in result["overlap"] if x["feature"] == check["feature"] and x["step"] == 200000]
            for col, total in dict(n=800, fresh_only=22, natural_only=25, both_fail=87, all_fail=26).items():
                self.assertEqual(sum(x[col] for x in g), total)
        html = files["stage-4j5.html"]
        d = json.loads(html.split('id="payload">')[1].split('</script>')[0])
        self.assertEqual(len(d["rows"]), 800)
        for r, (seed, i, words, _, base) in zip(rows, d["rows"]):
            self.assertEqual((seed, i, words[2], base, words[8], words[10]),
                             (r["seed"], r["case"], r["base"], r["base"], r["fresh20"], r["natural20"]))
        self.assertNotIn("@DATA@", html)
        self.assertLess(len(html.encode()), 1024*1024)

    def test_cost_and_arrivals(self):
        arms = report.compare(public(), report.records("stage-4i5.csv"))
        self.assertEqual([a["end"] for a in arms], [587, 601, 610, 582])
        self.assertEqual([a["cost"] for a in arms], [2659086, 3489811, 3490821, 2654440])
