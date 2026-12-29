import unittest

from curriculum import stage4j3 as flow
from curriculum.j_panel import public


class FlowTests(unittest.TestCase):
    def test_paired_marginals_and_patterns(self):
        data, _ = flow.compute(public(), None)
        for r in data["transitions"]:
            self.assertEqual(sum(list(r.values())[3:]), 100 if r["seed"] else 800)
        for r in data["overlaps"]:
            self.assertEqual(sum(v for k, v in r.items() if len(k) == 4 and set(k) <= set("HRFN-")),
                             100 if r["seed"] else 800)
            self.assertEqual(r["both_fail"], r["----"]+r["HR--"]+r["H---"]+r["-R--"])
            if r["seed"] == 0:
                traffic = [x for x in data["traffic"] if x["step"] == r["step"]]
                self.assertEqual(len(traffic), 100)
                for k, field in [("--F-", "fresh_only"), ("---N", "natural_only"), ("----", "all_fail")]:
                    self.assertEqual(r[k], sum(x[field] for x in traffic))

    def test_unique_is_among_four(self):
        r = dict(hard20="C", replay20="E", fresh20="A", natural20="C")
        self.assertEqual(flow.pattern(r, "20"), "--F-")
        r["hard20"] = "A"
        self.assertEqual(flow.pattern(r, "20"), "H-F-")
