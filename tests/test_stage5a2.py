import unittest

from curriculum.records import scenario
from curriculum.scenario_pools import ScenarioPool, Source
from curriculum.stage4h4a import BANDS, START


def fixture():
    def case(i):
        return scenario("train", 304, "hard", START+i)
    return dict(seed=304, background_start=5, window=3,
                history=[dict(index=i, first_hash="c"*64) for i in (3, 1, 2)],
                first_cases=3, first_by_band=dict.fromkeys(BANDS, 1),
                pairs=[dict(a=case(i), b=case(3+i), band=b, gap=.01,
                            first_hash="a"*64, fresh_hash="b"*64) for i, b in enumerate(BANDS)])


class PoolTests(unittest.TestCase):
    def test_immutable_sources(self):
        cfg = fixture()
        p = ScenarioPool.from_config(cfg)
        cfg["pairs"][0]["b"]["index"] = 0
        a = p.case(Source.FIRST, 0)
        b = p.case(Source.TRANSFER, 0, completed=3, limit=4)
        self.assertEqual(b["index"], START+3)
        self.assertEqual(a["delay"], b["delay"])
        self.assertNotEqual(a["sumo"], b["sumo"])
        h = p.case(Source.HISTORY, 0, completed=3, limit=1)
        self.assertEqual(h["index"], 3)
        self.assertEqual(p.case(Source.NEW, 5)["index"], 5)
        self.assertEqual(p.queues()["high"], (2,))

    def test_boundaries(self):
        p = ScenarioPool.from_config(fixture())
        for source, i, n, limit in [(Source.NEW, 4, 0, None), (Source.NEW, START, 0, None),
                                     (Source.FIRST, 2, 0, None), (Source.TRANSFER, 0, 2, 100),
                                     (Source.REPEAT, -1, 3, 1), (Source.HISTORY, 3, 3, 1),
                                     (Source.HISTORY, 1, 3, 0)]:
            with self.assertRaises(ValueError):
                p.case(source, i, completed=n, limit=limit)

    def test_reject_invalid_traffic_and_history(self):
        for field, value in (("gap", .1), ("a", scenario("test", 304, "hard", START)),
                             ("b", scenario("train", 304, "hard", START+2))):
            cfg = fixture()
            cfg["pairs"][0][field] = value
            with self.assertRaises(ValueError):
                ScenarioPool.from_config(cfg)
        cfg = fixture()
        cfg["history"][1]["index"] = 4
        with self.assertRaises(ValueError):
            ScenarioPool.from_config(cfg)
