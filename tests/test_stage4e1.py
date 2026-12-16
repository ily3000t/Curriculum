import unittest

from curriculum.records import scenario
from curriculum.stage4e1 import BEFORE, CUT, LATER, SEEDS, match_screen, panel


class DelayPanelTests(unittest.TestCase):
    def test_screen_confirmation_and_independent_test_streams(self):
        case = dict(scenario("train", 37, "hard", 4), cut=CUT, end=CUT)
        items = [r for block in panel([case]).values() for r in block]
        self.assertEqual(len(items), 12)
        self.assertEqual({r["delay"] for r in items if not r["stream"]}, {case["delay"]})
        self.assertEqual(len({r["delay"] for r in items}), 5)
        self.assertEqual({r["stream"] for r in items if r["checkpoint"] == LATER}, {3, 4})
        self.assertEqual({(r["sumo"], r["behavior"]) for r in items}, {(case["sumo"], case["behavior"])})
        with self.assertRaises(ValueError):
            panel([case, case])
        for change in (dict(split="validation"), dict(end=90000), dict(cut=LATER)):
            with self.assertRaisesRegex(ValueError, "window"):
                panel([dict(case, **change)])

    def test_replay_must_match_original_trajectory_pool_and_cost(self):
        sources = {str(s): dict(screen=dict(steps=0, pool=[])) for s in SEEDS}
        sources["37"]["screen"] = dict(steps=30, pool=[dict(index=4, previous="Arrived")])
        case = dict(scenario("train", 37, "hard", 4), stream=0, train_outcome="Collision",
                    initial_observation="same", trajectory="a", delays="b", steps=15, sim_steps=116)
        rows = [dict(case, checkpoint=BEFORE, outcome="Arrived"),
                dict(case, checkpoint=CUT, outcome="Collision")]
        match_screen(rows, rows, sources)
        with self.assertRaisesRegex(ValueError, "drift"):
            match_screen(rows, [rows[0], dict(rows[1], trajectory="wrong")], sources)
        sources["37"]["screen"]["steps"] = 31
        with self.assertRaisesRegex(ValueError, "charge"):
            match_screen(rows, rows, sources)
