import unittest

from curriculum.stage5a6 import FORMAL, points


class EvaluationPanel(unittest.TestCase):
    def test_exact_snapshot_grid(self):
        job = dict(events=dict(first_end=132000),
                   checkpoints=dict.fromkeys(map(str, (132000, 150000, 175000, 200000))))
        grid = points(job)
        self.assertEqual([grid[k] for k in FORMAL], [150000, 200000])
        for k in tuple(job["checkpoints"]):
            with self.assertRaises(ValueError):
                points(dict(job, checkpoints={t: None for t in job["checkpoints"] if t != k}))
        with self.assertRaises(ValueError):
            points(dict(job, events=dict(first_end=150000)))

    def test_only_primary_contrast_is_gated(self):
        from curriculum.stage5a1 import protocol
        from curriculum.stage5a6_analysis import METHODS, contrasts, passes

        rules = protocol()["evaluation"]
        row = dict(auc=1., wins=5, auc_lo=.01, collision=1.)
        self.assertTrue(passes(row, rules))
        for change in (dict(auc=.99), dict(wins=4), dict(auc_lo=0.), dict(collision=1.01)):
            self.assertFalse(passes(dict(row, **change), rules))
        metrics = [dict(seed=s, arm=m, auc=1 if m == "continuous" else 0,
                        a150=4 if m == "continuous" else 0, a200=0, collision=1, emergency=0, timeout=0)
                   for s in rules["bootstrap_order"] for m in METHODS]
        results, pairs = contrasts(metrics, rules)
        self.assertEqual(len(results), 33)
        self.assertEqual(len(pairs), 264)
        self.assertEqual(results[0]["comparison"], "continuous-cycle")
        self.assertEqual(results[0]["passed"], 1)
        self.assertTrue(all(r["passed"] == "" for r in results[1:]))
        with self.assertRaises(ValueError):
            contrasts(metrics[:-1], rules)

    def test_transitions_require_same_delay_and_traffic(self):
        from curriculum.stage5a6_analysis import cells

        case = dict(split="diagnostic", seed=473, index=1, sumo=1, behavior=1, delay=2, level="hard",
                    outcome="Collision")
        other = dict(case, outcome="Arrived")
        self.assertEqual(cells([case], [other])["CA"], 1)
        for key in ("delay", "sumo", "index"):
            with self.assertRaises(ValueError):
                cells([case], [dict(other, **{key: 20})])
