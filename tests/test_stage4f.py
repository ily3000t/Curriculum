import hashlib
import unittest

import numpy as np

from curriculum import pilot, stage4f
from curriculum.records import ROOT, scenario
from curriculum.audit import read


class CommonSeedsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read(ROOT / "configs/stage4f.json")

    def test_locked_grid(self):
        stage4f.validate(self.cfg)
        self.assertEqual(self.cfg["seeds"], [11, 23, 37, 59, 67, 79])
        self.assertEqual(len(stage4f.PAIRS), 7)
        for change in (dict(seeds=[11, 23]), dict(seeds=[101]), dict(validation_episodes=1),
                       dict(probe_episodes=9), dict(steps=100000)):
            with self.assertRaises(ValueError):
                stage4f.validate(dict(self.cfg, **change))

    def test_seed_mismatch(self):
        cfg = dict(method="d2", seed=67, curriculum_seed=10067, validation_seed=84)
        streams = dict(python=67, train=67, numpy=67, torch=67, screening=67, curriculum=10067, validation=84)
        meta = dict(config=dict(resolved=cfg), seeds=streams)
        stage4f.check_seeds(meta, 67)
        for k in streams:
            with self.assertRaises(ValueError):
                stage4f.check_seeds(dict(meta, seeds=dict(streams, **{k: 123})), 67)

    def test_shared_prefix_and_probe_flags_are_method_specific(self):
        for cfg in (self.cfg, read(ROOT / "configs/stage4f-smoke.json")):
            jobs = pilot.plan(cfg)
            self.assertEqual([(j["seed"], j["method"]) for j in jobs],
                             [(s, m) for s in cfg["seeds"] for m in stage4f.ARMS])
            for job in jobs:
                method = job["method"]
                if method == "hard":
                    hard = dict(job, prefix="shared")
                args = pilot.matched_arguments(cfg, job, None, hard)
                self.assertEqual("--pause-after" in args, method == "hard")
                self.assertEqual("--fork-hard" in args, method in stage4f.SCREENED)
                self.assertEqual("--probe-horizon" in args, method == "sfl")
                self.assertEqual("--probe-episodes" in args, method == "sfl")
                if method != "hard":
                    resumed = pilot.matched_arguments(cfg, job, ROOT / "prior", hard)
                    self.assertEqual(resumed[3:], ["--resume", str(ROOT / "prior")])
            with self.assertRaises(ValueError):
                pilot.matched_arguments(cfg, jobs[1], None, dict(hard, seed=0))

    def test_variable_duration_uses_the_same_delay_prefix(self):
        case = scenario("validation", 84, "hard", 0)
        full = np.random.RandomState(case["delay"]).randint(0, 21, 100).astype("u1").tobytes()
        rows = [dict(case, steps=i, delays=hashlib.sha256(full[:i]).hexdigest()) for i in (3, 99)]
        stage4f.check_delays(rows)
        rows[0]["steps"] += 1
        with self.assertRaises(ValueError):
            stage4f.check_delays(rows)

    def test_resampling_keeps_whole_seed_pairs_and_missing_rates(self):
        data = {}
        for seed in (11, 23):
            metrics = dict(auc=.125, fr=None if seed == 11 else .1)
            data[str(seed)] = dict(seed=seed, arms=dict(d2=dict(metrics=metrics)),
                                   contrasts={"d2-sfl": dict(delta=metrics)})
        report = stage4f.aggregate(data)
        self.assertEqual(report, stage4f.aggregate(data))
        result = report["paired"]["d2-sfl"]
        self.assertEqual(result["auc"]["ci95"], [.125, .125])
        self.assertEqual(result["auc"]["positive"], 2)
        self.assertIsNone(result["fr"])
        stats = stage4f.bootstrap([-1, 1, 0], np.array([[0, 1, 2]]))
        self.assertEqual((stats["positive"], stats["tied"], stats["negative"]), (1, 1, 1))
