import unittest

from curriculum.pilot import ROOT, matched_arguments, plan, read
from curriculum.stage4d import training_trace
from curriculum.stage4e5 import ARMS, CONFIRMED, PAIRS, check_screens, contrast, paid_choices


class AblationTests(unittest.TestCase):
    def test_development_only_and_one_prefix_per_seed(self):
        cfg = read(ROOT / "configs/stage4e5.json")
        jobs = plan(cfg)
        self.assertEqual(ARMS, ("hard", "d0", "d2", "e0", "e1", "e2", "e3"))
        self.assertEqual(len(set(PAIRS)), 8)
        self.assertEqual([(j["seed"], j["method"]) for j in jobs],
                         [(s, m) for s in (67, 79) for m in ARMS])
        self.assertEqual(len(plan(read(ROOT / "configs/stage4e5-smoke.json"))), len(ARMS))
        for job in jobs:
            if job["method"] == "hard":
                hard = dict(job, prefix="shared")
                continue
            args = matched_arguments(cfg, job, None, hard)
            self.assertEqual(args[-2:], ["--fork-hard", str(ROOT / "runs" / "shared")])
            self.assertNotIn("--study", args)
            self.assertNotIn("--probe-episodes", args)

    def test_extra_probes_cannot_hide_a_changed_primary_trace_or_cost(self):
        base = dict(steps=90, pool=[1])
        extra = dict(steps=7, complete=False, evidence=[])
        confirmed = dict(base, steps=97, confirmation=extra)
        reports = {m: confirmed if m in CONFIRMED else base for m in ARMS[1:]}
        rows = {m: [dict(trajectory="a")] for m in reports}
        for method in CONFIRMED:
            rows[method].append(dict(confirmation_stream=1))
        self.assertTrue(check_screens(reports, rows)["fallback"])
        with self.assertRaisesRegex(ValueError, "primary"):
            check_screens(reports, dict(rows, e3=[dict(trajectory="b")]))
        with self.assertRaisesRegex(ValueError, "within-group"):
            check_screens(dict(reports, e3=dict(confirmed, steps=96)), rows)
        extra["steps"] = 6
        with self.assertRaisesRegex(ValueError, "cost"):
            check_screens(reports, rows)

    def test_overlapping_trace_and_paid_starts_ignore_an_unspent_reset(self):
        a = dict(index=8, regression=True, rehearsal=5)
        b = dict(a, index=9, rehearsal=6)
        terminal = dict(steps=5)
        ledger = [dict(case=a), terminal, dict(case=b)]
        self.assertEqual(training_trace(ledger, 4), [a])
        self.assertEqual(training_trace(ledger, 5), [a, terminal, b])
        self.assertEqual(paid_choices(ledger, 5), [(8, True)])
        self.assertEqual(paid_choices(ledger, 6), [(8, True), (9, True)])
        self.assertEqual(contrast([8, 9, 8], [8, 8]),
                         dict(changed_positions=[2], first_change=2, extra_starts=1))
        self.assertIsNone(contrast([], [8])["first_change"])
