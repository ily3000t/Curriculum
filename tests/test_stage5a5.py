import tempfile
import unittest
from pathlib import Path

from curriculum.mixed_training import allocation, bounds, reconcile, targets
from curriculum.stage5a1 import MODES


class FormalBudget(unittest.TestCase):
    def test_charge_shared_prefix_once(self):
        jobs = allocation()
        self.assertEqual(len(jobs), 32)
        self.assertEqual(sum(jobs.values()), 1920000)
        for seed in (304, 309, 329, 361, 363, 392, 426, 440):
            self.assertEqual(jobs[f"{seed}-shared"], 30000)
            for mode in MODES:
                self.assertEqual(jobs[f"{seed}-{mode}"], 70000)

    def test_pause_after_post_update_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            for phase in ("shared", *MODES):
                stop = Path(temp)/phase
                lo, hi = bounds(phase)
                full = list(targets(phase, lo, stop))
                partial = targets(phase, lo, stop)
                first = next(partial)
                stop.touch()
                self.assertEqual(list(partial), [])
                continued = list(targets(phase, first[1], Path(temp)/"continue"))
                self.assertEqual([first]+continued, full)
                self.assertEqual(full[-1][1], hi)
                self.assertEqual([t for _, t in full], list(range(lo+10000, hi+1, 10000)))
                if phase != "shared":
                    self.assertIn(("pivot", 150000), full)
                    self.assertEqual(full[-1], ("end", 200000))
                with self.assertRaises(ValueError):
                    list(targets(phase, lo+1, stop))

    def test_common_pairs_require_identity_and_order(self):
        reports = {a: dict(first_policy="same", visits={b: list(range(8)) for b in ("low", "middle", "high")})
                   for a in MODES}
        reports["continuous"]["visits"]["high"].append(9)
        self.assertEqual(reconcile(reports), dict(low=8, middle=8, high=8))
        reports["continuous"]["visits"]["high"].reverse()
        with self.assertRaises(ValueError):
            reconcile(reports)
        reports["continuous"]["visits"]["high"] = list(range(7))
        with self.assertRaises(ValueError):
            reconcile(reports)
