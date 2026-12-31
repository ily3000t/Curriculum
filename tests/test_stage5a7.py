import unittest

from curriculum.mixed_schedule import MixedSchedule
from curriculum.source_controls import history_projection, replay
from curriculum.stage5a7 import grouped_finals
from curriculum.step_budget import LIMIT

if __package__:
    from .test_stage5a2 import fixture
else:
    from test_stage5a2 import fixture


class SourceChecks(unittest.TestCase):
    def test_grouping_uses_same_traffic_at_both_steps(self):
        def panel(events):
            return [dict(split="unseen", seed=473, index=i, sumo=i, behavior=i,
                         delay=2, level=1, steps=1, absolute_jerk=0, outcome=event)
                    for i, event in enumerate(events)]

        a, c, e = "Arrived", "Collision", "Emergency Stopping"
        batches = [panel(s) for s in ((a, a, c), (a, c, c), (a, c, c), (e, a, a))]
        both, fresh, mixed, neither = grouped_finals(304, *batches)
        self.assertEqual((both["AE"], fresh["CA"], mixed["cases"], neither["CA"]), (1, 1, 0, 1))
        for batch in batches:
            batch.reverse()
            with self.assertRaises(ValueError):
                grouped_finals(304, *batches)
            batch.reverse()

    def setUp(self):
        self.cfg = dict(fixture(), steps=10000, prefix=850, pivot=4000, curriculum_seed=10304,
                        second_steps=60, second_by_band=dict(low=20, middle=20, high=20))
        self.reads = range(10001)

    def stream(self, h):
        s = MixedSchedule("cycle", self.cfg, history_steps=h)
        result = []
        while s.spent < s.budget:
            i, t = s.episodes["hard"], s.spent
            c = s.next_case(304, i)
            n = min(200, s.budget-t)
            if c.get("rehearsal"):
                n = min(c["rehearsal_limit"], 20)
                s.charge_rehearsal(c, n)
                s.finish_rehearsal(c, "Arrived")
            result.append((i, c, t, n, "Arrived" if t+n < s.budget else None))
            s.control["hard"] += n
        return result

    def test_same_cycle_different_sources(self):
        for h in (0, 30, 60):
            row, _, _ = replay(self.cfg, self.stream(h), h, self.reads)
            self.assertEqual((row["first_end"], row["E"], row["reads"]), (1600, 8340, 60))
            self.assertEqual((row["H"], row["B"]), (h, 60-h))

    def test_wrong_delay_or_ratio_fails(self):
        records = self.stream(0)
        with self.assertRaises(ValueError):
            replay(self.cfg, records, 30, self.reads)
        records[8][1]["delay"] += 1
        with self.assertRaises(ValueError):
            replay(self.cfg, records, 0, self.reads)

    def test_projection_needs_valid_history_lengths(self):
        reference = self.stream(60)
        old = [r for r in reference if r[1]["role"] != "first"]
        # The old schedule has additional complete background episodes in place of the A round.
        old[-1] = (*old[-1][:3], 200, "Arrived")
        old.append((len(old), dict(role="background"), 10000, 0, None))
        result = history_projection(self.cfg, self.stream(0), old)
        self.assertEqual(replay(self.cfg, result, 60, self.reads)[0]["H_cases"], 3)
        old[5] = (*old[5][:-1], LIMIT)
        with self.assertRaises(ValueError):
            history_projection(self.cfg, self.stream(0), old)
        with self.assertRaises(ValueError):
            history_projection(self.cfg, self.stream(0), reference)
