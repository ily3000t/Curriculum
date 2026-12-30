import unittest

from curriculum.mixed_schedule import MixedSchedule, Source, needs_practice, next_source
if __package__:
    from .test_stage5a2 import fixture
else:
    from test_stage5a2 import fixture


class SchedulingTests(unittest.TestCase):
    def test_three_modes(self):
        def choices(t, used):
            return [needs_practice(mode, t, 132000, 150000, 200000, used, 15000)
                    for mode in ("cycle", "window", "continuous")]
        self.assertEqual(choices(135000, 2000), [True, False, False])
        self.assertEqual(choices(140000, 2500), [True, True, False])
        self.assertEqual(choices(150000, 7500), [True, False, False])
        self.assertEqual(choices(150001, 7500), [True, True, False])
        self.assertEqual(choices(198500, 14999), [True]*3)
        self.assertEqual(choices(200000, 15000), [False]*3)
        with self.assertRaises(ValueError):
            choices(199999, 12000)

    def test_dose_in_steps_not_episode_count(self):
        self.assertEqual(next_source(20, 100, 100, 200, Source.TRANSFER), Source.HISTORY)
        self.assertEqual(next_source(70, 100, 100, 200, Source.TRANSFER), Source.TRANSFER)
        self.assertEqual(next_source(0, 0, 0, 200, Source.REPEAT), Source.REPEAT)
        self.assertEqual(next_source(0, 0, 100, 0, Source.TRANSFER), Source.HISTORY)
        with self.assertRaises(ValueError):
            next_source(1, 2, 1, 2, Source.TRANSFER)

    @staticmethod
    def start(**kwargs):
        cfg = dict(fixture(), curriculum_seed=10304, prefix=1000, steps=10000,
                   pivot=5000, second_steps=60, second_by_band=dict(low=21, middle=21, high=18))
        s = MixedSchedule("cycle", cfg, **kwargs)
        s.memory.update(background=5, first=3)
        s.episodes["hard"] = 8
        s.control["hard"] = 2000
        return s

    def test_rounding_and_source_integrity(self):
        s = self.start()
        self.assertEqual(s.limits, dict(low=11, middle=10, high=9))
        h = s.next_case(304, 8)
        self.assertEqual(h["role"], "natural")
        with self.assertRaises(ValueError):
            s.next_case(304, 9)
        with self.assertRaises(ValueError):
            s.charge_rehearsal(h, 31)
        s.charge_rehearsal(h, 17)
        s.control["hard"] += 17
        s.finish_rehearsal(h, "Arrived")
        b = s.next_case(304, 9)
        self.assertEqual((b["pair"], b["rehearsal_limit"]), (0, 11))
        self.assertEqual(b["index"], s.cfg["pairs"][0]["b"]["index"])
        with self.assertRaises(ValueError):
            s.charge_rehearsal(dict(b, delay=1), 1)

    def test_pure_paired_control(self):
        s = self.start(history_steps=0, paired_source=Source.REPEAT)
        self.assertEqual(s.next_case(304, 8)["index"], s.cfg["pairs"][0]["a"]["index"])
        with self.assertRaises(ValueError):
            self.start(history_steps=-1)

    def test_per_action_charges_under_unequal_durations(self):
        for mode in ("cycle", "window", "continuous"):
            s = MixedSchedule(mode, self.start().cfg)
            seen = []
            while s.spent < s.budget:
                index = s.episodes["hard"]
                case = s.next_case(304, index)
                n = min(200 if index < 8 else 71+index % 53, s.budget-s.spent)
                if case.get("rehearsal"):
                    seen.append(case["sumo"])
                    n = min(n, case["rehearsal_limit"])
                    for _ in range(n):
                        s.control["hard"] += 1
                        s.charge_rehearsal(case, 1)
                    s.finish_rehearsal(case, "Rehearsal Budget")
                else:
                    s.control["hard"] += n
            self.assertEqual(s.spent, 10000)
            self.assertEqual(s.memory["mix"]["start"], 1600)
            self.assertEqual(s.memory["mix"]["history_used"], 30)
            self.assertEqual(s.memory["used"], s.limits)
            self.assertEqual(len(set(seen)), 4)
            self.assertEqual(s.next_case(304, s.episodes["hard"])["role"], "background")
