import unittest

from curriculum.stage4k3 import schedule, waiting


class CycleTests(unittest.TestCase):
    def test_overshoot(self):
        cfg = dict(half=75, second_steps=150, pivot=500)
        self.assertFalse(waiting(cfg, 390, 74))
        self.assertTrue(waiting(cfg, 399, 85))
        self.assertFalse(waiting(cfg, 500, 85))
        self.assertFalse(waiting(cfg, 499, 150))

    def test_resume_history(self):
        cfg = dict(seed=304, curriculum_seed=10304, prefix=10, steps=100, replay_steps=6,
                   half=3, second_steps=6, pivot=50, background_start=3, window=2,
                   history=[dict(index=i, first_hash=str(i)) for i in (1, 0)])
        s = schedule("natural", cfg)
        s.memory.update(background=3)
        s.control["hard"] = 11
        a = s.next_case(304, 0)
        s.charge_rehearsal(a, 4)
        s.finish_rehearsal(a, "Arrived")
        s.control["hard"] += 4
        self.assertEqual(s.next_case(304, 1)["index"], 3)
        s.control["hard"] = 51
        b = s.next_case(304, 2)
        self.assertEqual((b["index"], b["rehearsal_limit"]), (0, 2))
