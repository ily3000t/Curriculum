import unittest

from curriculum.stage5ar7_gate import DelayedFresh
from curriculum.stage4h4a import BANDS

if __package__:
    from .test_stage5a2 import fixture
else:
    from test_stage5a2 import fixture


class Switches(unittest.TestCase):
    def make(self):
        cfg = dict(
            fixture(),
            steps=50,
            prefix=5,
            pivot=20,
            late=35,
            curriculum_seed=7,
            half=3,
            second_steps=6,
            second_by_band=dict.fromkeys(BANDS, 2),
        )
        s = DelayedFresh(cfg)
        for i in range(20):
            case = s.next_case(304, i)
            self.assertEqual(case["role"], "first" if 5 <= i < 8 else "background")
            s.control["hard"] += 1
        return s

    def test_overflow_and_second_block_cursor(self):
        s = self.make()
        for i in range(20, 22):
            c = s.next_case(304, i)
            self.assertEqual(c["pair"], i - 20)
            self.assertEqual(c["delay"], s.pairs[i - 20]["a"]["delay"])
            self.assertEqual(c["sumo"], s.pairs[i - 20]["b"]["sumo"])
            s.charge_rehearsal(c, 2)
            s.finish_rehearsal(c, "Max Steps")
            s.control["hard"] += 2
        self.assertEqual(sum(s.memory["used"].values()), 4)
        self.assertEqual(s.next_case(304, 22)["index"], 17)
        s.control["hard"] += 12
        c = s.next_case(304, 23)
        self.assertEqual((c["pair"], c["rehearsal_limit"]), (2, 2))
        s.charge_rehearsal(c, 2)
        s.finish_rehearsal(c, "Max Steps")
        s.control["hard"] += 2
        self.assertEqual(s.next_case(304, 24)["index"], 18)
        self.assertEqual(sum(s.memory["used"].values()), 6)

    def test_reject_mismatched_fork(self):
        s = self.make()
        s.memory["mix"]["rule"] = ["cycle"]
        with self.assertRaises(ValueError):
            s.next_case(304, 20)
