import unittest
from curriculum.stage5ar6_gate import FirstOnly
from curriculum.stage4h4a import BANDS

if __package__:
    from .test_stage5a2 import fixture
else:
    from test_stage5a2 import fixture


class Dispatch(unittest.TestCase):
    def make(self):
        cfg = dict(
            fixture(),
            steps=50,
            prefix=5,
            pivot=20,
            curriculum_seed=7,
            second_steps=6,
            second_by_band=dict.fromkeys(BANDS, 2),
        )
        s = FirstOnly(cfg)
        for i in range(8):
            case = s.next_case(304, i)
            if i < 5:
                self.assertEqual(case["role"], "background")
            else:
                self.assertEqual((case["role"], case["pair"]), ("first", i - 5))
            s.control["hard"] += 1
        return s

    def test_continuation(self):
        s = self.make()
        for i in range(8, 50):
            c = s.next_case(304, i)
            self.assertEqual((c["index"], c["role"]), (i - 3, "background"))
            self.assertNotIn("rehearsal", c)
            s.control["hard"] += 1
        self.assertEqual(s.memory["mix"]["start"], 8)
        self.assertEqual(sum(s.memory["used"].values()), 0)

    def test_wrong_fork(self):
        for entry in (dict(background=9), dict(mix=dict(rule=["cycle"])), dict(active=1)):
            s = self.make()
            s.memory.update(entry)
            with self.assertRaises(ValueError):
                s.next_case(304, 8)
