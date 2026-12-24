import copy
import unittest

from curriculum.records import scenario
from curriculum.stage4h4a import BANDS
from curriculum.stratified_traffic import StratifiedSchedule, apportion


def settings():
    pairs = [dict(a=scenario("train", 617, "hard", 50000+2*i),
                  b=scenario("train", 617, "hard", 50001+2*i), band=b, gap=.01)
             for i, b in enumerate(BANDS * 2)]
    return dict(seed=617, curriculum_seed=10617, prefix=10, steps=50, first_cases=6,
                pairs=pairs, first_by_band=dict.fromkeys(BANDS, 2),
                second_by_band=dict(zip(BANDS, (4, 3, 2))), second_steps=9)


def after_first(arm):
    s = StratifiedSchedule(arm, settings())
    for i in range(7):
        case = s.next_case(617, i)
        assert case["role"] == ("background" if i == 0 else "first")
        s.control["hard"] += 11 if i == 0 else 2
    return s


class StratifiedTests(unittest.TestCase):
    def test_natural_weights_and_stable_ties(self):
        self.assertEqual(list(apportion(750, dict(zip(BANDS, (358, 331, 335)))).values()), [262, 243, 245])
        self.assertEqual(list(apportion(5, dict.fromkeys(BANDS, 1)).values()), [2, 2, 1])
        with self.assertRaises(ValueError):
            apportion(2, dict.fromkeys(BANDS, 1))

    def test_round_robin_closed_bands_and_different_durations(self):
        for arm, lengths, ids in (("replay", [2, 3, 2, 2], [0, 1, 2, 3]),
                                  ("fresh", [4, 2, 2, 1], [0, 1, 2, 4])):
            s = after_first(arm)
            for episode, (length, i) in enumerate(zip(lengths, ids), 7):
                case = s.next_case(617, episode)
                self.assertEqual(case["pair"], i)
                self.assertEqual(case["delay"], s.pairs[i]["a"]["delay"])
                self.assertEqual(case["sumo"], s.pairs[i]["a" if arm == "replay" else "b"]["sumo"])
                s.charge_rehearsal(case, length)
                s.finish_rehearsal(case, "Arrived")
                s.control["hard"] += length
            self.assertEqual(s.memory["used"], s.cfg["second_by_band"])
            self.assertEqual(s.next_case(617, 11)["index"], 1)

    def test_no_borrowing_or_silent_fallback(self):
        s = after_first("fresh")
        for i in range(7, 11):
            case = s.next_case(617, i)
            with self.assertRaisesRegex(ValueError, "overrun"):
                s.charge_rehearsal(case, case["rehearsal_limit"] + 1)
            s.charge_rehearsal(case, 1 if i in (7, 10) else case["rehearsal_limit"])
            s.finish_rehearsal(case, "Collision")
        with self.assertRaisesRegex(ValueError, "exhausted"):
            s.next_case(617, 11)

    def test_copy_mid_band_and_hard_control(self):
        s = after_first("replay")
        case = s.next_case(617, 7)
        s.charge_rehearsal(case, 1)
        t = after_first("replay")
        t.memory, t.episodes = copy.deepcopy(s.memory), s.episodes.copy()
        t.finish_rehearsal(case, "Arrived")
        self.assertEqual(t.next_case(617, 8)["pair"], 1)
        hard = StratifiedSchedule("hard", settings())
        hard.control["hard"] = 20
        self.assertEqual(hard.next_case(617, 0)["role"], "background")
