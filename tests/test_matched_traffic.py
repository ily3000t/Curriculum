import copy
import unittest

from curriculum.matched_traffic import ExposureSchedule, select_pairs
from curriculum.records import scenario


def settings():
    cfg = dict(seed=613, curriculum_seed=10613, steps=100, prefix=10, second_steps=6, first_cases=2)
    records = [dict(case=scenario("train", 613, "hard", 50000+i), observation=str(i)) for i in range(4)]
    pool = dict(pairs=[dict(a=i, b=i+1, band="low") for i in (0, 2)], scores=[.1, .11, .1, .11])
    return cfg, records, pool


class ExposureTests(unittest.TestCase):
    def test_natural_prefix_first_pass_and_paired_delays(self):
        cfg, records, pool = settings()
        pairs = select_pairs(pool, records, 2)
        traces = {}
        for arm in ("hard", "fresh", "replay"):
            schedule = ExposureSchedule(arm, cfg, pairs)
            trace = []
            for episode, length in enumerate((12, 5, 4, 2, 4, 10)):
                case = schedule.next_case(613, episode)
                trace.append(case)
                schedule.control["hard"] += length
                if "rehearsal" in case:
                    schedule.charge_rehearsal(case, length)
                    schedule.finish_rehearsal(case, "Arrived")
            traces[arm] = trace
        self.assertEqual([x["index"] for x in traces["hard"]], list(range(6)))
        left, right = traces["replay"], traces["fresh"]
        self.assertEqual(left[:3], right[:3])
        self.assertEqual(left[-1], right[-1])
        self.assertEqual(left[-1]["index"], 1)
        for i in (1, 2):
            self.assertEqual(left[i]["sumo"], left[i+2]["sumo"])
            self.assertNotEqual(left[i]["sumo"], right[i+2]["sumo"])
            self.assertEqual(left[i+2]["delay"], right[i+2]["delay"])
        self.assertEqual([r["rehearsal_limit"] for r in left[3:5]], [6, 4])

    def test_no_silent_fallback_overrun_or_pool_exhaustion(self):
        cfg, records, pool = settings()
        schedule = ExposureSchedule("fresh", cfg, select_pairs(pool, records, 2))
        schedule.control["hard"] = 10
        for i in range(4):
            case = schedule.next_case(613, i)
        with self.assertRaisesRegex(ValueError, "overrun"):
            schedule.charge_rehearsal(case, 7)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            schedule.next_case(613, 4)

    def test_reject_duplicate_or_out_of_caliper_pair(self):
        _, records, pool = settings()
        for change in (dict(scores=[0., .5, .1, .11]), dict(pairs=[copy.copy(pool["pairs"][0])]*2)):
            with self.assertRaises(ValueError):
                select_pairs(dict(pool, **change), records, 2)
