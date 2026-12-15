import unittest

from curriculum.records import scenario
from curriculum.stage4a1 import flat, followups, recent


def ledger(steps):
    records = []
    for i, length in enumerate(steps):
        records.append(dict(case=scenario("train", 11, "hard", i)))
        records.append(dict(index=i, steps=length, outcome="Collision"))
    records.append(dict(case=scenario("train", 11, "hard", len(steps))))
    return records


class TrainingWindowTest(unittest.TestCase):
    def test_open_left_closed_right_no_future_or_unfinished_episode(self):
        records = ledger([2000] * 45 + [1, 1999] + [2000] * 4 + [1])
        selected = recent(records, 11)
        self.assertEqual([c["end"] for c in selected],
                         [90001, 92000, 94000, 96000, 98000, 100000])
        self.assertEqual(selected[-1]["delay"], records[-5]["case"]["delay"])
        self.assertEqual(recent(records[:-2], 11), selected)
        cuts = recent(ledger([2000] * 100), 11)
        self.assertEqual([c["cut"] for c in cuts], [100000] * 5 + [150000] * 5)

    def test_invalid_terminal_or_wrong_split(self):
        for bad in (dict(steps=0), dict(index=1), dict(outcome="Probe Horizon")):
            records = ledger([2000])
            records[1].update(bad)
            with self.assertRaises(ValueError):
                recent(records, 11)
        records = ledger([2000])
        records[0]["case"] = scenario("validation", 11, "hard", 0)
        with self.assertRaises(ValueError):
            recent(records, 11)

    def test_pairing_follows_current_policy_not_training_outcome(self):
        first = recent(ledger([2000] * 50), 11)
        first[2]["train_outcome"] = "Arrived"
        rows = [dict(c, outcome="Arrived") for c in first]
        self.assertEqual(followups(first, rows), {})
        rows[2]["outcome"] = "Collision"
        extra = flat(followups(first, rows))
        self.assertEqual(len(extra), 5)
        self.assertEqual({c["sumo"] for c in extra}, {first[2]["sumo"]})
        pair = [first[2]] + extra
        self.assertEqual(len({c["delay"] for c in pair}), 3)
        for stream in range(3):
            subset = [c for c in pair if c["stream"] == stream]
            self.assertEqual({c["checkpoint"] for c in subset}, {50000, 100000})
            self.assertEqual(len({c["delay"] for c in subset}), 1)
        with self.assertRaises(ValueError):
            followups(first, rows[::-1])
        with self.assertRaises(ValueError):
            followups(first, rows[:-1])
