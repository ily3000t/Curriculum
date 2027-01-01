from unittest import TestCase
from curriculum.stage5ar5 import allocation, pair
from curriculum.stage5ar3 import BANDS, ARMS, dev


class Formal(TestCase):
    def test_work(self):
        q = allocation()
        self.assertEqual(list(q), [f"{s}-{a}" for s in dev.seeds for a in ARMS])
        self.assertEqual(len(q), 16)
        self.assertEqual(sum(q.values()), 1120000)
        self.assertEqual(set(q.values()), {70000})

    def test_controls(self):
        row = dict(
            first_policy="a",
            chain="b",
            exposure=dict(E_steps=52000),
            visits={b: list(range(9)) for b in BANDS},
        )
        self.assertEqual(pair(row, row), dict.fromkeys(BANDS, 9))
        for patch in [
            dict(chain="c"),
            dict(first_policy="d"),
            dict(exposure=dict(E_steps=50000)),
            dict(visits={b: list(range(7)) for b in BANDS}),
        ]:
            with self.assertRaises(ValueError):
                pair(row, dict(row, **patch))
