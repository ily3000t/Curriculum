import unittest

from curriculum.records import LEVELS, scenario
from curriculum.schedule import Schedule, learnability, normalized_area


def probes(counts, n=10):
    return [dict(scenario("probe", 11, level, j), steps=10,
                 outcome="Arrived" if j < count else "Collision")
            for level, count in zip(LEVELS, counts) for j in range(n)]


class SchedulingTests(unittest.TestCase):
    def test_sfl_score_and_charging(self):
        schedule = Schedule("sfl", 42, 1000, random_fraction=0.)
        report = schedule.update(probes([1, 5, 9]), 10)
        self.assertEqual(schedule.spent, 300)
        for level, expected in zip(LEVELS, (0.09, 0.25, 0.09)):
            self.assertAlmostEqual(report["scores"][level], expected)
        self.assertEqual({schedule.next_level() for _ in range(20)}, {"medium"})
        for value in (1.1, -1, float("nan")):
            with self.assertRaises(ValueError):
                learnability(value)

    def test_flat_and_symmetric_scores(self):
        for counts in ([10]*3, [0]*3, [0, 10, 10]):
            schedule = Schedule("sfl", 11, 1000)
            schedule.update(probes(counts), 10)
            self.assertEqual(schedule.top, LEVELS)
            self.assertEqual(set(schedule.next_level() for _ in range(50)), set(LEVELS))
        schedule = Schedule("sfl", 23, 1000)
        schedule.update(probes([1, 0, 9]), 10)
        self.assertEqual(schedule.top, ("easy", "hard"))

    def test_no_invalid_probe_sources(self):
        schedule = Schedule("sfl", 42, 1000)
        rows = probes([1, 2, 3])
        for bad in (rows[:-1], rows[:-1] + [rows[-2]], [dict(r, split="validation") for r in rows]):
            with self.assertRaises(ValueError):
                schedule.update(bad, 10)
        self.assertEqual(schedule.spent, 0)

    def test_reproducible_mixture(self):
        def sample():
            s = Schedule("sfl", 13, 50_000, random_fraction=0.2)
            s.update(probes([1, 5, 9]), 10)
            return [s.next_level() for _ in range(10_000)]
        values = sample()
        self.assertEqual(values, sample())
        self.assertAlmostEqual(values.count("medium")/len(values), 0.8+0.2/3, delta=0.02)

    def test_fixed_and_random_schedules(self):
        staged = Schedule("staged", 13, 3000)
        for n, expected in [(0, "easy"), (999, "easy"), (1001, "medium"), (2100, "hard")]:
            staged.control["easy"] = n
            self.assertEqual(staged.next_level(), expected)
        self.assertEqual(Schedule("hard", 13, 900).next_level(), "hard")
        uniform = Schedule("uniform", 13, 3000)
        sfl = Schedule("sfl", 13, 3000)
        self.assertEqual([uniform.next_level() for _ in range(40)], [sfl.next_level() for _ in range(40)])

    def test_uneven_checkpoints(self):
        self.assertAlmostEqual(normalized_area([(0, 0), (1, 1), (4, 1)]), 0.875)
        with self.assertRaises(ValueError):
            normalized_area([(0, 0), (1, 1), (1, 1)])
