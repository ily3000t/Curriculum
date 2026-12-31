import unittest

from curriculum.stage5b1 import candidates


class Eligibility(unittest.TestCase):
    def setUp(self):
        self.pairs = [dict(band=b) for b in ("low", "middle", "high")*4]

    def test_only_past_visits_remove_a_pair(self):
        self.assertEqual(candidates(self.pairs, range(12), [0, 1, 2, 3]), list(range(4, 12)))
        self.assertEqual(candidates(self.pairs, range(12), []), list(range(12)))

    def test_reordered_unknown_and_duplicate_ids_rejected(self):
        for ids in ([0, 3, 3], [1, 7], [2, 12], [5, 2]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                candidates(self.pairs, range(12), ids)
        with self.assertRaises(ValueError):
            candidates(self.pairs, range(11), [])
