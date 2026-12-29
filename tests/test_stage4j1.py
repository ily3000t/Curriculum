import unittest

from curriculum import j_panel as p, stage4j1 as fresh


class FreshTests(unittest.TestCase):
    def test_shared_prefix_and_recovery(self):
        rows = [dict(base="C", hard15="C", fresh15="A", hard20="C", fresh20="A"),
                dict(base="A", hard15="A", fresh15="A", hard20="A", fresh20="E")]
        d = fresh.compare(rows, "fresh", "hard")
        self.assertEqual((d["auc_pp"], d["kept"], d["recovered"], d["end"]), (12.5, -1, 1, 0))
        self.assertEqual((d["C_to_A"], d["A_to_E"]), (1, 1))

    def test_incomplete_panel(self):
        with self.assertRaises(ValueError):
            p.validate([])
