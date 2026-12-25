import unittest

from curriculum.stage4h4d import ARMS, GRID, common_ids, job_key


class TransferTests(unittest.TestCase):
    def test_grid_only_shares_actual_prefix(self):
        jobs = [job_key(163, "unseen", arm, t) for arm in ARMS for t in GRID]
        self.assertEqual(len(set(jobs)), 9)
        self.assertEqual(job_key(163, "unseen", "fresh", 100000), "163-unseen-hard-100000")
        self.assertEqual(job_key(113, "seen-113", "replay", 150000), "113-seen-113-replay-150000")

    def test_common_originals_exclude_both_unilateral_tails(self):
        def events(ids):
            return dict(second_events=[dict(pair=i) for i in ids])
        report = dict(arms=dict(replay=events([0, 1, 3, 4]), fresh=events([0, 1, 2, 4])),
                      common_pairs={"low": dict(common=1), "middle": dict(common=2)})
        self.assertEqual(common_ids(report), [0, 1, 4])
        report["common_pairs"]["low"]["common"] += 1
        with self.assertRaisesRegex(ValueError, "subset"):
            common_ids(report)
