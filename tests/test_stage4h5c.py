import unittest
from pathlib import Path
from unittest.mock import patch

from curriculum import stage4h5c as transfer
from curriculum.records import scenario


class TransferSourceTests(unittest.TestCase):
    def test_failed_training_audit_prevents_replay(self):
        with patch.object(transfer, "digest", return_value="sha"), \
                patch.object(transfer.stage4h5b, "verify", side_effect=ValueError("incomplete")), \
                patch.object(transfer.evaluation, "paired_sources") as runner:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                transfer.sources(None, None, Path("unused"))
            runner.assert_not_called()

    def test_single_prefix_and_independent_panels(self):
        e = transfer.evaluation
        cfg = transfer.protocol.EVALUATION
        pairs = [dict(a=scenario("train", 392, "hard", 50000+i), first_hash=str(i)) for i in range(3)]
        trial = dict(evaluation=cfg, grid=list(e.GRID), prefix=100000, pairs=pairs)
        jobs = {a: dict(checkpoints={str(t): dict(sha256="abc", policy="key") for t in e.GRID})
                for a in e.ARMS}
        meta = dict(queue="queue", config=dict(resolved=trial, scenario_file_hashes={}), jobs=jobs)
        report = dict(arms={a: dict(second_events=[dict(pair=i) for i in ids])
                            for a, ids in (("replay", [0, 1]), ("fresh", [0, 2]))},
                      common_pairs=dict(low=dict(common=1)))

        def header(file):
            return dict(seed=392, num_timesteps=int(file.stem.split("-")[1]))

        with patch.object(e, "read", return_value=meta), patch.object(e, "digest", return_value="abc"), \
                patch.object(e, "checkpoint_info", side_effect=header):
            design = e.paired_sources(Path("queue"), {"runs": {"392": "run"}}, {392: report},
                                      cfg, transfer.protocol.panel(), "stage4h5c")
        self.assertEqual(len(design["jobs"]), 18)
        self.assertEqual(len(design["groups"]["unseen"]), 100)
        self.assertEqual({c["seed"] for c in design["groups"]["unseen"]}, {473})
        self.assertEqual(design["groups"]["seen-392"], [dict(pairs[0]["a"], phase="stage4h5c")])
        self.assertNotIn("392-unseen-replay-100000", design["jobs"])
