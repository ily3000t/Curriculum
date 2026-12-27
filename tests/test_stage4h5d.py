import unittest

from curriculum import stage4h5d as d
from curriculum.records import scenario


def rows(outcomes):
    return [dict(scenario("diagnostic", 473, "hard", i), outcome=d.q.EVENTS[x],
                 steps=10, absolute_jerk=.3) for i, x in enumerate(outcomes)]


class DecisionTests(unittest.TestCase):
    def test_component_sensitivity_is_paired_and_does_not_pool_scenarios(self):
        seeds = {str(seed): dict(n=100, contrasts={
            key: dict(retained=8 if i else -56, rescued=4) for key in d.replication.CONTRASTS})
            for i, seed in enumerate(d.SEEDS)}
        result = d.sensitivity(dict(seeds=seeds))["fresh-replay"]
        self.assertEqual(result["retained"]["interval"]["mean"], 0)
        self.assertEqual(result["retained"]["signs"]["wins"], 7)
        self.assertEqual(result["retained"]["leave_one_out"]["392"], .01)
        self.assertEqual(result["rescued"]["interval"]["ci95"], [.005, .005])
        seeds["392"]["n"] = 99
        with self.assertRaisesRegex(ValueError, "complete fixed panel"):
            d.sensitivity(dict(seeds=seeds))

    def test_shared_origin_survives_a_later_reversal(self):
        base = rows([0, 1, 2, 3])
        arms = {a: [d.anchored(base, rows(y)) for y in t] for a, t in {
            "hard": [[0, 1, 2, 3], [1, 0, 2, 3]],
            "fresh": [[1, 0, 0, 3], [0, 1, 2, 0]]}.items()}
        result = d.paired(arms, "fresh-hard", 4)
        self.assertEqual(list(result["mid"].values()), [-1, 1, 1, 0])
        self.assertEqual(list(result["end"].values()), [1, -1, 0, 1])
        self.assertEqual((result["retained"], result["rescued"]), (-1, 4))
        self.assertEqual(result["delta"], 3/32)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            d.anchored(base, base[::-1])

    def test_seen_contributions_are_seed_weighted_and_ties_preserved(self):
        def record(n, value):
            zero = dict.fromkeys(d.q.EVENTS, 0)
            diff = dict(zero, Collision=value)
            contrast = d.paired(dict(hard=[zero, zero], fresh=[zero, diff]), "fresh-hard", n)
            return dict(n=n, contrasts={"fresh-hard": contrast})

        data = {"a": record(10, 2), "b": record(20, -2)}
        result = d.aggregate(data, "fresh-hard")
        self.assertEqual(result["totals"]["units"]["Collision"], 0)
        self.assertEqual(result["contributions"]["Collision"], 1/160)
        self.assertEqual(result["mid"]["ties"], 2)
        self.assertEqual(result["both_positive"], 0)

    def test_primary_and_switch_decisions_stay_separate(self):
        unseen, registered = dict(contrasts={}), dict(decisions={})
        for k in d.replication.CONTRASTS:
            ok = k == "fresh-hard"
            signs = d.signs([int(ok)]*8)
            unseen["contrasts"][k] = dict(auc=signs, mean=float(ok))
            registered["decisions"][k] = dict(signs, passed=ok, auc=dict(mean=float(ok)))
        result = d.conclusions(registered, unseen)
        self.assertTrue(result["primary_passed"])
        self.assertFalse(result["switch_passed"])
        self.assertFalse(result["training_started"])
        unseen["contrasts"]["fresh-hard"]["mean"] = 0
        with self.assertRaisesRegex(ValueError, "contrast changed"):
            d.conclusions(registered, unseen)
