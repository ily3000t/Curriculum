import unittest
from collections import Counter

import torch

from curriculum.stage4h4a import BANDS
from curriculum.step_budget import LIMIT
from curriculum.stratified_audit import reconcile, trace
from curriculum.stratified_traffic import StratifiedSchedule
from test_stratified_traffic import settings


def fixture(arm):
    cfg = dict(settings(), sac=dict(learning_starts=3), reset_steps=101, min_common=1,
               pool=dict(reset_steps=2020))
    s = StratifiedSchedule(arm, cfg)
    rows, outcomes = [], Counter()
    replay = {k: torch.zeros(50, 1) for k in ("dones", "timeouts")}
    while True:
        i = len(rows)//2
        case = s.next_case(617, i)
        rows.append(dict(case=case))
        if i and case["role"] == "background":
            break
        length = 11 if i == 0 else 2
        outcome = "Arrived"
        if case["role"] == "second":
            length, outcome = case["rehearsal_limit"], LIMIT
            s.charge_rehearsal(case, length)
            s.finish_rehearsal(case, outcome)
        s.control["hard"] += length
        replay["dones"][s.spent-1] = 1
        replay["timeouts"][s.spent-1] = int(outcome == LIMIT)
        rows.append(dict(steps=length, outcome=outcome, index=i))
        outcomes[outcome] += 1
    active = 50 - s.spent
    s.control["hard"] += active
    end = dict(active_case=case, actions=[0]*active, episodes=i+1, outcomes=dict(outcomes),
               steps=50, updates=47, control=dict(s.control), memory=s.memory, buffer=replay,
               starts=dict(s.episodes), warmup=(i+1)*101, probes=0)
    return cfg, arm, rows, end


class AuditTests(unittest.TestCase):
    def test_physical_deduplication_and_skipped_candidates(self):
        cfg = fixture("hard")[0]
        reports = {a: trace(*fixture(a)) for a in ("hard", "replay", "fresh")}
        self.assertEqual(reports["fresh"]["unused_pool_steps"], 11*101)
        self.assertEqual(reports["replay"]["unused_pool_steps"], 14*101)
        self.assertEqual(reports["hard"]["pool_steps"], 0)
        jobs = {a: dict(reconstruction=0 if a == "hard" else 111) for a in reports}
        result = reconcile(cfg, reports, dict(steps=10, warmup=101), jobs)
        self.assertEqual(result["physical"]["total_sim_steps"], 130 + 22*101 + 2020 + 222)
        self.assertTrue(all(result["common_pairs"][b]["common"] == 1 for b in BANDS))
        reports["fresh"]["second_actions"]["middle"] -= 1
        with self.assertRaisesRegex(ValueError, "Unequal"):
            reconcile(cfg, reports, dict(steps=10, warmup=101), jobs)

    def test_reject_wrong_delay_missing_bootstrap_or_wrong_reset_total(self):
        cfg, arm, rows, end = fixture("fresh")
        rows[14]["case"]["delay"] += 1
        with self.assertRaisesRegex(ValueError, "traffic"):
            trace(cfg, arm, rows, end)
        cfg, arm, rows, end = fixture("fresh")
        end["buffer"]["timeouts"].zero_()
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            trace(cfg, arm, rows, end)
        end["warmup"] += 101
        with self.assertRaisesRegex(ValueError, "Resource"):
            trace(cfg, arm, rows, end)
