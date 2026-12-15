import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from curriculum.audit import check_exposure, check_screen
from curriculum.records import digest, scenario
from curriculum.retention import protocol


class RetentionAuditTests(unittest.TestCase):
    def test_rebuild_charged_pair_and_reject_changed_decision(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folder = root / "screen-400"
        folder.mkdir()
        commands, ledger = folder / "commands.jsonl", folder / "episodes-11.jsonl"
        case = scenario("train", 11, "hard", 0)
        training = [dict(case=case), dict(index=0, steps=380, outcome="Collision")]
        rows = []
        calls = []
        for checkpoint, limit, outcome in [(400, 40, "Collision"), (200, 20, "Arrived")]:
            request = dict(case, phase="stage4b", cut=400, checkpoint=checkpoint, limit=limit)
            calls.append(dict(case=request, argv=["--seed", str(case["sumo"])]))
            stream = np.random.RandomState(case["delay"]).randint(0, 21, 20)
            rows.append(dict(request, steps=20, sim_steps=121, outcome=outcome, interventions=0,
                             initial_observation="same", delays=hashlib.sha256(stream.astype("u1")).hexdigest()))
        commands.write_text("\n".join(map(json.dumps, calls)))
        ledger.write_text("\n".join(map(json.dumps, rows)))
        report = dict(cut=400, available=1, attempted=1, incomplete=0, episodes=2, steps=40,
                      simulation_steps=242, pool=[dict(index=0, previous="Arrived")],
                      ledger_sha256=digest(ledger))
        cfg = dict(resolved=dict(interval=200, seed=11, retention=protocol("m2", 800, 200)),
                   screening_commands_sha256={"screen-400/commands.jsonl": digest(commands)})
        item = dict(budget=400, training_steps=400, screen=report)
        self.assertEqual(check_screen(root, cfg, training, item)["pool"], report["pool"])
        with self.assertRaisesRegex(ValueError, "decision"):
            check_screen(root, cfg, training, dict(item, screen=dict(report, pool=[])))
        rows[1]["initial_observation"] = "changed"
        ledger.write_text("\n".join(map(json.dumps, rows)))
        with self.assertRaisesRegex(ValueError, "traffic"):
            check_screen(root, cfg, training, item)
        commands.write_text("")
        with self.assertRaisesRegex(ValueError, "command"):
            check_screen(root, cfg, training, item)

    def test_rehearsal_steps_count_only_the_active_prefix(self):
        case = scenario("train", 11, "hard", 0)
        training = [dict(case=case), {}, dict(case=dict(case, rehearsal=1, regression=True))]
        episodes = [("hard", 100), ("hard", 50)]
        for steps in (0, 20, 50):
            item = dict(training_steps=100+steps, starts_per_level=dict(hard=2),
                        exposure=dict(fresh=1, rehearsals=1, regressions=1, rehearsal_steps=steps))
            check_exposure(training, episodes, item)
            with self.assertRaisesRegex(ValueError, "exposure"):
                check_exposure(training, episodes, dict(item, training_steps=99))
