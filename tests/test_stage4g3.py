import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from curriculum import stage4g3 as study
from curriculum.records import digest, scenario, write_json


class TrafficTest(unittest.TestCase):
    def test_design(self):
        cases = study.panel()
        self.assertEqual(cases, [scenario("diagnostic", 470, "hard", i) for i in range(100)])
        for key in ("sumo", "behavior", "delay"):
            self.assertEqual(len({r[key] for r in cases}), 100)
        self.assertLess(cases[-1]["sumo"], 2**31)
        self.assertEqual(study.METHODS, {"4f": ("hard", "d0", "d1", "d2", "sfl"),
                                         "4g1": ("hard", "d0", "d1", "d2")})
        self.assertEqual(study.BUDGETS, (150000, 200000))

    def test_ledger_identity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = study.panel()
            write_json(root / "scenarios.json", cases)
            rows = []
            for case in cases:
                stream = np.random.RandomState(case["delay"]).randint(0, 21, 5)
                rows.append(dict(case, steps=5, sim_steps=106, interventions=0, outcome="Arrived",
                                 initial_observation="start",
                                 delays=hashlib.sha256(bytes(stream.astype("u1"))).hexdigest()))
            cfg = dict(split_manifest_sha256=digest(root / "scenarios.json"),
                       resolved=dict(jobs={}), ledgers={}, scenario_file_hashes={})
            meta = dict(purpose=study.PURPOSE, config=cfg)
            for name in ("d1", "d2"):
                (root / name).mkdir()
                file = study.ledger(root, name)
                file.write_text("".join(json.dumps(r)+"\n" for r in rows))
                cfg["resolved"]["jobs"][name] = dict(policy_sha256="same", scenarios={})
                cfg["ledgers"][name] = digest(file)
            result = study.checked_rows(root, meta)
            self.assertEqual(study.totals(result)["control_steps"], 1000)
            file.write_text(file.read_text().replace("Arrived", "Collision"))
            with self.assertRaisesRegex(ValueError, "ledger"):
                study.checked_rows(root, meta)
            cfg["ledgers"]["d2"] = digest(file)
            with self.assertRaisesRegex(ValueError, "Identical policies"):
                study.checked_rows(root, meta)
            del cfg["ledgers"]["d2"]
            with self.assertRaisesRegex(ValueError, "missing block"):
                study.checked_rows(root, meta)
