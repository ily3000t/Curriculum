import copy
import json
import tempfile
import unittest
from pathlib import Path

from curriculum.provenance import REVISION, UPSTREAM, sha, validate


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.case = dict(split="train", seed=304, sumo=53, behavior=2, delay=4, index=0)
        self.inputs = self.folder / "scenarios.json"
        self.inputs.write_text(json.dumps([self.case]), encoding="utf8")
        (self.folder / "requirements.txt").write_text("torch==2\n", encoding="utf8")
        summary = self.folder / "summary.json"
        summary.write_text("{}", encoding="utf8")
        self.record = dict(
            run_id=self.folder.name, purpose="fixture", status="completed", summary_path=summary.name,
            git=dict(commit_sha="a"*40, dirty=False, upstream_sha=REVISION, upstream_url=UPSTREAM,
                     upstream_patch_path=None, patch_path=None),
            command=dict(cwd=".", argv=["python", "experiment.py"]),
            seeds=dict(python=304, numpy=304, torch=304, episode_seed_manifest_path=self.inputs.name),
            config=dict(resolved=dict(seed=304), split_manifest_path=self.inputs.name,
                        split_manifest_sha256=sha(self.inputs), scenario_file_hashes={"net.xml": "b"*64},
                        summary_sha256=sha(summary)),
            environment=dict(os="Linux", python="3", torch="2", sumo="1", sumolib="1", gymnasium="1",
                             traci="1", stable_baselines3="2", device="cpu", dependencies_lock_path="requirements.txt"))

    def test_mutations(self):
        self.assertEqual(validate(self.folder, self.record), 1)
        for section, field, value in [
            ("git", "commit_sha", "1"*7), ("git", "dirty", True), ("git", "upstream_sha", "f"*40),
            ("git", "upstream_patch_path", "patch"), ("command", "argv", []), ("seeds", "numpy", 999),
            ("config", "resolved", {}), ("environment", "python", None), ("config", "scenario_file_hashes", {}),
            ("config", "summary_sha256", "a"*64), ("config", "split_manifest_sha256", "a"*64),
        ]:
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                item = copy.deepcopy(self.record)
                item[section][field] = value
                validate(self.folder, item)

    def test_repeat_inside_one_split_only(self):
        for split in ["train", "test", "validation"]:
            self.inputs.write_text(json.dumps([self.case, dict(self.case, split=split)]), encoding="utf8")
            self.record["config"]["split_manifest_sha256"] = sha(self.inputs)
            if split == "train":
                self.assertEqual(validate(self.folder, self.record), 2)
            else:
                with self.assertRaisesRegex(ValueError, "across splits"):
                    validate(self.folder, self.record)

    def test_never_accept_incomplete_runs(self):
        for state in ("running", "failed", "paused"):
            with self.assertRaises(ValueError):
                validate(self.folder, dict(self.record, status=state))
