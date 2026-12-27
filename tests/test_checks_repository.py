"""Exercise actual Git hooks against a temporary, local copy of the frozen repository."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from checks import repository as repo

ROOT = Path(__file__).resolve().parents[1]


class PolicyTests(unittest.TestCase):
    def test_subject(self):
        for line in ["fix", "update code", "fix: update code", "feat: 修复！", "chore: wip", "docs: ..."]:
            with self.subTest(line=line), self.assertRaises(ValueError):
                repo.subject(line)
        repo.subject("fix(sumo): keep validation seeds apart")
        repo.subject("test: 检查固定训练种子")

    def test_pull_request(self):
        repo.pull_request(repo.TARGET, "sky/history")
        for pair in [("main", "sky/demo"), (repo.TARGET, "main"), (repo.TARGET, "sky/")]:
            with self.assertRaises(ValueError):
                repo.pull_request(*pair)

    def test_outgoing_refs(self):
        for target in ("main", "master", "release"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                repo.push([f"local {repo.BASE} refs/heads/{target} {repo.STABLE}"])
        repo.push([f"local {repo.BASE} refs/heads/{repo.TARGET} {repo.ref(repo.BASE+'^')}"])
        with self.assertRaises(ValueError):
            repo.push([f"local {repo.BASE} refs/tags/test {'0'*40}"])
        with self.assertRaises(ValueError):
            repo.push([f"local {'0'*40} refs/heads/sky/sample {repo.BASE}"])


class LocalHookTests(unittest.TestCase):
    def command(self, *args, error=None):
        result = subprocess.run(["git", *args], capture_output=True)
        output = (result.stdout + result.stderr).decode(errors="replace")
        if error:
            self.assertNotEqual(result.returncode, 0, output)
            self.assertIn(error, output)
        else:
            self.assertEqual(result.returncode, 0, output)
        return result.stdout.decode().strip()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)
        self.command("clone", "-q", "--no-hardlinks", "--no-checkout", str(ROOT), ".")
        self.command("switch", "-qc", "sky/fixture", repo.BASE)
        # A clone of a checkout already on the integration branch creates that
        # local branch automatically. Keep it separate from the frozen fixture.
        if self.command("branch", "--list", repo.TARGET):
            self.command("branch", "-m", repo.TARGET, "fixture-original-integration")
        self.command("branch", repo.TARGET, repo.BASE)
        self.command("config", "user.name", "Test fixture")
        self.command("config", "user.email", "fixture@example.invalid")
        self.command("config", "commit.gpgsign", "false")
        shutil.copytree(ROOT / ".githooks", ".githooks")
        shutil.copytree(ROOT / "checks", "checks", ignore=shutil.ignore_patterns("__pycache__"))
        self.command("config", "core.hooksPath", ".githooks")

    def stage(self, name, data="example\n"):
        path = Path(name)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(data, encoding="utf8")
        self.command("add", "-f", "--", name)

    def test_hooks_reject_bad_subject_and_block_direct_development(self):
        self.stage("notes.txt")
        repo.changes(expected=["notes.txt"])
        with self.assertRaises(ValueError):
            repo.changes(expected=["different.txt"])
        self.command("commit", "-m", "fix", error="Conventional")
        self.command("commit", "-m", "test(repo): record a clean example")
        repo.commits(repo.BASE, "HEAD", "sky/fixture")
        with self.assertRaises(ValueError):
            repo.commits(repo.BASE, "HEAD", repo.TARGET)
        self.command("switch", repo.TARGET)
        self.command("merge", "--no-ff", "sky/fixture", "-m", "chore(repo): integrate fixture")
        repo.commits(repo.BASE, "HEAD", repo.TARGET)
        self.stage("extra.txt")
        self.command("commit", "-m", "test(repo): attempt direct change", error="No direct commits")

    def test_force_added_files_and_credentials(self):
        for name, content in [("runs/log.txt", "data"), ("foo.pt", "model"), ("keys.pem", "abc"),
                              ("note.txt", "ghp_" + "a"*40), ("summaries/detail.csv", "a"*(1024**2+1))]:
            with self.subTest(name=name):
                self.stage(name, content)
                with self.assertRaises(ValueError):
                    repo.changes()
                self.command("restore", "--staged", "--", name)
        self.stage("runs/example.json")
        self.command("commit", "-m", "test(repo): try a raw output", error="Ignored file")

    def test_protocol_and_trailing_whitespace(self):
        self.stage("space.txt", "space  \n")
        with self.assertRaises(ValueError):
            repo.changes()
        self.stage("space.txt")
        self.stage(repo.PROTOCOLS[0])
        with self.assertRaisesRegex(ValueError, "Frozen protocol"):
            repo.changes()

    def test_control_and_guarded_commits(self):
        """Pair identical synthetic mistakes in two disposable, offline repositories."""
        self.command("clone", "-q", "--no-hardlinks", "--no-checkout", str(ROOT), "control")
        self.command("-C", "control", "switch", "-qc", "sky/control", repo.BASE)
        self.command("-C", "control", "config", "user.name", "Text fixture")
        self.command("-C", "control", "config", "user.email", "fixture@example.invalid")
        self.command("-C", "control", "config", "commit.gpgsign", "false")
        shutil.copyfile(ROOT / "AGENTS.md", "AGENTS.md")
        proper = "test(repo): check a synthetic example"
        for name, message, rejection in [
            ("text.txt", "update code", "Conventional"),
            ("runs/dummy.txt", proper, "Ignored file"),
            ("dummy.pt", proper, "Ignored file"),
            ("fixture.pem", proper, "credential"),
            (repo.PROTOCOLS[1], proper, "Frozen protocol"),
            ("clean.txt", proper, None),
        ]:
            with self.subTest(name=name):
                self.stage(name)
                copy = Path("control") / name
                copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(name, copy)
                self.command("-C", "control", "add", "-f", "--", name)
                self.command("-C", "control", "commit", "-m", message)
                self.command("commit", "-m", message, error=rejection)
                if rejection:
                    self.command("restore", "--staged", "--", name)
