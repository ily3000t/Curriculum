import unittest

from checks.context import inventory, measure, report, role
from checks.repository import BASE, PROTOCOLS


class ContextTests(unittest.TestCase):
    def test_instruction_sources_and_protocols(self):
        for name in ("AGENTS.md", "tools/SKILL.md", ".cursor/rules/goal.mdc",
                     ".cursorrules", "src/AGENTS.override.md", ".github/copilot-instructions.md"):
            self.assertEqual(role(name), "instructions")
        self.assertEqual(role("a/notes.md"), "reference")
        self.assertEqual(role("summaries/smoke.md"), "report")
        files = inventory(BASE)
        self.assertEqual(set(PROTOCOLS), {k for k, v in files.items() if v["role"] == "frozen"})

    def test_inventory_and_deletion(self):
        data = report()
        self.assertEqual(len(data["documents"]), 60)
        self.assertEqual(data["counts"]["instructions"], 1)
        self.assertEqual(measure("")["found"], 0)
        self.assertLess(data["comparison"]["original"]["found"], data["questions"])
