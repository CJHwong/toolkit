"""Offline tests for the hook install and uninstall, against a temporary config folder."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import ccrewrite  # noqa: E402

AUDIT = {"type": "command", "command": "existing-audit --log", "timeout": 7}
PROMPT = {"type": "prompt", "prompt": "Is this message polite?"}
NAMESAKE = {"type": "command", "command": "uv run /tools/my-ccrewrite.py hook"}
MENTION = {"type": "command", "command": "sha256sum /tools/ccrewrite.py"}


class InstallTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.config = Path(folder.name) / "config"
        self.config.mkdir()
        project = Path(folder.name) / "project"
        project.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(project)
        environment = patch.dict(os.environ, {"CLAUDE_CONFIG_DIR": str(self.config)})
        environment.start()
        self.addCleanup(environment.stop)
        self.settings = self.config / "settings.json"
        self.ours = {
            "type": "command",
            "command": f"uv run {self.config}/hooks/ccrewrite.py hook --lang zh",
        }

    def write(self, *groups):
        self.settings.write_text(
            json.dumps({"model": "opus", "hooks": {ccrewrite.EVENT: list(groups)}})
        )

    def groups(self):
        return json.loads(self.settings.read_text())["hooks"][ccrewrite.EVENT]

    def run_command(self, *arguments):
        with (
            patch.object(sys, "argv", ["ccrewrite.py", *arguments]),
            contextlib.redirect_stdout(io.StringIO()) as printed,
        ):
            self.assertEqual(ccrewrite.main(), 0)
        return printed.getvalue()

    def test_uninstall_keeps_the_other_hooks_of_a_shared_group(self):
        self.write(
            {"matcher": "*", "note": "mine", "hooks": [AUDIT, self.ours, PROMPT]}
        )
        self.run_command("uninstall")
        self.assertEqual(
            self.groups(), [{"matcher": "*", "note": "mine", "hooks": [AUDIT, PROMPT]}]
        )

    def test_install_twice_keeps_the_other_hooks_and_adds_one_entry(self):
        self.write({"hooks": [self.ours, AUDIT]}, {"hooks": [PROMPT, self.ours]})
        self.run_command("install", "--lang", "all")
        self.run_command("install", "--lang", "all")
        first, second, added = self.groups()
        self.assertEqual((first, second), ({"hooks": [AUDIT]}, {"hooks": [PROMPT]}))
        self.assertEqual(len(added["hooks"]), 1)
        self.assertIn("hook --lang all", added["hooks"][0]["command"])

    def test_a_similar_name_or_a_mention_of_the_file_is_not_ours(self):
        self.write({"hooks": [NAMESAKE]}, {"hooks": [MENTION]})
        self.run_command("uninstall")
        self.assertEqual(self.groups(), [{"hooks": [NAMESAKE]}, {"hooks": [MENTION]}])

    def test_a_command_with_an_open_quote_is_left_alone(self):
        broken = {"type": "command", "command": "echo 'ccrewrite.py hook"}
        self.write({"hooks": [broken, self.ours]})
        self.run_command("uninstall")
        self.assertEqual(self.groups(), [{"hooks": [broken]}])

    def test_an_install_from_another_folder_is_replaced(self):
        old = {
            "type": "command",
            "command": "env A=1 uv run /old/hooks/ccrewrite.py hook --lang zh",
        }
        self.write({"hooks": [old]})
        self.run_command("install", "--lang", "zh")
        self.assertEqual(len(self.groups()), 1)
        self.assertIn(str(self.config), self.groups()[0]["hooks"][0]["command"])

    def test_uninstall_of_the_only_hook_leaves_no_empty_section(self):
        self.write({"hooks": [self.ours]})
        self.run_command("uninstall")
        self.assertEqual(json.loads(self.settings.read_text()), {"model": "opus"})

    def test_a_copy_in_a_shared_group_of_another_file_is_reported(self):
        local = self.config / "settings.local.json"
        local.write_text(
            json.dumps({"hooks": {ccrewrite.EVENT: [{"hooks": [AUDIT, self.ours]}]}})
        )
        self.assertIn(str(local), self.run_command("install", "--lang", "zh"))


if __name__ == "__main__":
    unittest.main()
