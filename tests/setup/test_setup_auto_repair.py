"""Tests for Daecore setup auto-repair orphan-scrub primitives.

Both scrubs operate on a project root plus a list of just-deleted file
paths. The tests fabricate ``.claude/`` fixtures inside a temp dir and
assert idempotency, orphan detection, and the no-op cases.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytestmark = pytest.mark.usefixtures('host_configuration_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup.auto_repair import (  # noqa: E402
    scrub_dispatcher_orphan_entries,
    scrub_settings_json_orphan_blocks,
)


def _write_settings(project_root: Path, payload: dict) -> Path:
    settings_path = project_root / ".claude" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return settings_path


def _write_dispatcher(project_root: Path, name: str, body: str) -> Path:
    chains_dir = project_root / ".claude" / "hooks" / "chains"
    chains_dir.mkdir(parents=True, exist_ok=True)
    path = chains_dir / name
    path.write_text(body, encoding="utf-8")
    return path


class ScrubSettingsJsonOrphanBlocksTests(unittest.TestCase):
    def test_removes_block_when_hook_file_absent(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            _write_settings(root, {
                "hooks": {
                    "Stop": [
                        {
                            "_daecore_owned": "stop-orphan",
                            "hooks": [{"command": "node hooks/stop/stop-orphan.js"}],
                        },
                    ],
                },
            })
            removed = [root / ".claude" / "hooks" / "stop" / "stop-orphan.js"]
            count = scrub_settings_json_orphan_blocks(root, removed)
            self.assertEqual(count, 1)
            after = json.loads((root / ".claude" / "settings.json").read_text())
            self.assertEqual(after["hooks"]["Stop"], [])

    def test_keeps_block_when_hook_file_path_is_unrelated(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            _write_settings(root, {
                "hooks": {
                    "Stop": [
                        {
                            "_daecore_owned": "stop-keep",
                            "hooks": [{"command": "node hooks/stop/stop-keep.js"}],
                        },
                    ],
                },
            })
            removed = [root / ".claude" / "hooks" / "stop" / "stop-orphan.js"]
            count = scrub_settings_json_orphan_blocks(root, removed)
            self.assertEqual(count, 0)
            after = json.loads((root / ".claude" / "settings.json").read_text())
            self.assertEqual(len(after["hooks"]["Stop"]), 1)

    def test_idempotent_second_call_is_noop(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            _write_settings(root, {
                "hooks": {
                    "Stop": [
                        {
                            "_daecore_owned": "stop-orphan",
                            "hooks": [{"command": "node hooks/stop/stop-orphan.js"}],
                        },
                    ],
                },
            })
            removed = [root / ".claude" / "hooks" / "stop" / "stop-orphan.js"]
            first = scrub_settings_json_orphan_blocks(root, removed)
            second = scrub_settings_json_orphan_blocks(root, removed)
            self.assertEqual(first, 1)
            self.assertEqual(second, 0)

    def test_returns_zero_when_settings_absent(self):
        with TemporaryDirectory() as td:
            removed = [Path(td) / "any.js"]
            self.assertEqual(scrub_settings_json_orphan_blocks(Path(td), removed), 0)

    def test_returns_zero_when_settings_malformed(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / ".claude").mkdir(parents=True)
            (root / ".claude" / "settings.json").write_text("{not json", encoding="utf-8")
            removed = [root / "any.js"]
            self.assertEqual(scrub_settings_json_orphan_blocks(root, removed), 0)

    def test_removes_legacy_block_without_daecore_owned_marker(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            _write_settings(root, {
                "hooks": {
                    "UserPromptSubmit": [
                        {
                            "hooks": [
                                {
                                    "command": (
                                        "node \"${CLAUDE_PROJECT_DIR}/.claude/hooks/"
                                        "prompt/prompt-salience-relay.js\""
                                    ),
                                },
                            ],
                        },
                        {
                            "hooks": [
                                {
                                    "command": (
                                        "node \"${CLAUDE_PROJECT_DIR}/.claude/hooks/"
                                        "prompt/companion-preflight.js\""
                                    ),
                                },
                            ],
                        },
                    ],
                },
            })
            removed = [
                root / ".claude" / "hooks" / "prompt" / "prompt-salience-relay.js",
            ]
            count = scrub_settings_json_orphan_blocks(root, removed)
            self.assertEqual(count, 1)
            after = json.loads((root / ".claude" / "settings.json").read_text())
            commands = [
                hook["command"]
                for entry in after["hooks"]["UserPromptSubmit"]
                for hook in entry["hooks"]
            ]
            self.assertEqual(commands, [
                'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/prompt/companion-preflight.js"',
            ])

    def test_keeps_unowned_command_with_same_basename_outside_project_hooks(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            _write_settings(root, {
                "hooks": {
                    "UserPromptSubmit": [
                        {
                            "hooks": [
                                {
                                    "command": (
                                        'node "C:/custom/hooks/prompt-salience-relay.js"'
                                    ),
                                },
                            ],
                        },
                    ],
                },
            })
            removed = [
                root / ".claude" / "hooks" / "prompt" / "prompt-salience-relay.js",
            ]
            count = scrub_settings_json_orphan_blocks(root, removed)
            self.assertEqual(count, 0)
            after = json.loads((root / ".claude" / "settings.json").read_text())
            commands = [
                hook["command"]
                for entry in after["hooks"]["UserPromptSubmit"]
                for hook in entry["hooks"]
            ]
            self.assertEqual(commands, ['node "C:/custom/hooks/prompt-salience-relay.js"'])


class ScrubDispatcherOrphanEntriesTests(unittest.TestCase):
    def test_removes_entry_when_target_absent(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            body = (
                "module.exports = [\n"
                "  ['stop-keep', '../stop/stop-keep'],\n"
                "  ['stop-orphan', '../stop/stop-orphan'],\n"
                "];\n"
            )
            _write_dispatcher(root, "stop-chain.js", body)
            removed = [root / ".claude" / "hooks" / "stop" / "stop-orphan.js"]
            count = scrub_dispatcher_orphan_entries(root, removed)
            self.assertEqual(count, 1)
            after = (root / ".claude" / "hooks" / "chains" / "stop-chain.js").read_text()
            self.assertNotIn("stop-orphan", after)
            self.assertIn("stop-keep", after)

    def test_keeps_entry_when_target_exists(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            body = "module.exports = [\n  ['stop-keep', '../stop/stop-keep'],\n];\n"
            _write_dispatcher(root, "stop-chain.js", body)
            removed = [root / "different.js"]
            count = scrub_dispatcher_orphan_entries(root, removed)
            self.assertEqual(count, 0)

    def test_idempotent_second_call_is_noop(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            body = (
                "module.exports = [\n"
                "  ['stop-orphan', '../stop/stop-orphan'],\n"
                "];\n"
            )
            _write_dispatcher(root, "stop-chain.js", body)
            removed = [root / ".claude" / "hooks" / "stop" / "stop-orphan.js"]
            first = scrub_dispatcher_orphan_entries(root, removed)
            second = scrub_dispatcher_orphan_entries(root, removed)
            self.assertEqual(first, 1)
            self.assertEqual(second, 0)

    def test_returns_zero_when_chains_dir_absent(self):
        with TemporaryDirectory() as td:
            removed = [Path(td) / "any.js"]
            self.assertEqual(scrub_dispatcher_orphan_entries(Path(td), removed), 0)

    def test_returns_zero_when_removed_list_empty(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            _write_dispatcher(root, "stop-chain.js", "module.exports = [];\n")
            self.assertEqual(scrub_dispatcher_orphan_entries(root, []), 0)


if __name__ == "__main__":
    unittest.main()
