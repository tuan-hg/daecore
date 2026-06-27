"""Per-lane salience telemetry (Phase 1 — observability only, no enforcement):
the `channel_of` lane derivation, the audit-log `channel` field, and the CLI
per-lane spend rollup.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SRC = Path(__file__).resolve().parents[2] / 'src'
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from daecore.cli import salience_commands  # noqa: E402
from daecore.observability import salience_audit  # noqa: E402
from daecore.salience.situation import SituationVector, channel_of  # noqa: E402


class ChannelOfTests(unittest.TestCase):
    def test_prompt_when_no_tool(self):
        self.assertEqual(channel_of(SituationVector(prompt='do x')), 'prompt')

    def test_code_when_tool_and_file_path(self):
        s = SituationVector(tool='Edit', file_path='api/src/x.ts')
        self.assertEqual(channel_of(s), 'code')

    def test_tool_when_tool_without_file_path(self):
        self.assertEqual(channel_of(SituationVector(tool='Bash')), 'tool')
        self.assertEqual(channel_of(SituationVector(tool='TodoWrite')), 'tool')


class AuditChannelTests(unittest.TestCase):
    def _write(self, log: Path, **kw) -> dict:
        with mock.patch.dict(os.environ, {
            'DAECORE_SALIENCE_LOG': '1',
            'DAECORE_SALIENCE_LOG_PATH': str(log),
        }):
            self.assertTrue(salience_audit.append_decision(**kw))
        return json.loads(log.read_text(encoding='utf-8').strip())

    def test_append_decision_records_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = self._write(Path(tmp) / 'a.jsonl',
                                decision='fire', token_cost=42, channel='code')
            self.assertEqual(entry['channel'], 'code')
            self.assertEqual(entry['token_cost'], 42)

    def test_channel_omitted_when_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = self._write(Path(tmp) / 'b.jsonl', decision='skip')
            self.assertNotIn('channel', entry)  # additive: absent unless supplied


class ChannelRollupTests(unittest.TestCase):
    def test_rollup_aggregates_tokens_and_fires_per_lane(self):
        entries = [
            {'decision': 'fire', 'channel': 'code', 'token_cost': 100},
            {'decision': 'fire', 'channel': 'code', 'token_cost': 60},
            {'decision': 'skip', 'channel': 'code', 'token_cost': 0},
            {'decision': 'fire', 'channel': 'prompt', 'token_cost': 50},
        ]
        out = '\n'.join(salience_commands._render_channel_rollup(entries))
        self.assertIn('Per-lane spend', out)
        self.assertRegex(out, r'\|\s*code\s*\|\s*3\s*\|\s*2\s*\|\s*160\s*\|\s*80\s*\|')
        self.assertRegex(out, r'\|\s*prompt\s*\|\s*1\s*\|\s*1\s*\|\s*50\s*\|\s*50\s*\|')


if __name__ == '__main__':
    unittest.main()
