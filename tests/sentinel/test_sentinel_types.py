"""Unit tests for SentinelKey parsing.

Defect class: parse/equality asymmetry. ``SentinelKey`` accepts two
separators (slash for new keys, dot for legacy setup templates) but
equality compares only the semantic ``namespace`` + ``name`` pair. A
parser that lost that symmetry would let a legacy dotted key miss its
ownership match while looking valid.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.sentinel.types import SentinelKey  # noqa: E402


class SentinelKeyParseTests(unittest.TestCase):
    def test_slash_form_keeps_separator(self) -> None:
        key = SentinelKey.parse('claude/mcp')
        assert key is not None
        self.assertEqual((key.namespace, key.name, key.separator), ('claude', 'mcp', '/'))

    def test_dotted_form_splits_on_last_dot(self) -> None:
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        assert key is not None
        # rsplit on the final dot: everything before is the namespace.
        self.assertEqual(key.namespace, 'claude.hooks')
        self.assertEqual(key.name, 'stop-write-nudge')
        self.assertEqual(key.separator, '.')

    def test_str_round_trips_separator(self) -> None:
        for raw in ('claude/mcp', 'claude.hooks.banner'):
            key = SentinelKey.parse(raw)
            assert key is not None
            self.assertEqual(str(key), raw)

    def test_equality_ignores_separator(self) -> None:
        slash = SentinelKey(namespace='claude', name='mcp', separator='/')
        dotted = SentinelKey(namespace='claude', name='mcp', separator='.')
        self.assertEqual(slash, dotted)
        self.assertEqual(hash(slash), hash(dotted))

    def test_rejects_version_suffix_and_bad_chars(self) -> None:
        for raw in ('claude/mcp@1', 'claude mcp', 'a/b/c', '', 'plainword', '.foo', 'foo.'):
            with self.subTest(raw=raw):
                self.assertIsNone(SentinelKey.parse(raw))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
