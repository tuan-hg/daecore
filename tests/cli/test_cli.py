"""Unit contracts for pure CLI helpers.

Covers the pure helpers (no I/O, no MCP) so cli surface bugs surface in
unit-test runtime, not in human-driven smoke. The CLI subcommands
themselves are exercised end-to-end in cli-smoke runs; these tests pin
the helper invariants the smoke can't easily distinguish from no-op.
"""
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _stub_deps():
    """Same stub pattern test_searcher.py uses — keep these tests
    importable in the dev env without sqlite-vec / mcp installed."""
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()
from daecore.cli.retrieval_commands import search as search_commands  # noqa: E402
from tests._config_factory import load_test_config as load_config  # noqa: E402


class TruncateAtSentenceBoundaryTests(unittest.TestCase):
    def test_short_text_passes_through(self):
        self.assertEqual(search_commands._truncate_at_sentence_boundary('hi', 100), 'hi')

    def test_strips_leading_trailing_whitespace(self):
        self.assertEqual(search_commands._truncate_at_sentence_boundary('  hi  ', 100), 'hi')

    def test_cuts_at_period_within_lookback(self):
        text = 'A' * 400 + '. ' + 'B' * 200
        out = search_commands._truncate_at_sentence_boundary(text, 500)
        self.assertTrue(out.endswith(' …'))
        # Must include the period, must not extend past it into Bs.
        self.assertIn('A. ', out)
        self.assertNotIn('B', out)

    def test_falls_back_to_whitespace_when_no_sentence_boundary(self):
        text = ('word' * 200)  # no spaces, no punctuation
        out = search_commands._truncate_at_sentence_boundary(text, 50)
        # No internal whitespace — falls through to hard cut + ellipsis.
        self.assertTrue(out.endswith('…'))
        self.assertLessEqual(len(out), 51 + 1)  # 50 + ellipsis

    def test_handles_none(self):
        self.assertEqual(search_commands._truncate_at_sentence_boundary(None, 100), '')


class UniversalParserDefaultTests(unittest.TestCase):
    """The universal parser is the design — not an opt-in mode.

    Sources that omit `parser` get the universal dispatcher. Named
    parsers stay in the registry as `auto`'s internal dispatch
    targets, never as user-facing defaults.
    """

    def _write_toml(self, body: str) -> Path:
        import os as _os
        fd, name = tempfile.mkstemp(suffix='.toml')
        _os.close(fd)
        f = Path(name)
        f.write_text(body, encoding='utf-8')
        self.addCleanup(lambda: f.unlink(missing_ok=True))
        return f

    def test_source_without_parser_field_defaults_to_auto(self):
        # Drop the parser field entirely — the loader must fill in
        # 'auto', not 'markdown_section' or any other named parser.
        toml = self._write_toml(
            'schema_version = 1\n'
            '[[sources]]\nname = "docs"\npath = "docs"\n'
        )
        cfg = load_config(toml)
        self.assertEqual(cfg.sources[0].parser, 'auto')

    def test_only_auto_is_registered(self):
        # `auto` is the only registered parser. The per-shape extractors are
        # auto's internal dispatch targets, not registry entries a user selects.
        from daecore.parsers import names as parser_names
        registered = set(parser_names())
        self.assertIn('auto', registered)
        self.assertEqual(registered, {'auto'})


if __name__ == '__main__':
    unittest.main()
