"""Unit contracts for pure CLI helpers.

Covers the pure helpers (no I/O, no MCP) so cli surface bugs surface in
unit-test runtime, not in human-driven smoke. The CLI subcommands
themselves are exercised end-to-end in cli-smoke runs; these tests pin
the helper invariants the smoke can't easily distinguish from no-op.
"""
import tempfile
import unittest
from pathlib import Path

from tests._config_factory import load_test_config as load_config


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
