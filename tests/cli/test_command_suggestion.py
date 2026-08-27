"""Mistyped-command UX: a clean, suggestion-aware line instead of argparse's
full usage dump.

Pins the `_SuggestiveParser` contract: an invalid subcommand renders
``✗ unknown command 'x'`` + a `did you mean` hint (when a close match exists)
and exits 2, while every OTHER usage error (missing command, bad flag) keeps
argparse's default output. Covers the top level and one nested level.
"""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.cli.parser import _SuggestiveParser, build_parser  # noqa: E402


class CommandSuggestionTests(unittest.TestCase):
    def _err(self, argv):
        """Parse argv expecting SystemExit; return (code, captured stderr)."""
        buf = io.StringIO()
        with redirect_stderr(buf), self.assertRaises(SystemExit) as cm:
            build_parser().parse_args(argv)
        return cm.exception.code, buf.getvalue()

    def test_top_parser_is_suggestive(self):
        self.assertIsInstance(build_parser(), _SuggestiveParser)

    def test_typo_suggests_closest_and_stays_clean(self):
        code, out = self._err(['obsorb'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'obsorb'", out)
        self.assertIn("did you mean 'absorb'", out)
        self.assertNotIn('invalid choice', out)   # no raw argparse text
        self.assertNotIn('usage:', out)           # no full usage dump

    def test_unknown_with_no_close_match_omits_suggestion(self):
        code, out = self._err(['zzzzzzzz'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'zzzzzzzz'", out)
        self.assertNotIn('did you mean', out)      # no misleading guess
        self.assertIn('--help', out)               # help hint always shown
        self.assertNotIn('invalid choice', out)

    def test_valid_command_still_parses(self):
        self.assertEqual(build_parser().parse_args(['doctor']).cmd, 'doctor')

    def test_missing_command_renders_usage_error_shape(self):
        # required=True with no command is NOT an invalid-choice error; it
        # renders the designed usage-error shape (one fail line + a dim help
        # pointer) instead of argparse's usage dump.
        code, out = self._err([])
        self.assertEqual(code, 2)
        self.assertNotIn('did you mean', out)
        self.assertNotIn('usage:', out)
        self.assertIn('required', out)
        self.assertIn("see 'daecore --help'", out)

    def test_nested_typo_suggests_at_nested_level(self):
        code, out = self._err(['memory', 'lsit'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'lsit'", out)
        # prog names the level, so the help hint points at the right surface.
        self.assertIn('daecore memory --help', out)
        self.assertNotIn('invalid choice', out)

    def test_retired_runtime_group_gets_no_suggestion(self):
        # `runtime` no longer exists, and nothing may hint that it ever did.
        code, out = self._err(['runtime'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'runtime'", out)
        self.assertNotIn('did you mean', out)

    def test_hidden_models_leaf_never_surfaces_as_a_suggestion(self):
        # `models prepare` is callable by exact spelling only; a near-miss
        # must not advertise it.
        code, out = self._err(['models', 'prepar'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'prepar'", out)
        self.assertNotIn('did you mean', out)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
