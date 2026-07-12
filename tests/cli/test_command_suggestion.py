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

from daecore.cli.parser import _parse_invalid_choice, _SuggestiveParser, build_parser  # noqa: E402


class ParseInvalidChoiceTests(unittest.TestCase):
    """The choice extractor must survive both CPython 'choose from' formats —
    quoted ('a', 'b') and unquoted (a, b) — so the suggestion never silently
    vanishes on a newer interpreter (gh-130750)."""

    def test_quoted_format(self):
        msg = "argument cmd: invalid choice: 'obsorb' (choose from 'refresh', 'absorb', 'use')"
        self.assertEqual(_parse_invalid_choice(msg), ('obsorb', ['refresh', 'absorb', 'use']))

    def test_unquoted_format(self):
        msg = "argument cmd: invalid choice: obsorb (choose from refresh, absorb, use)"
        self.assertEqual(_parse_invalid_choice(msg), ('obsorb', ['refresh', 'absorb', 'use']))

    def test_non_choice_error_is_ignored(self):
        self.assertIsNone(_parse_invalid_choice('the following arguments are required: cmd'))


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

    def test_typo_for_runtime_verb_suggests_it(self):
        code, out = self._err(['runtme'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'runtme'", out)
        self.assertIn("did you mean 'runtime'", out)

    def test_nested_typo_under_runtime_suggests_at_nested_level(self):
        code, out = self._err(['runtime', 'rollbak'])
        self.assertEqual(code, 2)
        self.assertIn("unknown command 'rollbak'", out)
        self.assertIn("did you mean 'rollback'", out)
        self.assertIn('daecore runtime --help', out)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
