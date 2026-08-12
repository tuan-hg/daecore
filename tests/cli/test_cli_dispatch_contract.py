"""Contract for the parser -> handler dispatch seam.

`build_parser()` and `_build_command_handlers()` were split out of `main()`
so the two can be checked against each other. The runtime does
`_build_command_handlers()[args.cmd]`, so a subcommand registered without a
handler entry raises KeyError at dispatch, and a handler with no registered
subcommand is dead code. Both are caught here.
"""
from __future__ import annotations

import argparse
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Command names dispatched WITHOUT a registered subparser, i.e. handled only by
# the delegated short-circuit in main(). Currently empty: 'setup'/'install' are
# registered as stub subparsers (add_help=False) AND short-circuited, so they
# appear in both the parser choices and the handler map. A new delegated-only
# command must either register a stub subparser (preferred — keeps `--help`
# honest) or be listed here with a reason.
_DELEGATED_ONLY: frozenset[str] = frozenset()


def _subparser_choices(parser: argparse.ArgumentParser) -> set[str]:
    action = next(
        a for a in parser._actions
        if isinstance(a, argparse._SubParsersAction)
    )
    return set(action.choices)


class CliDispatchContractTests(unittest.TestCase):
    def test_every_subcommand_has_a_handler_and_vice_versa(self) -> None:
        from daecore.cli.parser import _build_command_handlers, build_parser

        choices = _subparser_choices(build_parser())
        handlers = set(_build_command_handlers())
        unwired = choices - handlers
        handler_only = handlers - choices
        self.assertEqual(
            unwired, set(),
            f'subcommands with no handler (KeyError at dispatch): {sorted(unwired)}',
        )
        self.assertEqual(
            handler_only, set(_DELEGATED_ONLY),
            f'handlers with no registered subcommand: {sorted(handler_only)}',
        )

    def test_all_handlers_are_callable(self) -> None:
        from daecore.cli.parser import _build_command_handlers

        handlers = _build_command_handlers()
        self.assertTrue(handlers)
        for name, fn in handlers.items():
            self.assertTrue(callable(fn), f'handler {name!r} is not callable')

    def test_registered_choices_are_independent_of_dev_visibility(self) -> None:
        # _show_dev_commands() gates help VISIBILITY only, never subparser
        # registration; the dispatch contract must hold regardless of the env,
        # so a contract test reading choices must not flake on DAECORE_SHOW_DEV.
        from daecore.cli.parser import build_parser

        prior = os.environ.get('DAECORE_SHOW_DEV')
        try:
            os.environ.pop('DAECORE_SHOW_DEV', None)
            operator_view = _subparser_choices(build_parser())
            os.environ['DAECORE_SHOW_DEV'] = '1'
            dev_view = _subparser_choices(build_parser())
        finally:
            if prior is None:
                os.environ.pop('DAECORE_SHOW_DEV', None)
            else:
                os.environ['DAECORE_SHOW_DEV'] = prior
        self.assertEqual(operator_view, dev_view)

    def test_nested_groups_fail_closed_on_unknown_subcommand(self) -> None:
        # A noun group invoked with an unknown sub-subcommand must fail closed,
        # never a silent no-op. Group members stamp `set_defaults(<group>_func=)`
        # so a parsed group always carries its handler; the only unknown-input
        # path is the parser itself (required=True subparsers reject it), so the
        # contract is exercised there.
        from daecore.cli.parser import build_parser

        for group in ('store', 'reports', 'runtime', 'memory', 'verify', 'archon'):
            with self.assertRaises(SystemExit):
                build_parser().parse_args([group, '__nonexistent__'])


if __name__ == '__main__':
    unittest.main()
