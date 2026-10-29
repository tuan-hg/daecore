"""Visibility never changes command registration; invalid leaves fail closed."""
from __future__ import annotations

import argparse
import unittest


def _subparser_choices(parser: argparse.ArgumentParser) -> set[str]:
    action = next(
        a for a in parser._actions
        if isinstance(a, argparse._SubParsersAction)
    )
    return set(action.choices)


class CliDispatchContractTests(unittest.TestCase):
    def test_hidden_commands_still_register_for_dispatch(self) -> None:
        # Help visibility never changes registration or dispatch.
        from daecore.cli.parser.builder import build_parser

        parser = build_parser()
        self.assertLessEqual({'serve', 'relocate', 'refresh'}, _subparser_choices(parser))
        self.assertNotIn('--all', parser._option_string_actions)

    def test_nested_groups_fail_closed_on_unknown_subcommand(self) -> None:
        # A noun group invoked with an unknown sub-subcommand must fail closed,
        # never a silent no-op. Group members stamp `set_defaults(<group>_func=)`
        # so a parsed group always carries its handler; the only unknown-input
        # path is the parser itself (required=True subparsers reject it), so the
        # contract is exercised there.
        from daecore.cli.parser.builder import build_parser

        for group in ('store', 'memory', 'models'):
            with self.subTest(group=group), self.assertRaises(SystemExit) as raised:
                build_parser().parse_args([group, '__nonexistent__'])
            self.assertEqual(raised.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
