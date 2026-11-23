"""Every command's help comes from one table, and the table matches the commands."""
from __future__ import annotations

import shlex

import pytest

from daecore import command_help, exit_codes
from daecore.cli.help_screens import help_parser
from daecore.cli.parser.builder import build_parser
from daecore.cli.parser.surface import RouteKind, advanced_routes, command_routes


def _routes_in_help(classifier_installed: bool):
    """Every command that plain help or ``--help --all`` lists."""
    routes = command_routes(build_parser(classifier_installed=classifier_installed))
    listed = advanced_routes(routes)
    return [route for route in routes if route.in_normal_help or route in listed]


def test_every_command_any_help_lists_has_exactly_one_entry():
    installed = {route.spelling for route in _routes_in_help(True)}
    assert installed == set(command_help.COMMANDS)
    # Nothing reveals the optional classifier while it is absent: its command alone leaves every help.
    assert {route.spelling for route in _routes_in_help(False)} == installed - {'memory reclassify'}


def test_each_page_has_a_one_line_summary_examples_that_parse_and_exit_codes():
    # The installed parser lists every command, so every page's examples are checked.
    root = build_parser(classifier_installed=True)
    for route in _routes_in_help(True):
        entry = command_help.COMMANDS[route.spelling]
        assert entry.summary and '\n' not in entry.summary and not entry.summary.endswith('.'), route.spelling
        if route.kind is RouteKind.GROUP:
            assert not entry.examples and not entry.exits, route.spelling
            continue
        assert 1 <= len(entry.examples) <= 3, route.spelling
        assert exit_codes.OK in entry.exits and exit_codes.FAILED in entry.exits, route.spelling
        for example in entry.examples:
            words = shlex.split(example)
            assert words[:1 + len(route.path)] == ['daecore', *route.path], example
            if route.path == ('setup',):
                help_parser(route).parse_args(words[2:])
            else:
                root.parse_args(words[1:])


def test_exit_code_5_is_listed_exactly_where_the_off_switch_refuses_the_command():
    """List exit 5 wherever a set or unreadable sentinel can refuse the command."""
    from daecore.operations.registry import (
        CLI_ENTRYPOINT_OPERATION_TYPES,
        while_disabled_permission,
    )

    for path, entry in command_help.COMMANDS.items():
        if not entry.exits:
            continue  # a group: its members carry the codes
        operations = CLI_ENTRYPOINT_OPERATION_TYPES[path]
        refused = any(
            not while_disabled_permission(operation, dry_run=False, sentinel_readable=readable)
            for operation in operations for readable in (True, False)
        )
        assert (exit_codes.DISABLED in entry.exits) is refused, path


# Setup accepts no shortened option names, so `--he` is not one of its help spellings.
@pytest.mark.parametrize('spelling', ['--help', '-h', '-hh'])
def test_every_help_spelling_argparse_accepts_honours_all(capsys, spelling):
    from daecore.setup.cli import build_parser as setup_parser

    for argv, shown in (([spelling, '--all'], True), ([spelling], False), ([spelling, '--', '--all'], False)):
        with pytest.raises(SystemExit):
            setup_parser().parse_args(argv)
        assert ('--accelerator MODE' in capsys.readouterr().out) is shown, argv


def test_exit_codes_read_as_one_note_with_the_shared_codes_in_order():
    note = command_help.exit_note('sources')
    assert note == ('Exit codes: 0 nothing needs attention; 1 failed; 2 invalid usage; '
                    '3 a source needs attention; 4 the report is incomplete; 130 cancelled')
