"""First visit, grouped reference and exact group help from the live parser."""
from __future__ import annotations

import argparse
import sys

from daecore import command_help, term
from daecore.term.verb_help import (
    heading,
    help_copy,
    help_rows,
    help_text,
    is_advanced,
    option_label,
)

_ROOT_SECTIONS = (
    ('Memory', ('search', 'remember', 'forget', 'memory')),
    ('Workspaces', ('add', 'remove', 'sources', 'sync')),
    ('Installation', ('setup', 'update', 'doctor', 'status', 'enable', 'disable', 'restart', 'uninstall')),
)
# The front door's recipe: how each step is typed, and the command it runs.
_FRONT_DOOR = (('daecore setup', 'setup'), ('daecore add <path>', 'add'), ('daecore search "..."', 'search'))


def _command_help_map(parser) -> dict[str, str]:
    return {choice.dest: choice.help or ''
            for action in parser._actions  # noqa: SLF001 - argparse has no public tree API
            if isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
            for choice in action._choices_actions  # noqa: SLF001
            if choice.help is not argparse.SUPPRESS}


def help_parser(route) -> argparse.ArgumentParser:
    """The parser whose page ``daecore <route> --help`` prints; setup owns its own."""
    if route.path == ('setup',):
        from daecore.setup.cli import build_parser

        return build_parser()
    return route.parser


def _advanced_rows(parser) -> list[tuple[str, str]]:
    """The commands and options only ``--help --all`` lists, with their summaries."""
    from daecore.cli.parser.surface import advanced_routes, command_routes

    routes = command_routes(parser)
    rows = [(route.spelling, command_help.summary(route.spelling)) for route in advanced_routes(routes)]
    for route in routes:
        if route.invocable and route.in_normal_help:
            rows += [(f'{route.spelling} {option_label(action)}', action.help)
                     for action in help_parser(route)._actions  # noqa: SLF001
                     if is_advanced(action)]
    return rows


def render_front_door(*, stream=None) -> None:
    """The logo and a three-command recipe. The caller retains usage exit 2."""
    from daecore import __version__

    s = stream or sys.stdout
    lines = [*term.logo_lines(term.version(__version__), tagline=True, stream=s), '',
             help_rows([(shown, command_help.summary(name)) for shown, name in _FRONT_DOOR], stream=s), '',
             help_copy(term.for_details('daecore --help'), 'dim', stream=s)]
    term.block('\n'.join(lines), stream=s, styled=True)


def render_bare_usage(*, stream=None) -> None:
    s = stream or sys.stderr
    term.block(f"usage: daecore <command> [options] - {term.for_details('daecore --help')}", stream=s)


def render_root_help(parser: argparse.ArgumentParser, *, stream=None, show_all: bool = False) -> None:
    """The commands by section; ``show_all`` adds the advanced ones."""
    s = stream or sys.stdout
    help_map = _command_help_map(parser)
    lines = [term.style(help_text('daecore <command> [options]', stream=s), 'bold', stream=s),
             help_copy('New to Daecore? Start with `daecore setup`', stream=s)]
    placed = set()
    for title, names in _ROOT_SECTIONS:
        # Visible developer additions remain discoverable in Installation.
        if title == 'Installation':
            names = (*names, *(name for name in help_map if name not in placed and name not in names))
        rows = [(name, help_map[name])
                for name in names if name in help_map]
        if rows:
            lines += ['', heading(title, stream=s), help_rows(rows, stream=s)]
        placed.update(names)
    advanced = _advanced_rows(parser) if show_all else []
    if advanced:
        lines += ['', heading('Advanced', stream=s), help_rows(advanced, stream=s)]
    options = [(', '.join(action.option_strings), action.help)
               for action in parser._actions  # noqa: SLF001 - argparse has no public tree API
               if action.option_strings and action.help is not argparse.SUPPRESS]
    lines += ['', heading('Options', stream=s), help_rows(options, stream=s), '',
              help_copy(term.for_details('daecore <command> --help'), 'dim', stream=s),
              help_copy(f'Docs: {command_help.DOCS_URL}', 'dim', stream=s)]
    term.block('\n'.join(lines), stream=s, styled=True)


def render_group_help(group: str, parser: argparse.ArgumentParser, *, bare=False, stream=None,
                      show_all: bool = False) -> None:
    """A group's members; ``show_all`` adds the advanced ones."""
    from daecore.cli.parser.surface import advanced_members

    s = stream or (sys.stderr if bare else sys.stdout)
    help_map = _command_help_map(parser)
    description = 'needs a subcommand' if bare else parser.description or 'Subcommands'
    lines = [term.style(help_text(f'daecore {group}', stream=s), 'bold', stream=s),
             help_text(description, stream=s)]
    if help_map:
        lines += ['', help_rows(list(help_map.items()), stream=s)]
    if show_all:
        advanced = [(name, command_help.summary(f'{group} {name}'))
                    for name in advanced_members(parser, (group,))]
        if advanced:
            lines += ['', heading('Advanced', stream=s), help_rows(advanced, stream=s)]
    if help_map:
        lines += ['', help_copy(term.for_details(f'daecore {group} <subcommand> --help'), 'dim', stream=s)]
    term.block('\n'.join(lines), stream=s, styled=True)
