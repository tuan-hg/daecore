"""First visit, grouped reference and exact group help from the live parser."""
from __future__ import annotations

import argparse
import sys

from daecore import term
from daecore.term.verb_help import heading, help_rows, help_text

_ROOT_SECTIONS = (
    ('Memory', ('search', 'remember', 'forget', 'memory')),
    ('Workspaces', ('add', 'remove', 'sources', 'sync')),
    ('Installation', ('setup', 'update', 'doctor', 'status', 'enable', 'disable', 'uninstall')),
)


def _command_help_map(parser) -> dict[str, str]:
    return {choice.dest: choice.help or ''
            for action in parser._actions  # noqa: SLF001 - argparse has no public tree API
            if isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
            for choice in action._choices_actions  # noqa: SLF001
            if choice.help is not argparse.SUPPRESS}


def render_front_door(*, stream=None) -> None:
    """A three-command recipe. The caller retains usage exit 2."""
    from daecore import __version__

    s = stream or sys.stdout
    lines = [term.style(f'daecore {__version__}', 'cyan', 'bold', stream=s),
             term.style(help_text('one local-first memory for your AI agents', stream=s), 'dim', stream=s), '',
             help_rows([
                 ('daecore setup', 'Prepare Daecore and connect your AI agents'),
                 ('daecore add <path>', 'Add another workspace'),
                 ('daecore search "..."', "Search your agents' memory"),
             ], stream=s), '',
             term.style(help_text("'daecore --help' lists all commands", stream=s), 'dim', stream=s)]
    term.block('\n'.join(lines), stream=s, styled=True)


def render_bare_usage(*, stream=None) -> None:
    s = stream or sys.stderr
    term.block("usage: daecore <command> [options] - 'daecore --help' lists all commands", stream=s)


def render_root_help(parser: argparse.ArgumentParser, *, stream=None) -> None:
    s = stream or sys.stdout
    help_map = _command_help_map(parser)
    groups = {action.dest for sub in parser._actions  # noqa: SLF001
              if isinstance(sub, argparse._SubParsersAction)  # noqa: SLF001
              for action in sub._choices_actions  # noqa: SLF001
              if any(isinstance(a, argparse._SubParsersAction) for a in sub.choices[action.dest]._actions)}  # noqa: SLF001
    lines = [term.style(help_text('daecore <command> [options]', stream=s), 'bold', stream=s)]
    placed = set()
    for title, names in _ROOT_SECTIONS:
        # Visible developer additions remain discoverable in Installation.
        if title == 'Installation':
            names = (*names, *(name for name in help_map if name not in placed and name not in names))
        rows = [(name, help_map[name])
                for name in names if name in help_map]
        if rows:
            lines += ['', heading(title, stream=s), help_rows(rows, stream=s, accented_labels=groups)]
        placed.update(names)
    options = [(', '.join(action.option_strings), action.help)
               for action in parser._actions  # noqa: SLF001 - argparse has no public tree API
               if action.option_strings and action.help is not argparse.SUPPRESS]
    lines += ['', heading('Options', stream=s), help_rows(options, stream=s), '',
              term.style(help_text("'daecore <command> --help' for details", stream=s), 'dim', stream=s)]
    term.block('\n'.join(lines), stream=s, styled=True)


def render_group_help(group: str, parser: argparse.ArgumentParser, *, bare=False, stream=None) -> None:
    s = stream or (sys.stderr if bare else sys.stdout)
    help_map = _command_help_map(parser)
    description = 'needs a subcommand' if bare else parser.description or 'Subcommands'
    lines = [term.style(help_text(f'daecore {group}', stream=s), 'bold', stream=s),
             help_text(description, stream=s)]
    if help_map:
        lines += ['', help_rows(sorted(help_map.items()), stream=s), '',
                  term.style(help_text(f"'daecore {group} <subcommand> --help' for details", stream=s),
                             'dim', stream=s)]
    term.block('\n'.join(lines), stream=s, styled=True)
