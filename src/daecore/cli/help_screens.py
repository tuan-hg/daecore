"""Designed help and usage screens for the daecore CLI.

argparse stays the parser; this module owns what the operator sees. Every
screen renders through :mod:`daecore.term` string primitives (plain string
composition — the help path never imports Rich), and the argparse usage
brace-wall (``{a,b,c}``) appears nowhere: command inventories live in these
screens, grouped and aligned, with descriptions read back out of the live
parser so there is a single source of truth for help text.

Screens:

- **front door** — bare ``daecore`` on a TTY: brand line, tagline, a short
  sectioned core-verb list, help pointer. Exits 2 (the screen is designed,
  but a bare invocation is still a usage error).
- **root help** — ``daecore --help``: the full grouped reference.
- **group help** — ``daecore <group> --help`` and bare ``daecore <group>``:
  member rows for one noun group; the bare form exits 2.
- **usage error** — one ``✗`` line plus a dim help pointer (exit 2 owned by
  the caller).
"""
from __future__ import annotations

import argparse
import sys
import textwrap

from daecore.cli import exit_codes

_TAGLINE = 'local context infrastructure for AI agents'

# Root-help layout: section heading -> ordered top-level verbs. Membership is
# layout only; names missing from the live parser are skipped, and visible
# parser commands missing here are appended under the last non-group section
# so a new verb can never silently vanish from help.
_ROOT_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('core', ('search', 'remember', 'forget')),
    ('workspace', ('absorb', 'sync', 'unregister')),
    ('machine', (
        'install', 'setup', 'update', 'doctor', 'status',
        'enable', 'disable', 'uninstall', 'version',
    )),
)
_GROUP_SECTION = 'command groups'
_GROUP_ORDER = (
    'memory',
    'store',
    'reports',
    'models',
)

# Front-door layout: the short list a first glance needs, not the full map.
_FRONT_DOOR_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('getting started', ('install', 'absorb', 'doctor')),
    ('everyday', ('search', 'remember', 'sync', 'update')),
)

_INDENT = '  '


class DesignedVerbParser(argparse.ArgumentParser):
    """Standalone verb parser using the shared help and usage-error chrome.

    Setup and install own their argument surfaces outside the root parser, but
    operators should not see a different visual system at that delegation seam.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Python 3.14's argparse colours its own help wherever the terminal
        # allows; this parser's chrome comes from restyled_verb_help alone.
        self.color = False

    def error(self, message):
        render_usage_error(self.prog, message)
        self.exit(exit_codes.USAGE)

    def print_help(self, file=None):
        restyled_verb_help(self, stream=file or sys.stdout)


def _command_help_map(parser: argparse.ArgumentParser) -> dict[str, str]:
    """Read ``{command: help_text}`` for the visible commands of ``parser``.

    Uses the subparsers action's choice rows, which visibility finalization
    has already filtered — hidden (dev-only) commands are simply absent.
    """
    sub = _subparsers_action(parser)
    if sub is None:
        return {}
    out: dict[str, str] = {}
    for action in sub._choices_actions:  # noqa: SLF001 - argparse has no public row API
        if action.help is not argparse.SUPPRESS:
            out[action.dest] = action.help or ''
    return out


def _subparsers_action(parser: argparse.ArgumentParser):
    for action in parser._actions:  # noqa: SLF001
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            return action
    return None


def _rows(names, help_map, *, stream, accent=False) -> list[str]:
    """Aligned ``name  description`` rows with hanging-indent wrapping."""
    from daecore import term
    present = [n for n in names if n in help_map]
    if not present:
        return []
    width = max(len(n) for n in present) + 2
    value_column = len(_INDENT) + width
    value_width = max(8, term.term_width(stream) - value_column)
    lines = []
    for name in present:
        label = term.style(name, 'cyan', stream=stream) if accent else name
        pad = ' ' * (width - len(name))
        chunks = textwrap.wrap(
            help_map[name],
            width=value_width,
            break_long_words=True,
            break_on_hyphens=False,
        ) or ['']
        lines.append(
            f'{_INDENT}{label}{pad}{term.style(chunks[0], "dim", stream=stream)}'
        )
        lines.extend(
            ' ' * value_column + term.style(chunk, 'dim', stream=stream)
            for chunk in chunks[1:]
        )
    return lines


def _heading(text: str, *, stream) -> str:
    from daecore import term
    return term.style(text, 'dim', stream=stream)


def render_front_door(parser: argparse.ArgumentParser, *, stream=None) -> None:
    """The bare-``daecore`` TTY screen. The caller exits 2."""
    from daecore import __version__ as version
    from daecore import term
    s = stream or sys.stdout
    help_map = _command_help_map(parser)
    s.write(
        term.style('daecore', 'cyan', 'bold', stream=s)
        + ' ' + term.style(version, 'dim', stream=s) + '\n'
    )
    s.write(term.style(_TAGLINE, 'dim', stream=s) + '\n')
    for title, names in _FRONT_DOOR_SECTIONS:
        rows = _rows(names, help_map, stream=s)
        if rows:
            s.write('\n' + _heading(title, stream=s) + '\n')
            s.write('\n'.join(rows) + '\n')
    s.write(
        '\n' + term.style("'daecore --help' lists all commands", 'dim', stream=s) + '\n'
    )
    s.flush()


def render_bare_usage(*, stream=None) -> None:
    """The non-TTY bare invocation: one line, no chrome. The caller exits 2."""
    s = stream or sys.stderr
    s.write("usage: daecore <command> [options] — 'daecore --help' lists all commands\n")
    s.flush()


def render_root_help(parser: argparse.ArgumentParser, *, stream=None) -> None:
    """The full grouped reference behind ``daecore --help``."""
    from daecore import term
    s = stream or sys.stdout
    help_map = _command_help_map(parser)
    s.write(
        term.style('daecore', 'bold', stream=s)
        + ' ' + term.style('<command> [options]', 'dim', stream=s) + '\n'
    )
    placed: set[str] = set()
    for title, names in _ROOT_SECTIONS:
        rows = _rows(names, help_map, stream=s)
        if rows:
            s.write('\n' + _heading(title, stream=s) + '\n')
            s.write('\n'.join(rows) + '\n')
        placed.update(names)
    groups = [g for g in _GROUP_ORDER if g in help_map]
    # Anything visible but not laid out lands with the machine verbs above the
    # groups, so an unmapped addition stays discoverable.
    strays = [n for n in help_map if n not in placed and n not in _GROUP_ORDER]
    if strays:
        s.write('\n'.join(_rows(sorted(strays), help_map, stream=s)) + '\n')
    if groups:
        s.write('\n' + _heading(_GROUP_SECTION, stream=s) + '\n')
        s.write('\n'.join(_rows(groups, help_map, stream=s, accent=True)) + '\n')
        s.write(
            _INDENT
            + term.style("more via 'daecore <group> --help'", 'dim', stream=s) + '\n'
        )
    s.write('\n' + _heading('options', stream=s) + '\n')
    options = (
        ('--version', 'print the active version'),
        ('--debug', 'full tracebacks on unexpected errors'),
        ('-h, --help', 'show this help'),
    )
    s.write('\n'.join(_rows(
        (flag for flag, _ in options),
        dict(options),
        stream=s,
    )) + '\n')
    s.flush()


def render_group_help(
    group: str,
    parser: argparse.ArgumentParser,
    *,
    bare: bool = False,
    stream=None,
) -> None:
    """One noun group's screen — for ``--help`` and for the bare-group error.

    ``parser`` is the group's own parser; its subcommand rows are already
    visibility-filtered. The bare form's caller exits 2.
    """
    from daecore import term
    s = stream or (sys.stderr if bare else sys.stdout)
    help_map = _command_help_map(parser)
    tail = 'needs a subcommand' if bare else (parser.description or '').strip() or 'subcommands'
    s.write(
        term.style(f'daecore {group}', 'bold', stream=s)
        + ' ' + term.style(tail, 'dim', stream=s) + '\n\n'
    )
    s.write('\n'.join(_rows(sorted(help_map), help_map, stream=s)) + '\n')
    s.write(
        '\n' + term.style(
            f"'daecore {group} <subcommand> --help' for details", 'dim', stream=s,
        ) + '\n'
    )
    s.flush()


def render_usage_error(prog: str, message: str, *, stream=None) -> None:
    """The usage-error shape: one ``✗`` line + a dim help pointer (exit 2)."""
    from daecore import term
    s = stream or sys.stderr
    term.step('fail', message, stream=s)
    s.write(
        _INDENT + _INDENT
        + term.style(f"see '{prog} --help'", 'dim', stream=s) + '\n'
    )
    s.flush()


def restyled_verb_help(parser: argparse.ArgumentParser, *, stream=None) -> None:
    """Verb-level help: argparse's layout with section headings dimmed.

    Verb screens keep argparse's option formatting (it is already an aligned
    name column); only the chrome is restyled so every help path shares the
    register. The usage brace-wall is gone parser-wide via the subcommand
    metavar.
    """
    s = stream or sys.stdout
    for line in parser.format_help().splitlines():
        if line and not line[0].isspace() and line.rstrip().endswith(':'):
            s.write(_heading(line.rstrip().removesuffix(':'), stream=s) + '\n')
        else:
            s.write(line + '\n')
    s.flush()
