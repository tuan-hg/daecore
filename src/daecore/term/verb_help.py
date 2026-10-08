"""The help and usage-error chrome every verb parser shares, root or standalone.

argparse stays the parser; this module owns how a verb's help and a usage error
look, so a command that owns its argument surface outside the root parser shows
the same visual system.
"""
from __future__ import annotations

import argparse
import sys

from daecore import exit_codes

_INDENT = '  '


def heading(text: str, *, stream) -> str:
    """A help section heading, dimmed."""
    from daecore import term
    return term.style(text, 'dim', stream=stream)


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
            s.write(heading(line.rstrip().removesuffix(':'), stream=s) + '\n')
        else:
            s.write(line + '\n')
    s.flush()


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
