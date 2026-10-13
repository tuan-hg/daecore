"""Suggestion-aware argparse subclass for the CLI parser tree."""
from __future__ import annotations

import argparse
import sys

from daecore import exit_codes
from daecore.cli.parser.visibility import (
    _is_visible,
    _show_dev_commands,
)
from daecore.term.verb_help import DesignedVerbParser, render_usage_error


class _SuggestiveParser(DesignedVerbParser):
    """ArgumentParser that turns an invalid `choices=` value -- most visibly a
    mistyped subcommand (`daecore obsorb`) -- into a clean, suggestion-aware
    line instead of argparse's full usage dump. The typed action supplies the
    valid names and visibility policy at each level. Other usage errors use
    the shared designed error renderer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # ``argparse`` copies ``_defaults`` from ``parents=[...]`` parsers.
        # Keep a separate declaration ledger so surface validation can tell a
        # handler wired on this parser from one merely inherited by copying.
        self._dc_own_default_keys: set[str] = set()

    def set_defaults(self, **kwargs) -> None:
        self._dc_own_default_keys.update(kwargs)
        super().set_defaults(**kwargs)

    def _check_value(self, action, value) -> None:
        """Render suggestions only for an actual subcommand action.

        Invalid option values and invalid subcommands share the same argparse
        error text. Intercepting the typed action here avoids scraping that
        text and prevents values such as ``--focus working`` from being
        diagnosed as commands.
        """
        if (
            isinstance(action, argparse._SubParsersAction)  # noqa: SLF001
            and action.choices is not None
            and value not in action.choices
        ):
            _render_unknown_choice(
                self.prog,
                str(value),
                self._offerable(action),
            )
            self.exit(exit_codes.USAGE)
        super()._check_value(action, value)  # noqa: SLF001

    def _offerable(self, action: argparse._SubParsersAction) -> list[str]:
        """Return commands this exact group may offer as suggestions."""
        choices = list(action.choices)
        visibility = getattr(action, '_dc_subcommand_visibility', None)
        if visibility is None:
            visibility = getattr(self, '_dc_subcommand_visibility', None)
        if visibility is None:
            return choices
        show_dev = getattr(action, '_dc_show_dev', None)
        if show_dev is None:
            show_dev = getattr(self, '_dc_show_dev', _show_dev_commands())
        return [c for c in choices if _is_visible(c, show_dev, visibility)]

    def print_help(self, file=None):
        from daecore.cli import help_screens
        role = getattr(self, '_dc_role', None)
        if role == 'root':
            help_screens.render_root_help(self, stream=file or sys.stdout)
        elif isinstance(role, tuple):
            help_screens.render_group_help(role[1], self, stream=file or sys.stdout)
        else:
            super().print_help(file)

def _render_unknown_choice(prog: str, bad: str, choices: list[str]) -> None:
    """Clean stderr lines for a mistyped command, with a `did you mean` hint."""
    import difflib

    match = difflib.get_close_matches(bad, choices, n=1, cutoff=0.6)
    render_usage_error(prog, f'{bad!r} is not a {prog} command',
                       suggestion=match[0] if match else None)
