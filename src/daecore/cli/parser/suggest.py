"""Suggestion-aware argparse subclass and the global --config propagation."""
from __future__ import annotations

import argparse
import sys

from daecore.cli import exit_codes
from daecore.cli.parser.visibility import (
    _CONFIG_HELP,
    _is_visible,
    _show_dev_commands,
)


class _SuggestiveParser(argparse.ArgumentParser):
    """ArgumentParser that turns an invalid `choices=` value -- most visibly a
    mistyped subcommand (`daecore obsorb`) -- into a clean, suggestion-aware
    line instead of argparse's full usage dump. Every other usage error keeps
    the default output. The valid set is read back out of argparse's own error
    text, so this covers the top-level command and any nested one (the prog in
    the help hint already names the level, e.g. `daecore memory`)."""

    def error(self, message):
        parsed = _parse_invalid_choice(message)
        if parsed is not None:
            bad, choices = parsed
            visibility = getattr(self, '_dc_subcommand_visibility', None)
            show_dev = getattr(self, '_dc_show_dev', _show_dev_commands())
            for action in self._actions:
                if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
                    action_visibility = getattr(action, '_dc_subcommand_visibility', None)
                    if action_visibility is not None:
                        visibility = action_visibility
                        show_dev = getattr(action, '_dc_show_dev', show_dev)
                    break
            if visibility is not None:
                choices = [
                    choice for choice in choices
                    if _is_visible(choice, show_dev, visibility)
                ]
            _render_unknown_choice(self.prog, bad, choices)
            self.exit(exit_codes.USAGE)
        # Every other usage error: one clean line + help pointer instead of
        # argparse's usage dump.
        from daecore.cli import help_screens
        help_screens.render_usage_error(self.prog, message)
        self.exit(exit_codes.USAGE)

    def print_help(self, file=None):
        from daecore.cli import help_screens
        role = getattr(self, '_dc_role', None)
        if role == 'root':
            help_screens.render_root_help(self, stream=file or sys.stdout)
        elif isinstance(role, tuple):
            help_screens.render_group_help(role[1], self, stream=file or sys.stdout)
        else:
            help_screens.restyled_verb_help(self, stream=file or sys.stdout)


def _parse_invalid_choice(message: str):
    """Pull (bad_token, [choices]) out of argparse's invalid-choice message, or
    None for any other error. Tolerates BOTH the quoted (`'a', 'b'`) and the
    unquoted (`a, b`) "choose from" formats CPython has shipped across the
    supported >=3.12 range (gh-130750) -- scraping only the quoted form would
    silently render no suggestion on a newer interpreter."""
    import re
    m = re.search(r"invalid choice: '?([^'\s)]+)'? \(choose from (.+)\)", message)
    if m is None:
        return None
    raw = m.group(2)
    quoted = re.findall(r"'([^']+)'", raw)
    choices = quoted or [c.strip() for c in raw.split(',') if c.strip()]
    return m.group(1), choices


def _render_unknown_choice(prog: str, bad: str, choices: list[str]) -> None:
    """Clean stderr lines for a mistyped command, with a `did you mean` hint."""
    import difflib

    from daecore import term
    s = sys.stderr
    term.step('fail', f'unknown command {bad!r}', stream=s)
    match = difflib.get_close_matches(bad, choices, n=1, cutoff=0.6)
    if match:
        s.write('    ' + term.style('did you mean ', 'dim', stream=s)
                + term.style(repr(match[0]), 'cyan', 'bold', stream=s)
                + term.style('?', 'dim', stream=s) + '\n')
    s.write('    ' + term.style(f'{prog} --help', 'cyan', stream=s)
            + term.style(' lists all commands', 'dim', stream=s) + '\n')
    s.flush()


def _accept_config_after_subcommand(parser: argparse.ArgumentParser) -> None:
    """Accept the global ``--config`` (daecore.toml path) after the subcommand.

    argparse does not inherit a top-level optional into its subparsers, so
    ``daecore <cmd> --config X`` is otherwise rejected while the prefix form
    ``daecore --config X <cmd>`` works. Recursively add ``--config`` to every
    subparser that does not already define it, with a ``SUPPRESS`` default so a
    value parsed from the prefix position is never clobbered — a non-SUPPRESS
    default would resurface as a value when nested subparser namespaces merge
    back up the chain and overwrite one set at a shallower level. The help
    text is real (not suppressed), so the now-position-independent flag stays
    documented on every subcommand it lands on. `absorb` and `update` are the
    exceptions: absorb reads only `<workspace>/daecore.toml` for reproducible
    source resolution, while update has no configuration input. No subcommand may define its
    own ``--config``: a leaf owning the spelling would shadow this global flag
    in the postfix position, silently routing an intended daecore.toml path
    onto the leaf's dest (``runtime hosts`` did exactly that before its flag
    was renamed to ``--host-config``). The already-defined guard below stays
    as crash-safety, and the no-owner invariant is pinned by
    ``test_runtime_hosts_config_scoping.py``.
    """
    for action in parser._actions:  # noqa: SLF001 — walk the argparse subparser tree
        if isinstance(action, argparse._SubParsersAction):  # noqa: SLF001
            for sub_parser in action.choices.values():
                if sub_parser.prog in {'daecore absorb', 'daecore update'}:
                    continue
                if '--config' not in sub_parser._option_string_actions:  # noqa: SLF001
                    sub_parser.add_argument(
                        '--config', default=argparse.SUPPRESS, help=_CONFIG_HELP,
                    )
                _accept_config_after_subcommand(sub_parser)
