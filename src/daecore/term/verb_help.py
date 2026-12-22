"""Designed help and usage errors shared by root and delegated parsers."""
from __future__ import annotations

import argparse
import sys

from daecore import exit_codes
from daecore.term.capabilities import glyph, style, term_width
from daecore.term.output import emit_text
from daecore.term.safety import safe_text
from daecore.term.styled_text import for_details, marked
from daecore.term.wrapping import visible_len, wrap_copy, wrap_text


def heading(text: str, *, stream) -> str:
    return style(text, 'dim', stream=stream)


def _help_chars(text: str, stream) -> str:
    # Only interface-authored punctuation; quoted result bodies use their own path.
    return safe_text(text).translate(str.maketrans({ch: glyph(ch, stream) for ch in set(text) if ord(ch) > 127}))


def help_text(text: str, *, stream, indent: int = 0) -> str:
    """Complete help text, with the same terminal-cell geometry as results."""
    width = max(1, min(80, term_width(stream)) - indent)
    return '\n'.join(' ' * indent + row for line in _help_chars(text, stream).split('\n')
                     for row in wrap_copy(line, width))


def help_copy(text: str, *styles: str, stream, indent: int = 0) -> str:
    """Help text in ``styles``, whose backticked commands read as commands."""
    return '\n'.join(marked(row, styles, stream) for row in help_text(text, stream=stream, indent=indent).split('\n'))


def _clause_text(text: str, *, stream) -> str:
    """A note of '; '-separated clauses, broken between clauses where they fit,
    so an exit code never ends one line with its meaning on the next."""
    width = max(1, min(80, term_width(stream)))
    parts = _help_chars(text, stream).split('; ')
    lines: list[str] = []
    for clause in [part + ';' for part in parts[:-1]] + parts[-1:]:
        if lines and visible_len(lines[-1]) + 1 + visible_len(clause) <= width:
            lines[-1] += ' ' + clause
        else:
            lines.append(clause)
    return '\n'.join(row for line in lines for row in wrap_text(line, width))


def help_rows(rows, *, stream) -> str:
    """Aligned labels at ordinary widths; stacked labels on narrow screens."""
    rows = [(_help_chars(label, stream), _help_chars(detail, stream)) for label, detail in rows]
    if not rows:
        return ''
    column = max(visible_len(label) for label, _ in rows) + 4
    width = min(80, term_width(stream))
    stacked = width - column < 24
    lines = []
    for label, detail in rows:
        if stacked:
            lines.append(help_text(label, stream=stream, indent=2))
            if detail:
                lines.append(help_copy(detail, 'dim', stream=stream, indent=4))
        else:
            chunks = [row for line in detail.split('\n') for row in wrap_copy(line, width - column)]
            lines.append('  ' + label + ' ' * (column - 2 - visible_len(label))
                         + marked(chunks[0], ('dim',), stream))
            lines.extend(' ' * column + marked(row, ('dim',), stream) for row in chunks[1:])
    return '\n'.join(lines)


def render_usage_error(prog: str, message: str, *, suggestion: str | None = None, stream=None) -> None:
    """One failure and one pointer, shared by all parser error paths."""
    s = stream or sys.stderr
    if message.startswith('the following arguments are required: '):
        message = 'required: ' + message.partition(': ')[2]
    elif message.startswith('unrecognized arguments: '):
        message = 'unrecognized argument: ' + message.partition(': ')[2]
    pointer = (f'did you mean `{suggestion}`?  ' if suggestion else '') + for_details(f'{prog} --help')
    emit_text(s, help_text(f"{glyph('✗', s)} {message}", stream=s, indent=2) + '\n'
               + help_copy(pointer, 'dim', stream=s, indent=4) + '\n')


def _operand(action) -> str:
    label = action.metavar or action.dest.upper()
    if isinstance(label, tuple):
        return ' '.join(label)
    if action.nargs == '?':
        return f'[{label}]'
    if action.nargs == '*':
        return f'[{label} ...]'
    if action.nargs == '+':
        return f'{label} [{label} ...]'
    if isinstance(action.nargs, int):
        return ' '.join([label] * action.nargs)
    return str(label)


def advanced(action: argparse.Action) -> argparse.Action:
    """Mark an option for troubleshooting: help shows it only with ``--help --all``."""
    action.dc_advanced = True
    return action


def is_advanced(action: argparse.Action) -> bool:
    return getattr(action, 'dc_advanced', False)


def all_requested(argv) -> bool:
    """Whether ``argv`` holds ``--all`` before any literal ``--``, after which words
    are arguments. Help that prints then also shows advanced commands and options,
    whichever spelling of help argparse accepted, such as ``-h`` or ``--he``."""
    words = list(argv)
    if '--' in words:
        words = words[:words.index('--')]
    return '--all' in words


def option_label(action: argparse.Action) -> str:
    """How help names an argument or option: ``-w, --workspace WORKSPACE``."""
    label = ', '.join(action.option_strings) if action.option_strings else _operand(action)
    if action.option_strings and action.nargs != 0:
        label += ' ' + _operand(action)
    return label


def _option_rows(actions) -> list[tuple[str, str]]:
    rows = []
    for action in actions:
        label = option_label(action)
        detail = str(action.help or '').rstrip('.')
        if '%(default)' in detail:
            detail = detail.replace('%(default)s', str(action.default))
        if action.choices is not None:
            detail += '\nChoices: ' + ', '.join(map(str, action.choices))
        rows.append((label, detail))
    return rows


def render_verb_help(parser: argparse.ArgumentParser, *, stream=None, show_all: bool = False) -> None:
    """Summary, compact usage, arguments and options, notes, examples and exit codes.

    ``show_all`` adds the advanced options under their own heading.
    """
    s = stream or sys.stdout
    actions = [a for a in parser._actions if a.help is not argparse.SUPPRESS]  # noqa: SLF001
    extra = [a for a in actions if is_advanced(a)] if show_all else []
    actions = [a for a in actions if not is_advanced(a)]
    positionals = [a for a in actions if not a.option_strings]
    options = [a for a in actions if a.option_strings]
    usage = [parser.prog, *(_operand(a) for a in positionals)]
    usage.extend(f'{a.option_strings[-1]} {_operand(a)}' for a in options if a.required)
    if any(not a.required for a in options + extra):
        usage.append('[options]')
    lines = [style(help_text(parser.prog, stream=s), 'bold', stream=s)]
    if parser.description:
        lines += [help_copy(parser.description, stream=s)]
    lines += ['', heading('Usage', stream=s), help_text(' '.join(usage), stream=s, indent=2)]
    for title, group in [('Arguments', positionals), ('Options', options), ('Advanced', extra)]:
        if group:
            lines += ['', heading(title, stream=s), help_rows(_option_rows(group), stream=s)]
    notes = getattr(parser, 'notes', ())
    if notes:
        lines += ['', heading('Notes', stream=s)]
        lines.extend(help_copy(note, stream=s, indent=2) for note in notes)
    examples = getattr(parser, 'examples', ())
    if examples:
        lines += ['', heading('Examples', stream=s)]
        lines.extend(help_text(example, stream=s, indent=2) for example in examples)
    if parser.epilog:
        lines += ['', _clause_text(parser.epilog, stream=s)]
    if related := getattr(parser, 'see_also', None):
        lines += ['', help_copy(related, stream=s)]
    emit_text(s, '\n'.join(lines) + '\n')


class DesignedVerbParser(argparse.ArgumentParser):
    """Argparse owns parsing; Daecore owns help and errors."""

    def __init__(self, *args, **kwargs):
        self.examples = kwargs.pop('examples', ())
        self.notes = kwargs.pop('notes', ())
        self.see_also = kwargs.pop('see_also', None)
        super().__init__(*args, **kwargs)
        self.color = False
        self.help_all = False
        for action in self._actions:
            if action.dest == 'help':
                action.help = 'Show help'

    def parse_known_args(self, args=None, namespace=None):
        # Help prints as soon as argparse meets a help option, before a later
        # --all is parsed, so --all is read from the words this parser receives.
        self.help_all = all_requested(sys.argv[1:] if args is None else args)
        return super().parse_known_args(args, namespace)

    def error(self, message):
        render_usage_error(self.prog, message)
        self.exit(exit_codes.USAGE)

    def print_help(self, file=None):
        render_verb_help(self, stream=file or sys.stdout, show_all=self.help_all)
