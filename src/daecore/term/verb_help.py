"""Designed help and usage errors shared by root and delegated parsers."""
from __future__ import annotations

import argparse
import sys

from daecore import exit_codes
from daecore.term.capabilities import glyph, style, term_width
from daecore.term.rendering import _emit_text, _visible_len, _wrap_text
from daecore.term.safety import safe_text


def heading(text: str, *, stream) -> str:
    return style(text, 'dim', stream=stream)


def _help_chars(text: str, stream) -> str:
    # Only interface-authored punctuation; quoted result bodies use their own path.
    return safe_text(text).translate(str.maketrans({ch: glyph(ch, stream) for ch in set(text) if ord(ch) > 127}))


def help_text(text: str, *, stream, indent: int = 0) -> str:
    """Complete help text, with the same terminal-cell geometry as results."""
    width = max(1, min(80, term_width(stream)) - indent)
    return '\n'.join(' ' * indent + row for line in _help_chars(text, stream).split('\n')
                     for row in _wrap_text(line, width))


def _clause_text(text: str, *, stream) -> str:
    """A note of '; '-separated clauses, broken between clauses where they fit,
    so an exit code never ends one line with its meaning on the next."""
    width = max(1, min(80, term_width(stream)))
    parts = _help_chars(text, stream).split('; ')
    lines: list[str] = []
    for clause in [part + ';' for part in parts[:-1]] + parts[-1:]:
        if lines and _visible_len(lines[-1]) + 1 + _visible_len(clause) <= width:
            lines[-1] += ' ' + clause
        else:
            lines.append(clause)
    return '\n'.join(row for line in lines for row in _wrap_text(line, width))


def help_rows(rows, *, stream, accented_labels=()) -> str:
    """Aligned labels at ordinary widths; stacked labels on narrow screens."""
    rows = [(_help_chars(label, stream), _help_chars(detail, stream)) for label, detail in rows]
    if not rows:
        return ''
    column = max(_visible_len(label) for label, _ in rows) + 4
    width = min(80, term_width(stream))
    stacked = width - column < 24
    lines = []
    for label, detail in rows:
        if stacked:
            rendered_label = help_text(label, stream=stream, indent=2)
            lines.append(style(rendered_label, 'cyan', stream=stream) if label in accented_labels else rendered_label)
            if detail:
                lines.append(style(help_text(detail, stream=stream, indent=4), 'dim', stream=stream))
        else:
            chunks = [row for line in detail.split('\n') for row in _wrap_text(line, width - column)]
            rendered_label = style(label, 'cyan', stream=stream) if label in accented_labels else label
            lines.append('  ' + rendered_label + ' ' * (column - 2 - _visible_len(label))
                         + style(chunks[0], 'dim', stream=stream))
            lines.extend(' ' * column + style(row, 'dim', stream=stream) for row in chunks[1:])
    return '\n'.join(lines)


def render_usage_error(prog: str, message: str, *, suggestion: str | None = None, stream=None) -> None:
    """One failure and one pointer, shared by all parser error paths."""
    s = stream or sys.stderr
    if message.startswith('the following arguments are required: '):
        message = 'required: ' + message.partition(': ')[2]
    elif message.startswith('unrecognized arguments: '):
        message = 'unrecognized argument: ' + message.partition(': ')[2]
    pointer = (f"did you mean '{suggestion}'?  " if suggestion else '') + f"see '{prog} --help'"
    _emit_text(s, help_text(f"{glyph('✗', s)} {message}", stream=s, indent=2) + '\n'
               + style(help_text(pointer, stream=s, indent=4), 'dim', stream=s) + '\n')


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


def render_verb_help(parser: argparse.ArgumentParser, *, stream=None) -> None:
    """Summary, compact usage, arguments/options, examples and meaningful exits."""
    s = stream or sys.stdout
    actions = [a for a in parser._actions if a.help is not argparse.SUPPRESS]  # noqa: SLF001
    positionals = [a for a in actions if not a.option_strings]
    options = [a for a in actions if a.option_strings]
    usage = [parser.prog, *(_operand(a) for a in positionals)]
    usage.extend(f'{a.option_strings[-1]} {_operand(a)}' for a in options if a.required)
    if any(not a.required for a in options):
        usage.append('[options]')
    lines = [style(help_text(parser.prog, stream=s), 'bold', stream=s)]
    if parser.description:
        lines += [help_text(parser.description, stream=s)]
    lines += ['', heading('Usage', stream=s), help_text(' '.join(usage), stream=s, indent=2)]
    for title, group in [('Arguments', positionals), ('Options', options)]:
        if not group:
            continue
        rows = []
        for action in group:
            label = ', '.join(action.option_strings) if action.option_strings else _operand(action)
            if action.option_strings and action.nargs != 0:
                label += ' ' + _operand(action)
            detail = str(action.help or '').rstrip('.')
            if '%(default)' in detail:
                detail = detail.replace('%(default)s', str(action.default))
            if action.choices is not None:
                detail += '\nChoices: ' + ', '.join(map(str, action.choices))
            rows.append((label, detail))
        lines += ['', heading(title, stream=s), help_rows(rows, stream=s)]
    examples = getattr(parser, 'examples', ())
    if examples:
        lines += ['', heading('Examples', stream=s)]
        lines.extend(help_text(example, stream=s, indent=2) for example in examples)
    if parser.epilog:
        lines += ['', _clause_text(parser.epilog, stream=s)]
    _emit_text(s, '\n'.join(lines) + '\n')


class DesignedVerbParser(argparse.ArgumentParser):
    """Argparse owns parsing; Daecore owns help and errors."""

    def __init__(self, *args, **kwargs):
        self.examples = kwargs.pop('examples', ())
        super().__init__(*args, **kwargs)
        self.color = False
        for action in self._actions:
            if action.dest == 'help':
                action.help = 'Show help'

    def error(self, message):
        render_usage_error(self.prog, message)
        self.exit(exit_codes.USAGE)

    def print_help(self, file=None):
        render_verb_help(self, stream=file or sys.stdout)
