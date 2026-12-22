"""Interface copy as styled text: commands, reasons, elapsed time and ``fix:`` lines."""
from __future__ import annotations

import re

from daecore.term.capabilities import _resolve, glyph, style, use_color
from daecore.term.safety import safe_text
from daecore.term.wrapping import BACKTICKED, visible_len, wrap_copy


def command(text: str, *, stream=None) -> str:
    """A command, as a person types it: bold on a colour terminal, plain otherwise."""
    return style(safe_text(text), 'bold', stream=_resolve(stream))


def for_details(command_text: str) -> str:
    """The one pointer to more detail, as interface copy: ``daecore status -v for details``.

    The command is backticked, so copy renderers show it bold and never break it.
    """
    return f'`{command_text}` for details'


def marked(text: str, codes: tuple[str, ...], stream) -> str:
    """Interface copy in ``codes``, with each backticked command shown bold on
    a colour terminal, without its backticks. Without colour the backticks
    stay: they are the command's only mark in plain text."""
    if '`' not in text or not use_color(stream):
        return style(text, *codes, stream=stream) if codes else text
    parts = BACKTICKED.split(text)
    return ''.join(
        command(part, stream=stream) if index % 2
        else (style(part, *codes, stream=stream) if codes else part)
        for index, part in enumerate(parts) if part
    )


# Lower-case names that keep their small first letter at the start of a sentence.
_SMALL_NAMES = frozenset({'daecore', 'git', 'iOS', 'macOS', 'pipx', 'uv'})


def as_sentence(text: str) -> str:
    """A verdict's note on its own line reads as a sentence: it starts with a
    capital letter. Only outcome notes take this rule; a row's detail can be
    data, such as a memory's text, and is always shown as written."""
    first = text.split(' ', 1)[0].rstrip('.,;:!?')
    if first.isalpha() and first[0].islower() and first not in _SMALL_NAMES:
        return text[0].upper() + text[1:]
    return text


def with_reason(text: str, reason: str | None, stream) -> str:
    """``text`` continued on its row by ``reason``, dim after a dash and shown as written."""
    if not reason:
        return text
    dash = style(f'{glyph("—", stream)} ', 'dim', stream=stream)
    return f'{text} {dash}{marked(reason, ("dim",), stream)}'


def with_elapsed(text: str, elapsed: str, stream) -> str:
    """Put dim timing beside the operation, before its optional detail."""
    if not elapsed:
        return text
    if not text:
        return style(elapsed, 'dim', stream=stream)
    return text + style(f' {glyph("·", stream)} {elapsed}', 'dim', stream=stream)


def _lone_command(action: str) -> bool:
    """Whether an action is exactly one ``daecore`` command, with no sentence around it."""
    return action.startswith('daecore ') and not re.search(r'[,;`]|\. |\.$', action)


def fix_text(action: str, stream) -> str:
    """An action's text: a lone ``daecore`` command reads as a command, and
    backticked commands inside a sentence do too."""
    action = safe_text(action)
    return command(action, stream=stream) if _lone_command(action) else marked(action, (), stream)


def fix_lines(action: str, *, indent: str, width: int = 0, stream=None) -> list[str]:
    """``fix: <action>`` under a problem, the way every problem closes.

    With ``width`` the action wraps, never inside a backticked command, and
    continues under its own first word; without it, it stays one line."""
    s = _resolve(stream)
    action = safe_text(action)
    lone = _lone_command(action)
    room = width - visible_len(indent) - 5 if width else 0
    rows = wrap_copy(action, room) if room >= 8 else [action]

    def styled(row: str) -> str:
        return command(row, stream=s) if lone else marked(row, (), s)

    return [indent + style('fix:', 'italic', stream=s) + ' ' + styled(rows[0]),
            *(indent + ' ' * 5 + styled(row) for row in rows[1:])]
