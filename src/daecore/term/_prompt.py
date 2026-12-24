"""Interactive prompt suite — one vocabulary for every question a verb asks.

Prompts render on **stderr** (stdout may be piped data) and share the
``confirm`` contract: a non-interactive stdin without an injected
``input_fn`` raises ``RuntimeError`` instead of hanging on a dead pipe,
unless a safe default lets the flow proceed unattended. ``input_fn`` is the
test seam; when set, the TTY check is skipped. Ctrl-C propagates to the
dispatch boundary, which owns the ``aborted`` rendering and exit 130.
"""
from __future__ import annotations

import sys

from .capabilities import glyph, style
from .live_region import suspend_live_output
from .safety import safe_text


def _out(stream):
    return stream if stream is not None else sys.stderr


def _require_interactive(what: str, input_fn):
    if input_fn is None:
        try:
            is_tty = bool(sys.stdin.isatty())
        except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
            is_tty = False
        if not is_tty:
            raise RuntimeError(f'no terminal to ask for {what}')
        input_fn = input
    reader = input_fn
    def read():
        try:
            return reader()
        except EOFError as exc:
            raise RuntimeError(f'input closed before {what} was given') from exc
    return read


def typed_confirm(prompt: str, expected: str, *, stream=None, input_fn=None) -> bool:
    """Destructive-action gate: the operator must type ``expected`` verbatim.

    A y/N reflex is too cheap for irreversible actions (purging a store);
    typing the phrase forces a deliberate act. Case-sensitive, one attempt —
    anything else returns False and the caller aborts.
    """
    out = _out(stream)
    input_fn = _require_interactive('typed confirmation', input_fn)
    with suspend_live_output(stream=out):
        out.write(f'{safe_text(prompt)}\n')
        out.write(
            '  '
            + style(
                f"type '{safe_text(expected)}' to proceed, anything else aborts",
                'dim',
                stream=out,
            )
            + '\n'
        )
        out.write('> ')
        out.flush()
        return (input_fn() or '').strip() == expected


def ask(prompt: str, *, default: str | None = None, stream=None, input_fn=None) -> str:
    """Free-text question. Empty input returns ``default`` when one exists.

    Non-interactive with a default returns the default silently (unattended
    flows proceed); without one it raises rather than hang.
    """
    out = _out(stream)
    if input_fn is None and default is not None:
        try:
            if not sys.stdin.isatty():
                return default
        except (AttributeError, OSError, ValueError):  # no stdin, or a closed one
            return default
    input_fn = _require_interactive('input', input_fn)
    suffix = '  ' + style(f'[{safe_text(default)}]', 'dim', stream=out) if default is not None else ''
    with suspend_live_output(stream=out):
        out.write(f'{safe_text(prompt)}{suffix} ')
        out.flush()
        raw = (input_fn() or '').strip()
    if not raw and default is not None:
        return default
    return raw


def choose(
    prompt: str,
    options,
    *,
    default: str | None = None,
    stream=None,
    input_fn=None,
) -> str:
    """Single-select. Returns the chosen option's value.

    ``options`` is a sequence of values or ``(value, description)`` pairs.
    Options whose values are all single letters are listed by letter, with the
    default in capitals as in ``[y/N]``; others are numbered. Selection is by
    number or by typing the value itself; empty input takes ``default``. Invalid input renders one ``✗`` line and re-prompts, so a
    typo never aborts a multi-step flow. Non-interactive with a default
    returns the default; without one it raises.
    """
    norm: list[tuple[str, str]] = []
    for opt in options:
        if isinstance(opt, tuple | list):
            norm.append((str(opt[0]), str(opt[1]) if len(opt) > 1 else ''))
        else:
            norm.append((str(opt), ''))
    if not norm:
        raise ValueError('choose() requires at least one option')
    values = [v for v, _ in norm]
    if default is not None and default not in values:
        raise ValueError(f'default {default!r} is not one of the options')

    out = _out(stream)
    if input_fn is None and default is not None:
        try:
            if not sys.stdin.isatty():
                return default
        except (AttributeError, OSError, ValueError):  # no stdin, or a closed one
            return default
    input_fn = _require_interactive('a selection', input_fn)

    with suspend_live_output(stream=out):
        out.write(f'{safe_text(prompt)}\n')
        lettered = len(norm) > 1 and all(len(value) == 1 and value.isalpha() and desc for value, desc in norm)
        for i, (value, desc) in enumerate(norm, start=1):
            if lettered:
                out.write(f'  {style(value, "bold", stream=out)}  {safe_text(desc)}\n')
                continue
            marker = (
                ' ' + style('(default)', 'dim', stream=out)
                if value == default
                else ''
            )
            line = f'  {style(str(i), "bold", stream=out)}. {safe_text(value)}{marker}'
            if desc:
                line += '  ' + style(safe_text(desc), 'dim', stream=out)
            out.write(line + '\n')
        hint = (f"Choose [{'/'.join(value.upper() if value == default else value for value in values)}]" if lettered
                else f'select [1-{len(norm)}]' if len(norm) > 1 else 'select [1]')
        while True:
            out.write(style(f'{hint}: ', 'dim', stream=out))
            out.flush()
            raw = (input_fn() or '').strip()
            if not raw and default is not None:
                return default
            if raw in values:
                return raw
            try:
                idx = int(raw)
                if 1 <= idx <= len(norm):
                    return values[idx - 1]
            except ValueError:
                pass
            mark = style(glyph('✗', out), 'red', stream=out)
            out.write(f'  {mark} not a valid choice\n')


__all__ = ['typed_confirm', 'ask', 'choose']
