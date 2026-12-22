"""Error-class rendering primitives — designed states, not accidents.

Every CLI failure class has one shape: a status line naming what happened
plus a dim next-action hint, so the error itself teaches the fix. All
primitives default to **stderr**: stdout may be piped data, and a diagnostic
frame interleaved into it would corrupt the machine surface.
"""
from __future__ import annotations

import sys

from daecore.exception_text import diagnostic_text, error_kind, reason
from daecore.term.output import emit_text
from daecore.term.rendering import fix_hint, step

from .capabilities import glyph, style
from .safety import safe_text


def _err_stream(stream):
    return stream if stream is not None else sys.stderr


def precondition(missing: str, prereq_verb: str, *, stream=None) -> None:
    """A dependency verb has not run yet: ``✗ <missing>`` + a ``fix:`` line.

    The hint names the exact command, so dependency ordering is taught by
    the error itself rather than by documentation.
    """
    s = _err_stream(stream)
    step('fail', missing, stream=s)
    fix_hint(f'daecore {prereq_verb}', stream=s)


def degraded(notice: str, fix_cmd: str = 'daecore refresh --all', *, stream=None) -> None:
    """Reconcilable drift: ``▲ <notice>`` + the one command that fixes it."""
    s = _err_stream(stream)
    step('warn', notice, stream=s)
    fix_hint(fix_cmd, stream=s)


def crash_frame(exc: BaseException, *, log_pointer: str | None = None, stream=None) -> None:
    """One compact frame for an unexpected exception — never a raw traceback.

    Shows the exception type + message, where to find the full record, and
    how to see the traceback. The dispatch boundary prints the traceback
    itself only under ``--debug``.
    """
    s = _err_stream(stream)
    mark = style(glyph('✗', s), 'red', 'bold', stream=s)
    dash = glyph('—', s)
    kind = safe_text(type(exc).__name__)
    msg = safe_text(exc) or '(no message)'
    text = (f'\n  {mark} {style("unexpected error", "red", "bold", stream=s)} '
            f'{dash} {kind}: {msg}\n')
    if log_pointer:
        text += '    ' + style(f'log: {safe_text(log_pointer)}', 'dim', stream=s) + '\n'
    text += '    ' + style('re-run with --debug for the full traceback',
                           'dim', stream=s) + '\n'
    emit_text(s, text)


__all__ = ['precondition', 'degraded', 'crash_frame', 'reason', 'diagnostic_text', 'error_kind']
