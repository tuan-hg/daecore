"""Error-class rendering primitives — designed states, not accidents.

Every CLI failure class has one shape: a status line naming what happened
plus a dim next-action hint, so the error itself teaches the fix. All
primitives default to **stderr**: stdout may be piped data, and a diagnostic
frame interleaved into it would corrupt the machine surface.
"""
from __future__ import annotations

import sys

from . import glyph, step, style


def _err_stream(stream):
    return stream if stream is not None else sys.stderr


def precondition(missing: str, prereq_verb: str, *, stream=None) -> None:
    """A dependency verb has not run yet: ``✗ <missing>`` + the prerequisite.

    The hint names the exact command, so dependency ordering is taught by
    the error itself rather than by documentation.
    """
    s = _err_stream(stream)
    step('fail', missing, stream=s)
    s.write('    ' + style(f"run 'daecore {prereq_verb}' first", 'dim', stream=s) + '\n')
    s.flush()


def degraded(notice: str, fix_cmd: str = 'daecore reconcile', *, stream=None) -> None:
    """Reconcilable drift: ``▲ <notice>`` + the one command that fixes it."""
    s = _err_stream(stream)
    step('warn', notice, stream=s)
    s.write('    ' + style(f"run '{fix_cmd}'", 'dim', stream=s) + '\n')
    s.flush()


def aborted(state_note: str = '', *, stream=None) -> None:
    """Ctrl-C rendering: ``‒ aborted`` + what survived (the state guarantee)."""
    s = _err_stream(stream)
    mark = style(glyph('‒', s), 'dim', stream=s)
    line = f'\n  {mark} aborted'
    if state_note:
        line += '  ' + style(state_note, 'dim', stream=s)
    s.write(line + '\n')
    s.flush()


def crash_frame(exc: BaseException, *, log_pointer: str | None = None, stream=None) -> None:
    """One compact frame for an unexpected exception — never a raw traceback.

    Shows the exception type + message, where to find the full record, and
    how to see the traceback. The dispatch boundary prints the traceback
    itself only under ``--debug`` / ``DAECORE_DEBUG=1``.
    """
    s = _err_stream(stream)
    mark = style(glyph('✗', s), 'red', 'bold', stream=s)
    dash = glyph('—', s)
    kind = type(exc).__name__
    msg = str(exc) or '(no message)'
    s.write(f'\n  {mark} {style("unexpected error", "red", "bold", stream=s)} '
            f'{dash} {kind}: {msg}\n')
    if log_pointer:
        s.write('    ' + style(f'log: {log_pointer}', 'dim', stream=s) + '\n')
    s.write('    ' + style('re-run with --debug (or DAECORE_DEBUG=1) for the full traceback',
                           'dim', stream=s) + '\n')
    s.flush()


__all__ = ['precondition', 'degraded', 'aborted', 'crash_frame']
