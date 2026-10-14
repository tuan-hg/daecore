"""Error-class rendering primitives — designed states, not accidents.

Every CLI failure class has one shape: a status line naming what happened
plus a dim next-action hint, so the error itself teaches the fix. All
primitives default to **stderr**: stdout may be piped data, and a diagnostic
frame interleaved into it would corrupt the machine surface.
"""
from __future__ import annotations

import sys

from .capabilities import glyph, style
from .rendering import _emit_text, fix_hint, step
from .safety import safe_text


def _err_stream(stream):
    return stream if stream is not None else sys.stderr


def reason(exc: BaseException) -> str:
    """The plain reason for an expected failure, for terminal copy and the
    records it later shows: the exception's own message, never its class name."""
    text = ' '.join(str(exc).split())
    return text or 'no further detail was reported'


def diagnostic_text(exc: BaseException) -> str:
    """Class name and message, for daemon logs and machine diagnostics only;
    terminal copy uses :func:`reason`."""
    return f'{type(exc).__name__}: {exc}'


def error_kind(exc: BaseException) -> str:
    """A plain, content-free cause for copy that must not carry the error's
    own message, such as a transfer refusal sent to the other device."""
    import socket
    import sqlite3
    import ssl

    kinds = (
        (KeyboardInterrupt, 'interrupted'),
        (sqlite3.Error, 'database error'),
        (TimeoutError, 'timed out'),
        (ConnectionRefusedError, 'connection refused'),
        (ConnectionError, 'connection lost'),
        (ssl.SSLError, 'TLS failure'),
        (socket.gaierror, 'address not resolved'),
        (PermissionError, 'permission denied'),
        (FileNotFoundError, 'file not found'),
        (OSError, 'system error'),
    )
    return next((text for kind, text in kinds if isinstance(exc, kind)), 'unexpected error')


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


def aborted(state_note: str = '', *, stream=None) -> None:
    """Ctrl-C rendering: ``‒ aborted`` + what survived (the state guarantee)."""
    s = _err_stream(stream)
    mark = style(glyph('‒', s), 'dim', stream=s)
    line = f'\n  {mark} aborted'
    if state_note:
        line += '  ' + style(safe_text(state_note), 'dim', stream=s)
    _emit_text(s, line + '\n')


def crash_frame(exc: BaseException, *, log_pointer: str | None = None, stream=None) -> None:
    """One compact frame for an unexpected exception — never a raw traceback.

    Shows the exception type + message, where to find the full record, and
    how to see the traceback. The dispatch boundary prints the traceback
    itself only under ``--debug`` / ``DAECORE_DEBUG=1``.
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
    text += '    ' + style('re-run with --debug (or DAECORE_DEBUG=1) for the full traceback',
                           'dim', stream=s) + '\n'
    _emit_text(s, text)


__all__ = ['precondition', 'degraded', 'aborted', 'crash_frame', 'reason', 'diagnostic_text', 'error_kind']
