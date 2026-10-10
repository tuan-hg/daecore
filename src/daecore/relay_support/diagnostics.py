"""Failure notes on stderr that cannot fail the code reporting them.

Long-lived processes (the daemon, its background workers and the stdio relay) report a failure on stderr while
they handle it. A closed or broken stderr, or none at all in a windowless process, loses only the note: that
failure never reaches the handler, and the note never falls through to stdout, which carries the relay's protocol.
Any other stream failure still raises, because it marks a bug rather than a lost stream. Like every relay source
module it imports only the standard library; ``scripts/relay_bundle.py`` inlines this module into the published
relay first.
"""
from __future__ import annotations

import contextlib
import contextvars
import sys

_NOTES_SUPPRESSED = contextvars.ContextVar('daecore_notes_suppressed', default=False)


@contextlib.contextmanager
def suppress_notes():
    """Keep read-only work from appending diagnostics to redirected stderr."""
    token = _NOTES_SUPPRESSED.set(True)
    try:
        yield
    finally:
        _NOTES_SUPPRESSED.reset(token)


def stderr_note(message: str) -> None:
    """Write one line to stderr; a missing, closed or broken stream loses only this note."""
    stream = sys.stderr
    if stream is None or _NOTES_SUPPRESSED.get():
        return
    with contextlib.suppress(OSError, ValueError):
        print(message, file=stream)
