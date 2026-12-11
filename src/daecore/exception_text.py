"""Exception text for people, for logs, and for machine records.

People read an exception's own message, never its class name; copy that must
stay content-free names a plain cause instead. Daemon logs keep the class name
beside the message, and records that key on the type (an ``error_type`` field,
an evidence code) keep the name alone. Modules that do not render to the
terminal import this module; :mod:`daecore.term` re-exports its functions for
those that do.
"""
from __future__ import annotations

# How a file a person reviewed no longer matches it, in the words every command uses after its review: the
# reason a plan is refused once it changed under the question that approved it.
SINCE_REVIEW = {
    'existence': 'created or deleted since the review',
    'content': 'edited since the review',
    # A file other programs also write: what changed is Daecore's own entry, or the file never held still.
    'entry': "edited in Daecore's entry since the review",
    'busy': 'changed by another program each time Daecore wrote it',
}


def reason(exc: BaseException) -> str:
    """The plain reason for an expected failure, for terminal copy and the
    records it later shows: the exception's own message, never its class name."""
    text = ' '.join(str(exc).split())
    return text or 'no further detail was reported'


def diagnostic_text(exc: BaseException) -> str:
    """Class name and message, for daemon logs and machine diagnostics only;
    people read :func:`reason`."""
    return f'{type(exc).__name__}: {exc}'


def type_name(exc: BaseException) -> str:
    """The exception's class name, for a field or code that keys on the type;
    never for text people read."""
    return type(exc).__name__


def error_kind(exc: BaseException) -> str:
    """A plain, content-free cause for copy that must not carry the error's
    own message, such as a content-free record or a transfer refusal sent to
    the other device."""
    import socket
    import sqlite3
    import ssl
    import subprocess

    kinds = (
        (KeyboardInterrupt, 'interrupted'),
        (sqlite3.Error, 'database error'),
        ((TimeoutError, subprocess.TimeoutExpired), 'timed out'),
        (ConnectionRefusedError, 'connection refused'),
        (ConnectionError, 'connection lost'),
        (ssl.SSLError, 'TLS failure'),
        (socket.gaierror, 'address not resolved'),
        (PermissionError, 'permission denied'),
        (FileNotFoundError, 'file not found'),
        (OSError, 'system error'),
        (UnicodeError, 'text encoding error'),
    )
    kind = next((text for kind, text in kinds if isinstance(exc, kind)), None)
    if kind is not None:
        return kind
    # Matched by module, so naming a cause never imports a native library.
    # The encrypted store's driver errors do not derive from sqlite3.Error.
    module = type(exc).__module__
    if module.startswith('daecore_core.sqlcipher'):
        return 'database error'
    if module.startswith('onnxruntime'):
        return 'model runtime error'
    return 'unexpected error'


__all__ = ['diagnostic_text', 'error_kind', 'reason', 'type_name']
