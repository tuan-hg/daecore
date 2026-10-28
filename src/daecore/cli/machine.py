"""The machine-readable contract surface — the anti-chrome path (canon § 8).

Where :mod:`daecore.term` renders styled output for humans, this module emits
the parseable JSON a script, the MCP launcher, or CI keys on. The two are
deliberately separate: a contracted ``--json`` run emits ONE JSON object to
stdout and nothing else there; all human chrome goes to stderr.

Shared envelope. Most contracted surfaces wrap their payload so a consumer can
branch on outcome without parsing prose:

    success:  {"schema_version": N, "ok": true,  <payload fields...>}
    failure:  {"schema_version": N, "ok": false, "error": "<message>"[, ...]}

``schema_version`` is PER-SURFACE — each emitter owns its own integer starting
at 1 and bumps only its own on a breaking change, so a consumer of surface X
is never churned by an unrelated change to surface Y. Evolution is
additive-only: new fields may appear, existing fields keep their name, type,
and nullability. The failure shape extends the ``{"ok": false, "error": ...}``
form already used across the CLI, now with
a version stamp and a home in one place.

The manifest separates shared-envelope contracts (:data:`CONTRACTED`), stable
command-owned schemas (:data:`DIRECT_CONTRACTED`), and best-effort output
(:data:`UNSTABLE`). The negative contract test requires every JSON-capable leaf
to belong to exactly one class.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

_result_started: ContextVar[bool] = ContextVar('cli_result_started', default=False)


def result_started() -> None:
    """Do not append a second document if cleanup or the result stream fails."""
    _result_started.set(True)


def emit_document(payload: dict[str, Any], *, ndjson: bool = False) -> None:
    """Emit one complete command-owned document, or one flushed watch line."""
    rendered = json.dumps(payload, indent=None if ndjson else 2, sort_keys=True)
    result_started()
    print(rendered, flush=ndjson)


def emit_success(payload: dict[str, Any], *, schema_version: int) -> None:
    """Print a contracted success envelope to stdout (the parseable stream).

    ``payload`` is merged at the top level; the reserved envelope keys
    (``schema_version``/``ok``) are written last so a surface can never shadow
    them.
    """
    envelope = {**payload, 'schema_version': schema_version, 'ok': True}
    emit_document(envelope)


def emit_error(
    message: str, *, schema_version: int, **fields: Any,
) -> None:
    """Print a contracted failure envelope to stdout.

    Failure JSON goes to stdout too, NOT stderr: a consumer that redirected
    stdout to capture the result must still receive a parseable object on a
    failing run rather than a truncated stream plus prose on stderr. Extra
    typed fields (e.g. a ``code`` or offending value) ride as ``**fields``.
    """
    envelope = {**fields, 'schema_version': schema_version, 'ok': False, 'error': str(message)}
    emit_document(envelope)


def chrome(message: str) -> None:
    """Write a human aside to stderr so it never pollutes the JSON on stdout."""
    print(message, file=sys.stderr)


def guard_json_call[T](
    operation: Callable[[], T], *, enabled: bool, schema_version: int,
) -> tuple[bool, T | None]:
    """Run one machine-report builder and preserve a parseable failure path.

    Human invocations retain the ordinary exception boundary. When machine
    output is enabled, an unexpected builder failure becomes exactly one
    versioned error envelope and a ``(False, None)`` result for the caller to
    map to its command exit code.
    """
    try:
        return True, operation()
    except Exception as exc:
        if not enabled:
            raise
        emit_error(str(exc), schema_version=schema_version)
        return False, None


# --- Coverage manifest -------------------------------------------------------
#
# Canonical leaf paths (the command words a user types, space-joined). The
# negative contract test walks ``build_parser()`` and asserts every JSON-
# emitting leaf appears in exactly one set. Shared-envelope surfaces use
# ``schema_version`` + ``ok``; direct surfaces own a complete versioned schema;
# unstable ones say so in help (canon § 8 escape hatch).

CONTRACTED: frozenset[str] = frozenset({
    'add',
    'remember',
    'forget',
    'memory health',
    'memory reclassify',
    'memory correct',
    'memory revert',
    'status',
    'sources',
    'sync',
    'remove',
})
"""Stable surfaces using the shared ``schema_version`` + ``ok`` envelope."""

DIRECT_CONTRACTED: frozenset[str] = frozenset({
    'doctor',
    'search',
    # Storage custody owns complete typed plan/result schemas. They carry
    # ``schema_version`` and ``ok`` inside their own object rather than through
    # the shared envelope, because a custody result is a full record of what
    # was captured, replaced, moved, or refused.
    'memory backup',
    'memory restore',
    'relocate',
    # Continuity transfer renders the engine's typed outcome on both
    # terminals; it is one record of what was requested, sent, refused, or
    # published and verified.
    'memory send',
    'memory receive',
})
"""Stable command-owned schemas that deliberately do not use the shared
envelope helpers."""

UNSTABLE: frozenset[str] = frozenset()
"""Surfaces that emit JSON best-effort and declare themselves unstable in help.

Empty: every JSON-capable leaf now belongs to a stable contract. Membership
here would be a deliberate "not yet contracted", not an oversight — the
negative test still requires each surface to be listed somewhere."""


__all__ = [
    'CONTRACTED',
    'DIRECT_CONTRACTED',
    'UNSTABLE',
    'chrome',
    'emit_error',
    'emit_success',
    'guard_json_call',
]
