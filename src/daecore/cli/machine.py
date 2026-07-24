"""The machine-readable contract surface — the anti-chrome path (canon § 8).

Where :mod:`daecore.term` renders styled output for humans, this module emits
the parseable JSON a script, the MCP launcher, or CI keys on. The two are
deliberately separate: a contracted ``--json`` run emits ONE JSON object to
stdout and nothing else there; all human chrome goes to stderr.

Envelope. Every contracted surface wraps its payload so a consumer can branch
on outcome without parsing prose:

    success:  {"schema_version": N, "ok": true,  <payload fields...>}
    failure:  {"schema_version": N, "ok": false, "error": "<message>"[, ...]}

``schema_version`` is PER-SURFACE — each emitter owns its own integer starting
at 1 and bumps only its own on a breaking change, so a consumer of surface X
is never churned by an unrelated change to surface Y. Evolution is
additive-only: new fields may appear, existing fields keep their name, type,
and nullability. The failure shape extends the ``{"ok": false, "error": ...}``
form already used ad hoc across the CLI (verify / inspect / archon), now with
a version stamp and a home in one place.

The manifest (:data:`CONTRACTED` / :data:`UNSTABLE`) is the coverage claim the
negative contract test checks the live parser against: every ``--json`` action
and every ``--format`` leaf offering a ``json`` choice must be listed as one or
the other, so a new machine surface cannot ship uncontracted by accident.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any, TypeVar

_T = TypeVar('_T')


def emit_success(payload: dict[str, Any], *, schema_version: int) -> None:
    """Print a contracted success envelope to stdout (the parseable stream).

    ``payload`` is merged at the top level; the reserved envelope keys
    (``schema_version``/``ok``) are written last so a surface can never shadow
    them.
    """
    envelope = {**payload, 'schema_version': schema_version, 'ok': True}
    print(json.dumps(envelope, indent=2, sort_keys=True))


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
    print(json.dumps(envelope, indent=2, sort_keys=True))


def chrome(message: str) -> None:
    """Write a human aside to stderr so it never pollutes the JSON on stdout."""
    print(message, file=sys.stderr)


def guard_json_call(
    operation: Callable[[], _T], *, enabled: bool, schema_version: int,
) -> tuple[bool, _T | None]:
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
# emitting leaf appears in exactly one of these sets — contracted surfaces
# carry the versioned envelope; unstable ones emit best-effort JSON and say so
# in their own help text (canon § 8 escape hatch). Keep in sync with the
# parser: a new ``--json``/``--format json`` leaf missing here fails the test.

CONTRACTED: frozenset[str] = frozenset({
    'status',
    'doctor',
    'reconcile',          # reconcile --check --json
    'update',             # update --check --json
    'runtime versions',
    'discover',
    'report info',
})
"""Surfaces under the versioned machine contract."""

UNSTABLE: frozenset[str] = frozenset({
    'store relocate',
    'report inspect', 'report explain',
    'runtime hosts',
    'verify events', 'verify chain', 'verify inclusion',
    'verify checkpoint', 'verify anchor',
    'archon log', 'archon breach', 'archon acknowledge',
    'archon feedback submit', 'archon feedback list',
    'maintenance status', 'maintenance recover',
    'remember', 'brief',
    'memory search', 'memory budget', 'memory graph',
    'memory map', 'memory clear-flag',
    'memory compact', 'memory sync-native', 'memory bootstrap-golden',
    'memory maintain',
    'store import list', 'store import detach',
})
"""Surfaces that emit JSON best-effort and declare themselves unstable in help.

Finalized against the live parser walk. Membership here is a deliberate
"not yet contracted", not an oversight — the negative test still requires
each surface to be listed."""

__all__ = [
    'CONTRACTED',
    'UNSTABLE',
    'chrome',
    'emit_error',
    'emit_success',
    'guard_json_call',
]
