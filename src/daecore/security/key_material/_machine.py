"""The development-only machine-derived master.

This is not a provider. It persists nothing, is never selected for a home, and
is never reached as a production fallback. It exists so a developer can run
isolated tests on a host with no usable credential store. An explicit test
launch and ``DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1`` are both required;
the key is recoverable from the host alone.

Because it is recomputed rather than stored, material from this source never
counts as previously persisted key material: it can never satisfy a home whose
provider record names a real provider, and it never writes a provider record.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import platform
import socket

from daecore import envconf

DESCRIPTION = 'machine-derived development key (recoverable from this host)'

KEY_BYTES = 32

_PEPPER: bytes = hashlib.sha256(b'daecore-keystore-v1').digest()
"""Domain-separation constant. The raw label is hashed to 32 bytes so it fills
a full HMAC-SHA256 block."""

OVERRIDE_ENV = 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'

WARNING = (
    'using the machine-derived development key: it is recoverable from this '
    'host alone. Run on a host with a working OS credential store for real '
    'at-rest protection.'
)


def override_enabled() -> bool:
    """True only for an admitted test that explicitly enables the weak key."""
    from daecore.testing.launch import admitted

    return admitted() and envconf.get(OVERRIDE_ENV)


def _host_id() -> str:
    """A stable hostname+username identifier for this machine.

    ``socket.gethostname()`` is preferred over ``platform.node()`` because the
    latter can return an empty string on some Windows configurations.
    """
    try:
        host = socket.gethostname() or platform.node() or 'unknown-host'
    except OSError:
        host = 'unknown-host'
    user = os.environ.get('USERNAME') or os.environ.get('USER') or 'unknown-user'
    return f'{host}|{user}'


def derive() -> bytes:
    """Recompute the deterministic development key for this host.

    Determinism is mandatory: the same host must derive the same key across
    restarts, or a store written under it becomes unreadable on the next launch.
    """
    digest = hmac.new(_PEPPER, _host_id().encode('utf-8'), hashlib.sha256).digest()
    return digest[:KEY_BYTES]


__all__ = [
    'DESCRIPTION',
    'KEY_BYTES',
    'OVERRIDE_ENV',
    'WARNING',
    'derive',
    'override_enabled',
]
