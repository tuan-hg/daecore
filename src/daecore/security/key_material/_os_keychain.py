"""The operating system's credential store, reached through ``keyring``.

macOS Keychain, Windows Credential Manager, and the Linux Secret Service all
expose the same contract through the ``keyring`` library, so one adapter serves
every platform. The entry is scoped to the logged-on user: content stays locked
under a different user even on the same machine.

The account name is namespaced by this home's immutable identity, so two
Daecore homes on one machine never read or delete each other's key.
"""
from __future__ import annotations

import logging
import os
import secrets
import sys
from pathlib import Path

_LOG = logging.getLogger(__name__)

PROVIDER_ID = 'os-keychain'
DESCRIPTION = 'operating-system credential store (user-bound)'

KEY_BYTES = 32
SERVICE = 'daecore'
ACCOUNT = 'daecore.main'
"""The one account family Daecore writes. It always carries a home suffix."""

_PROBE_ACCOUNT = 'daecore.backend-probe'
"""A never-provisioned account used only to prove the backend RESPONDS.

Importability is not enough: a headless Linux host can import ``keyring``
while having no Secret Service, and the failure surfaces only at call time. A
working backend returns ``None`` for this account; a broken one raises.
"""


def account_for(home_id: str) -> str:
    """The credential account backing one home."""
    if not home_id:
        raise ValueError('home_id must be a non-empty string')
    return f'{ACCOUNT}.{home_id}'


def _keyring():
    """The ``keyring`` library. ``ImportError`` when it is not installed.

    An agent app that starts Daecore may leave the session bus's address out of its environment, as Hermes does
    for every MCP server. The Secret Service is reached only through that bus, so its standard place is tried.
    """
    if sys.platform == 'linux' and 'DBUS_SESSION_BUS_ADDRESS' not in os.environ:
        bus = Path(os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{os.getuid()}') / 'bus'
        try:
            found = bus.is_socket()
        except OSError:
            found = False  # Another user's folder.
        if found:
            os.environ['DBUS_SESSION_BUS_ADDRESS'] = f'unix:path={bus}'
    import keyring  # type: ignore

    return keyring


def available() -> bool:
    """True when ``keyring`` is importable and its backend actually responds."""
    try:
        keyring = _keyring()
    except ImportError:
        return False
    try:
        keyring.get_password(SERVICE, _PROBE_ACCOUNT)
    except Exception:  # noqa: BLE001 — importable but backend not functional
        return False
    return True


def _backend_failures() -> tuple[type[BaseException], ...]:
    """Every way a credential backend can fail without being a Daecore bug.

    ``keyring.errors.KeyringError`` (and so ``KeyringLocked``) derives directly
    from ``Exception``, NOT from ``OSError`` or ``RuntimeError``. A locked
    macOS Keychain or a Secret Service that prompts and fails would otherwise
    escape this adapter, pass straight through ``resolve_master``, and crash
    the daemon instead of putting it into its locked diagnostic posture.

    ``pywintypes.error`` is the same hazard on Windows: keyring's Credential
    Manager backend re-raises it bare for every ``CredRead``/``CredWrite``
    failure other than "not found", and it too derives directly from
    ``Exception``.
    """
    failures: list[type[BaseException]] = [OSError, RuntimeError, ValueError]
    try:
        from keyring.errors import KeyringError  # type: ignore
    except ImportError:
        pass
    else:
        failures.append(KeyringError)
    try:
        import pywintypes  # type: ignore
    except ImportError:
        pass
    else:
        failures.append(pywintypes.error)
    return tuple(failures)


def get(*, home_id: str | None = None, home=None) -> bytes | None:
    """Return this home's stored master, or None. Never creates anything.

    Only the namespaced account is consulted. There is no un-namespaced
    fallback: reading a bare account could hand this home key material that
    belongs to a different installation.
    """
    _ = home
    if not home_id:
        return None
    try:
        keyring = _keyring()
    except ImportError:
        _LOG.warning("os-keychain: 'keyring' is not installed")
        return None
    try:
        stored = keyring.get_password(SERVICE, account_for(home_id))
    except _backend_failures():
        _LOG.warning('os-keychain: the credential backend did not respond')
        return None
    if not stored:
        return None
    try:
        key = bytes.fromhex(stored)
    except ValueError:
        _LOG.warning('os-keychain: the stored entry is not valid key material')
        return None
    return key if len(key) == KEY_BYTES else None


def create(*, home_id: str | None = None, home=None) -> bytes | None:
    """Mint and store a fresh master, returning what is durably readable."""
    _ = home
    if not home_id:
        return None
    try:
        keyring = _keyring()
    except ImportError:
        _LOG.warning("os-keychain: 'keyring' is not installed")
        return None
    key = secrets.token_bytes(KEY_BYTES)
    try:
        keyring.set_password(SERVICE, account_for(home_id), key.hex())
    except _backend_failures():
        _LOG.warning('os-keychain: the credential backend refused the write')
        return None
    # Credential-store APIs do not expose compare-and-set. The interface
    # serializes bootstrap across processes; this read-back additionally makes
    # a backend that rewrites or delays a value return its durable truth rather
    # than the process-local candidate.
    return get(home_id=home_id, home=home)


def deletion_targets(*, home_id: str | None = None, home=None):
    """This home's credential account, when one is actually present."""
    _ = home
    if not home_id:
        return ()
    try:
        keyring = _keyring()
    except ImportError:
        return ()
    account = account_for(home_id)
    try:
        if keyring.get_password(SERVICE, account) is None:
            return ()
    except Exception:  # noqa: BLE001 — report the target and let delete report failure
        return (account,)
    return (account,)


def delete(target: str) -> str:
    """Remove one credential entry. ``removed``, ``absent``, or ``failed``.

    Existence is probed before deleting because ``keyring``'s delete error does
    not distinguish a missing entry from a backend refusal.
    """
    try:
        keyring = _keyring()
    except ImportError:
        return 'failed'
    try:
        existing = keyring.get_password(SERVICE, target)
    except Exception:  # noqa: BLE001 — backend/transport failure
        return 'failed'
    if existing is None:
        return 'absent'
    try:
        keyring.delete_password(SERVICE, target)
    except Exception:  # noqa: BLE001 — delete refused / transport failure
        return 'failed'
    return 'removed'


__all__ = [
    'ACCOUNT',
    'DESCRIPTION',
    'KEY_BYTES',
    'PROVIDER_ID',
    'SERVICE',
    'account_for',
    'available',
    'create',
    'delete',
    'deletion_targets',
    'get',
]
