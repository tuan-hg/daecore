"""Shared optional-keyring helpers for platform keychain backends."""
from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

_LOG = logging.getLogger(__name__)

KEYCHAIN_SERVICE = "daecore"
KEYCHAIN_ACCOUNT_MAIN = "daecore.main"
KEYCHAIN_ACCOUNT_RECOVERY = "daecore.recovery"
KEYCHAIN_ACCOUNT_AUDIT_VAULT = "daecore.audit_vault"
KEY_BYTES = 32


@dataclass(frozen=True)
class KeychainResult:
    key: bytes
    created: bool
    legacy: bool = False


def _namespaced_account(base: str, home_id: str) -> str:
    """The per-home keychain account backing a ``KEYCHAIN_ACCOUNT_*`` base.

    ``base`` doubles as the LEGACY account name: a store created before this
    namespacing scheme existed keyed its key there directly. See
    :func:`resolve_key` for the read-time adoption that keeps such a store
    decryptable after the scheme was introduced.
    """
    return f"{base}.{home_id}"


def resolve_key(
    account: str = KEYCHAIN_ACCOUNT_MAIN,
    *,
    create: bool = True,
    existing_store: bool | None = None,
) -> KeychainResult | None:
    """Resolve or create this home's keyring-backed key.

    The immutable home identity addresses namespaced entries. Legacy bare
    entries are read only when an existing store is plausible: ``False`` skips
    them, ``True`` allows adoption, and ``None`` preserves read compatibility
    without ever promoting. A legacy hit is returned with ``legacy=True``;
    promotion is a separate post-validation operation.

    Returns ``None`` when the optional keyring backend is absent, the
    library import fails, or the underlying OS keychain raises a known
    runtime/OS error category (DBus failure on Linux, locked keychain
    on macOS, missing Credential Manager service on Windows). The
    keystore chain falls through to the next tier on ``None``; this backend emits
    a WARN-level log so the operator can see which tier was skipped.

    Exception narrowing: catch ``ImportError`` (library missing),
    ``RuntimeError`` (keyring library's own typed errors, e.g. no
    backend, locked store, ``PasswordSetError``), and ``OSError``
    (lower-level transport failures from libsecret / DPAPI / Security
    framework via the keyring bridge). Everything else is treated as a
    programming bug and re-raised so it surfaces in tests.
    """
    if create:
        require_operation_authority(Authority.KEY_MATERIAL, Effect.MUTATE)
    try:
        import keyring  # type: ignore
    except ImportError:
        _LOG.warning(
            "os-keychain (account=%s): 'keyring' library not installed; "
            "falling through to next tier",
            account,
        )
        return None
    from daecore.security.home_identity import load_home_id

    home_id = load_home_id(create=create)
    try:
        if home_id is not None:
            namespaced = _namespaced_account(account, home_id)
            existing = keyring.get_password(KEYCHAIN_SERVICE, namespaced)
            if existing:
                return KeychainResult(
                    bytes.fromhex(existing), created=False, legacy=False,
                )
        if existing_store is not False:
            legacy = keyring.get_password(KEYCHAIN_SERVICE, account)
            if legacy:
                return KeychainResult(
                    bytes.fromhex(legacy), created=False, legacy=True,
                )
        if not create:
            return None  # get-only probe: never mint a new key on read
        if home_id is None:  # Defensive: create=True always creates an identity.
            home_id = load_home_id(create=True)
        namespaced = _namespaced_account(account, home_id)
        key = secrets.token_bytes(KEY_BYTES)
        keyring.set_password(KEYCHAIN_SERVICE, namespaced, key.hex())
        return KeychainResult(key, created=True, legacy=False)
    except (ImportError, RuntimeError, OSError, ValueError):
        # ValueError covers bytes.fromhex() on a malformed stored entry;
        # RuntimeError covers keyring's typed errors hierarchy; OSError
        # covers transport-layer failures. Narrowed so a programming
        # bug (e.g. AttributeError on wrong API shape) still raises.
        _LOG.warning(
            "os-keychain (account=%s): keyring backend unavailable "
            "(import / runtime / OS error); falling through to next tier",
            account,
        )
        return None


def promote_legacy_key(account: str = KEYCHAIN_ACCOUNT_MAIN) -> bool:
    """Copy a validated legacy bare key into this home's namespace."""
    require_operation_authority(Authority.KEY_MATERIAL, Effect.MUTATE)
    try:
        import keyring  # type: ignore
    except ImportError:
        _LOG.warning(
            "os-keychain legacy promotion (account=%s): 'keyring' library "
            "not installed",
            account,
        )
        return False
    try:
        legacy = keyring.get_password(KEYCHAIN_SERVICE, account)
        if not legacy:
            return False
        bytes.fromhex(legacy)
        from daecore.security.home_identity import load_home_id

        home_id = load_home_id(create=True)
        keyring.set_password(
            KEYCHAIN_SERVICE,
            _namespaced_account(account, home_id),
            legacy,
        )
        return True
    except (ImportError, RuntimeError, OSError, ValueError):
        _LOG.warning(
            'os-keychain legacy promotion (account=%s): backend unavailable',
            account,
        )
        return False


ALL_KEYCHAIN_ACCOUNTS: tuple[str, ...] = (
    KEYCHAIN_ACCOUNT_MAIN,
    KEYCHAIN_ACCOUNT_RECOVERY,
    KEYCHAIN_ACCOUNT_AUDIT_VAULT,
)
"""Every account BASE FAMILY daecore writes under ``KEYCHAIN_SERVICE``, before
the per-home namespacing :func:`_namespaced_account` applies. ``--purge``
deletes this home's namespaced entries. Legacy bare entries may be shared by
other homes, so they are retained and reported rather than deleted."""


_PREFLIGHT_PROBE_ACCOUNT = "daecore.backend-probe"
"""A never-provisioned account used only to probe that the backend RESPONDS.
A working backend returns ``None`` for it; a fail/null/misconfigured backend
raises. Reading it has no side effect (no such entry is ever written)."""


def keychain_backend_available() -> bool:
    """True when the keyring backend is importable AND actually responds.

    Bare importability is NOT enough: a headless Linux box can import
    ``keyring`` while having no Secret Service, so the backend raises
    ``NoKeyringError`` only at call time. This probes with a real read against
    a never-provisioned account — a working backend returns ``None``, a
    non-functional one raises and is reported unavailable.

    `--purge` preflights this BEFORE destroying the on-disk bundle: aborting up
    front leaves a coherent retry path, where discovering it after the bundle is
    gone would strand credential entries with nothing left to pair them to.
    keyring is a hard dependency, so unavailability means a broken install, not
    a supported configuration.
    """
    try:
        import keyring  # type: ignore
    except ImportError:
        return False
    try:
        keyring.get_password(KEYCHAIN_SERVICE, _PREFLIGHT_PROBE_ACCOUNT)
    except Exception:  # noqa: BLE001 — importable but backend not functional
        return False
    return True


def legacy_entries_present(
    bases: tuple[str, ...] = ALL_KEYCHAIN_ACCOUNTS,
) -> dict[str, bool]:
    """Probe legacy bare accounts without creating or changing credentials."""
    absent = dict.fromkeys(bases, False)
    try:
        import keyring  # type: ignore
        return {
            base: bool(keyring.get_password(KEYCHAIN_SERVICE, base))
            for base in bases
        }
    except Exception:  # noqa: BLE001 — this probe never blocks uninstall
        _LOG.warning(
            'os-keychain legacy-entry probe: backend unavailable; '
            'reporting no confirmed legacy entries'
        )
        return absent


def delete_all_keys(*, home_id: str | None = None) -> dict[str, str]:
    """Delete every daecore keychain entry FOR THIS HOME; per-account outcome map.

    The `--purge` counterpart to :func:`resolve_key`. ``home_id`` defaults to
    the immutable identity loaded from this home. Deletion touches only
    the accounts namespaced to that id — the LEGACY, un-namespaced account is
    left standing, because a different Daecore home on the same machine may
    still depend on it (either never yet adopted, or adopted-by-copy into its
    own namespaced account per :func:`resolve_key`, which never removes the
    legacy source). Namespaced-only deletion is what makes purging one home
    safe on a machine that has more than one: it can never take another
    home's key with it, nor the legacy account a sibling home might still be
    reading from.

    Outcomes are keyed by the BASE account family (``KEYCHAIN_ACCOUNT_MAIN``
    etc.), not the raw namespaced string, so callers and receipts stay stable
    across homes. Outcomes: ``removed`` (entry existed and was deleted),
    ``absent`` (no entry to delete), ``failed`` (entry could not be read or
    deleted), ``backend-unavailable`` (no keyring backend importable),
    ``skipped`` (not attempted because a PRIOR account failed — see the
    ordering contract below). Never raises — uninstall must finish even when
    the credential store is down.

    ORDERING CONTRACT (purge honesty): the primary decryption key
    (``KEYCHAIN_ACCOUNT_MAIN``) is deleted LAST, and deletion STOPS at the first
    failure. So ANY failure leaves MAIN intact — the on-disk store the caller
    then PRESERVES stays decryptable and its "recoverable, retry" claim is true.
    Deleting MAIN first (or pressing on past a failure) could remove MAIN while a
    later account failed, stranding an UNDECRYPTABLE store behind a receipt that
    calls it recoverable. Existence is probed with ``get_password`` before
    deleting, because keyring's delete error does not distinguish a missing entry
    from a backend refusal. On the TPM / machine-derived branches there is no
    keychain entry, so every account reports ``absent`` (the sealed-key file
    under ``~/.daecore/.keystore`` is removed by the home wipe instead).
    """
    require_operation_authority(Authority.KEY_MATERIAL, Effect.DESTROY)
    if home_id is None:
        try:
            from daecore.security.home_identity import load_home_id

            home_id = load_home_id(create=False)
        except Exception as exc:  # noqa: BLE001 — uninstall must always finish
            ordered = [
                account for account in ALL_KEYCHAIN_ACCOUNTS
                if account != KEYCHAIN_ACCOUNT_MAIN
            ]
            ordered.append(KEYCHAIN_ACCOUNT_MAIN)
            _LOG.warning(
                'os-keychain purge: cannot determine this home namespace '
                '(%s); preserving the on-disk bundle and every key entry',
                type(exc).__name__,
            )
            outcomes = dict.fromkeys(ordered, 'skipped')
            outcomes[ordered[0]] = 'failed'
            return outcomes
    if home_id is None:
        return dict.fromkeys(ALL_KEYCHAIN_ACCOUNTS, 'absent')
    try:
        import keyring  # type: ignore
    except ImportError:
        return dict.fromkeys(ALL_KEYCHAIN_ACCOUNTS, "backend-unavailable")
    # MAIN last so a mid-sequence failure never removes the decryption key while
    # an auxiliary entry survives.
    ordered = [a for a in ALL_KEYCHAIN_ACCOUNTS if a != KEYCHAIN_ACCOUNT_MAIN]
    ordered.append(KEYCHAIN_ACCOUNT_MAIN)
    outcomes: dict[str, str] = {}
    stopped = False
    for base in ordered:
        account = _namespaced_account(base, home_id)
        if stopped:
            outcomes[base] = "skipped"
            continue
        try:
            existing = keyring.get_password(KEYCHAIN_SERVICE, account)
        except Exception:  # noqa: BLE001 — backend/transport failure
            outcomes[base] = "failed"
            stopped = True
            continue
        if existing is None:
            outcomes[base] = "absent"
            continue
        try:
            keyring.delete_password(KEYCHAIN_SERVICE, account)
            outcomes[base] = "removed"
        except Exception:  # noqa: BLE001 — delete refused / transport failure
            outcomes[base] = "failed"
            stopped = True
    return outcomes


__all__ = [
    "ALL_KEYCHAIN_ACCOUNTS",
    "KEYCHAIN_ACCOUNT_AUDIT_VAULT",
    "KEYCHAIN_ACCOUNT_MAIN",
    "KEYCHAIN_ACCOUNT_RECOVERY",
    "KEYCHAIN_SERVICE",
    "KeychainResult",
    "delete_all_keys",
    "keychain_backend_available",
    "legacy_entries_present",
    "promote_legacy_key",
    "resolve_key",
]
