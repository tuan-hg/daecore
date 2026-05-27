"""At-rest encryption keystore for the daecore daemon.

Provides the platform abstraction over key storage for the SQLCipher
integration.

Backend selection precedence:

  1. TPM-sealed key (Linux: ``tpm2-tss``; Windows: TBS via ``ncrypt``;
     Mac: Secure Enclave).  Preferred whenever available — the daemon
     cannot extract the key, only call ``unseal`` to perform encrypt /
     decrypt operations.  Not implemented at this layer; this module
     defines the stable contract for a future backend.

  2. OS keychain (Mac Keychain / Win Credential Manager / Linux
     libsecret).  Used when TPM is unavailable.  The keychain entry is
     scoped to the current user; daemon refuses to start under a
     different user even when running as the same uid (user-binding
     principle — the user that holds the key must be the user that
     uses it).

  3. Machine-derived fallback.  HMAC(hostname + username, daemon-static
     pepper) — weak by design because the key can be recovered from disk
     alone, but doctor reports the warning and the rest of the integrity
     chain stays consistent.  Suitable for development and experiments
     only.

Operators do not provide or hold a direct key. "User holding key = user
can tamper", so no ``--password`` flag is exposed, no passphrase prompt
is used, and the keystore returns bytes through a sealed handle the
daemon discards on shutdown.

Loaded configs default ``[security].encrypt_at_rest`` to ``True`` for fresh
homes. Existing plaintext homes are fail-closed by ``MemoryStore`` until
``daecore migrate-to-encrypted --no-dry-run`` moves their JSONL files into
SQLCipher. ``encryption_enabled()`` still returns ``False`` when called
without a config or environment override so low-level tests and legacy
helpers do not accidentally punch through to the operator's live home.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib
import os
import platform
import socket
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Any

KEYSTORE_KEY_BYTES: int = 32
"""Output key length in bytes.  SQLCipher accepts a 256-bit key directly
via ``PRAGMA key="x'...'"``; 32 bytes matches that contract."""

DAEMON_STATIC_PEPPER: bytes = hashlib.sha256(b'daecore-keystore-v1').digest()
"""Domain-separation pepper for the machine-derived fallback.  Distinct
constant so future re-derivations under a different keystore version
land on a different key without operator action.  The raw label is
hashed to 32 bytes so it fills a full HMAC-SHA256 block (block-friendly
for the HMAC key slot)."""


class KeystoreBackend(Enum):
    """Which key source the keystore resolved to.

    The daemon emits this verdict to ``daecore doctor`` so the operator
    can see at a glance whether their environment is on the strong
    (TPM / keychain) or weak (machine-derived) branch.
    """

    TPM = 'tpm'
    OS_KEYCHAIN = 'os_keychain'
    MACHINE_DERIVED = 'machine_derived'
    UNAVAILABLE = 'unavailable'


@dataclass(frozen=True)
class KeystoreVerdict:
    """Result of a single keystore resolution attempt.

    ``key`` is None when ``backend == UNAVAILABLE``; the daemon must
    refuse to start in encrypt-at-rest mode with that verdict
    (fail-closed rule).
    """

    backend: KeystoreBackend
    key: bytes | None = None
    warning: str | None = None


def encryption_enabled(*, config: Any | None = None) -> bool:
    """Resolve whether encryption-at-rest is enabled for this daemon.

    Precedence:
      1. ``DAECORE_ENCRYPT_AT_REST`` env (``'1'``/``'true'``/``'yes'``/``'on'`` enables).
      2. ``[security].encrypt_at_rest`` from the loaded config.
      3. Default ``False`` for bare helper calls with no loaded config.

    ``load_config()`` supplies ``security.encrypt_at_rest=True`` when the
    TOML omits the field; this helper intentionally keeps the no-config
    default false for compatibility and test isolation.
    """
    # Env presence wins over config so a security override is reachable
    # without editing daecore.toml. envconf's registry default is the
    # empty string, so guard on actual env presence.
    if 'DAECORE_ENCRYPT_AT_REST' in os.environ:
        return os.environ['DAECORE_ENCRYPT_AT_REST'].strip().lower() in {'1', 'true', 'yes', 'on'}
    if config is not None:
        section = getattr(config, 'security', None)
        if section is not None:
            cfg_value = getattr(section, 'encrypt_at_rest', None)
            if cfg_value is not None:
                return bool(cfg_value)
    return False


def resolve_key(
    *,
    prefer_machine_derived: bool = False,
    config: Any | None = None,
    encryption_required: bool | None = None,
) -> KeystoreVerdict:
    """Resolve a key via the most-trusted backend the platform supports.

    Order of attempts: TPM → OS keychain → machine-derived.  Each
    backend's resolver is a small private function so a backend that
    fails to import or raises at runtime degrades the verdict to the
    next tier; the chain never crashes the caller.

    ``prefer_machine_derived=True`` skips the secure backends and goes
    straight to the deterministic fallback.  Tests use this to exercise
    the weak path on a machine that may have a real keychain.
    """
    if not prefer_machine_derived:
        verdict = _try_tpm_backend()
        if verdict is not None:
            return verdict
        verdict = _try_os_keychain_backend()
        if verdict is not None:
            return verdict
    verdict = _machine_derived_backend()
    required = encryption_enabled(config=config) if encryption_required is None else encryption_required
    if required and verdict.backend is KeystoreBackend.MACHINE_DERIVED:
        if os.environ.get('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '').strip().lower() in {'1', 'true', 'yes', 'on'}:
            return KeystoreVerdict(
                backend=verdict.backend,
                key=verdict.key,
                warning=(verdict.warning or '') + ' Explicit weak-key override is enabled.',
            )
        raise KeystoreUnavailableError(
            'F-encstore-machine-derived-tier-refused: encrypt-at-rest is enabled '
            'but no TPM or OS keychain backend returned a key. Refusing the '
            'machine-derived fallback by default. Install/configure a strong '
            'backend, or set DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1 for local '
            'development only.'
        )
    return verdict


def _try_tpm_backend() -> KeystoreVerdict | None:
    """Best-effort TPM key resolution.

    Returns ``None`` when no TPM-equivalent is available so the caller
    falls through to the next backend. On Windows this routes to
    DPAPI-sealed storage (operationally TPM-equivalent for daecore's
    threat model); on Linux + macOS this routes to stable-contract
    scaffolds whose real implementation is deferred to the encrypted-storage
    workstream.

    Exception narrowing: catch ``ImportError`` (module missing),
    ``OSError`` (filesystem / DPAPI transport failure), ``ValueError``
    (corrupt sealed bytes), and ``RuntimeError`` (TPM SDK typed
    errors). Programming bugs (``AttributeError`` on wrong contract
    shape, ``TypeError`` on bad arg) still raise so tests catch them.
    """
    module_name = _platform_module_name('tpm')
    if module_name is None:
        return None
    try:
        module = importlib.import_module(module_name)
        key = module.resolve_key()
    except (ImportError, OSError, ValueError, RuntimeError):
        return None
    if not key:
        return None
    return KeystoreVerdict(backend=KeystoreBackend.TPM, key=bytes(key))


def _try_os_keychain_backend() -> KeystoreVerdict | None:
    """Best-effort OS keychain resolution.

    Routes per ``sys.platform`` to the ``keyring``-backed shim (Mac
    Keychain / Win Credential Manager / Linux libsecret); the platform
    shim emits its own WARN on failure and returns ``None``.

    Exception narrowing matches :func:`_try_tpm_backend` — known
    transport failure categories fall through silently; programming
    bugs raise.
    """
    module_name = _platform_module_name('keychain')
    if module_name is None:
        return None
    try:
        module = importlib.import_module(module_name)
        result = module.resolve_key()
    except (ImportError, OSError, ValueError, RuntimeError):
        return None
    if result is None:
        return None
    key = getattr(result, 'key', result)
    return KeystoreVerdict(backend=KeystoreBackend.OS_KEYCHAIN, key=bytes(key))


def _platform_module_name(prefix: str) -> str | None:
    if sys.platform == 'win32':
        suffix = 'windows'
    elif sys.platform == 'darwin':
        suffix = 'macos'
    elif sys.platform.startswith('linux'):
        suffix = 'linux'
    else:
        return None
    return f'daecore.security.{prefix}_{suffix}'


def _machine_derived_backend() -> KeystoreVerdict:
    """Deterministic-from-host-id fallback.

    Computes ``HMAC-SHA256(pepper, host_id)`` where ``pepper`` is the
    fixed-key domain-separation constant and ``host_id`` is
    ``f"{hostname}|{username}"``.  KDF convention: domain string is the
    data, fixed secret is the key.  Determinism is required: the daemon
    must derive the same key across restarts on the same machine;
    otherwise an encrypted store becomes permanently unreadable on the
    next launch.
    """
    host_id = _machine_host_id().encode('utf-8')
    digest = hmac.new(DAEMON_STATIC_PEPPER, host_id, hashlib.sha256).digest()
    return KeystoreVerdict(
        backend=KeystoreBackend.MACHINE_DERIVED,
        key=digest[:KEYSTORE_KEY_BYTES],
        warning=(
            'keystore: using machine-derived fallback. '
            'Run on a host with TPM or OS keychain support to upgrade '
            'to the strong branch (sealed key, daemon cannot extract).'
        ),
    )


def _machine_host_id() -> str:
    """Return a stable hostname+username identifier for the local machine.

    `socket.gethostname()` is used in preference to platform.node()
    because the latter can return an empty string on some Windows
    configurations.  Falls back to ``'unknown-host|unknown-user'`` only
    when both resolution paths fail.
    """
    try:
        host = socket.gethostname() or platform.node() or 'unknown-host'
    except OSError:
        host = 'unknown-host'
    user = (
        os.environ.get('USERNAME')
        or os.environ.get('USER')
        or 'unknown-user'
    )
    return f'{host}|{user}'


class KeystoreUnavailableError(RuntimeError):
    """Raised when the daemon needs a key but the keystore cannot deliver one.

    The intended caller is the encrypt-at-rest startup gate: when
    ``encryption_enabled()`` returns True but :func:`resolve_key`
    surfaces an UNAVAILABLE verdict (or a None key), refuse to proceed
    rather than silently fall through to an unencrypted store.
    """


def require_key(verdict: KeystoreVerdict) -> bytes:
    """Return ``verdict.key`` or raise :class:`KeystoreUnavailableError`.

    Use at the daemon startup boundary when encryption is enabled —
    callers downstream can then assume the returned bytes are real
    keying material without a None check at every use site.
    """
    if verdict.backend == KeystoreBackend.UNAVAILABLE or verdict.key is None:
        raise KeystoreUnavailableError(
            'daemon refuses to start in encrypt-at-rest mode without a keystore key '
            f'(verdict.backend={verdict.backend.value}, key={"None" if verdict.key is None else "present"})'
        )
    return verdict.key


__all__ = [
    'KEYSTORE_KEY_BYTES',
    'KeystoreBackend',
    'KeystoreUnavailableError',
    'KeystoreVerdict',
    'encryption_enabled',
    'require_key',
    'resolve_key',
]
