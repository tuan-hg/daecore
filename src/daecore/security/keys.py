"""Master-key bootstrap and domain-separated keys for encryption at rest.

Resolves the operator master key from the configured keystore backend at
daemon startup (returning None when encryption at rest is disabled, and
raising a typed failure when it is required but unavailable), and derives
deterministic SQLCipher keys for the installation-global memory/index stores
and for project-scoped encrypted stores. Keys re-derive on restart without
persisting any intermediary. Key bytes live in process memory only.
"""
from __future__ import annotations

from pathlib import Path


def encrypted_artifacts_present(home: Path | None = None) -> bool:
    """Return whether the home already contains encrypted key/store artifacts.

    Fail-closed on enumeration errors: if a probe root cannot be scanned
    (permissions, a transient I/O error, a path segment that is a file
    instead of a directory, ...) this returns True rather than treating
    the probe as empty. The caller uses this bool to gate whether it is
    safe to mint a fresh key (``create=True``); an inconclusive probe
    that reads as "nothing here" risks minting a new key over a store
    this function simply failed to see, which makes that store
    permanently unreadable. A false-positive refusal-to-mint is
    recoverable (retry once the filesystem issue clears); minting over
    a live store is not.
    """
    if home is None:
        from daecore.paths import home as system_home

        home = system_home()
    probes = (
        (home / '.keystore', '*.sealed'),
        (home, '*.enc'),
        (home / 'projects', '*/store.enc'),
        (home, '*.gen-*'),
    )
    for root, pattern in probes:
        try:
            if next(root.glob(pattern), None) is not None:
                return True
        except OSError:
            return True
    return False


def encrypted_artifacts_present_for_config(config) -> bool:
    """Probe the installation home and configured index for encrypted state."""
    from daecore.paths import home as system_home

    if encrypted_artifacts_present(system_home()):
        return True
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return False
    from daecore.storage.index_generations import pointer_path

    base = Path(index_path)
    try:
        return base.exists() or pointer_path(base).exists() or any(
            base.parent.glob(base.name + '.gen-*')
        )
    except OSError:
        return True


def bootstrap_master_key(config) -> bytes:
    """Resolve the operator master key at daemon startup.

    Returns the raw 32-byte master key on success. Raises
    :class:`KeystoreUnavailableError` when no keystore backend can deliver a
    key. The daemon boundary
    maps that failure to locked diagnostic mode when encrypted artifacts
    already exist; first-time provisioning still refuses before creating
    content state.

    The returned bytes live in the daemon's process RSS only; they are
    NEVER written to disk by this function (the keychain entry is the
    only durable copy). Store keys derive lazily on first access.

    Separating this helper out of ``cmd_serve`` makes the test surface
    legible — test_serve_master_key_bootstrap.py exercises this directly
    rather than spinning up the whole daemon.
    """
    # Import the module (not the symbols) so monkeypatching
    # ``sqlcipher_keystore.resolve_key`` in tests intercepts the call —
    # ``from X import resolve_key`` would rebind the local name and
    # bypass the patch.
    from daecore.security import sqlcipher_keystore as _keystore

    required = True
    # DAECORE_HOME owns every encrypted installation artifact. A retired
    # split-home tree is inert and cannot be overwritten by this process.
    existing_store = encrypted_artifacts_present_for_config(config)
    try:
        if existing_store:
            verdict = _keystore.resolve_key(
                config=config,
                encryption_required=required,
                create=False,
                existing_store=True,
            )
        else:
            from daecore.operations.contract import Authority, Effect
            from daecore.operations.registry import INTERNAL_OPERATION_TYPES
            from daecore.operations.runtime import domain_authority_scope

            with domain_authority_scope(
                internal_operation_type=(
                    INTERNAL_OPERATION_TYPES["key-material-provision"]
                ),
                authority=Authority.KEY_MATERIAL,
                effect=Effect.MUTATE,
            ):
                verdict = _keystore.resolve_key(
                    config=config,
                    encryption_required=required,
                    create=True,
                    existing_store=False,
                )
    except _keystore.KeystoreUnavailableError as exc:
        if not existing_store:
            raise
        raise _keystore.KeystoreUnavailableError(
            'an existing encrypted store was found but no keystore tier '
            'returned its key; refusing to mint a new key over an existing '
            'store because that would make it permanently unreadable. Check '
            'the OS keychain, the .keystore sealed files, and the home '
            'identity file, then run `daecore doctor`.'
        ) from exc
    # resolve_key raises KeystoreUnavailableError on the machine-derived
    # tier when encryption is required and the operator has not enabled
    # the explicit weak override; let the daemon boundary choose locked
    # diagnostics for existing artifacts or fail first-time provisioning.
    if verdict.key is None:
        if existing_store:
            raise _keystore.KeystoreUnavailableError(
                'an existing encrypted store was found but no keystore tier '
                'returned its key; refusing to mint a new key over an existing '
                'store because that would make it permanently unreadable. '
                'Check the OS keychain, the .keystore sealed files, and the '
                'home identity file, then run `daecore doctor`.'
            )
        raise _keystore.KeystoreUnavailableError(
            'keystore returned no key for required at-rest encryption. '
            f'verdict.backend={verdict.backend.value}; '
            f'warning={verdict.warning!r}'
        )
    return verdict.key


def validate_master_key_against_existing_artifacts(
    config,
    master_key: bytes,
) -> None:
    """Prove that an already-encrypted content artifact accepts ``master_key``.

    SQLCipher accepts a connection before it reads the first page, so resolving
    32 bytes from a keystore does not prove that those bytes belong to this
    installation.  Daemon startup calls this read-only probe before publishing
    the content plane.  A wrong key, corrupt encrypted artifact, or unusable
    generation pointer is mapped to the same locked diagnostic posture as an
    unavailable key.

    Fresh homes have nothing to prove and return without creating files.
    Plaintext content artifacts are invalid in the current runtime.
    """
    from daecore.paths import home
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.encrypted import open_encrypted_db
    from daecore.storage.index_generations import resolve_index_path

    try:
        active_home = home()
        projects_root = active_home / 'projects'
        store_paths: list[Path] = []
        if projects_root.exists():
            store_paths = sorted(projects_root.glob('*/store.enc'))

        for store_path in store_paths:
            store_key = (
                derive_memory_key(master_key)
                if store_path.parent.name == 'default'
                else derive_project_key(master_key, store_path.parent.name)
            )
            conn = open_encrypted_db(
                store_path,
                store_key,
                mode='recovery-ro',
            )
            conn.close()

        index_base_raw = getattr(config, 'index_path', None)
        if index_base_raw is not None:
            index_base = Path(index_base_raw)
            from daecore.storage.index_generations import index_exists

            if index_exists(index_base):
                index_path = resolve_index_path(index_base)
                conn = open_encrypted_db(
                    index_path,
                    derive_index_key(master_key),
                    mode='recovery-ro',
                )
                conn.close()
    except Exception as exc:
        if isinstance(exc, KeystoreUnavailableError):
            raise
        raise KeystoreUnavailableError(
            'an existing encrypted content artifact rejected the resolved '
            f'master key ({type(exc).__name__}: {exc}); starting without the '
            'content plane. Check the configured keychain and encrypted '
            'artifacts, then run `daecore doctor`.'
        ) from exc


def _derive_key32(master_key: bytes, *, salt: bytes, info: bytes) -> bytes:
    """Shared HKDF-SHA256 core: validate the master key, derive 32 bytes.

    Every derivation domain (project/memory stores, retrieval index) accepts
    the same master-key shape; one core keeps their lock/unlock behavior
    from diverging when the validation rule or HKDF parameters change.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError('master_key must be bytes-like')
    if len(master_key) != 32:
        raise ValueError(
            f'master_key must be 32 bytes; got {len(master_key)}'
        )
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=info,
    ).derive(bytes(master_key))


def derive_project_key(master_key: bytes, project_id: str) -> bytes:
    """Derive a per-project SQLCipher key from the master via HKDF.

    Salt is the project id (ASCII bytes); info string pins the protocol
    version. Deterministic: same (master, project_id) pair always
    yields the same 32-byte project key, so the daemon can re-derive
    on restart without persisting any intermediary.
    """
    if not project_id:
        raise ValueError('project_id must be a non-empty string')
    return _derive_key32(
        master_key,
        salt=project_id.encode('utf-8'),
        info=b'daecore-ecs-project-key-v1',
    )


def derive_memory_key(master_key: bytes) -> bytes:
    """Derive the installation-global generated-memory store key.

    The existing sole installation was encrypted with the historical
    ``project_id='default'`` derivation. Keeping that exact cryptographic
    domain avoids a pointless rekey while runtime routing is retired: the
    fixed input is now an implementation constant, never a caller-selected
    project/workspace axis.
    """
    return derive_project_key(master_key, 'default')


def derive_index_key(master_key: bytes) -> bytes:
    """Derive the installation-global retrieval-index key.

    The global index spans every corpus workspace and every projected memory
    store, so it must not reuse any per-project key. A fixed, versioned salt
    and info label give the index its own cryptographic domain while keeping
    derivation deterministic across restarts.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-global-index-v1',
        info=b'daecore-ecs-retrieval-index-key-v1',
    )


def derive_delivery_receipt_key(master_key: bytes) -> bytes:
    """Derive the installation-local delivery-receipt sealing key.

    A delivery receipt is a self-contained sealed token: it carries the
    query text, the delivered identities, and their ranks so the
    acknowledgement boundary can settle without any server-side pending
    state that a restart would lose. That payload is content-bearing and
    must be readable only by this daemon, so it gets its own cryptographic
    domain — never a store key, never the telemetry key.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-delivery-receipts-v1',
        info=b'daecore-delivery-receipt-token-key-v1',
    )


def derive_erasure_ledger_key(master_key: bytes) -> bytes:
    """Derive the installation-bound key encrypting the erasure ledger.

    The ledger records that owned memory was permanently erased. It must be
    unreadable outside this installation and must never share a key with the
    stores whose content it fences, so it gets its own cryptographic domain.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-erasure-ledger-v1',
        info=b'daecore-erasure-ledger-store-key-v1',
    )


def derive_erasure_fingerprint_key(master_key: bytes) -> bytes:
    """Derive the keyed-fingerprint key for permanent erasure markers.

    Owned-memory identities are content-derived SHA-256 digests, so storing a
    raw identity in the ledger would retain a directly reusable content hash.
    Markers instead store an HMAC under this installation-bound key: the ledger
    can recognize an erased identity it is shown, while the marker alone cannot
    be dictionary-tested against candidate content or correlated across
    installations. Deliberately distinct from the ledger's at-rest key.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-erasure-fingerprint-v1',
        info=b'daecore-erasure-marker-hmac-key-v1',
    )


def derive_telemetry_key(master_key: bytes) -> bytes:
    """Derive the installation-global content-bearing telemetry key.

    Query telemetry carries raw operator query text, so it gets its own
    cryptographic domain: never a store key, never the index key. A fixed,
    versioned salt and info label keep derivation deterministic across
    restarts without persisting any intermediary.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-telemetry-v1',
        info=b'daecore-telemetry-log-key-v1',
    )
