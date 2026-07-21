"""Master-key bootstrap and domain-separated keys for encryption at rest.

Resolves the operator master key from the configured keystore backend at
daemon startup (returning None when encryption at rest is disabled, and
raising a typed failure when it is required but unavailable), and derives
deterministic SQLCipher keys for the installation-global memory/index stores
and for project-scoped Archon stores. Keys re-derive on restart without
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
    for marker in (
        home / '.daecore_ecs_enabled',
        home / 'index.db.encrypted.json',
    ):
        try:
            if marker.exists():
                return True
        except OSError:
            return True
    probes = (
        (home / '.keystore', '*.sealed'),
        (home, '*.enc'),
        (home / 'projects', '*/store.enc'),
        (home, '*.encrypted.json'),
    )
    for root, pattern in probes:
        try:
            if next(root.glob(pattern), None) is not None:
                return True
        except OSError:
            return True
    return False


def encrypted_artifacts_present_for_config(config) -> bool:
    """Probe both installation control home and effective relocated store home."""
    from daecore.paths import effective_home
    from daecore.paths import home as system_home

    roots = [system_home(), effective_home(config)]
    return any(
        encrypted_artifacts_present(root)
        for index, root in enumerate(roots)
        if root not in roots[:index]
    )


def bootstrap_master_key(config) -> bytes | None:
    """Resolve the operator master key at daemon startup.

    Returns the raw 32-byte master key on success, or ``None`` when
    encryption-at-rest is disabled (the default until the operator opts
    in). Raises :class:`KeystoreUnavailableError` when encryption is
    enabled but no keystore backend can deliver a key. The daemon boundary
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

    required = _keystore.encryption_enabled(config=config)
    if not required:
        # Explicit encryption-at-rest opt-out: no master key is installed in
        # the process and the store dispatcher remains on its plaintext path.
        return None
    # Probe both the system home (`paths.home()`) and the effective store
    # home (`paths.effective_home(config)`), which differs once the store
    # is relocated via `DAECORE_MEMORY_HOME` / `config.memory_root`.
    # Checking only the system home would miss a relocated store, so
    # `resolve_key` below would be called with `create=True` and mint a
    # fresh key over a store it never saw — permanently unreadable.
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
    Plaintext pre-cutover artifacts are deliberately ignored here; their
    one-time transition is owned by ``daecore store encrypt-index``.
    """
    from daecore.paths import effective_home
    from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
    from daecore.storage.encrypted import open_encrypted_db
    from daecore.storage.index_generations import resolve_index_path
    from daecore.storage.index_key import index_activation_marker

    try:
        active_home = effective_home(config)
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
            if index_activation_marker(index_base).exists():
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


def derive_adoption_key(master_key: bytes) -> bytes:
    """Derive the installation-local adoption evidence key.

    Session fingerprints and encrypted legacy-ledger recovery material share
    this installation-scoped root, while their final uses remain separated by
    the adoption module's own versioned HMAC and AEAD domains.
    """
    return _derive_key32(
        master_key,
        salt=b'daecore-installation-adoption-evidence-v1',
        info=b'daecore-agent-use-adoption-key-v1',
    )
