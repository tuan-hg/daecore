"""Local generated-memory store for Daecore — public facade."""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Literal

# Re-exports kept here so existing ``from daecore.memory.store import X``
# imports continue to resolve without change.
from daecore.memory.engine import (
    _DISTINCT_QUERIES_CAP,
    _PRODUCER_HISTORY_CAP,
    _PROMOTION_DISTINCT_QUERIES_THRESHOLD,
    _QUERY_BEARING_EVENT_TYPES,
    _WORKSPACE_UNSET,
    ACTIVATION_PROFILES,
    DEFAULT_OVERLOAD_THRESHOLD,
    DEFAULT_OVERLOAD_WINDOW_HOURS,
    Engine,
    _constrain_content,
    _fit_utf8,
)
from daecore.memory.jsonl_backend import (
    DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    JsonlBackend,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.schema import (
    TIER_CONTENT_BYTE_LIMITS,
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    MemoryTier,
)
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope

_LOG = logging.getLogger(__name__)
_DIRECT_STORE_MUTATION = INTERNAL_OPERATION_TYPES["canonical-store-mutation"]


def _canonical_store_mutation(method):
    """Admit direct facade writes and preserve stricter caller authority."""
    @wraps(method)
    def guarded(*args, **kwargs):
        with domain_authority_scope(
            internal_operation_type=_DIRECT_STORE_MUTATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            return method(*args, **kwargs)

    return guarded

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

__all__ = [
    'MemoryStore',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'EcsRequiredButUnavailableError',
    '_constrain_content',
    '_fit_utf8',
    '_DISTINCT_QUERIES_CAP',
    '_PRODUCER_HISTORY_CAP',
    '_PROMOTION_DISTINCT_QUERIES_THRESHOLD',
    '_QUERY_BEARING_EVENT_TYPES',
    'ACTIVATION_PROFILES',
    'DEFAULT_OVERLOAD_THRESHOLD',
    'DEFAULT_OVERLOAD_WINDOW_HOURS',
    'TIER_CONTENT_BYTE_LIMITS',
    'ECS_MARKER_FILENAME',
    'GLOBAL_MEMORY_STORE_ID',
    'DEFAULT_PROJECT_ID',
    '_load_ecs_marker_and_resolve_key',
]


class EcsRequiredButUnavailableError(RuntimeError):
    """Marker present but key resolution failed — fail-closed signal.

    Raised by :func:`_load_ecs_marker_and_resolve_key` when the per-home
    ECS marker file exists (operator has migrated to encrypted storage)
    but the keystore cannot deliver a key. The marker is an operator
    promise that every subsequent ``MemoryStore(config)`` call site is
    on encrypted storage; silently falling back to JsonlBackend in that
    state would produce a split-state where new writes land in plaintext
    ``records.jsonl`` while the encrypted ``store.enc`` still exists.
    That violates the no-plaintext-canonical-residue invariant, so the
    helper raises rather than returns ``None`` in this branch. The
    marker-absent branch keeps the soft ``return None`` fallback
    because no operator promise is in play there.
    """


class StoreNotProvisionedError(RuntimeError):
    """Read-only construction found no store to open (``create=False``).

    Raised by :func:`_load_ecs_marker_and_resolve_key` when a caller constructs
    ``MemoryStore(config, create=False)`` and the installation-global
    ``store.enc`` does not yet exist. Read-only/probe callers catch this and
    treat the store as absent, so observation never seals a key or creates a
    fresh encrypted authority.
    """


ECS_MARKER_FILENAME = '.daecore_ecs_enabled'
"""Per-home sentinel file written by ``daecore store encrypt``.

Mere presence is the signal — file contents are not consulted. The
constructor below inspects this when called with default arguments
(no explicit ``backend`` and no ``encryption_key``) and auto-routes
to :class:`SqlcipherBackend` when the marker exists. Write-policy:
the marker is the LAST artifact created by a successful migration,
so its presence implies every preceding step (store.enc write,
verify, plaintext relocation, archon.jsonl.enc) completed clean.
"""


GLOBAL_MEMORY_STORE_ID = 'default'
"""Reserved physical id for the one installation-global memory store.

The ``projects/default`` directory remains the on-disk location so the sole
installation does not need a content rewrite merely to rename a directory.
``default`` is not a project/workspace selector: runtime memory access never
consults cwd, config ``project_id``, or ``DAECORE_PROJECT_ID``.
"""

# Internal portable/archive code still uses this physical-layout name. It is
# not a supported generated-memory routing selector.
DEFAULT_PROJECT_ID = GLOBAL_MEMORY_STORE_ID


def _ecs_home_for(config_or_root) -> Path | None:
    """Resolve the per-home directory the ECS marker would live in.

    Mirrors :func:`daecore.memory.forget._daecore_home` — when the
    config carries a ``memory_root``, ``home == memory_root.parent``
    (since the loader plants ``memory_root = home() / 'memory'``).
    Falls back to :func:`daecore.paths.home` when no memory_root is
    available (test fixtures constructing MemoryStore over a bare
    repo path skip this path entirely because they pass no marker).

    Returns ``None`` when no home can be resolved — auto-routing
    refuses to fire on a config it cannot anchor.
    """
    memory_root = getattr(config_or_root, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    # No memory_root means the caller is one of the legacy
    # JsonlBackend-only patterns (e.g. tests passing a bare repo_root);
    # do not consult home() because that would punch through to the
    # operator's live ~/.daecore. Auto-routing only activates on
    # configs that explicitly carry a memory_root.
    return None


def _active_store_home_for(config_or_root) -> Path | None:
    """Derive the home guarded before either memory backend is constructed."""
    memory_root = getattr(config_or_root, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    repo_root = getattr(config_or_root, 'repo_root', None)
    if repo_root is None and not hasattr(config_or_root, 'memory_root'):
        repo_root = config_or_root
    if repo_root is None:
        return None
    return Path(repo_root) / '.daecore'


def _global_memory_store_dir(home: Path) -> Path:
    """Return the sole installation-global generated-memory store directory."""
    return home / 'projects' / GLOBAL_MEMORY_STORE_ID


def _load_ecs_marker_and_resolve_key(
    config_or_root, *, create: bool = True,
) -> tuple[Path, bytes, bool] | None:
    """Return ``(memory_store_dir, memory_key)`` when ECS is required.

    Returns ``None`` ONLY when the soft-fallback conditions hold:
      * the config cannot anchor a home (no ``memory_root``);
      * neither the marker nor the loaded config requires encrypted storage.

    When encryption IS required, this helper fails CLOSED rather than
    silently routing to the plaintext backend:

      * key resolver raises → :class:`EcsRequiredButUnavailableError`
        wrapping the original exception;
      * resolver returns a ``None`` key → :class:`EcsRequiredButUnavailableError`.
      * a config-default encrypted home still has plaintext canonical JSONL
        files → :class:`EcsRequiredButUnavailableError` with a migrate hint.

    Falling through to JsonlBackend on a marker-present home would
    create a split-state where new writes land in plaintext
    ``records.jsonl`` while the encrypted ``store.enc`` still exists.
    That violates the no-plaintext-canonical-residue invariant. The
    operator promise the marker encodes is that every subsequent
    ``MemoryStore(config)`` is on encrypted storage; when that promise cannot
    be honored, the store must raise instead of papering over it.

    The memory key uses a fixed cryptographic domain matching the existing
    ``projects/default`` store. No caller-controlled project/workspace value
    participates in path or key selection.
    """
    home = _ecs_home_for(config_or_root)
    if home is None:
        return None
    marker = home / ECS_MARKER_FILENAME
    marker_present = marker.exists()
    # Late-bound imports — sqlcipher_keystore + daemon_commands both
    # pull in security/keychain stacks that are heavy at import time.
    # Deferring until ECS can actually fire keeps the bare-JSONL hot path cheap.
    from daecore.security import sqlcipher_keystore as _keystore

    encryption_required = marker_present or _keystore.encryption_enabled(
        config=config_or_root,
    )
    if not encryption_required:
        return None

    if not marker_present and _plaintext_canonical_residue_exists(home):
        raise EcsRequiredButUnavailableError(
            f"Encrypted memory is enabled for {home}, but plaintext "
            f"canonical JSONL files already exist under {home / 'memory'}. "
            f"Run `daecore store encrypt --no-dry-run` to preserve "
            f"and migrate the existing store; refusing to append more "
            f"plaintext residue."
        )

    # Marker present or config-default encryption enabled — every failure
    # path is fail-closed from here on. Generated memory has one fixed physical
    # store; corpus/workspace state cannot select a different authority.
    memory_store_dir = _global_memory_store_dir(home)
    store_exists = (memory_store_dir / 'store.enc').exists()
    if not create and not store_exists:
        # Read-only construction against a not-yet-provisioned store: do NOT
        # resolve a key (which seals/mints material) and do NOT create the
        # store. Signal "nothing to open" so the caller reads it as absent.
        raise StoreNotProvisionedError(str(memory_store_dir))
    from daecore.security.keys import derive_memory_key
    try:
        # Never mint a key over an EXISTING store, regardless of what the
        # caller passed for `create`. A bare `MemoryStore(config)` defaults
        # create=True, which is correct for fresh provisioning
        # (store_exists=False) but would otherwise let a higher-priority
        # tier that only became available AFTER the store was sealed (e.g.
        # TPM appearing on a store first keyed via the OS keychain) MINT a
        # fresh key, win the tier order, and render the existing store.enc
        # PERMANENTLY unreadable. Forcing get-only whenever the store
        # already exists closes this gap for every caller, not only
        # explicit create=False probes -- fresh provisioning
        # (store_exists=False) still mints normally, and the
        # legacy-adoption / promote_legacy_key() path below is unaffected
        # since it only runs after the resolved key validates against the
        # existing store.
        effective_create = create and not store_exists
        if effective_create:
            with domain_authority_scope(
                internal_operation_type=(
                    INTERNAL_OPERATION_TYPES["key-material-provision"]
                ),
                authority=Authority.KEY_MATERIAL,
                effect=Effect.MUTATE,
            ):
                verdict = _keystore.resolve_key(
                    config=config_or_root,
                    encryption_required=True,
                    create=True,
                    existing_store=False,
                )
        else:
            verdict = _keystore.resolve_key(
                config=config_or_root,
                encryption_required=True,
                create=False,
                existing_store=store_exists,
            )
    except Exception as exc:
        reason = f"ECS marker present at {marker}" if marker_present else (
            f"encrypted memory enabled for {home}"
        )
        raise EcsRequiredButUnavailableError(
            f"{reason} but keystore raised "
            f"{type(exc).__name__}: {exc}. Refusing fallback to "
            f"plaintext JsonlBackend (would create split-state)."
        ) from exc
    if verdict.key is None:
        reason = f"ECS marker present at {marker}" if marker_present else (
            f"encrypted memory enabled for {home}"
        )
        raise EcsRequiredButUnavailableError(
            f"{reason} but keystore returned no "
            f"key (backend={verdict.backend.value}, "
            f"warning={verdict.warning!r}). Refusing fallback to "
            f"plaintext JsonlBackend (would create split-state)."
        )
    memory_key = derive_memory_key(verdict.key)
    return memory_store_dir, memory_key, bool(getattr(verdict, 'legacy_source', False))


def _plaintext_canonical_residue_exists(home: Path) -> bool:
    """Return True when legacy JSONL canonical memory files already exist."""
    memory_dir = home / 'memory'
    return any(
        (memory_dir / name).exists()
        for name in (
            'records.jsonl',
            'events.jsonl',
            'edges.jsonl',
            'bindings.jsonl',
            'conversations.jsonl',
        )
    )


class MemoryStore:
    """Canonical generated-memory store over SQLCipher or explicit JSONL.

    Fresh configured homes route to ``store.enc``. JSONL remains available for
    explicit plaintext/test configurations and the one-time migration reader.
    This layer never edits canonical source docs.

    Owns the file lock so that test patches on ``store._locked`` or
    ``store._acquire_file_lock_nonblocking`` intercept every lock acquisition
    initiated by the engine or migration helpers.
    """

    def __init__(
        self,
        config_or_root,
        *,
        backend: Literal['jsonl', 'sqlcipher'] = 'jsonl',
        encryption_key: bytes | None = None,
        create: bool = True,
        recovery_ro: bool = False,
    ):
        """Construct a MemoryStore over the requested backend.

        ``create=False`` is an OPEN-EXISTING mode for read-only / probe callers:
        if the installation-global encrypted store is not yet provisioned,
        construction raises :class:`StoreNotProvisionedError` instead of sealing
        a key and creating a fresh ``store.enc`` (JSONL is lazy and provisions
        nothing on construction regardless).

        ``recovery_ro=True`` is a stronger, orthogonal read-only mode for
        callers (export, backup verification) that must be able to READ a
        store whose home has been refused for ACTIVE use by
        :func:`daecore.storage.fs_safety.ensure_active_store_fs` (e.g. a
        cloud-synced or network path). When set: the active filesystem
        guard is skipped entirely, key resolution is forced GET-ONLY
        (never mints, regardless of ``create``), the legacy-key keychain
        promotion side effect is skipped (a read-only open must never
        write to the keychain), and — when routing lands on
        ``SqlcipherBackend`` — the connection opens with
        ``mode='recovery-ro'`` (read-only URI, ``query_only=ON``, no WAL,
        never creates). Default ``False`` leaves every existing call site
        byte-identical.

        Default dispatch: when the caller passes neither ``backend`` nor
        ``encryption_key``, the constructor routes to ``SqlcipherBackend``
        when the per-home ECS marker exists or the loaded configuration enables
        encryption. It resolves the master key, derives the fixed memory key via
        HKDF, and fails closed rather than falling back to plaintext. A legacy
        home with canonical JSONL must cross over through
        ``daecore store encrypt --no-dry-run``; fresh encrypted-by-default homes
        provision SQLCipher directly.

        ``backend='sqlcipher'`` (explicit) requires ``encryption_key``
        (32 bytes). The store materializes a SqlcipherBackend rooted at
        the same ``memory_dir`` the JSONL backend uses; the migrate verb
        composes JsonlBackend (read) + SqlcipherBackend (write) inside a
        single process.

        Tier-1 invariant: the lock at ``MemoryStore._locked`` is the
        single coordination point for multi-write transactions. Both
        backends operate inside it; SQLCipher's internal WAL handles
        sub-statement serialization but never replaces the store-level
        lock.
        """
        active_home = _active_store_home_for(config_or_root)
        if active_home is not None and not recovery_ro:
            from daecore.setup.fs_probe import read_virtualization_ack
            from daecore.storage.fs_safety import ensure_active_store_fs

            ack_present = read_virtualization_ack() is not None
            ensure_active_store_fs(active_home, ack_present=ack_present)

        # Auto-routing gate — kicks in ONLY on the bare-default call
        # shape (backend='jsonl' AND encryption_key=None). Tests and any
        # explicit caller that passes either argument bypasses this path
        # entirely, preserving explicit JSONL/test composition. The helper raises
        # :class:`EcsRequiredButUnavailableError` when the marker is
        # present but the keystore cannot deliver a key — see its
        # docstring for the fail-closed rationale.
        auto_memory_store_dir: Path | None = None
        auto_legacy_source = False
        if backend == 'jsonl' and encryption_key is None:
            # recovery_ro is read-only by construction (there is nothing to
            # provision): force get-only resolution unconditionally rather
            # than relying solely on the store_exists-based guard inside
            # the helper, so a recovery_ro call against an unexpectedly
            # absent store still fails closed instead of minting.
            resolve_create = False if recovery_ro else create
            auto = _load_ecs_marker_and_resolve_key(
                config_or_root, create=resolve_create,
            )
            if auto is not None:
                auto_memory_store_dir, encryption_key, auto_legacy_source = auto
                backend = 'sqlcipher'

        if backend == 'sqlcipher':
            if encryption_key is None:
                raise ValueError(
                    "MemoryStore(backend='sqlcipher') requires an encryption_key "
                    "(32 bytes). Resolve via security.sqlcipher_keystore.resolve_key "
                    "then derive the appropriate store key before construction."
                )
            # When auto-routing fired, the helper picked the fixed global
            # memory directory. When the caller passed an
            # explicit encryption_key, fall back to JsonlBackend's
            # path-resolution so the explicit-sqlcipher path still
            # routes under the (unmigrated) <home>/memory/ root — that
            # branch is exercised only by migrate-internal composition
            # and a handful of explicit tests, neither of which writes
            # under <home>/projects/.
            jsonl_helper = JsonlBackend(config_or_root)
            backend_root = (
                auto_memory_store_dir
                if auto_memory_store_dir is not None
                else jsonl_helper.memory_dir
            )
            self._backend = SqlcipherBackend(
                backend_root, encryption_key,
                mode='recovery-ro' if recovery_ro else 'active',
            )
            self._backend.repo_root = jsonl_helper.repo_root  # type: ignore[attr-defined]
            if auto_legacy_source and not recovery_ro:
                # Opening performs the SQLCipher page read that proves this
                # legacy key belongs to the existing store. Promotion is
                # intentionally after that cryptographic validation. Skipped
                # under recovery_ro: a read-only open must never write to
                # the keychain. The keychain write is a one-time namespace
                # migration, so escalate through the registered key-material
                # provisioning coordinator — ordinary read/write operations
                # do not carry a key-material claim of their own.
                self._backend._connection()
                try:
                    from daecore.security.keychain_common import promote_legacy_key

                    with domain_authority_scope(
                        internal_operation_type=(
                            INTERNAL_OPERATION_TYPES["key-material-provision"]
                        ),
                        authority=Authority.KEY_MATERIAL,
                        effect=Effect.MUTATE,
                    ):
                        promoted = promote_legacy_key()
                except Exception as exc:  # noqa: BLE001 — open must still succeed
                    _LOG.warning(
                        'legacy key validated but keychain promotion failed: %s',
                        exc,
                    )
                else:
                    if not promoted:
                        _LOG.warning(
                            'legacy key validated but keychain promotion did not complete'
                        )
            self.backend_kind: str = 'sqlcipher'
        elif backend == 'jsonl':
            self._backend = JsonlBackend(config_or_root)
            self.backend_kind = 'jsonl'
        else:
            raise ValueError(
                f"MemoryStore: unsupported backend {backend!r}; "
                "expected 'jsonl' or 'sqlcipher'."
            )
        self._engine = Engine(self)
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._lock_handle = None
        # Home for the installation-wide access lease (see access_lock). None
        # when the caller cannot anchor a home, in which case there is no
        # store for a replacing operation to contend over either.
        self._access_home = _active_store_home_for(config_or_root)
        self.lock_timeout_seconds = max(
            0.0,
            float(getattr(
                config_or_root,
                'lock_timeout_seconds',
                DEFAULT_LOCK_TIMEOUT_SECONDS,
            )),
        )
        self.lock_retry_interval_seconds = max(
            0.001,
            float(getattr(
                config_or_root,
                'lock_retry_interval_seconds',
                DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
            )),
        )

    def close(self) -> None:
        """Release backend-owned database resources."""
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()

    def read_identity_snapshot(self) -> dict[str, object]:
        """Read semantic store identity without exposing key material."""
        reader = getattr(self._backend, "read_identity_snapshot", None)
        if not callable(reader):
            raise RuntimeError(
                "semantic identity is available only for the encrypted store"
            )
        return dict(reader())

    # ------------------------------------------------------------------
    # Public backend handle — forget.py + future migrate verb call into
    # this to dispatch reads/writes without depending on the underlying
    # backend type. Exposed as a property (not a raw attribute) so a
    # later cluster can introduce a dispatching adapter without breaking
    # call sites.
    # ------------------------------------------------------------------

    @property
    def backend(self):
        return self._backend

    def configure_near_duplicate_probe(
        self,
        *,
        threshold: float,
        probe,
    ) -> None:
        """Configure daemon-owned near-duplicate detection without exposing Engine."""
        self._engine._near_dup_enabled = True
        self._engine._near_dup_threshold = float(threshold)
        self._engine._near_dup_probe = probe

    # ------------------------------------------------------------------
    # Path attributes — back-compat; tests and callers access these directly.
    # ------------------------------------------------------------------

    @property
    def memory_dir(self):
        return self._backend.memory_dir

    @property
    def repo_root(self):
        return self._backend.repo_root

    @property
    def records_path(self):
        return self._backend.records_path

    @property
    def events_path(self):
        return self._backend.events_path

    @property
    def edges_path(self):
        return self._backend.edges_path

    @property
    def lock_path(self):
        return self._backend.lock_path

    # ------------------------------------------------------------------
    # Locking — lives here so test patches on store._locked /
    # store._acquire_file_lock_nonblocking intercept every acquisition.
    # ------------------------------------------------------------------

    def _acquire_file_lock_nonblocking(self, handle) -> bool:
        try:
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def _release_file_lock(self, handle) -> None:
        handle.seek(0)
        if os.name == 'nt':
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _locked(self):
        """Serialize this canonical mutation against writers and replacers.

        Two authorities, always in this order. The installation-wide access
        lease comes first: it lives at the home root, outside the store
        directory a restore/import replaces, and is what makes a write either
        complete before the replacement starts or refuse outright instead of
        landing in a window where nothing preserves it. The store lock then
        serializes mutations against each other. Reversing the order between
        two callers would deadlock them.
        """
        if self._access_home is None:
            with self._locked_store():
                yield
            return
        from daecore.memory.access_lock import store_access

        with store_access(
            self._access_home,
            operation='memory write',
            timeout_seconds=self.lock_timeout_seconds,
        ):
            with self._locked_store():
                yield

    @contextmanager
    def _locked_store(self):
        self._backend._ensure_dir()
        with self._thread_lock:
            if self._lock_depth == 0:
                handle = self.lock_path.open('a+b')
                try:
                    if handle.tell() == 0:
                        handle.write(b'\0')
                        handle.flush()
                        os.fsync(handle.fileno())
                    handle.seek(0)
                    deadline = time.monotonic() + self.lock_timeout_seconds
                    while not self._acquire_file_lock_nonblocking(handle):
                        if time.monotonic() >= deadline:
                            raise MemoryStoreLockTimeout(
                                'timed out waiting for memory store lock '
                                f'{self.lock_path} after '
                                f'{self.lock_timeout_seconds:.3f}s'
                            )
                        time.sleep(self.lock_retry_interval_seconds)
                except Exception:
                    handle.close()
                    raise
                self._lock_handle = handle
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0 and self._lock_handle is not None:
                    handle = self._lock_handle
                    self._lock_handle = None
                    try:
                        self._release_file_lock(handle)
                    finally:
                        handle.close()

    # ------------------------------------------------------------------
    # Event passthrough
    # ------------------------------------------------------------------

    @_canonical_store_mutation
    def append_event(self, event: MemoryEvent) -> None:
        with self._locked():
            self._backend._append_event_unlocked(event)

    @_canonical_store_mutation
    def append_event_type(
        self,
        record_id: str,
        event_type: MemoryEventType,
        *,
        created_at=None,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from daecore.time_utils import utc_now
        self.append_event(MemoryEvent(
            record_id=record_id,
            event_type=event_type,
            created_at=created_at or utc_now(),
            reason=reason,
            metadata=dict(metadata or {}),
        ))

    def list_events(self) -> list[MemoryEvent]:
        return self._backend.list_events()

    def list_edges(self) -> list[MemoryEdge]:
        return self._backend.list_edges()

    def pending_projection_records(self, *, limit: int | None = None) -> list[MemoryRecord]:
        reader = getattr(self._backend, 'pending_projection_records', None)
        if not callable(reader):
            return []
        return reader(limit=limit)

    def _snapshot_backend(self, memory_dir: Path, *, recovery_ro: bool = False):
        """Return a same-key encrypted peer for a recovery snapshot.

        This is deliberately store-internal: forget code can create/read a
        standard ``store.enc`` without accepting raw key bytes in its API.
        """
        factory = getattr(self._backend, 'snapshot_backend', None)
        if not callable(factory):
            raise RuntimeError('snapshot backend is available only for encrypted stores')
        return factory(memory_dir, recovery_ro=recovery_ro)

    # ------------------------------------------------------------------
    # Engine delegates
    # ------------------------------------------------------------------

    def get(self, record_id: str) -> MemoryRecord | None:
        return self._engine.get(record_id)

    def predecessors_of(self, record_id: str) -> list[MemoryRecord]:
        """Reverse supersession edge — records superseded BY ``record_id``.

        Reads the durable backend (chain edges are committed at supersede);
        used by bi-temporal ``as_of`` recall to walk a chain backward from a
        head. Returns terminal/superseded rows; never the record itself.
        """
        return self._backend.predecessors_of(record_id)

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        return self._engine.list_records(include_inactive=include_inactive)

    def iter_record_batches(
        self,
        *,
        include_inactive: bool = False,
        batch_size: int = 256,
    ):
        """Yield stable, bounded record windows for bulk readers."""
        yield from self._engine.iter_record_batches(
            include_inactive=include_inactive,
            batch_size=batch_size,
        )

    def intake_pressure(
        self,
        *,
        now=None,
        threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
    ) -> dict[str, Any]:
        return self._engine.intake_pressure(
            now=now, threshold=threshold, window_hours=window_hours,
        )

    @_canonical_store_mutation
    def reinforce_edges(
        self,
        record_ids: list[str],
        *,
        now=None,
        edge_type: MemoryEdgeType = MemoryEdgeType.COACTIVATED,
        weight_delta: float = 1.0,
    ) -> list[MemoryEdge]:
        return self._engine.reinforce_edges(
            record_ids, now=now, edge_type=edge_type, weight_delta=weight_delta,
        )

    @_canonical_store_mutation
    def save_record(
        self,
        record: MemoryRecord,
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> MemoryRecord:
        return self._engine.save_record(record, event_type=event_type, reason=reason)

    @_canonical_store_mutation
    def remember(
        self,
        content: str,
        *,
        tier: MemoryTier | str | None = None,
        source: str = 'agent',
        types: list[str] | None = None,
        confidence: float | None = None,
        tags: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        now=None,
        state: MemoryState = MemoryState.ACTIVE,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        overload_threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        overload_window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
        source_origin: str | None = None,
        _stamped_source: str | None = None,
        scanner_flagged: bool = False,
        scanner_unavailable: bool = False,
        content_type: str | None = None,
        epistemic_class: str | None = None,
        lifecycle_state: str | None = None,
        validation_status: str | None = None,
        action_vector: str | None = None,
        memory_kind: str | None = None,
        zone: str | None = None,
        code_anchors: list[dict[str, Any]] | None = None,
        valid_at=None,
        invalid_at=None,
        observed_at=None,
        superseded_at=None,
        facet_posteriors: dict[str, float] | None = None,
        classifier_version: str | None = None,
        tau_version: str | None = None,
        declared_types: list[str] | None = None,
        workspace_id=_WORKSPACE_UNSET,
        _return_result: bool = False,
    ):
        return self._engine.remember(
            content,
            tier=tier, source=source, types=types,
            confidence=confidence, tags=tags, evidence=evidence,
            now=now, state=state, linked_memory_ids=linked_memory_ids,
            metadata=metadata, content_byte_limit=content_byte_limit,
            overload_threshold=overload_threshold,
            overload_window_hours=overload_window_hours,
            source_origin=source_origin, _stamped_source=_stamped_source,
            scanner_flagged=scanner_flagged, scanner_unavailable=scanner_unavailable,
            content_type=content_type, epistemic_class=epistemic_class,
            lifecycle_state=lifecycle_state, validation_status=validation_status,
            action_vector=action_vector, memory_kind=memory_kind,
            zone=zone, code_anchors=code_anchors,
            valid_at=valid_at, invalid_at=invalid_at,
            observed_at=observed_at, superseded_at=superseded_at,
            facet_posteriors=facet_posteriors,
            classifier_version=classifier_version,
            tau_version=tau_version,
            declared_types=declared_types,
            workspace_id=workspace_id,
            _return_result=_return_result,
        )

    @_canonical_store_mutation
    def activate(
        self,
        record_id: str,
        event_type: MemoryEventType | str,
        *,
        now=None,
        reason: str | None = None,
        coactivated_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        query: str | None = None,
    ) -> MemoryRecord:
        return self._engine.activate(
            record_id, event_type,
            now=now, reason=reason, coactivated_ids=coactivated_ids,
            metadata=metadata, query=query,
        )

    @_canonical_store_mutation
    def activate_many(
        self,
        record_ids: list[str],
        event_type: MemoryEventType | str,
        *,
        now=None,
        reason: str | None = None,
        coactivate_all: bool = False,
    ) -> list[MemoryRecord]:
        return self._engine.activate_many(
            record_ids, event_type,
            now=now, reason=reason, coactivate_all=coactivate_all,
        )

    @_canonical_store_mutation
    def update_many(
        self,
        records_to_update: list[MemoryRecord],
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> None:
        self._engine.update_many(
            records_to_update, event_type=event_type, reason=reason,
        )

    @_canonical_store_mutation
    def patch_matching_under_lock(self, **kwargs) -> dict:
        """Delegate to the engine's atomic predicate-patch (see engine)."""
        return self._engine.patch_matching_under_lock(**kwargs)
