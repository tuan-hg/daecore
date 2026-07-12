"""Local generated-memory store for Daecore — public facade."""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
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
from daecore.memory.migrations.migration import merge_from as _merge_from
from daecore.memory.migrations.migration import migrate_per_repo_memory_if_needed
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

_LOG = logging.getLogger(__name__)

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

__all__ = [
    'MemoryStore',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'EcsRequiredButUnavailableError',
    'migrate_per_repo_memory_if_needed',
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
    ``MemoryStore(config, create=False)`` and the routed project's ``store.enc``
    does not yet exist. Read-only / probe callers (reconcile planning, doctor,
    ``update --check``) catch this and treat the store as absent, so a probe on a
    home whose routed project is unprovisioned never seals a key or creates a
    fresh encrypted store — closing the gap where a home-scoped presence probe
    read "present" while the project-scoped constructor would have provisioned a
    DIFFERENT (routed) project.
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


DEFAULT_PROJECT_ID = 'default'
"""Per-home default project id for the single-project layout.

The canonical encrypted layout is ``<home>/projects/<id>/store.enc``.
When no explicit ``--project`` flag was passed to migrate (the common
single-project case), the verb uses this id and the auto-route helper
opens the matching directory. The bare directory name is also the
HKDF salt for :func:`derive_project_key`, so the convention is
consistent across migrate (write), auto-route (read), export/import
(round-trip), and doctor (integrity probe).
"""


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


def _resolve_project_dir_for_auto_route(home: Path, config_or_root) -> Path:
    """Pick the per-project directory the auto-route helper should open.

    Canonical layout is ``<home>/projects/<id>/store.enc``. Resolution
    order (highest priority first):

    1. An explicit project id: a ``project_id`` attribute on an explicitly-
       passed object, else the ``DAECORE_PROJECT_ID`` environment variable.
       (The standard loaded Config no longer carries ``project_id`` — the
       corpus axis renamed it to ``workspace_id`` — so the env var is the live
       operator knob for the memory-store ECS project.)
    2. Auto-resolve: walk ``<home>/projects/`` for dirs containing
       ``store.enc``. Exactly one found → return it. Zero found → lazy
       target ``<home>/projects/<DEFAULT_PROJECT_ID>/``.  More than one
       found → raise :class:`EcsRequiredButUnavailableError`; the caller
       must supply an explicit project id via option 1.

    The bare directory name is what gets fed into HKDF as the salt,
    so the path returned here uniquely determines the project_key
    derivation downstream — same convention migrate, export/import,
    and doctor each use.
    """
    projects_root = home / 'projects'

    # Explicit project id — highest priority, overrides auto-resolve
    # regardless of how many stores exist on disk.
    explicit_id = (getattr(config_or_root, 'project_id', None) or None) \
        or (os.environ.get('DAECORE_PROJECT_ID') or None)
    if explicit_id:
        return projects_root / explicit_id

    # Auto-resolve: collect all project dirs that already have a store.
    candidates: list[Path] = []
    if projects_root.is_dir():
        for project_dir in sorted(projects_root.iterdir()):
            if not project_dir.is_dir():
                continue
            if (project_dir / 'store.enc').is_file():
                candidates.append(project_dir)

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        ids = ', '.join(p.name for p in candidates)
        raise EcsRequiredButUnavailableError(
            f"Multiple per-project stores found under {projects_root} "
            f"({ids}). Auto-routing is ambiguous with more than one "
            f"store.enc present. Pass an explicit project via the "
            f"DAECORE_PROJECT_ID environment variable to resolve the ambiguity."
        )

    # Zero candidates — lazy target: project dir will be created on
    # first write, matching migrate-to-encrypted default behaviour.
    return projects_root / DEFAULT_PROJECT_ID


def _load_ecs_marker_and_resolve_key(
    config_or_root, *, create: bool = True,
) -> tuple[Path, bytes, bool] | None:
    """Return ``(project_dir, project_key)`` when ECS encryption is required.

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

    Project-key derivation uses the BARE PROJECT DIRECTORY NAME as the
    HKDF salt (``project_key = HKDF(master, salt, info)``). The
    convention matches what migrate-to-encrypted writes, what
    export/import use for round-trip, and what doctor uses for its
    page-integrity probe. The bare name survives home directory
    relocation without rekeying every project store.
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
    # path is fail-closed from here on. Resolve the routed project dir FIRST
    # (pure path logic, no key material) so a read-only construction can bail
    # before touching the keystore.
    project_dir = _resolve_project_dir_for_auto_route(home, config_or_root)
    store_exists = (project_dir / 'store.enc').exists()
    if not create and not store_exists:
        # Read-only construction against a not-yet-provisioned project: do NOT
        # resolve a key (which seals/mints material) and do NOT create the
        # store. Signal "nothing to open" so the caller reads it as absent.
        raise StoreNotProvisionedError(str(project_dir))
    from daecore.security.keys import derive_project_key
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
        verdict = _keystore.resolve_key(
            config=config_or_root,
            encryption_required=True,
            create=effective_create,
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
    project_key = derive_project_key(verdict.key, project_dir.name)
    return project_dir, project_key, bool(getattr(verdict, 'legacy_source', False))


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
    """File-backed generated memory store.

    ``records.jsonl`` is the materialized current state; ``events.jsonl`` is
    append-only activation/resolution history. This layer never edits canonical
    source docs.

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
        if the auto-routed project's encrypted store is not yet provisioned,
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
        ``encryption_key`` (the bare ``MemoryStore(config)`` pattern used
        by 25+ existing call sites), the constructor consults the
        per-home ECS marker file
        ``<home>/.daecore_ecs_enabled``. Marker present → resolve the
        master key via :func:`security.sqlcipher_keystore.resolve_key`,
        derive a project key via HKDF, route to ``SqlcipherBackend``.
        Marker absent → fall through to ``JsonlBackend`` exactly as the
        2226 pre-ECS baseline did. The marker is written by
        ``daecore store encrypt --no-dry-run`` and only after the
        migration verifies clean, so no live home enters sqlcipher mode
        without an operator-driven migration.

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
        # explicit caller that passes either argument bypass this path
        # entirely, preserving the 2226-test baseline byte-for-byte on
        # homes that have not migrated. The helper raises
        # :class:`EcsRequiredButUnavailableError` when the marker is
        # present but the keystore cannot deliver a key — see its
        # docstring for the fail-closed rationale.
        auto_project_dir: Path | None = None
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
                auto_project_dir, encryption_key, auto_legacy_source = auto
                backend = 'sqlcipher'

        if backend == 'sqlcipher':
            if encryption_key is None:
                raise ValueError(
                    "MemoryStore(backend='sqlcipher') requires an encryption_key "
                    "(32 bytes). Resolve via security.sqlcipher_keystore.resolve_key "
                    "then derive the per-project key via HKDF before construction."
                )
            # When auto-routing fired, the helper picked the project
            # directory under <home>/projects/<id>/ to match the layout
            # migrate-to-encrypted writes. When the caller passed an
            # explicit encryption_key, fall back to JsonlBackend's
            # path-resolution so the explicit-sqlcipher path still
            # routes under the (unmigrated) <home>/memory/ root — that
            # branch is exercised only by migrate-internal composition
            # and a handful of explicit tests, neither of which writes
            # under <home>/projects/.
            jsonl_helper = JsonlBackend(config_or_root)
            backend_root = (
                auto_project_dir
                if auto_project_dir is not None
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
                # the keychain.
                self._backend._connection()
                try:
                    from daecore.security.keychain_common import promote_legacy_key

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

    def append_event(self, event: MemoryEvent) -> None:
        with self._locked():
            self._backend._append_event_unlocked(event)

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

    def save_record(
        self,
        record: MemoryRecord,
        *,
        event_type: MemoryEventType | None = None,
        reason: str | None = None,
    ) -> MemoryRecord:
        return self._engine.save_record(record, event_type=event_type, reason=reason)

    def remember(
        self,
        content: str,
        *,
        tier: MemoryTier | str | None = None,
        source: str = 'agent',
        types: list[str] | None = None,
        scope: str | None = None,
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
    ) -> MemoryRecord:
        return self._engine.remember(
            content,
            tier=tier, source=source, types=types,
            scope=scope, confidence=confidence, tags=tags, evidence=evidence,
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
        )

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

    def merge_from(
        self,
        other: MemoryStore,
        *,
        source_scope: str | None = None,
        now=None,
    ) -> dict[str, int]:
        return _merge_from(self, other, source_scope=source_scope, now=now)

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

    def patch_matching_under_lock(self, **kwargs) -> dict:
        """Delegate to the engine's atomic predicate-patch (see engine)."""
        return self._engine.patch_matching_under_lock(**kwargs)
