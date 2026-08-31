"""Local generated-memory store for Daecore — public facade."""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.memory.backend_errors import (
    DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.engine import (
    _PRODUCER_HISTORY_CAP,
    DEFAULT_OVERLOAD_THRESHOLD,
    DEFAULT_OVERLOAD_WINDOW_HOURS,
    Engine,
)
from daecore.memory.lifecycle import TierMode
from daecore.memory.location import (
    GLOBAL_MEMORY_STORE_ID,
    resolve_memory_store_location,
)
from daecore.memory.remember import RememberWriteResult
from daecore.memory.schema import (
    MemoryEdge,
    MemoryEvent,
    MemoryRecord,
)
from daecore.memory.sqlcipher_backend import SqlcipherBackend
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope

if TYPE_CHECKING:
    from daecore.memory.facet_restamp import FacetRestamp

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
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'EcsRequiredButUnavailableError',
    '_PRODUCER_HISTORY_CAP',
    'DEFAULT_OVERLOAD_THRESHOLD',
    'DEFAULT_OVERLOAD_WINDOW_HOURS',
    'GLOBAL_MEMORY_STORE_ID',
    '_resolve_memory_store_key',
]


class EcsRequiredButUnavailableError(RuntimeError):
    """The mandatory encrypted store cannot resolve its governed key."""


class StoreNotProvisionedError(RuntimeError):
    """Read-only construction found no store to open (``create=False``).

    Raised by :func:`_resolve_memory_store_key` when a caller constructs
    ``MemoryStore(config, create=False)`` and the installation-global
    ``store.enc`` does not yet exist. Read-only/probe callers catch this and
    treat the store as absent, so observation never seals a key or creates a
    fresh encrypted authority.
    """


def _active_store_home_for(config_or_root) -> Path | None:
    """Derive the home guarded before the encrypted store is constructed."""
    try:
        return resolve_memory_store_location(config_or_root).home
    except TypeError:
        return None


def ensure_master_key_provisioned(config_or_root) -> None:
    """Provision the home's single master key under the store's minting rules.

    A fresh home mints once (domain-authority scoped); a home with any
    provisioned material resolves get-only. The index build calls this BEFORE
    its first index open: the index key derives get-only from the same master,
    so resolving the index key first would cache a machine-derived key while
    the mid-build store bootstrap seals a strong-backend master — one home,
    two keys, and the next process cannot open the index it just built.
    """
    _resolve_memory_store_key(config_or_root, create=True)


def _resolve_memory_store_key(
    config_or_root, *, create: bool = True,
) -> tuple[Path, bytes]:
    """Resolve the canonical directory and mandatory domain-separated key.

    The memory key uses a fixed cryptographic domain matching the existing
    ``projects/default`` store. No caller-controlled project/workspace value
    participates in path or key selection.
    """
    location = resolve_memory_store_location(config_or_root)
    home = location.home
    from daecore.paths import retired_plaintext_memory_residues
    from daecore.security import sqlcipher_keystore as _keystore

    plaintext_residues = retired_plaintext_memory_residues(home)
    if plaintext_residues:
        raise EcsRequiredButUnavailableError(
            "retired plaintext memory artifacts exist: "
            + ", ".join(str(path) for path in plaintext_residues)
            + "; the current runtime opens only the encrypted canonical store"
        )

    memory_store_dir = location.store_dir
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
        # (store_exists=False) still mints normally.
        effective_create = create and not store_exists
        verdict = None
        if effective_create:
            # A master key may already be provisioned before the first memory
            # row or store file exists (install and the index bootstrap both do
            # this). Resolve that key get-only first. Treating an absent
            # store.enc as proof that no key exists needlessly asks an offline
            # read/build path for mutation authority and can mint over a
            # deliberately pre-provisioned authority.
            try:
                existing = _keystore.resolve_key(
                    config=config_or_root,
                    encryption_required=True,
                    create=False,
                    existing_store=False,
                )
            except _keystore.KeystoreUnavailableError:
                existing = None
            if (
                existing is not None
                and existing.key is not None
                and existing.backend in {
                    _keystore.KeystoreBackend.TPM,
                    _keystore.KeystoreBackend.OS_KEYCHAIN,
                }
            ):
                # Only persisted secure backends prove that installation key
                # material predates the store. MACHINE_DERIVED is recomputed
                # on every get-only call, so accepting it here would bypass
                # the authorized provisioning path on every fresh weak-key
                # development home.
                verdict = existing
        if effective_create and verdict is None:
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
        elif verdict is None:
            verdict = _keystore.resolve_key(
                config=config_or_root,
                encryption_required=True,
                create=False,
                existing_store=store_exists,
            )
    except Exception as exc:
        raise EcsRequiredButUnavailableError(
            f"mandatory encrypted memory at {home} cannot resolve its key: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if verdict.key is None:
        raise EcsRequiredButUnavailableError(
            f"mandatory encrypted memory at {home} received no key "
            f"(backend={verdict.backend.value}, warning={verdict.warning!r})"
        )
    memory_key = derive_memory_key(verdict.key)
    return memory_store_dir, memory_key


class MemoryStore:
    """Public facade over the installation-global encrypted memory store.

    Owns the file lock so that test patches on ``store._locked`` or
    ``store._acquire_file_lock_nonblocking`` intercept every lock acquisition
    initiated by the engine or maintenance helpers.
    """

    def __init__(
        self,
        config_or_root,
        *,
        encryption_key: bytes | None = None,
        create: bool = True,
        recovery_ro: bool = False,
    ) -> None:
        """Open the canonical SQLCipher store.

        ``create=False`` is an OPEN-EXISTING mode for read-only / probe callers:
        if the installation-global encrypted store is not yet provisioned,
        construction raises :class:`StoreNotProvisionedError` instead of sealing
        a key and creating a fresh ``store.enc``.

        ``recovery_ro=True`` is a stronger, orthogonal read-only mode for
        callers (export, backup verification) that must be able to READ a
        store whose home has been refused for ACTIVE use by
        :func:`daecore.storage.fs_safety.ensure_active_store_fs` (e.g. a
        cloud-synced or network path). When set: the active filesystem
        guard is skipped entirely, key resolution is forced GET-ONLY
        (never mints, regardless of ``create``), and the connection opens with
        ``mode='recovery-ro'`` (read-only URI, ``query_only=ON``, no WAL,
        never creates). ``encryption_key`` is an explicit test/recovery
        injection; ordinary callers resolve the governed master key and derive
        the fixed memory-store key.

        Tier-1 invariant: the lock at ``MemoryStore._locked`` is the
        single coordination point for multi-write transactions. SQLCipher's
        internal WAL handles sub-statement serialization but never replaces
        the store-level lock.
        """
        injected_encryption_key = encryption_key is not None
        location = resolve_memory_store_location(config_or_root)
        active_home = _active_store_home_for(config_or_root)
        if active_home is not None and not recovery_ro:
            from daecore.setup.fs_probe import read_virtualization_ack
            from daecore.storage.fs_safety import ensure_active_store_fs

            ack_present = read_virtualization_ack() is not None
            ensure_active_store_fs(active_home, ack_present=ack_present)

        store_dir = location.store_dir
        if encryption_key is None:
            resolve_create = False if recovery_ro else create
            store_dir, encryption_key = _resolve_memory_store_key(
                config_or_root, create=resolve_create,
            )
        elif not create and not (store_dir / 'store.enc').exists():
            raise StoreNotProvisionedError(str(store_dir))
        self._backend = SqlcipherBackend(
            store_dir,
            encryption_key,
            mode='recovery-ro' if recovery_ro else 'active',
            repo_root=location.repo_root,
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
        if (
            not recovery_ro
            and not injected_encryption_key
            and getattr(config_or_root, 'memory_root', None) is not None
        ):
            self._converge_erasure_before_use(config_or_root)

    def _converge_erasure_before_use(self, config) -> None:
        """Apply durable erasure state before this live store escapes."""

        from daecore.memory.erasure_ledger import erasure_ledger_path

        if self._access_home is None or not erasure_ledger_path(
            self._access_home
        ).exists():
            return
        from daecore.memory.forget import (
            due_forget_mutation_unit,
            ensure_erasure_ready,
            erasure_convergence_required,
        )

        if not erasure_convergence_required(config, store=self):
            return
        with due_forget_mutation_unit() as admitted:
            if not admitted:
                raise MemoryStoreWriteError(
                    'permanent erasure state cannot converge while content '
                    'mutation is paused'
                )
            ensure_erasure_ready(config, store=self)

    def close(self) -> None:
        """Release backend-owned database resources."""
        self._backend.close()

    def read_identity_snapshot(self) -> dict[str, object]:
        """Read semantic store identity without exposing key material."""
        return dict(self._backend.read_identity_snapshot())

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent encrypted snapshot without exposing the key."""
        return self._backend.backup_to(destination)

    # ------------------------------------------------------------------
    # Public backend handle for atomic store operations and projection workers.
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
    # Canonical encrypted-store paths.
    # ------------------------------------------------------------------

    @property
    def memory_dir(self):
        return self._backend.memory_dir

    @property
    def repo_root(self):
        return self._backend.repo_root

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

    def list_events(self) -> list[MemoryEvent]:
        return self._backend.list_events()

    def list_edges(self) -> list[MemoryEdge]:
        return self._backend.list_edges()

    def subject_events_for_record(self, record_id: str) -> list[MemoryEvent]:
        """Index-served read of the events this record is the SUBJECT of."""
        return self._backend.subject_events_for_record(record_id)

    def edges_for_record(self, record_id: str) -> list[MemoryEdge]:
        """Indexed read of retained topology touching one record."""
        return self._backend.edges_for_record(record_id)

    def pending_projection_records(self, *, limit: int | None = None) -> list[MemoryRecord]:
        """Pending-upsert records for the composed-recall canonical union.

        A live ``MemoryStore`` cannot reach this method until its constructor
        has synchronously applied every due request and reconciled the
        ledger's generation with the canonical store. A merely pending
        request does not suppress unrelated projection rows, while a missing,
        unreadable, or rolled-back authority prevents construction entirely.
        """
        return self._backend.pending_projection_records(limit=limit)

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
    def remember(
        self,
        content: str,
        *,
        producer_id: str = 'agent',
        content_types: list[str] | None = None,
        tags: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        now=None,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        overload_threshold: int = DEFAULT_OVERLOAD_THRESHOLD,
        overload_window_hours: float = DEFAULT_OVERLOAD_WINDOW_HOURS,
        content_type: str | None = None,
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
        workspace_id: str | None = None,
        _defer_visibility: bool = False,
        _allow_near_duplicate: bool = True,
        _required_inactive_metadata: dict[str, Any] | None = None,
    ) -> RememberWriteResult:
        return self._engine.remember(
            content,
            producer_id=producer_id, content_types=content_types,
            tags=tags, evidence=evidence,
            now=now,
            linked_memory_ids=linked_memory_ids,
            metadata=metadata, content_byte_limit=content_byte_limit,
            overload_threshold=overload_threshold,
            overload_window_hours=overload_window_hours,
            content_type=content_type,
            zone=zone, code_anchors=code_anchors,
            valid_at=valid_at, invalid_at=invalid_at,
            observed_at=observed_at, superseded_at=superseded_at,
            facet_posteriors=facet_posteriors,
            classifier_version=classifier_version,
            tau_version=tau_version,
            declared_types=declared_types,
            workspace_id=workspace_id,
            _defer_visibility=_defer_visibility,
            _allow_near_duplicate=_allow_near_duplicate,
            _required_inactive_metadata=_required_inactive_metadata,
        )

    @_canonical_store_mutation
    def set_tier_mode(
        self,
        record_id: str,
        mode: TierMode | str,
        *,
        now=None,
        reason: str | None = None,
    ) -> MemoryRecord:
        return self._engine.set_tier_mode(
            record_id, mode, now=now, reason=reason,
        )

    def delivered_queries_for(
        self,
        record_id: str,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Retained delivered-query occurrences naming ``record_id``."""
        return self.backend.query_occurrences_for_record(record_id, limit=limit)

    def delivered_query_count_for(self, record_id: str) -> int:
        """Exact retained delivered-query count naming ``record_id``."""
        return self.backend.query_occurrence_count_for_record(record_id)

    def delivered_query(self, occurrence_id: str) -> dict[str, Any] | None:
        """One retained delivered-query occurrence with its result links."""
        return self.backend.query_occurrence(occurrence_id)

    @_canonical_store_mutation
    def settle_delivery(
        self,
        *,
        receipt_id: str,
        occurrence: dict[str, Any],
        links: list[dict[str, Any]],
        withdrawn_source_ids: set[str] | None = None,
        now=None,
    ) -> dict[str, Any]:
        """Commit one acknowledged delivery (evidence + credit) atomically."""
        return self._engine.settle_delivery(
            receipt_id=receipt_id,
            occurrence=occurrence,
            links=links,
            withdrawn_source_ids=withdrawn_source_ids,
            now=now,
        )

    @_canonical_store_mutation
    def apply_facet_restamps(
        self,
        changes: list[FacetRestamp],
        *,
        now: datetime,
    ) -> int:
        """Commit one bulk classifier re-stamp atomically; return the count.

        ``changes`` is a sequence of
        :class:`~daecore.memory.facet_restamp.FacetRestamp` values: memory-owned
        facet evidence (record id, thresholded content types, posterior map,
        classifier version, threshold version) already produced outside this
        lock. Every changed record, its ``RESTAMPED`` event, and its projection
        obligation commit together or not at all. The offline replacement
        authority is required because its fence keeps the classified content
        stable until the in-lock commit.
        """
        require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
        return self._engine.apply_facet_restamps(changes, now=now)
