"""Local generated-memory store for Daecore — public facade."""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.canonical.errors import (
    DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    MemoryStoreIntegrityError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.location import (
    GLOBAL_MEMORY_STORE_ID,
    resolve_memory_store_location,
)
from daecore.memory.engine import (
    _PRODUCER_HISTORY_CAP,
    Engine,
)
from daecore.memory.inventory import empty_counts as empty_inventory_counts
from daecore.memory.records.lifecycle import TierMode
from daecore.memory.records.remember import RememberWriteResult
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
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
    'empty_inventory_counts',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'EcsRequiredButUnavailableError',
    '_PRODUCER_HISTORY_CAP',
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
    from daecore.security.key_material import (
        bootstrap_master,
        derive_memory_key,
        resolve_master,
    )
    try:
        # An existing store never mints. ``bootstrap_master`` refuses to mint
        # over a home that already holds a provider record or encrypted
        # artifacts, and admits its mutation operation only on the branch that
        # actually provisions — so a provider that became usable after the
        # store was sealed can never win and strand it, and an ordinary read
        # never claims mutation authority.
        if create and not store_exists:
            master = bootstrap_master(config=config_or_root, home=home)
        else:
            master = resolve_master(config=config_or_root, home=home)
    except Exception as exc:
        raise EcsRequiredButUnavailableError(
            f"mandatory encrypted memory at {home} cannot resolve its key: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    memory_key = derive_memory_key(master.key)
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
        :func:`daecore.storage.database.ensure_active_store_fs` (e.g. a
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
            from daecore.storage.database import ensure_active_store_fs, read_virtualization_ack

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
        self._similar_memory_scope = nullcontext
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
            try:
                self._converge_erasure_before_use(config_or_root)
            except BaseException as exc:
                # The caller never receives this object. Its exception can
                # retain the backend through a traceback during rollback.
                try:
                    self.close()
                except Exception as cleanup_error:  # noqa: BLE001 - preserve the construction failure
                    exc.add_note(f'memory store cleanup failed: {cleanup_error}')
                raise

    def _converge_erasure_before_use(self, config) -> None:
        """Apply durable erasure state before this live store escapes."""

        from daecore.memory.canonical.erasure_ledger import erasure_ledger_path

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

    def configure_similar_memory_probe(
        self,
        *,
        threshold: float,
        probe,
        write_scope=nullcontext,
    ) -> None:
        """Configure optional similarity hints using the daemon's warm searcher.

        The scope may yield cleanup for its temporary hint. Direct failures
        leave through that scope; an enclosing mutation retains the cleanup
        until its durable outcome is known.
        """
        self._engine._similar_memory_enabled = True
        self._engine._similar_memory_threshold = float(threshold)
        self._engine._similar_memory_probe = probe
        self._similar_memory_scope = write_scope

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
    def _locked(self, *, timeout_seconds: float | None = None):
        """Serialize this canonical mutation against writers and replacers.

        Two authorities, always in this order. The installation-wide access
        lease comes first: it lives at the home root, outside the store
        directory a restore/import replaces, and is what makes a write either
        complete before the replacement starts or refuse outright instead of
        landing in a window where nothing preserves it. The store lock then
        serializes mutations against each other. Reversing the order between
        two callers would deadlock them.
        """
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds

        def remaining():
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        if self._access_home is None:
            with self._locked_store(timeout_seconds=remaining()):
                yield
            return
        from daecore.memory.canonical.access_lock import store_access

        with store_access(
            self._access_home,
            operation='memory write',
            timeout_seconds=self.lock_timeout_seconds if deadline is None else remaining(),
        ):
            with self._locked_store(timeout_seconds=remaining()):
                yield

    @contextmanager
    def _locked_store(self, *, timeout_seconds: float | None = None):
        self._backend._ensure_dir()
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        if not self._thread_lock.acquire(timeout=-1 if timeout_seconds is None else timeout_seconds):
            raise MemoryStoreLockTimeout('timed out waiting for the in-process memory writer')
        try:
            if deadline is None:
                deadline = time.monotonic() + self.lock_timeout_seconds
            if self._lock_depth == 0:
                handle = self.lock_path.open('a+b')
                try:
                    if handle.tell() == 0:
                        handle.write(b'\0')
                        handle.flush()
                        os.fsync(handle.fileno())
                    handle.seek(0)
                    while not self._acquire_file_lock_nonblocking(handle):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise MemoryStoreLockTimeout(f'timed out waiting for memory store lock {self.lock_path}')
                        time.sleep(min(self.lock_retry_interval_seconds, remaining))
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
        finally:
            self._thread_lock.release()

    def list_events(self) -> list[MemoryEvent]:
        return self._backend.list_events()

    def subject_events_for_record(self, record_id: str) -> list[MemoryEvent]:
        """Index-served read of the events this record is the SUBJECT of."""
        return self._backend.subject_events_for_record(record_id)

    def subject_events_for_records(
        self, record_ids: Iterable[str],
    ) -> dict[str, list[MemoryEvent]]:
        """One index-served read of the events each record is the SUBJECT of."""
        return self._backend.subject_events_for_records(record_ids)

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
        used by ``as_of`` recall to walk a chain backward from a head. Retained
        events and receipt boundaries determine historical availability.
        Returns terminal/superseded rows; never the record itself.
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

    @_canonical_store_mutation
    def remember(
        self,
        content: str,
        *,
        producer_id: str = 'agent',
        content_types: list[str] | None = None,
        evidence: dict[str, Any] | None = None,
        now=None,
        linked_memory_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        content_type: str | None = None,
        facet_posteriors: dict[str, float] | None = None,
        classifier_version: str | None = None,
        tau_version: str | None = None,
        declared_types: list[str] | None = None,
        workspace_id: str | None = None,
        client: str | None = None,
        model: str | None = None,
        session: str | None = None,
        citations: tuple[Any, ...] = (),
        corpus_resolver: Any | None = None,
        _pending_winner_for: str | None = None,
    ) -> RememberWriteResult:
        from daecore.memory.canonical.retry_outcomes import current_invocation

        # The scope catches a failed direct write. An MCP write joins its
        # caller's transaction, which can still roll back after this method
        # returns; its owner retains the same cleanup until the final commit.
        with self._similar_memory_scope() as discard_hint:
            invocation = current_invocation(self._backend)
            if invocation is not None and discard_hint is not None:
                invocation.on_rollback(discard_hint)
            return self._engine.remember(
                content,
                producer_id=producer_id, content_types=content_types,
                evidence=evidence,
                now=now,
                linked_memory_ids=linked_memory_ids,
                metadata=metadata, content_byte_limit=content_byte_limit,
                content_type=content_type,
                facet_posteriors=facet_posteriors,
                classifier_version=classifier_version,
                tau_version=tau_version,
                declared_types=declared_types,
                workspace_id=workspace_id,
                client=client,
                model=model,
                session=session,
                citations=citations,
                corpus_resolver=corpus_resolver,
                _pending_winner_for=_pending_winner_for,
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

    def has_records(self) -> bool:
        """Whether any memory identity exists, without decoding record bodies."""
        return self.backend.has_records()

    def delivered_query_count_for(self, record_id: str) -> int:
        """Exact retained delivered-query count naming ``record_id``."""
        return self.backend.query_occurrence_count_for_record(record_id)

    def delivered_query(self, occurrence_id: str) -> dict[str, Any] | None:
        """One retained delivered-query occurrence with its result links."""
        return self.backend.query_occurrence(occurrence_id)

    @_canonical_store_mutation
    def record_return(
        self,
        *,
        response_id: str,
        occurrence: dict[str, Any],
        links: list[dict[str, Any]],
        withdrawn_source_ids: set[str] | None = None,
        now=None,
    ) -> dict[str, Any]:
        """Commit one completed response write (evidence + credit) atomically."""
        return self._engine.record_return(
            response_id=response_id,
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

    @_canonical_store_mutation
    def update_citations(
        self,
        record_id: str,
        *,
        citations_revision: str,
        add: tuple[Any, ...] = (),
        remove: tuple[str, ...] = (),
        corpus_resolver: Any | None = None,
        client: str | None = None,
        model: str | None = None,
        session: str | None = None,
        now=None,
    ) -> dict[str, Any]:
        """Edit one current owned memory's citations; see the engine owner."""
        return self._engine.update_citations(
            record_id, citations_revision=citations_revision, add=add, remove=remove,
            corpus_resolver=corpus_resolver, client=client, model=model, session=session, now=now,
        )

    @_canonical_store_mutation
    def complete_classification(self, item, stamps, *, now=None, worker_backend=None) -> str:
        """Finish one queued classification stage; see the engine owner."""
        return self._engine.complete_classification(item, stamps, now=now, worker_backend=worker_backend)
