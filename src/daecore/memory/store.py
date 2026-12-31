"""Public interface to the local memory store."""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._exclusive_lock import lock_contended
from daecore.memory.canonical._import_history import ImportHistory
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.errors import (
    DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
    DEFAULT_LOCK_TIMEOUT_SECONDS,
    MemoryStoreIntegrityError,
    MemoryStoreLockError,
    MemoryStoreLockTimeout,
    MemoryStoreWriteError,
)
from daecore.memory.canonical.location import (
    GLOBAL_MEMORY_STORE_ID,
    resolve_memory_store_location,
)
from daecore.memory.citation_updates import update_citations
from daecore.memory.inventory import empty_counts as empty_inventory_counts
from daecore.memory.records.authorship import UNATTRIBUTED, MemoryAuthor
from daecore.memory.records.remember import ReadoptionIntent, RememberWriteResult
from daecore.memory.records.revisions import ObservedMemory
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.memory.writes import MemoryWriter
from daecore.operations.context import current_operation_context
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.request_deadline import wait_allowance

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


def _writer_name() -> str:
    """The running operation in words, so a waiter and health can name the holder."""
    context = current_operation_context()
    if context is None or context.descriptor.operation_type == _DIRECT_STORE_MUTATION:
        return 'memory write'
    return context.descriptor.operation_type.removeprefix('daecore.').replace('.', ' ').replace('_', ' ')


if os.name == 'nt':
    import msvcrt
else:
    import fcntl

__all__ = [
    'MemoryStore',
    'ImportHistory',
    'empty_inventory_counts',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'EcsRequiredButUnavailableError',
    'GLOBAL_MEMORY_STORE_ID',
    'resolve_store_key',
]


class EcsRequiredButUnavailableError(RuntimeError):
    """The mandatory encrypted store cannot resolve its governed key."""


class StoreNotProvisionedError(RuntimeError):
    """Opening an absent store with create=False must never provision its key or database."""


def ensure_master_key_provisioned(config) -> None:
    """Resolve or create the shared master key before the first index open can cache a fallback."""
    resolve_store_key(config, create=True)


def resolve_store_key(
    config, *, create: bool = True,
) -> tuple[Path, bytes]:
    """Select the installation's memory key, without provisioning for reads or existing stores."""
    location = resolve_memory_store_location(config)
    home = location.home

    memory_store_dir = location.store_dir
    store_exists = file_probe.path_exists(memory_store_dir / 'store.enc')
    if not create and not store_exists:
        raise StoreNotProvisionedError(str(memory_store_dir))
    from daecore.security.key_material import (
        bootstrap_master,
        derive_memory_key,
        resolve_master,
    )
    try:
        if store_exists:
            master = resolve_master(config=config, home=home)
        else:
            master = bootstrap_master(config=config, home=home)
    except Exception as exc:
        raise EcsRequiredButUnavailableError(
            f"mandatory encrypted memory at {home} cannot resolve its key: "
            f"{exception_text.reason(exc)}"
        ) from exc
    memory_key = derive_memory_key(master.key)
    return memory_store_dir, memory_key


class MemoryStore:
    """Serialize canonical writes and keep recovery reads independent from active writers."""

    def __init__(
        self,
        config,
        *,
        encryption_key: bytes | None = None,
        create: bool = True,
        recovery_ro: bool = False,
        after_planned_stop: bool = False,
    ) -> None:
        """Open canonical memory. Recovery reads never provision a key or open a writable connection."""
        injected_encryption_key = encryption_key is not None
        location = resolve_memory_store_location(config)
        self._database = self._open_database(config, location, encryption_key, create, recovery_ro, after_planned_stop)
        self._writer = MemoryWriter(self)
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._lock_handle = None
        self._access_home = location.home
        self.authority_config = config
        # Callers that inject a key already own the exclusion checks.
        self._check_exclusions_on_write = not recovery_ro and not injected_encryption_key
        # Even memory-only configurations must check the retained source snapshot.
        self.correction_index_path = Path(getattr(config, 'index_path', location.home / 'index.db'))
        self.lock_timeout_seconds = max(0.0, float(getattr(config, 'lock_timeout_seconds', DEFAULT_LOCK_TIMEOUT_SECONDS)))
        self.lock_retry_interval_seconds = max(
            0.001, float(getattr(config, 'lock_retry_interval_seconds', DEFAULT_LOCK_RETRY_INTERVAL_SECONDS)))
        if self._check_exclusions_on_write:
            try:
                self._converge_erasure_before_use(config)
            except BaseException as exc:
                # The caller never receives this object, but a traceback can keep the database open.
                try:
                    self.close()
                except Exception as cleanup_error:  # noqa: BLE001 - preserve the construction failure
                    exc.add_note(f'memory store cleanup failed: {cleanup_error}')
                raise

    def _open_database(self, config, location, encryption_key, create, recovery_ro, after_planned_stop):
        if not recovery_ro:
            from daecore.storage.database import ensure_active_store_fs, read_virtualization_ack

            ensure_active_store_fs(location.home, ack_present=read_virtualization_ack() is not None)
        store_dir = location.store_dir
        if encryption_key is None:
            store_dir, encryption_key = resolve_store_key(config, create=create and not recovery_ro)
        elif not create and not file_probe.path_exists(store_dir / 'store.enc'):
            raise StoreNotProvisionedError(str(store_dir))
        stopped = None
        if after_planned_stop:
            from daecore.memory.canonical import planned_stop

            stopped = planned_stop.take(store_dir / 'store.enc')
        return CanonicalDatabase(store_dir, encryption_key, mode='recovery-ro' if recovery_ro else 'active',
                                 repo_root=location.repo_root, writer_lock=self._locked, stopped=stopped)

    def _converge_erasure_before_use(self, config) -> None:
        """Apply durable erasure state before this live store escapes."""

        from daecore.memory.forget import (
            due_forget_mutation_unit,
            ensure_erasure_ready,
            erasure_convergence_required,
        )

        if not erasure_convergence_required(config, store=self):
            return
        self._database.finish_check()
        with due_forget_mutation_unit() as admitted:
            if not admitted:
                raise MemoryStoreWriteError(
                    'permanent erasure state cannot converge while content '
                    'mutation is paused'
                )
            ensure_erasure_ready(config, store=self)

    def close(self) -> None:
        """Release database-owned database resources."""
        self._database.close()

    @property
    def check_owed(self) -> bool:
        """Whether this store is being read before its own process has checked every row."""
        return self._database.check_owed

    def abandon_check(self) -> None:
        """Let a stopping service leave a check unfinished; its next start then checks first."""
        self._database.abandon_check()

    def finish_check(self) -> None:
        """Wait until every row is checked, for no longer than the current tool call may wait."""
        try:
            self._database.finish_check(timeout_seconds=wait_allowance())
        except TimeoutError as exc:
            raise MemoryStoreLockTimeout('the memory store is still being checked after this start') from exc

    def empty_write_log(self) -> bool:
        """Move every saved change into the store file; False while a read still uses the log.

        SQLite does this by itself only when the last connection closes.
        """
        from daecore.sqlite_space import clear_wal
        from daecore.storage.database import DB_ERRORS, is_database_interruption

        with self._locked_store():
            try:
                return clear_wal(self._database._connection())
            except DB_ERRORS as exc:
                if not is_database_interruption(exc):
                    raise
                return False

    def record_planned_stop(self) -> None:
        """Leave the next start what :mod:`daecore.memory.canonical.planned_stop` describes; the store is closed."""
        from daecore.memory.canonical import planned_stop

        planned_stop.record(self._database.store_path, owner_home=self._access_home)

    def link_replayed_projects(self, registry, manifest, digest, observation, pairs):
        with self._locked():
            return self.database.link_replayed_projects(registry, manifest, digest, observation, pairs)

    @_canonical_store_mutation
    def update_project(self, registry, descriptor, *, removed=False, accepted=()):
        with self._locked():
            self.database.update_project(registry, descriptor, removed=removed, accepted=accepted)

    def read_identity_snapshot(self, *, known: Callable[[], Mapping[str, object] | None] | None = None) -> dict[str, object]:
        """Read semantic store identity without exposing key material."""
        return dict(self._database.read_identity_snapshot(known=known))

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent encrypted snapshot without exposing the key."""
        return self._database.backup_to(destination)

    @property
    def database(self):
        return self._database

    @property
    def memory_dir(self):
        return self._database.memory_dir

    @property
    def repo_root(self):
        return self._database.repo_root

    @property
    def lock_path(self):
        return self._database.lock_path

    def _acquire_file_lock_nonblocking(self, handle) -> bool:
        """Whether the store lock was taken; False only when another holder has it."""
        try:
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if lock_contended(exc):
                return False
            raise MemoryStoreLockError.from_fault(f'the memory store lock {self.lock_path} failed', exc) from exc
        return True

    def _release_file_lock(self, handle) -> None:
        handle.seek(0)
        if os.name == 'nt':
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _locked(self, *, timeout_seconds: float | None = None):
        """Lock in publication, installation, store order. Check the writer connection only under the last lock."""
        self.finish_check()
        allowance = wait_allowance()
        if allowance is not None:
            timeout_seconds = allowance if timeout_seconds is None else min(timeout_seconds, allowance)
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds

        def remaining():
            return None if deadline is None else max(0.0, deadline - time.monotonic())

        from daecore.memory.canonical.access_lock import store_access
        from daecore.memory.publication import mutation_publication

        publication = (mutation_publication(self.authority_config, self._database,
                                            timeout_seconds=self.lock_timeout_seconds if deadline is None else remaining())
                       if self._check_exclusions_on_write else nullcontext())
        with publication as admit, store_access(
            self._access_home,
            operation=_writer_name(),
            timeout_seconds=self.lock_timeout_seconds if deadline is None else remaining(),
        ):
            with self._locked_store(timeout_seconds=remaining()):
                if admit is not None:
                    admit()
                yield

    def lock_wait_seconds(self) -> float:
        """How long one lock wait may last: the call's allowance inside a tool call, else the configured limit."""
        allowance = wait_allowance()
        return self.lock_timeout_seconds if allowance is None else allowance

    @contextmanager
    def _locked_store(self, *, timeout_seconds: float | None = None):
        self._database._ensure_dir()
        deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
        if not self._thread_lock.acquire(timeout=-1 if timeout_seconds is None else timeout_seconds):
            raise MemoryStoreLockTimeout('timed out waiting for the in-process memory writer')
        try:
            if deadline is None:
                deadline = time.monotonic() + self.lock_timeout_seconds
            if self._lock_depth == 0:
                self._lock_handle = self._take_store_lock(deadline)
            self._lock_depth += 1
            try:
                with self._database.writer_hold_scope():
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

    def _take_store_lock(self, deadline):
        handle = self._open_lock_file()
        try:
            while not self._acquire_file_lock_nonblocking(handle):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MemoryStoreLockTimeout(f'timed out waiting for memory store lock {self.lock_path}')
                time.sleep(min(self.lock_retry_interval_seconds, remaining))
            return handle
        except BaseException:
            handle.close()
            raise

    def _open_lock_file(self):
        try:
            handle = self.lock_path.open('a+b')
            try:
                if handle.tell() == 0:
                    handle.write(b'\0')
                    handle.flush()
                    os.fsync(handle.fileno())
                handle.seek(0)
                return handle
            except BaseException:
                handle.close()
                raise
        except OSError as exc:
            raise MemoryStoreLockError.from_fault(f'the memory store lock {self.lock_path} failed', exc) from exc

    def list_events(self) -> list[MemoryEvent]:
        return self._database.list_events()

    def subject_events_for_record(self, record_id: str) -> list[MemoryEvent]:
        """Index-served read of the events this record is the SUBJECT of."""
        return self._database.subject_events_for_record(record_id)

    def subject_events_for_records(
        self, record_ids: Iterable[str],
    ) -> dict[str, list[MemoryEvent]]:
        """One index-served read of the events each record is the SUBJECT of."""
        return self._database.subject_events_for_records(record_ids)

    @contextmanager
    def _observation_snapshot(self):
        # A token read from a transaction that rolls back could match an unrelated later edit.
        self._database._connection()
        with self._database.query_snapshot(frozen=True) as reader:
            yield reader

    def get(self, record_id: str) -> MemoryRecord | None:
        return self._database.get_record(record_id)

    def observe(self, record_id: str) -> ObservedMemory | None:
        """The committed record and the exact edit token read with that state."""
        with self._observation_snapshot() as reader:
            return reader.observe_record(record_id)

    def require_reviewed(self, expected: dict[str, str]) -> None:
        """Reject stale edits before slower lookups. Commit checks the same tokens under lock."""
        with self._observation_snapshot() as reader:
            reader.require_revisions(expected)

    def observe_all(self) -> list[ObservedMemory]:
        """The complete retained population from one committed snapshot."""
        with self._observation_snapshot() as reader:
            return reader.observe_records()

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        """Exclude retired correction revisions unless requested."""
        records = list(self._database.read_records().values())
        if include_inactive:
            return records
        return [record for record in records if record.is_current]

    def iter_record_batches(
        self,
        *,
        include_inactive: bool = False,
        batch_size: int = 256,
    ):
        """Yield stable, bounded record windows for bulk readers."""
        for batch in self._database.iter_record_batches(batch_size=batch_size):
            if not include_inactive:
                batch = [record for record in batch if record.is_current]
            if batch:
                yield batch

    @_canonical_store_mutation
    def remember(
        self,
        content: str,
        *,
        author: MemoryAuthor = UNATTRIBUTED,
        evidence: dict[str, Any] | None = None,
        now=None,
        metadata: dict[str, Any] | None = None,
        content_byte_limit: int | None = None,
        citations: tuple[Any, ...] = (),
        corpus_resolver: Any | None = None,
        _pending_winner_for: str | None = None,
        readopt: ReadoptionIntent | None = None,
    ) -> RememberWriteResult:

        if readopt is not None:
            from daecore.memory.correction import readopt_record

            if _pending_winner_for is not None:
                raise ValueError('readoption cannot stage a correction replacement')
            return readopt_record(
                self, content, readopt, author=author, evidence=evidence, now=now,
                content_byte_limit=content_byte_limit, citations=citations, corpus_resolver=corpus_resolver,
            )

        return self._writer.remember(
            content,
            author=author,
            evidence=evidence,
            now=now,
            metadata=metadata, content_byte_limit=content_byte_limit,
            citations=citations,
            corpus_resolver=corpus_resolver,
            _pending_winner_for=_pending_winner_for,
        )

    def has_records(self) -> bool:
        """Whether any memory identity exists, without decoding record bodies."""
        return self.database.has_records()

    def delivered_query(self, occurrence_id: str) -> dict[str, Any] | None:
        """One retained delivered-query occurrence with its result links."""
        return self.database.query_occurrence(occurrence_id)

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
        """Commit one completed response write and its delivery records atomically."""
        return self._writer.record_return(
            response_id=response_id,
            occurrence=occurrence,
            links=links,
            withdrawn_source_ids=withdrawn_source_ids,
            now=now,
        )

    def capture_name_targets(self, *, cancelled=None):
        """Capture names and their previous witnesses from one committed snapshot."""
        from daecore.memory.code_references.publication import capture_targets

        with self._observation_snapshot() as reader:
            return capture_targets(reader, cancelled)

    def _name_turn(self, position: int, cancelled):
        """The lease for one step of a name round, after a pause that lets a waiting writer in."""
        from daecore.memory.code_references import limits

        if position:
            time.sleep(limits.ROUND_BATCH_PAUSE_SECONDS)
        if cancelled is not None and cancelled():
            raise InterruptedError('name history publication cancelled')
        return self._locked()

    def _retire_name_rounds(self, cancelled) -> None:
        """Give waiting saves a turn between cleanup batches."""
        from daecore.memory.code_references import limits

        position = 0

        def take_turn():
            nonlocal position
            turn = self._name_turn(position, cancelled)
            position += 1
            return turn

        while True:
            if cancelled is not None and cancelled():
                raise InterruptedError('name history publication cancelled')
            if not self._database.retire_name_rounds(limits.ROUND_BATCH_ROWS, take_turn=take_turn):
                return

    def _return_empty_space(self) -> None:
        """Give the disk what deleted rows left empty, in short steps, until only room for growth is left."""
        from daecore.storage.database import is_database_interruption

        position = 0
        while True:
            try:
                with self._name_turn(position, None):
                    step = self._database.reclaim_space()
            except Exception as exc:
                if is_database_interruption(exc):
                    return  # another connection is using the store; the next round continues
                raise
            if step.status != 'pending' or step.after.free_pages >= step.before.free_pages:
                return
            position += 1

    @_canonical_store_mutation
    def publish_name_round(self, capture, projects, observations, *, started_at: float, authorities: dict,
                           set_aside=frozenset(), still_valid=lambda: True, cancelled=None, clock=time.time):
        """Publish a complete check. Cleanup after publication cannot revoke the result."""
        from daecore.memory.canonical.access_lock import StoreAccessBusyError
        from daecore.memory.code_references.listings import ListingChanged
        from daecore.memory.code_references.publication import NamePublication
        from daecore.memory.code_references.rounds import RoundReport

        try:
            with self._name_turn(0, cancelled):
                round_id, before = self._database.begin_name_round(started_at=started_at, authorities=authorities)
            self._retire_name_rounds(cancelled)
            if before != capture.predecessor:
                return RoundReport(False)
            publication = NamePublication(self._database, self._observation_snapshot, self._name_turn, cancelled)
            report = publication.publish(round_id, capture, projects, observations, set_aside, still_valid, clock)
        except (StoreAccessBusyError, MemoryStoreLockTimeout, ListingChanged):
            return RoundReport(False)
        if report.published:
            try:
                self._retire_name_rounds(None)
                self._return_empty_space()
            except (StoreAccessBusyError, MemoryStoreLockTimeout):
                pass  # The next round resumes this cleanup.
        return report

    @_canonical_store_mutation
    def repair_word_index(self, *, rebuild: bool) -> dict[str, Any]:
        """Compare the word index exact-word reads search with the records; rebuild it if asked and it differs."""
        with self._locked():
            return self._database.repair_word_index(rebuild=rebuild)

    @_canonical_store_mutation
    def update_citations(
        self,
        record_id: str,
        *,
        memory_revision: str,
        add: tuple[Any, ...] = (),
        remove: tuple[str, ...] = (),
        edit: tuple[tuple[str, Any], ...] = (),
        renew: tuple[str, ...] = (),
        corpus_resolver: Any | None = None,
        author: MemoryAuthor = UNATTRIBUTED,
        now=None,
    ) -> dict[str, Any]:
        """Edit one current owned memory's citations; see ``memory/citation_updates.py``."""
        return update_citations(
            self, record_id, memory_revision=memory_revision, add=add, remove=remove, edit=edit, renew=renew,
            corpus_resolver=corpus_resolver, author=author, now=now,
        )
