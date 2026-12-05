"""Local generated-memory store for Daecore — public facade."""
from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable
from contextlib import contextmanager, nullcontext
from functools import wraps
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._exclusive_lock import lock_contended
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



def _round_entries(capture, decided):
    """The round's writes in batches for short transactions: each captured assertion with its decided names, a
    long one split across batches, which write its assertion once."""
    from daecore.memory.name_state import (
        ROUND_BATCH_ROWS,
        ROUND_RECORD_ROWS,
        round_batches,
        target_key,
    )

    names = {}
    for target, _rows, _result in decided.values():
        names.setdefault((target.record_id, target.assertion_id), []).append(target)
    costs = {key: 1 + sum(1 + len(row.files) for row in rows.values())
             for key, (_target, rows, _result) in decided.items()}
    written, batches = set(), []
    for batch in round_batches([target for targets in names.values() for target in targets], costs):
        entries = {}
        for target in batch:
            entries.setdefault((target.record_id, target.assertion_id), []).append(decided[target_key(target)])
        entry_list = []
        for (record_id, assertion_id), entry in entries.items():
            first = (record_id, assertion_id) not in written
            written.add((record_id, assertion_id))
            entry_list.append((record_id, assertion_id, first, entry))
        batches.append(entry_list)
    # Assertions with no names still mark their memory as captured whole.
    empty = [(record_id, assertion_id, True, []) for record_id, assertion_id in capture.assertions
             if (record_id, assertion_id) not in names]
    size = max(1, ROUND_BATCH_ROWS // ROUND_RECORD_ROWS)
    for offset in range(0, len(empty), size):
        batches.append(empty[offset:offset + size])
    return batches


def _round_report(capture, set_aside, checked, staged, fresh, projects):
    """Compare the whole round as staged, read back from the store, with what its capture and predecessor require.

    Every captured assertion is wholly written or wholly dropped. One written has a result for each of its names,
    each checked project's row for each name it could check, and every other row of those names exactly as the
    capture read it. Every other assertion, a dropped one included, keeps exactly the predecessor's rows and
    results (``staged.inherited``). Each project's row is as built and each file listing whole: ``projects`` holds
    the project rows the round built, those read back, and how many listings are not whole. Expectations come from
    the capture, never from what the round built.
    """
    from daecore.memory.name_state import CHANGED, RoundReport, kept_evidence, target_key

    built, written, broken_listings = projects
    captured = {target_key(target) for target in capture.targets}
    live = {key for key in captured if key[:2] not in staged.dropped}
    expected_fresh = {(*key, workspace_id) for key in live if key not in set_aside for workspace_id in checked}
    # A row this round could not decide keeps the evidence its capture read: a project it could not check, one no
    # longer enabled, or a name no project's root could hold.
    expected_kept = {(*key, workspace_id): kept_evidence(row) for key, rows in capture.rows.items() if key in live
                     for workspace_id, row in rows.items() if workspace_id not in checked or key in set_aside}
    kept = {identity: kept_evidence(row) for identity, row in staged.kept.items()}
    assertions = set(capture.assertions)
    inherited_missing, inherited_unexpected = staged.inherited
    missing = (len(expected_fresh - staged.fresh) + len(live - staged.results)
               + sum(kept.get(identity) != evidence for identity, evidence in expected_kept.items())
               + len(assertions - staged.headers - staged.dropped) + inherited_missing
               + len(built - written) + broken_listings)
    unexpected = (len(staged.fresh - expected_fresh) + len(staged.results - live) + len(kept.keys() - expected_kept.keys())
                  + len((staged.headers | staged.dropped) - assertions) + len(staged.headers & staged.dropped)
                  + inherited_unexpected + len(written - built))
    counts = {workspace_id: {'eligible': 0, **fresh.get(workspace_id, {})} for workspace_id in checked}
    for key in captured - set_aside:
        for workspace_id in checked:
            counts[workspace_id]['eligible'] += 1
            if key[:2] in staged.dropped:
                counts[workspace_id][CHANGED] = counts[workspace_id].get(CHANGED, 0) + 1
    return RoundReport(False, counts, missing=missing, unexpected=unexpected)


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
    'empty_inventory_counts',
    'MemoryStoreIntegrityError',
    'MemoryStoreLockError',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'EcsRequiredButUnavailableError',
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


def ensure_master_key_provisioned(config) -> None:
    """Provision the home's single master key under the store's minting rules.

    A fresh home mints once (domain-authority scoped); a home with any
    provisioned material resolves get-only. The index build calls this BEFORE
    its first index open: the index key derives get-only from the same master,
    so resolving the index key first would cache a machine-derived key while
    the mid-build store bootstrap seals a strong-database master — one home,
    two keys, and the next process cannot open the index it just built.
    """
    _resolve_memory_store_key(config, create=True)


def _resolve_memory_store_key(
    config, *, create: bool = True,
) -> tuple[Path, bytes]:
    """Resolve the canonical directory and mandatory domain-separated key.

    The memory key uses a fixed cryptographic domain matching the existing
    ``projects/default`` store. No caller-controlled project/workspace value
    participates in path or key selection.
    """
    location = resolve_memory_store_location(config)
    home = location.home

    memory_store_dir = location.store_dir
    store_exists = file_probe.path_exists(memory_store_dir / 'store.enc')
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
            master = bootstrap_master(config=config, home=home)
        else:
            master = resolve_master(config=config, home=home)
    except Exception as exc:
        raise EcsRequiredButUnavailableError(
            f"mandatory encrypted memory at {home} cannot resolve its key: "
            f"{exception_text.reason(exc)}"
        ) from exc
    memory_key = derive_memory_key(master.key)
    return memory_store_dir, memory_key


class MemoryStore:
    """Public facade over the installation-global encrypted memory store.

    Owns the file lock so that test patches on ``store._locked`` or
    ``store._acquire_file_lock_nonblocking`` intercept every lock acquisition
    initiated by the writer or maintenance helpers.
    """

    def __init__(
        self,
        config,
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
        location = resolve_memory_store_location(config)
        if not recovery_ro:
            from daecore.storage.database import ensure_active_store_fs, read_virtualization_ack

            ack_present = read_virtualization_ack() is not None
            ensure_active_store_fs(location.home, ack_present=ack_present)

        store_dir = location.store_dir
        if encryption_key is None:
            resolve_create = False if recovery_ro else create
            store_dir, encryption_key = _resolve_memory_store_key(
                config, create=resolve_create,
            )
        elif not create and not file_probe.path_exists(store_dir / 'store.enc'):
            raise StoreNotProvisionedError(str(store_dir))
        self._database = CanonicalDatabase(
            store_dir,
            encryption_key,
            mode='recovery-ro' if recovery_ro else 'active',
            repo_root=location.repo_root,
            writer_lock=self._locked,
        )
        self._writer = MemoryWriter(self)
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._lock_handle = None
        # Home for the installation-wide access lease (see access_lock).
        self._access_home = location.home
        self.authority_config = config
        # Explicit-key staged/test stores already belong to their recovery
        # owner. Ordinary active facades must also gate each warm writer.
        self._check_exclusions_on_write = not recovery_ro and not injected_encryption_key
        # Correction isolation also covers the installation's retained source
        # snapshot. Minimal memory-only configs still check the fixed location.
        self.correction_index_path = Path(getattr(config, 'index_path', location.home / 'index.db'))
        self.lock_timeout_seconds = max(
            0.0,
            float(getattr(
                config,
                'lock_timeout_seconds',
                DEFAULT_LOCK_TIMEOUT_SECONDS,
            )),
        )
        self.lock_retry_interval_seconds = max(
            0.001,
            float(getattr(
                config,
                'lock_retry_interval_seconds',
                DEFAULT_LOCK_RETRY_INTERVAL_SECONDS,
            )),
        )
        if not recovery_ro and not injected_encryption_key:
            try:
                self._converge_erasure_before_use(config)
            except BaseException as exc:
                # The caller never receives this object. Its exception can
                # retain the database through a traceback during rollback.
                try:
                    self.close()
                except Exception as cleanup_error:  # noqa: BLE001 - preserve the construction failure
                    exc.add_note(f'memory store cleanup failed: {cleanup_error}')
                raise

    def _converge_erasure_before_use(self, config) -> None:
        """Apply durable erasure state before this live store escapes."""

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
        """Release database-owned database resources."""
        self._database.close()

    def link_replayed_projects(self, registry, manifest, digest, observation, pairs):
        with self._locked():
            return self.database.link_replayed_projects(registry, manifest, digest, observation, pairs)

    @_canonical_store_mutation
    def update_project(self, registry, descriptor, *, removed=False, accepted=()):
        with self._locked():
            self.database.update_project(registry, descriptor, removed=removed, accepted=accepted)

    def read_identity_snapshot(self) -> dict[str, object]:
        """Read semantic store identity without exposing key material."""
        return dict(self._database.read_identity_snapshot())

    def backup_to(self, destination: Path | str) -> Path:
        """Create a consistent encrypted snapshot without exposing the key."""
        return self._database.backup_to(destination)

    # ------------------------------------------------------------------
    # Public database handle for atomic store operations and projection workers.
    # ------------------------------------------------------------------

    @property
    def database(self):
        return self._database

    # ------------------------------------------------------------------
    # Canonical encrypted-store paths.
    # ------------------------------------------------------------------

    @property
    def memory_dir(self):
        return self._database.memory_dir

    @property
    def repo_root(self):
        return self._database.repo_root

    @property
    def lock_path(self):
        return self._database.lock_path

    # ------------------------------------------------------------------
    # Locking — lives here so test patches on store._locked /
    # store._acquire_file_lock_nonblocking intercept every acquisition.
    # ------------------------------------------------------------------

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
        """Serialize this canonical mutation against writers and replacers.

        Publication admission comes before the installation-wide access
        lease, which lives at the home root, outside the store
        directory a restore/import replaces, and is what makes a write either
        complete before the replacement starts or refuse outright instead of
        landing in a window where nothing preserves it. The store lock then
        serializes mutations against each other. Reversing the order between
        two callers would deadlock them. Publication's check of the store runs
        last, under the store lock, because it reads the connection that
        writers in other threads use.

        Inside a tool call the three waits share one deadline, the call's
        own less its reply reserve; outside one, each has its own limit.
        """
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
                try:
                    handle = self.lock_path.open('a+b')
                    try:
                        if handle.tell() == 0:
                            handle.write(b'\0')
                            handle.flush()
                            os.fsync(handle.fileno())
                        handle.seek(0)
                    except BaseException:
                        handle.close()
                        raise
                except OSError as exc:
                    raise MemoryStoreLockError.from_fault(f'the memory store lock {self.lock_path} failed', exc) from exc
                try:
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

    def pending_projection_observations(self, *, limit: int | None = None) -> list[ObservedMemory]:
        """Pending bodies and tokens from one committed snapshot.

        A live ``MemoryStore`` cannot reach this method until its constructor
        has synchronously applied every due request and reconciled the
        ledger's generation with the canonical store. A merely pending
        request does not suppress unrelated projection rows, while a missing,
        unreadable, or rolled-back authority prevents construction entirely.
        """
        with self._observation_snapshot() as reader:
            return reader.pending_projection_observations(limit=limit)

    @contextmanager
    def _observation_snapshot(self):
        # Keep normal lazy provisioning/admission, but never let a public
        # observation borrow an unfinished writer transaction. A token for
        # rolled-back state could otherwise match an unrelated later edit.
        self._database._connection()
        with self._database.query_snapshot(frozen=True) as reader:
            yield reader

    # ------------------------------------------------------------------
    # Reads and writes
    # ------------------------------------------------------------------

    def get(self, record_id: str) -> MemoryRecord | None:
        # One statement reads the record and its correction facts. Work grows with the decisions
        # that name this memory, independently of the length of the history behind them.
        return self._database.get_record(record_id)

    def observe(self, record_id: str) -> ObservedMemory | None:
        """The committed record and the exact edit token read with that state."""
        with self._observation_snapshot() as reader:
            return reader.observe_record(record_id)

    def require_reviewed(self, expected: dict[str, str]) -> None:
        """Refuse with ``memory_changed`` unless each reviewed memory still reads as reviewed.

        A change checks this before any slower lookup, so a stale call learns
        that first; its commit checks the same tokens again under the lock.
        """
        with self._observation_snapshot() as reader:
            reader.require_revisions(expected)

    def observe_all(self) -> list[ObservedMemory]:
        """The complete retained population from one committed snapshot."""
        with self._observation_snapshot() as reader:
            return reader.observe_records()

    def list_records(self, *, include_inactive: bool = False) -> list[MemoryRecord]:
        """Stored records; the default view is every CURRENT revision.

        Only retired correction revisions leave the default read;
        ``include_inactive=True`` adds them.
        """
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
        """What a code name round starts from, read in one snapshot (``NameCapture``).

        Every tracked memory takes part, a retired one too, so file filters can still find it: each one's current
        assertion and the names it holds, with the rows and results the round it builds from keeps for them.
        """
        from daecore.memory.name_state import (
            NameCapture,
            assertion_basis,
            current_targets,
            target_key,
            tracks_code_references,
        )

        def check_cancelled():
            if cancelled is not None and cancelled():
                raise InterruptedError('name target capture cancelled')

        with self._observation_snapshot() as reader:
            removals = reader.name_removal_revision()
            before = reader.name_predecessor_round()
            assertions, targets = {}, []
            for batch in reader.iter_record_batches(batch_size=256):
                check_cancelled()
                batch = [record for record in batch if tracks_code_references(record)]
                if not batch:
                    continue
                ids = [record.id for record in batch]
                events = reader.subject_events_for_records(ids)
                undone = reader.undone_effects(ids)
                for record in batch:
                    basis = assertion_basis(record, events[record.id], undone[record.id])
                    assertions[record.id, basis.identity] = basis.release
                    targets.extend(current_targets(record, basis))
            keys = {target_key(target) for target in targets}
            records = {record_id for record_id, _assertion in assertions}
            rows = {key: value for key, value in reader.name_round_rows(before, records, files=True).items()
                    if key in keys}
            results = {target_key(target): result for names in reader.name_round_names(before, records).values()
                       for target, result in names if target_key(target) in keys}
            projects = reader.name_round_projects(before)
            carried = {workspace_id: project.scan_finished if project.unchecked is None else project.carried_since
                       for workspace_id, project in projects.items()}
            listings = {workspace_id: (project.alias_map, project.root) for workspace_id, project in projects.items()
                        if project.alias_map is not None}
            return NameCapture(before, removals, assertions, tuple(targets), rows, results,
                               reader.name_floors(before), {key: value for key, value in carried.items()
                                                            if value is not None}, listings)

    def _name_turn(self, position: int, cancelled):
        """The lease for one step of a name round, after a pause that lets a waiting writer in."""
        from daecore.memory import name_state

        if position:
            time.sleep(name_state.ROUND_BATCH_PAUSE_SECONDS)
        if cancelled is not None and cancelled():
            raise InterruptedError('name history publication cancelled')
        return self._locked()

    def _retire_name_rounds(self, cancelled) -> None:
        """Delete, in short steps, what retired rounds left."""
        from daecore.memory import name_state

        position = 0
        while True:
            with self._name_turn(position, cancelled):
                if not self._database.retire_name_rounds(name_state.ROUND_BATCH_ROWS):
                    return
            position += 1

    @_canonical_store_mutation
    def publish_name_round(self, capture, projects, observations, *, started_at: float, authorities: dict,
                           set_aside=frozenset(), still_valid=lambda: True, cancelled=None, clock=time.time):
        """Decide, stage, seal and publish one round in short transactions, so other writers pass between them.

        ``projects`` holds a ``RoundProject`` for each enabled project, ``observations`` each target's admitted
        observation by checked project, and ``set_aside`` the targets no enabled project's root could hold.
        Readers keep the previous result until the last step moves the published pointer, which happens only
        when the round's staged results match the names it set out to check, in both directions, and
        ``still_valid()`` confirms the authorities it captured. The returned ``RoundReport`` says whether it
        published, and if not, whether it must simply run again or miscounted.
        """
        from dataclasses import replace

        from daecore.memory import name_state
        from daecore.memory.canonical import _name_history
        from daecore.memory.canonical.access_lock import StoreAccessBusyError
        from daecore.memory.name_state import RoundReport, decide_result, decide_rows, target_key
        from daecore.name_coverage import coverage_comparison_round

        again = RoundReport(False)
        try:
            with self._name_turn(0, cancelled):
                round_id, before = self._database.begin_name_round(started_at=started_at, authorities=authorities)
            # Beginning retired any round left unfinished; what it and replaced rounds left goes before staging.
            self._retire_name_rounds(cancelled)
            if before != capture.predecessor:
                return again  # another round published since this one captured its names
            enabled = {project.workspace_id for project in projects}
            checked = {project.workspace_id for project in projects if project.unchecked is None}
            decided = {}
            with coverage_comparison_round():
                for target in capture.targets:
                    key = target_key(target)
                    aside = key in set_aside
                    seen = observations.get(target, {})
                    release = capture.assertions[target.record_id, target.assertion_id]
                    checks = {workspace_id: None if aside or workspace_id not in checked else seen.get(workspace_id)
                              for workspace_id in enabled}
                    rows = decide_rows(capture.rows.get(key, {}), checks, round_id=round_id,
                                       asserted_at=target.asserted_at, reference=target.reference, release=release)
                    decided[key] = (target, rows, decide_result(rows, capture.results.get(key), enabled=enabled,
                                                                target_key=key, release=release, set_aside=aside))
            fence = (round_id, before, capture.removals)
            stored, maps = [], []
            for project in projects:
                # A project the round could not check keeps the file listing behind the result it carries.
                alias_map, root = capture.listings.get(project.workspace_id, (None, None))
                if project.unchecked is None:
                    alias_map, root = _name_history.digest(project.alias_paths), project.root
                    maps.append((alias_map, tuple(project.alias_paths)))
                floor = capture.floors.get(project.workspace_id)
                latest = floor if project.unchecked is not None else max(
                    value for value in (floor, project.finished_at) if value is not None)
                stored.append((project.workspace_id, project.scan_id, project.boot_id, project.started_at,
                               project.finished_at, project.coverage_hash,
                               None if project.unchecked is None else str(project.unchecked),
                               capture.carried.get(project.workspace_id) if project.unchecked is not None else None,
                               latest, alias_map, root))
            # The project rows name each alias map first, so no cleanup takes a map that is still being written;
            # the seal checks every one is whole.
            with self._name_turn(1, cancelled):
                if not self._database.write_name_projects(*fence, stored):
                    return again
            for alias_map, pairs in maps:
                with self._observation_snapshot() as reader:
                    whole = reader.name_alias_map_whole(alias_map)
                for offset in range(0, 0 if whole else len(pairs), name_state.ROUND_BATCH_ROWS):
                    with self._name_turn(offset + 1, cancelled):
                        if not self._database.write_name_alias_pairs(
                                *fence, alias_map, pairs[offset:offset + name_state.ROUND_BATCH_ROWS]):
                            return again
            for position, batch in enumerate(_round_entries(capture, decided), start=1):
                with self._name_turn(position, cancelled):
                    if not self._database.write_name_batch(*fence, batch):
                        return again
            after, position = 0, 1
            while True:
                with self._name_turn(position, cancelled):
                    after = self._database.copy_name_retained(*fence, after, max(1, name_state.ROUND_BATCH_ROWS // 4))
                if after is False:
                    return again
                if after is None:
                    break
                position += 1
            with self._observation_snapshot() as reader:
                if not reader.name_round_staging(*fence):
                    return again  # an erasure, or a newer round, since the last batch: an ordinary retry
                staged = reader.name_staged_round(round_id)
                fresh = reader.name_outcome_counts(round_id)
                stuck = reader.name_stuck_counts(round_id)
                broken = sum(not reader.name_alias_map_whole(alias_map) for alias_map, _pairs in maps)
                written = {tuple(project) for project in reader.name_round_projects(round_id).values()}
            report = _round_report(capture, set_aside, checked, staged, fresh, (set(stored), written, broken))
            if report.missing or report.unexpected:
                return report
            with self._name_turn(1, cancelled):
                if not self._database.seal_name_round(*fence):
                    return again
            if not still_valid():
                return again
            with self._name_turn(1, None):
                if not self._database.publish_name_round(*fence, published_at=clock()):
                    return again
        except (StoreAccessBusyError, MemoryStoreLockTimeout):
            return again
        try:
            self._retire_name_rounds(None)
        except (StoreAccessBusyError, MemoryStoreLockTimeout):
            pass  # what the replaced round left goes at the start of the next round
        return replace(report, published=True, stuck=stuck)

    @_canonical_store_mutation
    def repair_word_index(self, *, rebuild: bool) -> dict[str, Any]:
        """Compare the word index exact-word reads search with the records; rebuild it if asked and it differs."""
        with self._locked():
            return self._database.repair_word_index(rebuild=rebuild)

    # Classifier labels: derived results keyed by the exact text they describe.

    def facet_labels(self, digests: Iterable[bytes], *, contract: str):
        """Stored labels for these inputs under ``contract``; an unlabeled input is absent.

        Reads on a pooled query connection, never the writer's.
        """
        with self._database.query_snapshot(frozen=True) as reader:
            return reader.facet_labels(digests, contract=contract)

    @_canonical_store_mutation
    def commit_facet_labels(
        self, labels, failures, *, contract: str, erasure_generation: int, now,
        installation_generation: int,
    ) -> int | None:
        """Store a batch's labels and failures; None when an erasure completed since it was planned."""
        with self._locked():
            return self._database.commit_facet_labels(
                labels, failures, contract=contract, erasure_generation=erasure_generation, now=now,
                installation_generation=installation_generation,
            )

    @_canonical_store_mutation
    def purge_facet_labels(self) -> int:
        """Remove every label and retry row; returns how many labels went."""
        with self._locked():
            return self._database.purge_facet_labels()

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
