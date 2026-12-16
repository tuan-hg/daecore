"""Background consumer for the canonical memory projection outbox."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS
from daecore.relay_support.diagnostics import stderr_note

_DATABASE_RETRY_SECONDS = 30.0
"""Delay for database faults requiring recovery; brief lock contention polls sooner."""
_DEVICE_RETRY_SECONDS = 30.0
"""Fixed delay after a temporary accelerator failure, which clears without a repair."""
_UNREADABLE_FILE_RETRY_SECONDS = 30.0
"""Delay before an imported file that could not be read, such as one another program holds open, is read again."""

QUERY_WITHDRAWAL_SCHEMA_VERSION = 1
# Stable routing namespace. Payload versions change how an obligation is
# decoded, never where it is discovered: changing this prefix on a schema bump
# would orphan unacknowledged work in the previously served generation.
_QUERY_WITHDRAWAL_META_PREFIX = 'query_result_withdrawal.v1.'
_QUERY_WITHDRAWAL_BATCH_SIZE = 400
_QUERY_WITHDRAWAL_POLL_SECONDS = 3.0


class QueryWithdrawalJournalError(RuntimeError):
    """The serving index contains a malformed query-withdrawal obligation."""


@dataclass(frozen=True)
class QueryResultWithdrawal:
    """One durable batch of result identities withdrawn by the corpus owner."""

    key: str
    result_ids: tuple[str, ...]


def _withdrawal_payload(result_ids: tuple[str, ...]) -> str:
    return json.dumps(
        {
            'schema_version': QUERY_WITHDRAWAL_SCHEMA_VERSION,
            'result_ids': list(result_ids),
        },
        sort_keys=True,
        separators=(',', ':'),
    )


def enqueue_query_result_withdrawals(conn, result_ids) -> int:
    """Journal exact withdrawn results in the caller's index transaction, a bounded batch at a time.

    ``result_ids`` arrive in ascending order, each once, so the same withdrawals always make the same batches and
    any number of them can stream through; an id out of order raises. The index owner calls this beside the row
    deletion. The memory worker is the only consumer and the caller retains commit/rollback ownership.
    Deterministic keys collapse a retried identical batch without hiding a partially overlapping batch;
    canonical-store deletion is independently idempotent.
    """
    from daecore.evidence_identity import EvidenceKind, require_canonical_kind

    inserted = 0
    batch: list[str] = []
    last = None
    for value in result_ids:
        result_id = require_canonical_kind(str(value), EvidenceKind.CORPUS, operation='query-result withdrawal').text
        if last is not None and result_id <= last:
            raise ValueError('withdrawn results must arrive in ascending order, each once')
        last = result_id
        batch.append(result_id)
        if len(batch) == _QUERY_WITHDRAWAL_BATCH_SIZE:
            inserted += _journal_withdrawals(conn, tuple(batch))
            batch = []
    if batch:
        inserted += _journal_withdrawals(conn, tuple(batch))
    return inserted


def _journal_withdrawals(conn, batch: tuple[str, ...]) -> int:
    """Journal one batch under its content key; returns 1 when it was new."""
    payload = _withdrawal_payload(batch)
    key = _QUERY_WITHDRAWAL_META_PREFIX + hashlib.sha256(payload.encode('utf-8')).hexdigest()
    before = conn.total_changes
    conn.execute('INSERT OR IGNORE INTO daecore_meta(key, value) VALUES (?, ?)', (key, payload))
    return int(conn.total_changes > before)


def carry_query_result_withdrawals(target, serving) -> int:
    """Carry unacknowledged obligations into an unserved generation.

    A full build creates a fresh database rather than snapshotting the serving
    one.  Pending source-owned obligations are publication state, so they move
    forward unchanged.  The caller owns the target transaction.
    """
    if serving is None:
        return 0
    # Read as the rows are copied, however many are pending.
    rows = serving.execute(
        'SELECT key, value FROM daecore_meta WHERE key >= ? AND key < ? '
        'ORDER BY key',
        (_QUERY_WITHDRAWAL_META_PREFIX, _QUERY_WITHDRAWAL_META_PREFIX + '\uffff'),
    )
    inserted = 0
    for row in rows:
        key = str(row['key'] if hasattr(row, 'keys') else row[0])
        value = str(row['value'] if hasattr(row, 'keys') else row[1])
        before = target.total_changes
        target.execute(
            'INSERT OR IGNORE INTO daecore_meta(key, value) VALUES (?, ?)',
            (key, value),
        )
        inserted += int(target.total_changes > before)
    return inserted


def journal_generation_withdrawals(target, serving) -> None:
    """Carry pending withdrawals and journal corpus passages lost in a generation switch.

    The publisher owns the target transaction. A first generation has no withdrawals to inherit or record.
    """
    if serving is None:
        return
    carry_query_result_withdrawals(target, serving)
    enqueue_query_result_withdrawals(target, _withdrawn_corpus_ids(serving, target))


def _withdrawn_corpus_ids(serving, target) -> Iterator[str]:
    """The corpus results the served generation holds and the candidate does not, in ascending order."""
    query = 'SELECT id FROM chunks WHERE memory_id IS NULL ORDER BY id'
    kept = iter(target.execute(query))
    candidate = next(kept, None)
    for row in serving.execute(query):
        while candidate is not None and candidate[0] < row[0]:
            candidate = next(kept, None)
        if candidate is None or candidate[0] != row[0]:
            yield str(row[0])


def _decode_query_withdrawal(key: str, value: str) -> QueryResultWithdrawal:
    try:
        payload = json.loads(value)
        schema_version = payload['schema_version']
        raw_ids = payload['result_ids']
    except (KeyError, TypeError, ValueError) as exc:
        raise QueryWithdrawalJournalError(
            f'malformed query-withdrawal obligation {key}'
        ) from exc
    if (
        type(schema_version) is not int
        or schema_version != QUERY_WITHDRAWAL_SCHEMA_VERSION
        or not isinstance(raw_ids, list)
        or not raw_ids
        or len(raw_ids) > _QUERY_WITHDRAWAL_BATCH_SIZE
    ):
        raise QueryWithdrawalJournalError(
            f'malformed query-withdrawal obligation {key}'
        )
    result_ids = tuple(str(value) for value in raw_ids)
    try:
        from daecore.evidence_identity import EvidenceKind, require_canonical_kind

        canonical_ids = tuple(
            require_canonical_kind(
                value,
                EvidenceKind.CORPUS,
                operation='query-result withdrawal replay',
            ).text
            for value in result_ids
        )
    except (TypeError, ValueError) as exc:
        raise QueryWithdrawalJournalError(
            f'malformed query-withdrawal obligation {key}'
        ) from exc
    if (
        canonical_ids != result_ids
        or result_ids != tuple(sorted(set(result_ids)))
        or key != _QUERY_WITHDRAWAL_META_PREFIX + hashlib.sha256(
            _withdrawal_payload(result_ids).encode('utf-8')
        ).hexdigest()
    ):
        raise QueryWithdrawalJournalError(
            f'malformed query-withdrawal obligation {key}'
        )
    return QueryResultWithdrawal(key=key, result_ids=result_ids)


class IndexQueryWithdrawalJournal:
    """Stable-generation access to source-owned withdrawal obligations."""

    def __init__(self, index_path: str | Path) -> None:
        self.index_path = Path(index_path)

    def pending(self, *, limit: int = 100) -> list[QueryResultWithdrawal]:
        """Obligations in the index being served, read without its lease because a worker polls this every few seconds.

        :meth:`apply` takes the lease and checks each one again, so a row read during a switch is safe to act on.
        """
        from daecore.storage.index import connections
        from daecore.storage.index import generations as gens

        if not gens.index_exists(self.index_path):
            return []
        conn = connections.open_db_readonly(self.index_path, allow_wal=True, metadata_only=True)
        try:
            rows = conn.execute(
                'SELECT key, value FROM daecore_meta '
                'WHERE key >= ? AND key < ? ORDER BY key LIMIT ?',
                (
                    _QUERY_WITHDRAWAL_META_PREFIX,
                    _QUERY_WITHDRAWAL_META_PREFIX + '\uffff',
                    max(0, int(limit)),
                ),
            ).fetchall()
        finally:
            conn.close()
        return [
            _decode_query_withdrawal(
                str(row['key'] if hasattr(row, 'keys') else row[0]),
                str(row['value'] if hasattr(row, 'keys') else row[1]),
            )
            for row in rows
        ]

    def apply(
        self,
        item: QueryResultWithdrawal,
        consumer: Callable[[tuple[str, ...]], None],
    ) -> bool:
        """Withdraw still-absent results and acknowledge one obligation.

        A corpus identity is content-addressed and may legitimately reappear.
        Recheck membership while holding the generation lease so a replay
        after canonical cleanup committed, but before its acknowledgement, can
        never delete links created for a restored live result. The canonical
        deletion remains independently idempotent; the index acknowledgement
        commits only after it returns.
        """
        from daecore.storage.index import connections
        from daecore.storage.index import generations as gens

        with gens.generation_lease(self.index_path):
            if not gens.index_exists(self.index_path):
                return False
            conn = connections.open_db(self.index_path)
            try:
                conn.execute('BEGIN IMMEDIATE')
                row = conn.execute(
                    'SELECT value FROM daecore_meta WHERE key = ?',
                    (item.key,),
                ).fetchone()
                if row is None:
                    conn.rollback()
                    return False
                current = _decode_query_withdrawal(
                    item.key,
                    str(row['value'] if hasattr(row, 'keys') else row[0]),
                )
                placeholders = ','.join('?' for _ in current.result_ids)
                present_ids = {
                    str(row['id'])
                    for row in conn.execute(
                        'SELECT id FROM chunks WHERE memory_id IS NULL '
                        f'AND id IN ({placeholders})',
                        current.result_ids,
                    ).fetchall()
                }
                absent_ids = tuple(
                    result_id
                    for result_id in current.result_ids
                    if result_id not in present_ids
                )
                if absent_ids:
                    consumer(absent_ids)
                conn.execute(
                    'DELETE FROM daecore_meta WHERE key = ?',
                    (current.key,),
                )
                conn.commit()
                return True
            except BaseException:
                conn.rollback()
                raise
            finally:
                conn.close()


class ProjectionDeferred(RuntimeError):
    """Expected publication contention; leave the obligation untouched."""


class FilePublicationWaiting(RuntimeError):
    """A placed memory of the file still waits for its own search update; the file publishes after it."""


class FilePublicationUnreadable(RuntimeError):
    """The file cannot be read now: its document stays, and the publication is tried again later without spending
    a retry, since a failed read says nothing about the file's bytes."""


def _environmental_retry_delay(error: BaseException, *, poll_seconds: float) -> float | None:
    """Separate shared index and device failures from a record's finite retry budget."""
    import sqlite3

    from daecore.inference.failures import AcceleratorError
    from daecore.memory.canonical.errors import MemoryStoreLockError
    from daecore.storage.database import DB_ERRORS, DB_OPERATIONAL_ERRORS
    from daecore.storage.index.errors import SchemaMismatchError

    if isinstance(error, AcceleratorError) and error.temporary:
        # Queued or cooling GPU work says nothing about the record.
        return _DEVICE_RETRY_SECONDS
    if isinstance(error, SchemaMismatchError | MemoryStoreLockError):
        # A layout the index cannot serve, or a store lock that cannot be
        # taken, says nothing about the record either.
        return _DATABASE_RETRY_SECONDS
    if isinstance(error, DB_ERRORS):
        code = getattr(error, 'sqlite_errorcode', None)
        # Native authorization failures are DatabaseError, not OperationalError.
        # These failures concern the database; retrying a different record
        # cannot repair them. Constraint and value errors keep a finite budget.
        base = code & 0xff if isinstance(code, int) else None
        if base in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            return poll_seconds
        if base in {
            sqlite3.SQLITE_FULL,
            sqlite3.SQLITE_IOERR, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_NOMEM,
            sqlite3.SQLITE_CANTOPEN, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB,
            sqlite3.SQLITE_PROTOCOL, sqlite3.SQLITE_AUTH,
        }:
            return _DATABASE_RETRY_SECONDS
    if isinstance(error, DB_OPERATIONAL_ERRORS):
        # Some SQL layout failures have no more specific code than SQLITE_ERROR.
        message = str(error).lower()
        if any(text in message for text in ('no column named', 'no such column', 'no such table')):
            return _DATABASE_RETRY_SECONDS
    return None


def _failure_detail(error: BaseException) -> str:
    """Keep connection-cleanup failures visible alongside the original fault."""
    return '\n'.join((str(error), *getattr(error, '__notes__', ())))


class OutboxDrainer:
    """Idempotently project durable store obligations into the retrieval index."""

    def __init__(
        self,
        database,
        *,
        project: Callable,
        remove: Callable[[str], None],
        withdrawal_journal: IndexQueryWithdrawalJournal | None = None,
        withdraw_results: Callable[[tuple[str, ...]], None] | None = None,
        project_links: Callable | None = None,
        publish_file: Callable | None = None,
        poll_seconds: float = 0.3,
    ) -> None:
        if (withdrawal_journal is None) != (withdraw_results is None):
            raise ValueError(
                'query-withdrawal journal and consumer must be configured together'
            )
        self.database = database
        self.project = project
        self.remove = remove
        # A change to a record's citations or notes alone refreshes its links;
        # without this callback the whole record is projected again, which
        # writes them too.
        self.project_links = project_links or project
        # Imported files publish whole, after the memories of the same pass: without this callback the queue waits.
        self.publish_file = publish_file
        self.withdrawal_journal = withdrawal_journal
        self.withdraw_results = withdraw_results
        self.poll_seconds = max(0.01, float(poll_seconds))
        self._retry_at = 0.0
        self._withdrawal_poll_at = 0.0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._stop.is_set():
            raise RuntimeError('projection drainer has stopped')
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name='daecore-projection-outbox',
            daemon=True,
        )
        try:
            self._thread.start()
        except Exception:
            if self._thread.ident is None:
                self._thread = None
            raise

    def notify(self) -> None:
        self._wake.set()

    def stop(self, timeout: float | None = 2.0) -> None:
        """Close only after the worker releases its connection and callbacks."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=None if timeout is None else max(0.0, timeout))
            if self._thread.is_alive():
                raise TimeoutError('projection drainer is still running; its database remains open')
        close = getattr(self.database, 'close', None)
        if callable(close):
            close()

    def drain_once(self, *, limit: int = 100, max_attempts: int | None = MAX_PROJECTION_ATTEMPTS,
                   files_due_at: float | None = None) -> int:
        """Run one pass; ``files_due_at`` fixes when a paused file publication counts as due, as an update
        does so that each file it cannot read gets one try and is then the daemon's."""
        if time.monotonic() < self._retry_at:
            return 0
        completed = 0
        for item in self.database.pending_projection(limit=limit, max_attempts=max_attempts):
            projected = False
            try:
                if item.op == 'delete':
                    self.remove(item.record_id)
                else:
                    record = self.database.get_record(item.record_id)
                    if record is None:
                        self.remove(item.record_id)
                    elif item.op == 'links':
                        self.project_links(record)
                    else:
                        self.project(record)
                projected = True
                self.database.complete_projection(item.seq)
                completed += 1
            except ProjectionDeferred:
                break
            except Exception as exc:  # noqa: BLE001 — retry is the contract
                if self._failed(exc, item.seq, self.database.record_projection_failure, done=projected):
                    break
        else:
            # Files publish after the memories they hold, so a pass that stopped early leaves them for the next.
            completed += self._drain_file_publications(
                limit=limit, max_attempts=max_attempts,
                due_at=time.time() if files_due_at is None else files_due_at)
        completed += self._drain_query_withdrawals(limit=limit)
        return completed

    def _drain_file_publications(self, *, limit: int, max_attempts: int | None, due_at: float) -> int:
        if self.publish_file is None:
            return 0
        completed = 0
        for item in self.database.pending_file_publications(limit=limit, max_attempts=max_attempts, due_at=due_at):
            published = False
            try:
                # The publisher reads through this worker's own connection, which sees only committed work.
                self.publish_file(item, self.database)
                published = True
                self.database.complete_file_publication(item.seq)
                completed += 1
            except FilePublicationWaiting:
                # A memory of the file still waits for its own search update; a later pass publishes the file.
                continue
            except FilePublicationUnreadable as exc:
                try:
                    self.database.record_file_publication_failure(
                        item.seq, _failure_detail(exc), spend_attempt=False,
                        retry_at=time.time() + _UNREADABLE_FILE_RETRY_SECONDS)
                except Exception as record_exc:  # noqa: BLE001 - reported; losing the record never stops the drain
                    stderr_note(f'daecore: could not pause file publication seq {item.seq}: '
                                f'{_failure_detail(record_exc)}')
                continue
            except ProjectionDeferred:
                break
            except Exception as exc:  # noqa: BLE001 — retry is the contract
                if self._failed(exc, item.seq, self.database.record_file_publication_failure, done=published):
                    break
        return completed

    def _failed(self, exc: BaseException, seq: int, record_failure: Callable, *, done: bool) -> bool:
        """Note one failed piece of queued work by its sequence number; whether this pass must stop."""
        from daecore.inference.model.registry import ModelStagingInProgress
        from daecore.memory.canonical.access_lock import StoreAccessBusyError
        from daecore.memory.canonical.errors import MemoryStoreLockTimeout
        from daecore.security.key_material import KeyMaterialUnavailableError
        from daecore.storage.index.generations import GenerationLeaseHeldError
        from daecore.storage.index.key import IndexKeyUnavailable

        # Expected resource ownership waits already have their own
        # status surfaces. Leave the work unchanged.
        if isinstance(exc,
            GenerationLeaseHeldError | IndexKeyUnavailable | KeyMaterialUnavailableError
            | MemoryStoreLockTimeout | ModelStagingInProgress | StoreAccessBusyError,
        ):
            return True
        delay = _environmental_retry_delay(exc, poll_seconds=self.poll_seconds)
        if done or delay is not None:
            # An acknowledgment failure also says nothing about the work: its
            # index write already succeeded. Replay it after backoff without
            # spending a content retry.
            self._retry_at = time.monotonic() + (self.poll_seconds if delay is None else delay)
            try:
                record_failure(seq, _failure_detail(exc), spend_attempt=False)
            except Exception as record_exc:  # noqa: BLE001 - reported; losing the record never stops the drain
                stderr_note(f'daecore: could not record deferred search work seq {seq}: {_failure_detail(record_exc)}')
            return True
        try:
            record_failure(seq, _failure_detail(exc))
        except Exception as record_exc:  # noqa: BLE001 - reported; losing the record never stops the drain
            # The attempt counter is what caps retries and what doctor
            # reads; losing it silently would mask a wedged queue.
            stderr_note(f'daecore: could not record failed search work seq {seq}: {_failure_detail(record_exc)}')
        return False

    def _drain_query_withdrawals(self, *, limit: int) -> int:
        from daecore.storage.index.generations import GenerationLeaseHeldError

        journal = self.withdrawal_journal
        consumer = self.withdraw_results
        if (
            journal is None
            or consumer is None
            or time.monotonic() < self._withdrawal_poll_at
        ):
            return 0
        completed = 0
        try:
            pending = journal.pending(limit=limit)
        except Exception as exc:  # noqa: BLE001 -- durable work remains queued
            self._withdrawal_poll_at = (
                time.monotonic() + _QUERY_WITHDRAWAL_POLL_SECONDS
            )
            stderr_note(f'daecore: query-withdrawal journal unavailable ({exc})')
            return 0
        for item in pending:
            try:
                # The journal rechecks current index membership under the
                # generation lease, then the canonical mutation owns link
                # deletion and final-link cleanup in one transaction. A crash
                # after that commit safely repeats only for still-absent ids.
                if journal.apply(item, consumer):
                    completed += 1
            except Exception as exc:  # noqa: BLE001 -- retry is the contract
                self._withdrawal_poll_at = (
                    time.monotonic() + _QUERY_WITHDRAWAL_POLL_SECONDS
                )
                # A publisher owns the generation briefly; the obligation
                # waits out the ordinary poll delay without a report.
                if not isinstance(exc, GenerationLeaseHeldError):
                    stderr_note(f'daecore: query-withdrawal cleanup deferred ({exc})')
                break
        if len(pending) < limit and time.monotonic() >= self._withdrawal_poll_at:
            self._withdrawal_poll_at = (
                time.monotonic() + _QUERY_WITHDRAWAL_POLL_SECONDS
            )
        return completed

    def _has_pending_work(self) -> bool:
        """Cheaply distinguish an idle poll from a background execution.

        A failed probe deliberately returns ``True`` so the real drain runs
        inside its operation scope and emits normal failure telemetry if the
        database read is still broken there.
        """
        if time.monotonic() < self._retry_at:
            return False
        try:
            if self.database.pending_projection(limit=1, max_attempts=MAX_PROJECTION_ATTEMPTS):
                return True
            if self.publish_file is not None and self.database.pending_file_publications(
                    limit=1, max_attempts=MAX_PROJECTION_ATTEMPTS, due_at=time.time()):
                return True
            if (
                self.withdrawal_journal is not None
                and time.monotonic() >= self._withdrawal_poll_at
            ):
                if self.withdrawal_journal.pending(limit=1):
                    return True
                self._withdrawal_poll_at = (
                    time.monotonic() + _QUERY_WITHDRAWAL_POLL_SECONDS
                )
            return False
        except Exception:  # noqa: BLE001 - preserve traced failure behavior
            return True

    def _drain_if_pending(self) -> int:
        """Drain one batch only when an eligible obligation exists."""
        if not self._has_pending_work():
            return 0

        from daecore.daemon.quiescence import background_mutation_unit

        self.database.finish_check()  # Before any lease a drain takes: others refuse at once while one is held.
        with background_mutation_unit("projection-outbox") as admitted:
            return self.drain_once() if admitted else 0

    def _run(self) -> None:
        retry_delay = max(1.0, self.poll_seconds)
        while not self._stop.is_set():
            self._wake.wait(self.poll_seconds)
            self._wake.clear()
            if self._stop.is_set():
                break
            try:
                self._drain_if_pending()
            except Exception as exc:  # noqa: BLE001 - the durable outbox must survive a failed poll
                stderr_note(f'daecore: projection polling failed; retrying ({exc})')
                if self._stop.wait(retry_delay):
                    break
                retry_delay = min(30.0, retry_delay * 2)
            else:
                retry_delay = max(1.0, self.poll_seconds)


__all__ = [
    'FilePublicationUnreadable',
    'FilePublicationWaiting',
    'IndexQueryWithdrawalJournal',
    'OutboxDrainer',
    'ProjectionDeferred',
    'QueryResultWithdrawal',
    'QueryWithdrawalJournalError',
    'carry_query_result_withdrawals',
    'enqueue_query_result_withdrawals',
    'journal_generation_withdrawals',
]
