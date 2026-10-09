"""Background consumer for the canonical memory projection outbox."""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS

_DATABASE_RETRY_SECONDS = 30.0
"""Delay for database faults requiring recovery; brief lock contention polls sooner."""
_DEVICE_RETRY_SECONDS = 30.0
"""Fixed delay after a temporary accelerator failure, which clears without a repair."""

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
    """Journal exact withdrawn results in the caller's index transaction.

    The index owner calls this beside the row deletion.  The memory worker is
    the only consumer and the caller retains commit/rollback ownership.
    Deterministic keys collapse a retried identical batch without hiding a
    partially overlapping batch; canonical-store deletion is independently
    idempotent.
    """
    from daecore.evidence_identity import EvidenceKind, require_canonical_kind

    ordered = tuple(sorted({
        require_canonical_kind(
            str(value),
            EvidenceKind.CORPUS,
            operation='query-result withdrawal',
        ).text
        for value in result_ids
    }))
    inserted = 0
    for offset in range(0, len(ordered), _QUERY_WITHDRAWAL_BATCH_SIZE):
        batch = ordered[offset:offset + _QUERY_WITHDRAWAL_BATCH_SIZE]
        payload = _withdrawal_payload(batch)
        key = _QUERY_WITHDRAWAL_META_PREFIX + hashlib.sha256(
            payload.encode('utf-8')
        ).hexdigest()
        before = conn.total_changes
        conn.execute(
            'INSERT OR IGNORE INTO daecore_meta(key, value) VALUES (?, ?)',
            (key, payload),
        )
        inserted += int(conn.total_changes > before)
    return inserted


def carry_query_result_withdrawals(target, serving) -> int:
    """Carry unacknowledged obligations into an unserved generation.

    A full build creates a fresh database rather than snapshotting the serving
    one.  Pending source-owned obligations are publication state, so they move
    forward unchanged.  The caller owns the target transaction.
    """
    if serving is None:
        return 0
    rows = serving.execute(
        'SELECT key, value FROM daecore_meta WHERE key >= ? AND key < ? '
        'ORDER BY key',
        (_QUERY_WITHDRAWAL_META_PREFIX, _QUERY_WITHDRAWAL_META_PREFIX + '\uffff'),
    ).fetchall()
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
        from daecore.storage.index import connections
        from daecore.storage.index import generations as gens

        with gens.generation_lease(self.index_path):
            if not gens.index_exists(self.index_path):
                return []
            conn = connections.open_db(self.index_path)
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


def _environmental_retry_delay(error: BaseException, *, poll_seconds: float) -> float | None:
    """Separate shared index and device failures from a record's finite retry budget."""
    import sqlite3

    from daecore.inference.execution import AcceleratorError
    from daecore.storage.database import DB_ERRORS, DB_OPERATIONAL_ERRORS
    from daecore.storage.index.errors import SchemaMismatchError

    if isinstance(error, AcceleratorError) and error.temporary:
        # Queued or cooling GPU work says nothing about the record.
        return _DEVICE_RETRY_SECONDS
    if isinstance(error, SchemaMismatchError):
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


@dataclass(frozen=True)
class ProjectionBacklog:
    """One shared summary of an outbox pending list.

    Doctor and the `health` tool previously derived staleness/failure signals
    independently and could paint two different pictures of the same backlog
    during an incident; both now read this aggregation.
    """

    count: int
    oldest_enqueued_at: str | None
    oldest_seconds: float
    max_attempts: int
    failed_at_cap: int
    last_error: str | None


def summarize_pending(pending, *, now: datetime | None = None) -> ProjectionBacklog:
    """Aggregate an outbox pending list into one backlog summary."""
    items = list(pending)
    if not items:
        return ProjectionBacklog(
            count=0,
            oldest_enqueued_at=None,
            oldest_seconds=0.0,
            max_attempts=0,
            failed_at_cap=0,
            last_error=None,
        )
    at = now or datetime.now(UTC)
    timestamps = []
    for item in items:
        raw = getattr(item, 'enqueued_at', None)
        if not raw:
            continue
        try:
            parsed = datetime.fromisoformat(str(raw).replace('Z', '+00:00'))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        timestamps.append((parsed, str(raw)))
    timestamps.sort(key=lambda pair: pair[0])
    oldest_seconds = (
        max(0.0, (at - timestamps[0][0]).total_seconds()) if timestamps else 0.0
    )
    attempts = [int(getattr(item, 'attempts', 0)) for item in items]
    last_error = next(
        (
            str(item.last_error)
            for item in reversed(items)
            if getattr(item, 'last_error', None)
        ),
        None,
    )
    return ProjectionBacklog(
        count=len(items),
        oldest_enqueued_at=timestamps[0][1] if timestamps else None,
        oldest_seconds=oldest_seconds,
        max_attempts=max(attempts),
        failed_at_cap=sum(
            1 for value in attempts if value >= MAX_PROJECTION_ATTEMPTS
        ),
        last_error=last_error,
    )


class OutboxDrainer:
    """Idempotently project durable store obligations into the retrieval index."""

    def __init__(
        self,
        backend,
        *,
        project: Callable,
        remove: Callable[[str], None],
        withdrawal_journal: IndexQueryWithdrawalJournal | None = None,
        withdraw_results: Callable[[tuple[str, ...]], None] | None = None,
        classify: Callable | None = None,
        project_links: Callable | None = None,
        poll_seconds: float = 0.3,
    ) -> None:
        if (withdrawal_journal is None) != (withdraw_results is None):
            raise ValueError(
                'query-withdrawal journal and consumer must be configured together'
            )
        self.backend = backend
        self.project = project
        self.remove = remove
        # A change to a record's citations or notes alone refreshes its links;
        # without this callback the whole record is projected again, which
        # writes them too.
        self.project_links = project_links or project
        # The callback owns the fenced canonical commit on the worker's
        # independent connection, serialized with foreground writes.
        self.classify = classify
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
                raise TimeoutError('projection drainer is still running; its backend remains open')
        close = getattr(self.backend, 'close', None)
        if callable(close):
            close()

    def drain_once(self, *, limit: int = 100, max_attempts: int | None = MAX_PROJECTION_ATTEMPTS) -> int:
        if time.monotonic() < self._retry_at:
            return 0
        completed = 0
        from daecore.memory.canonical.errors import MemoryWriteTimeError
        from daecore.memory.deferred_classification import ClassificationDeferred

        for item in self.backend.pending_projection(
            limit=limit, max_attempts=max_attempts, include_held_classification=False,
        ):
            projected = False
            try:
                if item.op == 'classify':
                    if self.classify is None:
                        raise ClassificationDeferred('no classification worker is configured')
                    # Completion owns its atomic stage-to-publication handoff.
                    self.classify(item)
                elif item.op == 'delete':
                    self.remove(item.record_id)
                else:
                    record = self.backend.get_record(item.record_id)
                    if record is None:
                        self.remove(item.record_id)
                    elif item.op == 'links':
                        self.project_links(record)
                    else:
                        self.project(record)
                projected = True
                if item.op != 'classify':
                    self.backend.complete_projection(item.seq)
                completed += 1
            except ProjectionDeferred:
                break
            except (ClassificationDeferred, MemoryWriteTimeError) as exc:
                # A hold or regressed clock says nothing about whether the
                # body classifies; retain the stage without spending retries.
                try:
                    self.backend.record_projection_failure(
                        item.seq, _failure_detail(exc), spend_attempt=False,
                    )
                except Exception as record_exc:  # noqa: BLE001 - reported; losing the record never stops the drain
                    print(
                        'daecore: could not record deferred classification for '
                        f'outbox seq {item.seq}: {_failure_detail(record_exc)}',
                        file=sys.stderr,
                    )
                continue
            except Exception as exc:  # noqa: BLE001 — retry is the contract
                from daecore.inference.model.registry import ModelStagingInProgress
                from daecore.memory.canonical.access_lock import StoreAccessBusyError
                from daecore.memory.canonical.errors import MemoryStoreLockTimeout
                from daecore.security.key_material import KeyMaterialUnavailableError
                from daecore.storage.index.generations import GenerationLeaseHeldError
                from daecore.storage.index.key import IndexKeyUnavailable

                # Expected resource ownership waits already have their own
                # status surfaces. Leave the obligation unchanged.
                if isinstance(exc,
                    GenerationLeaseHeldError | IndexKeyUnavailable | KeyMaterialUnavailableError
                    | MemoryStoreLockTimeout | ModelStagingInProgress | StoreAccessBusyError,
                ):
                    break
                delay = _environmental_retry_delay(exc, poll_seconds=self.poll_seconds)
                if projected or delay is not None:
                    # An acknowledgment failure also says nothing about the
                    # record: its index write already succeeded. Replay it
                    # after backoff without spending a content retry.
                    self._retry_at = time.monotonic() + (self.poll_seconds if delay is None else delay)
                    try:
                        self.backend.record_projection_failure(
                            item.seq, _failure_detail(exc), spend_attempt=False,
                        )
                    except Exception as record_exc:  # noqa: BLE001 - reported; losing the record never stops the drain
                        print(
                            'daecore: could not record deferred projection for '
                            f'outbox seq {item.seq}: {_failure_detail(record_exc)}',
                            file=sys.stderr,
                        )
                    break
                try:
                    self.backend.record_projection_failure(item.seq, _failure_detail(exc))
                except Exception as record_exc:  # noqa: BLE001 - reported; losing the record never stops the drain
                    # The attempt counter is what caps retries and what doctor
                    # reads; losing it silently would mask a wedged outbox.
                    print(
                        'daecore: could not record projection failure for '
                        f'outbox seq {item.seq}: {_failure_detail(record_exc)}',
                        file=sys.stderr,
                    )
        completed += self._drain_query_withdrawals(limit=limit)
        return completed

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
            # A publisher owns the generation briefly; the journal remains
            # available once that lease ends. Keep the ordinary poll delay.
            if not isinstance(exc, GenerationLeaseHeldError):
                print(
                    f'daecore: query-withdrawal journal unavailable ({exc})',
                    file=sys.stderr,
                )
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
                if not isinstance(exc, GenerationLeaseHeldError):
                    print(
                        f'daecore: query-withdrawal cleanup deferred ({exc})',
                        file=sys.stderr,
                    )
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
        backend read is still broken there.
        """
        if time.monotonic() < self._retry_at:
            return False
        try:
            if self.backend.pending_projection(
                limit=1,
                max_attempts=MAX_PROJECTION_ATTEMPTS,
                include_held_classification=False,
            ):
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
                print(f'daecore: projection polling failed; retrying ({exc})', file=sys.stderr)
                if self._stop.wait(retry_delay):
                    break
                retry_delay = min(30.0, retry_delay * 2)
            else:
                retry_delay = max(1.0, self.poll_seconds)


__all__ = [
    'IndexQueryWithdrawalJournal',
    'OutboxDrainer',
    'ProjectionBacklog',
    'ProjectionDeferred',
    'QueryResultWithdrawal',
    'QueryWithdrawalJournalError',
    'carry_query_result_withdrawals',
    'enqueue_query_result_withdrawals',
    'summarize_pending',
]
