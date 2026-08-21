"""Background consumer for the canonical projection outbox."""
from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

MAX_PROJECTION_ATTEMPTS = 5
"""Retry budget per obligation before the drainer stops re-attempting it.

A record whose content deterministically breaks projection would otherwise be
retried every poll cycle forever. At the cap the drainer skips the row; it
stays visible to diagnostics (doctor / health read the outbox uncapped), and
the record itself remains canonical in the store.
"""

_SCHEMA_DRIFT_RETRY_SECONDS = 30.0
"""Minimum delay before retrying work against an outdated index schema."""


class ProjectionDeferred(RuntimeError):
    """Expected publication contention; leave the obligation untouched."""


def _is_index_schema_drift(error: BaseException) -> bool:
    """Whether a database operation failed because the index layout is old."""
    from daecore.storage.encrypted import DB_OPERATIONAL_ERRORS

    if not isinstance(error, DB_OPERATIONAL_ERRORS):
        return False
    text = str(error).lower()
    return (
        'no column named' in text
        or 'no such column' in text
        or 'no such table' in text
    )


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
        poll_seconds: float = 0.3,
        start: bool = True,
    ) -> None:
        self.backend = backend
        self.project = project
        self.remove = remove
        self.poll_seconds = max(0.01, float(poll_seconds))
        self._schema_retry_at = 0.0
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        if start:
            self.start()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run,
            name='daecore-projection-outbox',
            daemon=True,
        )
        self._thread.start()

    def notify(self) -> None:
        self._wake.set()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, timeout))
        close = getattr(self.backend, 'close', None)
        if callable(close):
            close()

    def drain_once(self, *, limit: int = 100) -> int:
        if time.monotonic() < self._schema_retry_at:
            return 0
        completed = 0
        for item in self.backend.pending_projection(
            limit=limit, max_attempts=MAX_PROJECTION_ATTEMPTS,
        ):
            try:
                if item.op == 'delete':
                    self.remove(item.record_id)
                else:
                    record = self.backend.get_record(item.record_id)
                    if record is None:
                        self.remove(item.record_id)
                    else:
                        self.project(record)
                self.backend.complete_projection(item.seq)
                completed += 1
            except ProjectionDeferred:
                break
            except Exception as exc:  # noqa: BLE001 — retry is the contract
                from daecore.inference.model.registry import (
                    ModelStagingInProgress,
                )
                from daecore.security.sqlcipher_keystore import (
                    KeystoreUnavailableError,
                )
                from daecore.storage.index_generations import (
                    GenerationLeaseHeldError,
                )
                from daecore.storage.index_key import IndexKeyUnavailable

                # Conditions that say nothing about this record: publication
                # contention, an unavailable index key, and a model bundle
                # mid-staging are store-wide and transient. The attempt budget
                # exists to identify a record whose own content cannot
                # project, so only record-specific failures may spend it —
                # otherwise a locked keychain (or a multi-minute embedder
                # download on first run) would exhaust five attempts in ~1.5s
                # and strand healthy records outside the index forever.
                if isinstance(
                    exc,
                    GenerationLeaseHeldError
                    | IndexKeyUnavailable
                    | KeystoreUnavailableError
                    | ModelStagingInProgress,
                ):
                    break
                if _is_index_schema_drift(exc):
                    # The record did not cause a missing index table or column.
                    # Keep the error visible without using its five record
                    # retries, and throttle the whole worker because every row
                    # would hit the same outdated layout.
                    self._schema_retry_at = (
                        time.monotonic() + _SCHEMA_DRIFT_RETRY_SECONDS
                    )
                    try:
                        self.backend.record_projection_failure(
                            item.seq, str(exc), spend_attempt=False,
                        )
                    except Exception as record_exc:
                        print(
                            'daecore: could not record index-schema failure for '
                            f'outbox seq {item.seq}: {record_exc}',
                            file=sys.stderr,
                        )
                    break
                try:
                    self.backend.record_projection_failure(item.seq, str(exc))
                except Exception as record_exc:
                    # The attempt counter is what caps retries and what doctor
                    # reads; losing it silently would mask a wedged outbox.
                    print(
                        'daecore: could not record projection failure for '
                        f'outbox seq {item.seq}: {record_exc}',
                        file=sys.stderr,
                    )
        return completed

    def _has_pending_work(self) -> bool:
        """Cheaply distinguish an idle poll from a background execution.

        A failed probe deliberately returns ``True`` so the real drain runs
        inside its operation scope and emits normal failure telemetry if the
        backend read is still broken there.
        """
        if time.monotonic() < self._schema_retry_at:
            return False
        try:
            return bool(self.backend.pending_projection(
                limit=1,
                max_attempts=MAX_PROJECTION_ATTEMPTS,
            ))
        except Exception:  # noqa: BLE001 - preserve traced failure behavior
            return True

    def _drain_if_pending(self) -> int:
        """Drain one batch only when an eligible obligation exists."""
        if not self._has_pending_work():
            return 0

        from daecore.daemon.maintenance.quiescence import background_mutation_unit

        with background_mutation_unit("projection-outbox") as admitted:
            return self.drain_once() if admitted else 0

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.poll_seconds)
            self._wake.clear()
            if self._stop.is_set():
                break
            self._drain_if_pending()


__all__ = [
    'MAX_PROJECTION_ATTEMPTS',
    'OutboxDrainer',
    'ProjectionBacklog',
    'ProjectionDeferred',
    'summarize_pending',
]
