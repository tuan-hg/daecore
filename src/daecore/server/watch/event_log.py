"""What live updates record: one line per outcome in the reindex event log, without document text."""
from __future__ import annotations

import os

from daecore import exception_text
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.relay_support.diagnostics import stderr_note


def watcher_failed(error: str) -> None:
    """Record that this process's watcher boot did not produce a live watcher."""
    append_reindex_event({
        'kind': 'watcher_failed',
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0,
        'error': error,
        'pid': os.getpid(),
    })


def native_watcher_failed(error: str) -> None:
    """Record failure of the independent native-memory filesystem observer."""
    append_reindex_event({
        'kind': 'native_watcher_failed',
        'error': error,
        'pid': os.getpid(),
    })


def append_reindex_event(event: dict) -> None:
    """Append one event line to reindex_events.jsonl. Best-effort.

    Schema (v1) includes ordinary delta outcomes plus explicit watcher
    lifecycle, overload-recovery, durable-pause, and native-sync records.
    Common delta fields are:
        {
          "ts": "<ISO8601 UTC>",
          "kind": "created" | "modified" | "deleted" | "no_match"
                | "no_chunks" | "error",
          "source_path": "<repo-relative posix>" (omitted on watcher_failed),
          "inserted": <int>, "deleted": <int>, "unchanged": <int>,
          "chunk_count": <int>,
          "duration_ms": <int> (apply latency; omitted on watcher_failed),
          "error": "<msg>" (only on watcher_failed)
        }
    """
    import json as _json
    from datetime import UTC as _UTC
    from datetime import datetime as _dt

    from daecore.observability.rotate import append_with_rotation as _rotate_append
    try:
        path = query_log.reindex_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        full = {'ts': _dt.now(_UTC).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z', **event}
        issues = validate_event_record('reindex_events', full, file=path.name)
        if issues:
            stderr_note(f"daecore reindex_log: dropped invalid event ({issues[0].message})", bounded=True)
            return
        line = _json.dumps(full, ensure_ascii=False, separators=(',', ':')) + '\n'
        _rotate_append(path, line)
    except OSError as e:
        stderr_note(f"daecore reindex_log: append failed ({exception_text.reason(e)})", bounded=True)


def native_sync_event(report, source_path: str, duration_ms: int) -> dict:
    """One native_memory_sync event, shaped to the reindex_events schema."""
    errors = [*report.errors, *(f'skipped: {item}' for item in report.skipped)]
    return {
        'kind': 'native_memory_sync',
        'source_path': source_path,
        'inserted': report.records_imported,
        'updated': report.records_updated,
        'deleted': report.records_withdrawn,
        'withdrawn': report.records_withdrawn,
        'pending_removal': report.records_pending_removal,
        'transient_unavailable_sources': report.transient_unavailable_sources,
        'unchanged': report.skipped_unchanged,
        'chunk_count': report.records_imported + report.records_updated,
        'duration_ms': duration_ms,
        'errors': errors,
        'substages': {
            stage: round(elapsed, 3) for stage, elapsed in sorted(report.stage_ms.items())
        },
        'unchanged_replays': report.unchanged_replays,
    }


def update_failed(source_path: str, error: str, *, chunk_count: int = 0) -> None:
    """Record an update that did not happen, with the counts every reader of an update's line expects."""
    append_reindex_event({
        'kind': 'error',
        'source_path': source_path,
        'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': chunk_count,
        'error': error,
    })


def queue_error(kind: str, identity: str, exc: BaseException) -> None:
    update_failed(identity, f'{kind} queue callback failed: {exception_text.reason(exc)}')


def queue_exhausted(
    scope: str,
    attempts: int,
    reason: str,
    *,
    resumes: str,
) -> None:
    """Persist a visible receipt after bounded recovery attempts, naming what resumes the scope."""
    # attempts == 0 means the work never got a recovery attempt at all — a
    # shutdown drain retained it (e.g. admission fenced while the daemon was
    # stopping); "blocked after 0 recovery attempts" would misread as a
    # failure count.
    detail = (
        f'watcher scope blocked after {attempts} recovery attempts: {reason}'
        if attempts > 0
        else f'watcher scope retained unapplied work at shutdown: {reason}'
    )
    update_failed(scope, f'{detail}; {resumes}')


def native_queue_exhausted(scope: str, attempts: int, reason: str) -> None:
    # Maintenance-fence refusals DEFER (never exhaust), so reaching here means
    # the native sync itself failed repeatedly, each time against a freshly
    # read file list.
    queue_exhausted(
        scope,
        attempts,
        reason,
        resumes='it resumes on its next change after a short cooldown or after the next full native-memory sync',
    )


def scope_rearmed(scope: str) -> None:
    """A change after a blocked scope's cooldown re-armed its recovery."""
    append_reindex_event({
        'kind': 'watcher_unblocked',
        'scope': scope,
        'recovery': 'change-after-cooldown',
    })


def corpus_queue_overflowed(scope: str, dropped: int) -> None:
    append_reindex_event({
        'kind': 'watcher_overflow',
        'scope': scope,
        'dropped_paths': dropped,
        'recovery': 'workspace-inventory-rescan',
    })


def native_queue_overflowed(scope: str, dropped: int) -> None:
    append_reindex_event({
        'kind': 'native_watcher_overflow',
        'scope': scope,
        'dropped_paths': dropped,
        'recovery': 'native-source-reconciliation',
    })
