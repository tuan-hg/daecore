"""Operator forget protocol helpers for generated-memory records."""
from __future__ import annotations

import getpass
import json
import os
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from daecore.memory.schema import (
    MemoryEdge,
    MemoryEvent,
    MemoryRecord,
    format_time,
    origin_workspaces,
    parse_time,
    utc_now,
)
from daecore.memory.store import MemoryStore
from daecore.observability.semconv import validate_event_record
from daecore.paths import home as default_home

FORGET_SCHEMA_VERSION = 2
FORGET_OPERATION_KIND = 'daecore_forget_operation'
FORGET_SNAPSHOT_KIND = 'daecore_forget_snapshot'
FORGET_OPERATIONS_FILE = 'forget_operations.jsonl'
FORGET_DELAY_MIN_HOURS = 1.0
FORGET_DELAY_DEFAULT_HOURS = 24.0
FORGET_RECOVERY_MIN_DAYS = 7
FORGET_RECOVERY_DEFAULT_DAYS = 30


class ForgetError(RuntimeError):
    """Raised when a forget operation cannot be planned or executed safely."""


@dataclass(frozen=True)
class ForgetSelector:
    workspace: str | None = None
    before: str | datetime | None = None
    all_records: bool = False


@dataclass(frozen=True)
class ForgetPlan:
    selector: dict[str, Any]
    record_ids: list[str]
    record_count: int
    confirmation_phrase: str


@dataclass(frozen=True)
class ForgetScheduleResult:
    forget_id: str
    record_count: int
    execute_after: datetime
    recovery_expires_at: datetime


@dataclass
class ForgetOperation:
    forget_id: str
    selector: dict[str, Any]
    record_ids: list[str]
    record_count: int
    status: str
    created_at: datetime
    execute_after: datetime
    recovery_expires_at: datetime
    canceled_at: datetime | None = None
    executed_at: datetime | None = None
    snapshot_path: Path | None = None


@dataclass(frozen=True)
class ForgetExecutionResult:
    forget_id: str
    record_count: int
    snapshot_path: Path | None


@dataclass(frozen=True)
class ForgetRecoveryResult:
    snapshot_path: Path
    records_recovered: int
    edges_recovered: int


def _utc_now() -> datetime:
    return utc_now()


def _daecore_home(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return default_home()


def _operations_path(config) -> Path:
    return _daecore_home(config) / FORGET_OPERATIONS_FILE


def _archon_path(config) -> Path:
    return _daecore_home(config) / 'archon.jsonl'


def _quarantine_dir(config) -> Path:
    return _daecore_home(config) / 'quarantine'


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        with tmp.open('w', encoding='utf-8', newline='\n') as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic_write_text(
        path,
        ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows),
    )


def _append_archon_event(
    config,
    kind: str,
    *,
    now: datetime,
    level: str = 'info',
    **extra: Any,
) -> None:
    path = _archon_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        'schema_version': FORGET_SCHEMA_VERSION,
        'kind': kind,
        'level': level,
        'timestamp': format_time(now),
        'created_at': format_time(now),
        'operator': getpass.getuser(),
        **extra,
    }
    if validate_event_record('archon', event, file=path.name):
        return
    with path.open('a', encoding='utf-8', newline='\n') as fh:
        fh.write(json.dumps(event, sort_keys=True) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def _resolve_workspace_selector(token: str) -> str:
    """Resolve a `--workspace` token (ws-id or unique display name) to a ws-id.

    Fails loud on an unknown token — a forget selector must never silently
    widen or match nothing because of a typo.
    """
    from daecore.workspace.registry import load_registry

    try:
        registry = load_registry()
    except ValueError as exc:
        raise ForgetError(f'workspace registry is not loadable: {exc}') from exc
    if registry.get(token) is not None:
        return token
    named = [e for e in registry.workspaces if e.display_name == token]
    if len(named) == 1:
        return named[0].workspace_id
    if len(named) > 1:
        raise ForgetError(
            f'workspace name {token!r} is ambiguous; use its workspace_id'
        )
    raise ForgetError(f'unknown workspace: {token!r} (not a registered id or name)')


def _selector_to_dict(selector: ForgetSelector) -> dict[str, Any]:
    active = [
        value is not None and value is not False
        for value in (selector.workspace, selector.before, selector.all_records)
    ]
    if sum(active) != 1:
        raise ForgetError('choose exactly one forget selector: --workspace, --before, or --all')
    if selector.workspace is not None:
        return {
            'type': 'workspace',
            'workspace_id': _resolve_workspace_selector(selector.workspace),
        }
    if selector.before is not None:
        return {
            'type': 'before',
            'before': format_time(parse_time(selector.before)),
        }
    return {'type': 'all'}


def _workspace_matches(record: MemoryRecord, workspace_id: str) -> bool:
    return workspace_id in origin_workspaces(record)


def _matches_selector(record: MemoryRecord, selector: dict[str, Any]) -> bool:
    selector_type = selector['type']
    if selector_type == 'all':
        return True
    if selector_type == 'workspace':
        return _workspace_matches(record, selector['workspace_id'])
    if selector_type == 'before':
        # --before compares created_at only. A legacy persisted operation may
        # still carry a 'by' key; it is ignored so the comparison never widens
        # to a validity field.
        if record.created_at is None:
            return False
        return record.created_at < parse_time(selector['before'])
    raise ForgetError(f'unsupported forget selector type: {selector_type!r}')


def required_confirmation_phrase(record_count: int, *, all_records: bool = False) -> str:
    if all_records:
        return (
            'I understand I am erasing ALL my Daecore memory and this '
            'cannot be undone after 30 days'
        )
    return (
        f'I understand I am erasing {record_count} records and this '
        'cannot be undone after 30 days'
    )


def plan_forget(config, selector: ForgetSelector) -> ForgetPlan:
    selector_payload = _selector_to_dict(selector)
    store = MemoryStore(config)
    records = [
        record for record in store.list_records(include_inactive=True)
        if _matches_selector(record, selector_payload)
    ]
    records.sort(key=lambda item: (item.created_at, item.id))
    if not records:
        raise ForgetError('no matching generated-memory records')
    return ForgetPlan(
        selector=selector_payload,
        record_ids=[record.id for record in records],
        record_count=len(records),
        confirmation_phrase=required_confirmation_phrase(
            len(records),
            all_records=selector_payload['type'] == 'all',
        ),
    )


def _delay_hours(value: float | None) -> float:
    if value is None:
        raw = os.environ.get('DAECORE_FORGET_DELAY_HOURS', '').strip()
        value = float(raw) if raw else FORGET_DELAY_DEFAULT_HOURS
    return max(FORGET_DELAY_MIN_HOURS, float(value))


def _recovery_days(value: int | None) -> int:
    if value is None:
        raw = os.environ.get('DAECORE_FORGET_RECOVERY_DAYS', '').strip()
        value = int(raw) if raw else FORGET_RECOVERY_DEFAULT_DAYS
    return max(FORGET_RECOVERY_MIN_DAYS, int(value))


def _operation_to_dict(operation: ForgetOperation) -> dict[str, Any]:
    return {
        'schema_version': FORGET_SCHEMA_VERSION,
        'kind': FORGET_OPERATION_KIND,
        'forget_id': operation.forget_id,
        'selector': dict(operation.selector),
        'record_ids': list(operation.record_ids),
        'record_count': operation.record_count,
        'status': operation.status,
        'created_at': format_time(operation.created_at),
        'execute_after': format_time(operation.execute_after),
        'recovery_expires_at': format_time(operation.recovery_expires_at),
        'canceled_at': (
            format_time(operation.canceled_at) if operation.canceled_at else None
        ),
        'executed_at': (
            format_time(operation.executed_at) if operation.executed_at else None
        ),
        'snapshot_path': str(operation.snapshot_path) if operation.snapshot_path else None,
    }


def _operation_from_dict(data: dict[str, Any]) -> ForgetOperation:
    if data.get('kind') != FORGET_OPERATION_KIND:
        raise ForgetError(f"unsupported forget operation kind: {data.get('kind')!r}")
    schema_version = int(data.get('schema_version', 0))
    if schema_version > FORGET_SCHEMA_VERSION:
        raise ForgetError(
            f'forget operation schema_version {schema_version} is newer '
            f'than this runtime supports ({FORGET_SCHEMA_VERSION})'
        )
    snapshot = data.get('snapshot_path')
    return ForgetOperation(
        forget_id=data['forget_id'],
        selector=dict(data.get('selector') or {}),
        record_ids=list(data.get('record_ids') or []),
        record_count=int(data.get('record_count', 0)),
        status=data.get('status', 'pending'),
        created_at=parse_time(data.get('created_at')),
        execute_after=parse_time(data.get('execute_after')),
        recovery_expires_at=parse_time(data.get('recovery_expires_at')),
        canceled_at=(
            parse_time(data.get('canceled_at')) if data.get('canceled_at') else None
        ),
        executed_at=(
            parse_time(data.get('executed_at')) if data.get('executed_at') else None
        ),
        snapshot_path=Path(snapshot) if snapshot else None,
    )


def _read_operations(config) -> list[ForgetOperation]:
    path = _operations_path(config)
    if not path.exists():
        return []
    operations: list[ForgetOperation] = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        operations.append(_operation_from_dict(json.loads(line)))
    return operations


def _write_operations(config, operations: list[ForgetOperation]) -> None:
    _write_jsonl(
        _operations_path(config),
        [_operation_to_dict(operation) for operation in operations],
    )


def schedule_forget(
    config,
    selector: ForgetSelector,
    *,
    confirmation: str,
    now: datetime | None = None,
    delay_hours: float | None = None,
    recovery_days: int | None = None,
) -> ForgetScheduleResult:
    at = now or _utc_now()
    plan = plan_forget(config, selector)
    if confirmation != plan.confirmation_phrase:
        raise ForgetError('confirmation did not match the required phrase')
    execute_after = at + timedelta(hours=_delay_hours(delay_hours))
    recovery_expires_at = execute_after + timedelta(days=_recovery_days(recovery_days))
    forget_id = f'fg_{uuid.uuid4().hex[:12]}'
    operation = ForgetOperation(
        forget_id=forget_id,
        selector=plan.selector,
        record_ids=plan.record_ids,
        record_count=plan.record_count,
        status='pending',
        created_at=at,
        execute_after=execute_after,
        recovery_expires_at=recovery_expires_at,
    )
    _append_archon_event(
        config,
        'forget_requested',
        now=at,
        forget_id=forget_id,
        selector=plan.selector,
        record_count=plan.record_count,
    )
    _append_archon_event(
        config,
        'forget_confirmed',
        now=at,
        forget_id=forget_id,
        execute_after=format_time(execute_after),
        recovery_expires_at=format_time(recovery_expires_at),
    )
    # Append to the journal UNDER the store lock. The autonomous sweep mutates
    # the same whole-list journal under this lock; an unsynchronized append here
    # could revert a just-executed op back to 'pending' (last-writer-wins),
    # re-arming it for a duplicate sweep + duplicate forget_executed audit row.
    # plan_forget + confirmation + the archon appends stay OUTSIDE the lock
    # (plan_forget reads the store; the file lock is not reentrant across store
    # instances).
    store = MemoryStore(config)
    with store._locked():
        operations = _read_operations(config)
        operations.append(operation)
        _write_operations(config, operations)
    return ForgetScheduleResult(
        forget_id=forget_id,
        record_count=plan.record_count,
        execute_after=execute_after,
        recovery_expires_at=recovery_expires_at,
    )


def list_forgets(config, *, include_completed: bool = False) -> list[ForgetOperation]:
    operations = _read_operations(config)
    if include_completed:
        return operations
    return [
        operation for operation in operations
        if operation.status in {'pending', 'executing'}
    ]


def _find_operation(operations: list[ForgetOperation], forget_id: str) -> ForgetOperation:
    for operation in operations:
        if operation.forget_id == forget_id:
            return operation
    raise ForgetError(f'forget operation not found: {forget_id}')


def cancel_forget(
    config,
    forget_id: str,
    *,
    now: datetime | None = None,
) -> ForgetOperation:
    at = now or _utc_now()
    # Serialize the journal read-modify-write on the SAME store lock that
    # execute_due_forgets now holds. The autonomous sweep (daemon startup,
    # per-MCP-call background sweep, per-CLI-invocation sweep) can fire in a
    # racing thread/process; without this lock an at-/just-past-due op could be
    # swept to 'executed' while this whole-list write clobbers it back to
    # 'canceled' (lost-update — records gone, journal lies, operator gets no
    # error). Re-read INSIDE the lock so the status guards below see the
    # sweep's committed 'executed'/'executing' state and raise instead.
    store = MemoryStore(config)
    with store._locked():
        operations = _read_operations(config)
        operation = _find_operation(operations, forget_id)
        if operation.status == 'executed':
            raise ForgetError(
                f'forget already executed at {format_time(operation.executed_at)}; '
                'use daecore store recover --from <snapshot> to restore'
            )
        if operation.status == 'executing':
            raise ForgetError(
                'forget execution has already started; wait for completion or '
                'rerun daecore store forget --execute-due to resume'
            )
        if operation.status == 'canceled':
            return operation
        operation.status = 'canceled'
        operation.canceled_at = at
        _write_operations(config, operations)
    # Archon append stays OUTSIDE the lock: it opens no MemoryStore, and the
    # cross-process file lock is not reentrant across store instances.
    _append_archon_event(
        config,
        'forget_aborted',
        now=at,
        forget_id=forget_id,
    )
    return operation


def _write_records(path: Path, records: list[MemoryRecord]) -> None:
    _write_jsonl(path, [record.to_dict() for record in records])


def _write_events(path: Path, events: list[MemoryEvent]) -> None:
    _write_jsonl(path, [event.to_dict() for event in events])


def _write_edges(path: Path, edges: list[MemoryEdge]) -> None:
    _write_jsonl(path, [edge.to_dict() for edge in edges])


def _snapshot_path(config, operation: ForgetOperation, *, now: datetime) -> Path:
    stamp = format_time(now).replace(':', '').replace('-', '').replace('.', '')
    stamp = stamp.replace('Z', 'Z')
    return _quarantine_dir(config) / f'pre-forget-{stamp}-{operation.forget_id}'


def _create_snapshot(
    config,
    operation: ForgetOperation,
    *,
    records: list[MemoryRecord],
    events: list[MemoryEvent],
    edges: list[MemoryEdge],
    now: datetime,
    store: MemoryStore,
) -> Path:
    """Materialize a recovery snapshot directory.

    Encrypted homes write a standard ``memory/store.enc`` with the SAME
    installation-global memory key as the canonical store. This closes the durable plaintext
    recovery copy without adding a second key hierarchy. Legacy JSONL homes
    retain their native JSONL snapshot layout.
    """
    path = _snapshot_path(config, operation, now=now)
    if path.exists():
        raise ForgetError(f'forget snapshot already exists: {path}')
    memory_dir = path / 'memory'
    memory_dir.mkdir(parents=True)
    main_store_backend = getattr(store, 'backend_kind', 'jsonl')
    if main_store_backend == 'sqlcipher':
        snapshot_backend = store._snapshot_backend(memory_dir)
        try:
            snapshot_backend.commit_rekey(
                records={record.id: record for record in records},
                events=events,
                edges={edge.id: edge for edge in edges},
                bindings=[],
            )
        finally:
            snapshot_backend.close()
        snapshot_files = {'store': 'memory/store.enc'}
        snapshot_backend_kind = 'sqlcipher'
    else:
        _write_records(memory_dir / 'records.jsonl', records)
        _write_events(memory_dir / 'events.jsonl', events)
        _write_edges(memory_dir / 'edges.jsonl', edges)
        snapshot_files = {
            'records': 'memory/records.jsonl',
            'events': 'memory/events.jsonl',
            'edges': 'memory/edges.jsonl',
        }
        snapshot_backend_kind = 'jsonl'
    # Forensic-manifest accuracy: under the SqlcipherBackend the main
    # store has no records.jsonl/events.jsonl/edges.jsonl files —
    # records live in store.enc tables. Reflect that reality so the
    # manifest is honest about where the records came from.
    if main_store_backend == 'sqlcipher':
        main_store_files: dict[str, str] = {
            'records': 'store.enc:records',
            'events': 'store.enc:events',
            'edges': 'store.enc:edges',
        }
    else:
        main_store_files = {
            'records': 'records.jsonl',
            'events': 'events.jsonl',
            'edges': 'edges.jsonl',
        }
    manifest = {
        'schema_version': FORGET_SCHEMA_VERSION,
        'kind': FORGET_SNAPSHOT_KIND,
        'forget_id': operation.forget_id,
        'created_at': format_time(now),
        'expires_at': format_time(operation.recovery_expires_at),
        'selector': dict(operation.selector),
        'record_ids': [record.id for record in records],
        'record_count': len(records),
        'snapshot_backend': snapshot_backend_kind,
        'files': snapshot_files,
        # Main store backend at snapshot time — restore tooling reads
        # this to decide JSONL repopulation vs SQLCipher INSERT.
        'main_store_backend': main_store_backend,
        'main_store_files': main_store_files,
    }
    _atomic_write_text(
        path / 'manifest.json',
        json.dumps(manifest, indent=2, sort_keys=True) + '\n',
    )
    return path


def _event_related_to_ids(event: MemoryEvent, record_ids: set[str]) -> bool:
    return event.record_id in record_ids or any(
        item in record_ids for item in event.coactivated_ids
    )


def _due_operations(operations: list[ForgetOperation], at: datetime) -> list[ForgetOperation]:
    """Operations eligible for execution at ``at``.

    A pending op is due once its ``execute_after`` has elapsed. An
    ``executing`` op is ALWAYS due-now: it is a crash-resume that must
    re-run regardless of clock, or its records stay live behind a
    forget marked half-complete (guards the interrupted-resume path).
    """
    return [
        operation for operation in operations
        if (
            operation.status == 'executing'
            or (operation.status == 'pending' and operation.execute_after <= at)
        )
    ]


def forget_watermark(config, *, now: datetime | None = None) -> bool:
    """Cheap read-path gate: is any forget due at ``now``?

    Reads the small ``forget_operations.jsonl`` journal (the durable
    ``scheduled_for`` of record) and reports whether a sweep would do any
    work. Returns ``True`` when any op is ``executing`` (crash-resume, due
    regardless of clock) OR any ``pending`` op's ``execute_after`` has
    elapsed. The entry-path hooks call this before paying for a
    ``MemoryStore`` open + file lock, so a quiet read path stays quiet.
    """
    at = now or _utc_now()
    return bool(_due_operations(_read_operations(config), at))


def execute_due_forgets(
    config,
    *,
    now: datetime | None = None,
    trigger: str = 'operator',
    store: MemoryStore | None = None,
) -> list[ForgetExecutionResult]:
    """Delete every due forget's records.

    ``store``: reuse a caller-owned store instead of opening a fresh one. The
    daemon passes its singleton so the deletions this sweep writes enqueue
    projection obligations on the instance the drainer actually reads — a
    throwaway store's obligations die with it, leaving forgotten records
    live in the index until the next refresh. Callers on a hot path pass a
    factory to ``maybe_sweep_due`` instead, so nothing is opened unless a
    forget is actually due.
    """
    at = now or _utc_now()
    store = store or MemoryStore(config)
    results: list[ForgetExecutionResult] = []
    with store._locked():
        # Re-read the journal UNDER the store lock. With autonomous entry
        # points (daemon startup, MCP/CLI ticks) the sweep can now race
        # itself across threads/processes; a pre-lock read + post-lock
        # write would let two sweeps double-snapshot the same op or clobber
        # each other's journal flush. The store file-lock (cross-process
        # via msvcrt/fcntl) serializes all entry points, and re-reading
        # inside it means a sweep that lost the race sees the winner's
        # already-'executed' rows and filters them out as not-due.
        operations = _read_operations(config)
        due = _due_operations(operations, at)
        if not due:
            return []
        records = store._backend._read_records()
        edges = store._backend._read_edges()
        events = store.list_events()
        for operation in due:
            snapshot: Path
            result_count: int
            delete_ids = {
                record_id for record_id in operation.record_ids
                if record_id in records
            }
            if operation.status == 'pending':
                selected_records = [
                    records[record_id]
                    for record_id in operation.record_ids
                    if record_id in delete_ids
                ]
                selected_events = [
                    event for event in events
                    if _event_related_to_ids(event, delete_ids)
                ]
                selected_edges = [
                    edge for edge in edges.values()
                    if edge.source_id in delete_ids or edge.target_id in delete_ids
                ]
                snapshot = _create_snapshot(
                    config,
                    operation,
                    records=selected_records,
                    events=selected_events,
                    edges=selected_edges,
                    now=at,
                    store=store,
                )
                operation.status = 'executing'
                operation.snapshot_path = snapshot
                _write_operations(config, operations)
                result_count = len(selected_records)
            else:
                if operation.snapshot_path is None:
                    raise ForgetError(
                        f'forget operation {operation.forget_id} is executing '
                        'without a recovery snapshot'
                    )
                snapshot = operation.snapshot_path
                if not snapshot.exists():
                    raise ForgetError(
                        f'forget recovery snapshot is missing: {snapshot}'
                    )
                result_count = operation.record_count
            for record_id in delete_ids:
                records.pop(record_id, None)
            edges = {
                edge_id: edge for edge_id, edge in edges.items()
                if edge.source_id not in delete_ids and edge.target_id not in delete_ids
            }
            results.append(ForgetExecutionResult(
                forget_id=operation.forget_id,
                record_count=result_count,
                snapshot_path=snapshot,
            ))
        store._backend._write_records(records)
        store._backend._write_edges(edges)
        # Mark the operations executed ONLY after their records + stats are
        # durably gone. Flipping status inside the per-op loop (before the batch
        # writes above) let a later pending op's whole-list _write_operations
        # flush leak an earlier op's premature 'executed' to disk — excluding it
        # from retry if a later commit failed (orphaned stats) or, in a crash
        # window, leaving its records live behind a forget marked complete.
        # Deferring keeps every due op 'executing' (re-runnable) until durable.
        for operation in due:
            operation.status = 'executed'
            operation.executed_at = at
        # Final journal flush stays UNDER the lock so the whole
        # read-filter-snapshot-delete-write cycle is atomic against a
        # concurrent sweep. A flush outside the lock could be overwritten
        # by a racing entry-point sweep that read a now-stale operations
        # list, resurrecting an already-'executed' op.
        _write_operations(config, operations)
    for result in results:
        _append_archon_event(
            config,
            'forget_executed',
            now=at,
            forget_id=result.forget_id,
            record_count=result.record_count,
            snapshot_path=str(result.snapshot_path) if result.snapshot_path else None,
            # Discriminates an autonomous startup/entry-path sweep from an
            # operator `forget --execute-due`. Optional field on the
            # forget_executed event schema (semconv); validates either way.
            trigger=trigger,
        )
    return results


# ---------------------------------------------------------------------------
# Autonomous entry-path sweep — wires the executor to daemon startup and to a
# throttled cheap check on MCP/CLI activity, so a forget due during downtime
# fires on the NEXT daecore activity of any kind. The startup sweep + this
# entry check ARE the periodic tick; there is no separate scheduler thread.
# ---------------------------------------------------------------------------

# Default throttle window for the in-daemon MCP entry check (seconds). The
# watermark read is cheap, but the long-lived daemon serves many calls/min;
# the throttle keeps the journal read off the hot path between windows.
ENTRY_SWEEP_THROTTLE_SECONDS = 60.0

_throttle_lock = threading.Lock()
# Maps a throttle key (e.g. memory_root) -> last monotonic check timestamp.
# Process-local: meaningful only for the long-lived daemon. A fresh CLI
# interpreter starts empty, so CLI relies on the per-invocation watermark
# read (tiny JSONL) rather than this in-memory throttle.
_last_entry_check: dict[str, float] = {}


def _throttle_key(config) -> str:
    return str(getattr(config, 'memory_root', None) or _daecore_home(config))


def _throttle_passed(config, *, window_seconds: float, monotonic: float) -> bool:
    """True if enough time has elapsed since the last entry-path check.

    Records the new check timestamp when it returns True so the next call
    within the window short-circuits. Thread-safe for the daemon's
    concurrent MCP workers.
    """
    if window_seconds <= 0:
        return True
    key = _throttle_key(config)
    with _throttle_lock:
        last = _last_entry_check.get(key)
        if last is not None and (monotonic - last) < window_seconds:
            return False
        _last_entry_check[key] = monotonic
        return True


def maybe_sweep_due(
    config,
    *,
    trigger: str = 'autonomous',
    throttle_seconds: float = 0.0,
    now: datetime | None = None,
    store_factory: Callable[[], MemoryStore] | None = None,
) -> list[ForgetExecutionResult]:
    """Run the due-forget sweep IFF a forget is due — best-effort, never raises.

    The wiring primitive for autonomous execution. Order of gates (cheapest
    first):

    1. Optional in-process throttle (``throttle_seconds`` > 0): skip if the
       last check for this home was within the window. Used on the MCP hot
       path in the long-lived daemon; left at 0 for startup and CLI (which
       want every activation to be a real check).
    2. Cheap watermark read: if nothing is due, return ``[]`` without opening
       the store or taking the file lock.
    3. Full ``execute_due_forgets`` under the store lock.

    Wrapped fail-soft: a forget-journal hiccup must never break the daemon
    boot, an MCP recall, or a CLI command. The sweep is idempotent, so a
    swallowed error simply retries on the next activation.
    """
    try:
        if throttle_seconds > 0 and not _throttle_passed(
            config,
            window_seconds=throttle_seconds,
            monotonic=time.monotonic(),
        ):
            return []
        if not forget_watermark(config, now=now):
            return []
        # Resolved only AFTER the watermark gate: this runs on every MCP tool
        # call, and opening the store to discover there is nothing to sweep
        # would spend the cost the gate above exists to avoid.
        return execute_due_forgets(
            config,
            now=now,
            trigger=trigger,
            store=store_factory() if store_factory is not None else None,
        )
    except Exception:  # noqa: BLE001 — autonomous sweep is best-effort
        # Never propagate into the host path (daemon boot / recall / CLI).
        # The executor is idempotent and re-fires next activation.
        return []


def _reset_entry_throttle_for_tests() -> None:
    with _throttle_lock:
        _last_entry_check.clear()


def _snapshot_member_path(root: Path, raw: Any, *, field: str) -> Path:
    """Resolve one manifest member without allowing it to escape ``root``."""
    if not isinstance(raw, str) or not raw.strip():
        raise ForgetError(f'forget snapshot manifest field files.{field} is invalid')
    relative = Path(raw)
    if relative.is_absolute():
        raise ForgetError(
            f'forget snapshot member files.{field} must stay within the snapshot directory'
        )
    resolved_root = root.resolve()
    resolved_member = (resolved_root / relative).resolve()
    try:
        resolved_member.relative_to(resolved_root)
    except ValueError as exc:
        raise ForgetError(
            f'forget snapshot member files.{field} must stay within the snapshot directory'
        ) from exc
    return resolved_member


def _load_snapshot(
    config, path: Path,
) -> tuple[dict[str, Any], list[MemoryRecord], list[MemoryEvent], list[MemoryEdge]]:
    manifest_path = path / 'manifest.json'
    if not manifest_path.exists():
        raise ForgetError(f'forget snapshot manifest not found: {manifest_path}')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ForgetError(f'forget snapshot manifest is not valid JSON: {exc}') from exc
    if manifest.get('kind') != FORGET_SNAPSHOT_KIND:
        raise ForgetError(f"unsupported forget snapshot kind: {manifest.get('kind')!r}")
    schema_version = int(manifest.get('schema_version', 0))
    if schema_version > FORGET_SCHEMA_VERSION:
        raise ForgetError(
            f'forget snapshot schema_version {schema_version} is newer than '
            f'this runtime supports ({FORGET_SCHEMA_VERSION})'
        )
    files = manifest.get('files')
    if not isinstance(files, dict):
        raise ForgetError('forget snapshot manifest files must be an object')
    snapshot_backend = str(manifest.get('snapshot_backend') or 'jsonl')
    if snapshot_backend == 'sqlcipher':
        store_path = _snapshot_member_path(path, files.get('store'), field='store')
        if not store_path.is_file():
            raise ForgetError(f'encrypted forget snapshot store not found: {store_path}')
        main_store = MemoryStore(config)
        backend = main_store._snapshot_backend(store_path.parent, recovery_ro=True)
        try:
            records = list(backend.read_records().values())
            events = backend.read_events()
            edges = list(backend.read_edges().values())
        except Exception as exc:
            raise ForgetError(f'encrypted forget snapshot could not be read: {exc}') from exc
        finally:
            backend.close()
        return manifest, records, events, edges
    if snapshot_backend != 'jsonl':
        raise ForgetError(f'unsupported forget snapshot backend: {snapshot_backend!r}')
    memory_dir = path

    def read_rows(name: str) -> list[dict[str, Any]]:
        file_path = _snapshot_member_path(memory_dir, files.get(name), field=name)
        if not file_path.is_file():
            raise ForgetError(f'forget snapshot member not found: {file_path}')
        return [
            json.loads(line)
            for line in file_path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]

    record_rows = read_rows('records')
    # A row predating workspace attribution still restores. Its id was always
    # derived from normalized content ALONE — the retired free-text `scope`
    # never contributed — so the id a snapshot carries is exactly the id the
    # current algorithm mints, and `from_dict` simply ignores the dead field.
    # Such a record comes back unattributed rather than not at all: recovery
    # exists to make forget reversible, and refusing the snapshot to avoid
    # losing an attribution tag would trade the whole body for the label on it.
    records = [MemoryRecord.from_dict(row) for row in record_rows]
    events = [MemoryEvent.from_dict(row) for row in read_rows('events')]
    edges = [MemoryEdge.from_dict(row) for row in read_rows('edges')]
    return manifest, records, events, edges


def recover_forget_snapshot(
    config,
    snapshot: str | Path,
    *,
    now: datetime | None = None,
    before_commit: Callable[[], None] | None = None,
) -> ForgetRecoveryResult:
    at = now or _utc_now()
    snapshot_path = Path(snapshot)
    manifest, records, events, edges = _load_snapshot(config, snapshot_path)
    # The retention window is the whole safety story of forget, so an
    # unevaluable window refuses rather than defaults. `parse_time` here
    # substitutes "now" for a missing value, which would silently place the
    # expiry in the future and admit every snapshot whose manifest lost the
    # field — so absence is refused BEFORE the parse, and a present-but-
    # garbage value refuses with the typed error instead of leaking a
    # ValueError.
    raw_expires_at = manifest.get('expires_at')
    if not raw_expires_at:
        raise ForgetError('snapshot manifest has no expiry; refusing to restore')
    try:
        expires_at = parse_time(raw_expires_at)
    except (TypeError, ValueError) as exc:
        raise ForgetError(
            'snapshot manifest expiry is unreadable; refusing to restore'
        ) from exc
    if at > expires_at:
        raise ForgetError(f'snapshot expired at {format_time(expires_at)}')
    store = MemoryStore(config)
    if before_commit is not None:
        before_commit()
    with store._locked():
        existing = store._backend._read_records()
        for record in records:
            existing[record.id] = record
        existing_edges = store._backend._read_edges()
        for edge in edges:
            existing_edges[edge.id] = edge
        # Events carry no id, so convergence keys on the full serialized
        # payload: a rerun after a crash re-merges instead of double-
        # appending. The full-state commit is journaled on JSONL and a single
        # transaction on the encrypted backend, so a kill mid-restore can
        # never leave records, edges, and events torn across files.
        #
        # A torn tail in the event log is exactly the state recovery is
        # invoked for, so an unreadable line must not make the restore
        # impossible. ``events=None`` preserves the existing bytes and selects
        # append-only recovery. Rewriting an incompletely parsed log would
        # destroy the readable history it still holds.
        events_unreadable: Exception | None = None
        try:
            current_events = store._backend.list_events()
        except (ValueError, KeyError, TypeError) as exc:
            current_events = None
            events_unreadable = exc
        merged_events = None
        if current_events is not None:
            seen = {
                json.dumps(event.to_dict(), sort_keys=True)
                for event in current_events
            }
            merged_events = current_events + [
                event
                for event in events
                if json.dumps(event.to_dict(), sort_keys=True) not in seen
            ]
        store._backend.commit_snapshot_restore(
            records=existing,
            events=merged_events,
            edges=existing_edges,
            restored_ids={record.id for record in records},
        )
        if events_unreadable is not None:
            for event in events:
                store._backend._append_event_unlocked(event)
    if events_unreadable is not None:
        _append_archon_event(
            config,
            'forget_recovery_event_log_unreadable',
            now=at,
            snapshot_path=str(snapshot_path),
            detail=f'{type(events_unreadable).__name__}: {events_unreadable}',
        )
    _append_archon_event(
        config,
        'forget_recovered',
        now=at,
        forget_id=str(manifest.get('forget_id') or ''),
        snapshot_path=str(snapshot_path),
        record_count=len(records),
    )
    return ForgetRecoveryResult(
        snapshot_path=snapshot_path,
        records_recovered=len(records),
        edges_recovered=len(edges),
    )
