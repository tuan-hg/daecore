"""Plan, schedule, and execute final delayed owned-memory erasure.

The public workflow is intentionally small: resolve one exact impact, approve
it, wait 24 hours, optionally undo while pending, then converge forward. All
durable protocol state lives inside the encrypted erasure authority; this
module owns domain planning and canonical-store application only.
"""
from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore.evidence_identity import EvidenceKind
from daecore.memory.canonical.erasure_ledger import (
    ERASURE_LEDGER_FILENAME,
    FORGET_DELAY,
    ErasureAuthority,
    ErasureAuthorityError,
    ErasureRequest,
    ErasureRequestCollisionError,
    ErasureTarget,
    daecore_home_for,
    erasure_admission,
    erasure_ledger_path,
)
from daecore.memory.records.schema import origin_workspaces
from daecore.storage.database import DB_ERRORS

if TYPE_CHECKING:
    from daecore.memory.records.schema import MemoryRecord
    from daecore.memory.store import MemoryStore

_watermark_lock = threading.Lock()
_watermark_cache: dict[
    str,
    tuple[tuple[tuple[int, int, int], ...], datetime | None, bool],
] = {}


class ForgetError(RuntimeError):
    """A forget request cannot be planned, scheduled, or converged safely."""


class ForgetSweepPartialError(ForgetError):
    """Some due requests committed before another request failed."""

    def __init__(
        self,
        message: str,
        *,
        results: list[ForgetExecutionResult],
        cause: BaseException,
    ) -> None:
        super().__init__(message)
        self.results = results
        self.cause = cause


@dataclass(frozen=True)
class ForgetPlan:
    scope: dict[str, Any]
    record_ids: tuple[str, ...]
    incarnation_ids: tuple[str, ...]
    confirmation_phrase: str
    quarantined_count: int = 0
    unattributable_held_count: int = 0

    def __post_init__(self) -> None:
        if len(self.record_ids) != len(self.incarnation_ids):
            raise ValueError('forget plan identities and incarnations differ')
        if len(set(self.record_ids)) != len(self.record_ids):
            raise ValueError('forget plan contains duplicate record identities')

    @property
    def record_count(self) -> int:
        return len(self.record_ids)

    @property
    def targets(self) -> tuple[ErasureTarget, ...]:
        return tuple(
            ErasureTarget(record_id, incarnation_id)
            for record_id, incarnation_id
            in zip(self.record_ids, self.incarnation_ids, strict=True)
        )


ForgetRequest = ErasureRequest


@dataclass(frozen=True)
class ForgetExecutionResult:
    request_id: str
    records_erased: int
    events_deleted: int


def _utc_now() -> datetime:
    return datetime.now(tz=UTC)


def _open_store(config):
    from daecore.memory.store import MemoryStore

    return MemoryStore(config)


def _home(config) -> Path:
    return daecore_home_for(config)


def _open_authority(config, *, create: bool = False) -> ErasureAuthority:
    return ErasureAuthority.open(
        _home(config), key_config=config, create=create,
    )


@contextmanager
def due_forget_mutation_unit():
    """Admit and track the erasure executor without nesting a caller's lease.

    Normal CLI and MCP work may construct the canonical store while their own
    operation is active. The due sweep needs a different registered authority,
    so it temporarily yields that caller's admission lease, runs the child,
    and restores the caller before returning; maintenance-safe work holds no
    lease and yields nothing, and a closed caller is refused. When the current
    operation is the sweep itself, it is reused rather than admitted twice
    while it is still active; an inactive sweep is not admitted.
    """

    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Posture
    from daecore.operations.runtime import yield_operation_admission

    operation_type = 'daecore.background.due_forget_sweep'
    current = current_operation_context()
    if current is None or current.descriptor.operation_type == operation_type:
        with background_mutation_unit('due-forget-sweep') as admitted:
            yield admitted
        return
    if current.descriptor.minimum_posture is Posture.OFFLINE:
        yield False
        return
    with yield_operation_admission():
        with background_mutation_unit('due-forget-sweep') as admitted:
            yield admitted


def _ledger_stamp(path: Path) -> tuple[tuple[int, int, int], ...]:
    stamp: list[tuple[int, int, int]] = []
    for candidate in (path, Path(str(path) + '-wal')):
        try:
            stat = candidate.stat()
        except FileNotFoundError:
            stamp.append((0, 0, 0))
        else:
            stamp.append((int(stat.st_ino), int(stat.st_size), int(stat.st_mtime_ns)))
    return tuple(stamp)


def _invalidate_watermark(config) -> None:
    with _watermark_lock:
        _watermark_cache.pop(str(erasure_ledger_path(_home(config))), None)


def _record_request_error(authority, request_id: str, exc: Exception) -> None:
    """Note a request's failure on its ledger row unless the ledger itself is failing."""
    try:
        authority.set_request_error(request_id, exc)
    except DB_ERRORS:
        pass


def _resolve_workspace_selector(token: str) -> tuple[str, str]:
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import (
        WorkspaceSelectorError,
        display_label,
        resolve_selector,
    )

    try:
        registry = load_registry()
    except ValueError as exc:
        raise ForgetError(f'workspace registry is not loadable: {exc}') from exc
    try:
        entry = resolve_selector(registry, token)
    except WorkspaceSelectorError as exc:
        raise ForgetError(str(exc)) from exc
    return entry.workspace_id, display_label(entry, registry)


def _is_owned_memory(record: MemoryRecord) -> bool:
    return str(record.id).startswith(EvidenceKind.MEMORY.prefix)


def _held_workspace_ids(raw_payload: str) -> frozenset[str | None] | None:
    """Read attribution from a held payload without accepting it as a record."""

    try:
        payload = json.loads(raw_payload)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    workspace_id = payload.get('workspace_id')
    if workspace_id is not None and not isinstance(workspace_id, str):
        return None
    metadata = payload.get('metadata') or {}
    if not isinstance(metadata, dict):
        return None
    corroboration = metadata.get('corroboration_origins') or []
    if not isinstance(corroboration, list) or any(
        not isinstance(value, str) for value in corroboration
    ):
        return None
    return frozenset({workspace_id, *corroboration})


def _chain_with_predecessors(store: MemoryStore, head_id: str) -> tuple[str, ...]:
    memory_prefix = EvidenceKind.MEMORY.prefix
    ordered: list[str] = []
    seen: set[str] = set()
    frontier = [head_id]
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        ordered.append(current)
        frontier.extend(
            predecessor_id
            for predecessor_id in store.backend.predecessor_ids_of(current)
            if predecessor_id.startswith(memory_prefix)
            and predecessor_id not in seen
        )
    return tuple(ordered)


def required_confirmation_phrase(
    record_count: int,
    *,
    all_records: bool = False,
) -> str:
    noun = 'memory' if record_count == 1 else 'memories'
    if all_records:
        return (
            f'I understand Daecore will permanently erase ALL {record_count} '
            'of my memories and cannot restore them'
        )
    return (
        f'I understand Daecore will permanently erase {record_count} {noun} '
        'and cannot restore them'
    )


def plan_forget(
    config,
    *,
    reference: str | None = None,
    workspace: str | None = None,
    all_records: bool = False,
) -> ForgetPlan:
    chosen = [value for value in (reference, workspace, all_records) if value]
    if len(chosen) != 1:
        raise ForgetError(
            'choose exactly one erasure scope: a mem_ reference, '
            '--workspace WORKSPACE, or --all'
        )
    store = _open_store(config)
    try:
        return _plan_forget_with_store(
            store, reference=reference, workspace=workspace,
        )
    finally:
        store.close()


def _plan_forget_with_store(
    store: MemoryStore,
    *,
    reference: str | None,
    workspace: str | None,
) -> ForgetPlan:
    memory_prefix = EvidenceKind.MEMORY.prefix
    held_ids = {
        held for held in store.backend.held_record_ids()
        if held.startswith(memory_prefix)
    }
    quarantined_count = 0
    unattributable_held_count = 0
    if reference is not None:
        from daecore.memory.reference import resolve_record_reference

        record_id = resolve_record_reference(
            store,
            reference,
            expected=EvidenceKind.MEMORY,
            operation='permanent erasure',
        )
        if not store.backend.record_exists(record_id):
            raise ForgetError(f'no owned memory matches {record_id}')
        record_ids = _chain_with_predecessors(store, record_id)
        quarantined_count = sum(rid in held_ids for rid in record_ids)
        scope: dict[str, Any] = {'kind': 'record', 'reference': record_id}
    elif workspace is not None:
        workspace_id, label = _resolve_workspace_selector(workspace)
        matched = [
            record for record in store.list_records(include_inactive=True)
            if _is_owned_memory(record)
            and workspace_id in origin_workspaces(record)
        ]
        matched.sort(key=lambda item: (item.created_at, item.id))
        record_ids_list = [record.id for record in matched]
        for held_id, _incarnation_id, raw_payload in (
            store.backend.held_record_erasure_rows()
        ):
            workspace_ids = _held_workspace_ids(raw_payload)
            if workspace_ids is None:
                unattributable_held_count += 1
            elif workspace_id in workspace_ids:
                record_ids_list.append(held_id)
                quarantined_count += 1
        record_ids = tuple(record_ids_list)
        scope = {
            'kind': 'workspace',
            'workspace_id': workspace_id,
            'workspace_label': label,
        }
    else:
        record_ids = tuple(
            record_id
            for record_id, _incarnation_id
            in store.backend.record_erasure_target_rows()
            if record_id.startswith(memory_prefix)
        )
        quarantined_count = sum(rid in held_ids for rid in record_ids)
        scope = {'kind': 'all'}
    if not record_ids:
        raise ForgetError('no owned memory matches the requested scope')
    incarnations = store.backend.record_incarnations(record_ids)
    if set(incarnations) != set(record_ids):
        raise ForgetError(
            'memory changed while the erasure impact was being resolved; retry'
        )
    return ForgetPlan(
        scope=scope,
        record_ids=record_ids,
        incarnation_ids=tuple(incarnations[rid] for rid in record_ids),
        confirmation_phrase=required_confirmation_phrase(
            len(record_ids), all_records=scope['kind'] == 'all',
        ),
        quarantined_count=quarantined_count,
        unattributable_held_count=unattributable_held_count,
    )


def _request_scope(plan: ForgetPlan) -> tuple[str, str | None]:
    kind = str(plan.scope.get('kind'))
    if kind == 'record':
        return kind, str(plan.scope['reference'])
    if kind == 'workspace':
        return kind, str(
            plan.scope.get('workspace_label') or plan.scope['workspace_id']
        )
    if kind == 'all':
        return kind, None
    raise ForgetError(f'forget plan has unknown scope {kind!r}')


def schedule_forget(
    config,
    plan: ForgetPlan,
    *,
    now: datetime | None = None,
) -> ForgetRequest:
    at = now or _utc_now()
    store = _open_store(config)
    try:
        with store._locked():
            current = store.backend.record_incarnations(plan.record_ids)
            planned = dict(zip(
                plan.record_ids, plan.incarnation_ids, strict=True,
            ))
            if current != planned:
                raise ForgetError(
                    'memory changed after approval; review and approve a new '
                    'erasure impact'
                )
            with _open_authority(config, create=True) as authority:
                scope_kind, scope_label = _request_scope(plan)
                for _attempt in range(8):
                    request = ErasureRequest(
                        request_id='fg_' + secrets.token_hex(16),
                        scope_kind=scope_kind,
                        scope_label=scope_label,
                        record_count=plan.record_count,
                        quarantined_count=plan.quarantined_count,
                        unattributable_held_count=(
                            plan.unattributable_held_count
                        ),
                        status='pending',
                        created_at=at,
                        execute_after=at + FORGET_DELAY,
                    )
                    try:
                        authority.create_request(request, plan.targets)
                    except ErasureRequestCollisionError:
                        continue
                    else:
                        _invalidate_watermark(config)
                        return request
                raise ForgetError(
                    'could not mint a unique forget request id; retry'
                )
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc
    finally:
        store.close()


def list_requests(
    config,
    *,
    include_closed: bool = False,
) -> list[ForgetRequest]:
    if not erasure_ledger_path(_home(config)).exists():
        return []
    try:
        with _open_authority(config) as authority:
            return authority.requests(include_closed=include_closed)
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def find_request(config, request_id: str) -> ForgetRequest:
    try:
        with _open_authority(config) as authority:
            return authority.request(request_id)
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def undo_forget(
    config,
    request_id: str,
    *,
    now: datetime | None = None,
) -> ForgetRequest:
    at = now or _utc_now()
    try:
        with _open_authority(config) as authority:
            request = authority.undo_request(request_id, at=at)
        _invalidate_watermark(config)
        return request
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def unresolved_forget_requests(config) -> tuple[Any, ...]:
    """Erasure requests that are scheduled or executing but not yet applied.

    Read-only: a caller that must not mutate the store (continuity transfer
    opens the source read-only) uses this to refuse rather than converge.
    """
    if not erasure_ledger_path(_home(config)).exists():
        return ()
    with ErasureAuthority.open(
        _home(config),
        key_config=config,
        read_only=True,
    ) as authority:
        return tuple(authority.requests())


def forget_watermark(config, *, now: datetime | None = None) -> bool:
    """Whether encrypted state proves work is due now."""

    if not erasure_ledger_path(_home(config)).exists():
        return False
    at = now or _utc_now()
    path = erasure_ledger_path(_home(config))
    stamp = _ledger_stamp(path)
    with _watermark_lock:
        cached = _watermark_cache.get(str(path))
    if cached is not None and cached[0] == stamp:
        _cached_stamp, next_deadline, executing = cached
        return executing or (
            next_deadline is not None and next_deadline <= at
        )
    try:
        with _open_authority(config) as authority:
            requests = authority.requests()
            executing = any(request.status == 'executing' for request in requests)
            deadlines = [
                request.execute_after
                for request in requests
                if request.status == 'pending'
            ]
            next_deadline = min(deadlines) if deadlines else None
        fresh_stamp = _ledger_stamp(path)
        with _watermark_lock:
            _watermark_cache[str(path)] = (
                fresh_stamp, next_deadline, executing,
            )
        return executing or (
            next_deadline is not None and next_deadline <= at
        )
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def erasure_convergence_required(
    config,
    *,
    store: MemoryStore,
    now: datetime | None = None,
) -> bool:
    """Whether a live store needs mutation before it may escape."""

    if not erasure_ledger_path(_home(config)).exists():
        return False
    if forget_watermark(config, now=now):
        return True
    floor = store.backend.erasure_generation_floor()
    try:
        snapshot = erasure_admission(
            _home(config), generation_floor=floor, key_config=config,
        )
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc
    return snapshot.generation > floor


def execute_due_forgets(
    config,
    *,
    now: datetime | None = None,
    store: MemoryStore | None = None,
) -> list[ForgetExecutionResult]:
    at = now or _utc_now()
    owned_store = store is None
    store = store or _open_store(config)
    results: list[ForgetExecutionResult] = []
    first_error: Exception | None = None
    try:
        with store._locked():
            with _open_authority(config) as authority:
                for request in authority.due_requests(at=at):
                    try:
                        executing, targets = authority.begin_execution(
                            request.request_id, at=at,
                        )
                        if executing.generation is None:
                            raise ForgetError(
                                f'{request.request_id} has no erasure generation'
                            )
                    except Exception as exc:  # noqa: BLE001 - the sweep raises its first failure after the rest run
                        _record_request_error(authority, request.request_id, exc)
                        _invalidate_watermark(config)
                        if first_error is None:
                            first_error = exc
                        continue
                    try:
                        counts = store.backend.commit_erasure(
                            {
                                target.record_id: target.incarnation_id
                                for target in targets
                            },
                            erasure_generation=executing.generation,
                        )
                    except Exception as exc:  # noqa: BLE001 - the sweep raises its first failure after the rest run
                        _record_request_error(authority, request.request_id, exc)
                        _invalidate_watermark(config)
                        if first_error is None:
                            first_error = exc
                        continue
                    try:
                        authority.complete_request(request.request_id, at=at)
                    except Exception as exc:  # noqa: BLE001 - erasure is committed; its receipt is retried
                        # The irreversible marker and canonical deletion are
                        # already committed. A receipt-finalization failure is
                        # retryable housekeeping, not grounds to expose a
                        # deleted incarnation or wedge every unrelated read.
                        _record_request_error(authority, request.request_id, exc)
                        _invalidate_watermark(config)
                        continue
                    _invalidate_watermark(config)
                    results.append(
                        ForgetExecutionResult(
                            request_id=request.request_id,
                            records_erased=request.record_count,
                            events_deleted=counts.events_deleted,
                        )
                    )
        if first_error is not None:
            if results:
                raise ForgetSweepPartialError(
                    f'{len(results)} due erasure(s) completed before one '
                    f'failed: {first_error}',
                    results=results,
                    cause=first_error,
                )
            raise first_error
        return results
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc
    finally:
        if owned_store:
            store.close()


def reconcile_erasure_publication(
    config,
    *,
    store: MemoryStore | None = None,
    store_factory: Callable[[], MemoryStore] | None = None,
) -> int:
    """Apply permanent markers to a restored or externally replaced store."""

    path = erasure_ledger_path(_home(config))
    if not path.exists():
        return 0
    owned_store = store is None and store_factory is None
    if store is None:
        store = store_factory() if store_factory else _open_store(config)
    try:
        with store._locked():
            floor = store.backend.erasure_generation_floor()
            snapshot = erasure_admission(
                _home(config), generation_floor=floor, key_config=config,
            )
            if snapshot.generation == 0:
                return 0
            refused = {
                record_id: incarnation_id
                for record_id, incarnation_id
                in store.backend.record_erasure_target_rows()
                if snapshot.is_refused(record_id, incarnation_id)
            }
            counts = store.backend.commit_erasure(
                refused,
                erasure_generation=snapshot.generation,
            )
            return counts.records_deleted
    finally:
        if owned_store:
            store.close()


def maybe_sweep_due(
    config,
    *,
    now: datetime | None = None,
    store_factory: Callable[[], MemoryStore] | None = None,
) -> list[ForgetExecutionResult]:
    """Synchronously converge due requests before a content operation.

    A deadline or executing request is never skipped because an earlier tool
    call refreshed a process-local timer.
    """

    if not forget_watermark(config, now=now):
        return []
    store = store_factory() if store_factory is not None else None
    return execute_due_forgets(config, now=now, store=store)


def ensure_erasure_ready(
    config,
    *,
    store: MemoryStore,
    now: datetime | None = None,
) -> list[ForgetExecutionResult]:
    """Synchronous admission gate for a live canonical store."""

    if not erasure_ledger_path(_home(config)).exists():
        return []
    results = (
        execute_due_forgets(config, now=now, store=store)
        if forget_watermark(config, now=now)
        else []
    )
    reconcile_erasure_publication(config, store=store)
    return results


__all__ = [
    'ERASURE_LEDGER_FILENAME',
    'FORGET_DELAY',
    'ForgetError',
    'ForgetExecutionResult',
    'ForgetPlan',
    'ForgetRequest',
    'ForgetSweepPartialError',
    'due_forget_mutation_unit',
    'erasure_convergence_required',
    'ensure_erasure_ready',
    'execute_due_forgets',
    'find_request',
    'forget_watermark',
    'list_requests',
    'maybe_sweep_due',
    'plan_forget',
    'reconcile_erasure_publication',
    'required_confirmation_phrase',
    'schedule_forget',
    'undo_forget',
]
