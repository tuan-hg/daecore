"""Plan, schedule, and execute final delayed owned-memory erasure.

Each request holds one exact impact. It can be undone while pending, or
started at its deadline or by explicit approval during export. All
durable protocol state lives inside the encrypted erasure authority; this
module owns domain planning and canonical-store application only.
"""
from __future__ import annotations

import os
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import file_probe
from daecore.evidence_identity import DISPLAY_BODY_LENGTH, MINIMUM_LOOKUP_LENGTH
from daecore.memory.canonical.erasure_ledger import (
    ERASURE_LEDGER_FILENAME,
    FORGET_DELAY,
    ErasureAuthority,
    ErasureAuthorityError,
    ErasureRequest,
    ErasureRequestCollisionError,
    daecore_home_for,
    erasure_admission,
    erasure_ledger_path,
)
from daecore.memory.erasure_selection import ForgetError, ForgetPlan
from daecore.storage.database import DB_ERRORS
from daecore.time_utils import utc_now

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore

_watermark_lock = threading.Lock()
_watermark_cache: dict[
    str,
    tuple[tuple[tuple[int, int, int], ...], datetime | None, bool],
] = {}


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


ForgetRequest = ErasureRequest


@dataclass(frozen=True)
class ForgetExecutionResult:
    request_id: str
    records_erased: int
    events_deleted: int


def _utc_now() -> datetime:
    return utc_now()


def _open_store(config):
    from daecore.memory.store import MemoryStore

    return MemoryStore(config)


def _home(config) -> Path:
    return daecore_home_for(config)


def _open_authority(config, *, create: bool = False, master_key: bytes | None = None) -> ErasureAuthority:
    return ErasureAuthority.open(
        _home(config), key_config=config, master_key=master_key, create=create,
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


def plan_forget(config, *, reference=None, workspace=None, all_records=False, filters=None,
                timeout_seconds: float = 5.0) -> ForgetPlan:
    """Freeze one exact snapshot; planning never creates or converges canonical state."""
    from daecore.evidence_identity import EvidenceKind, require_kind
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        ErasureAuthorityError,
        daecore_home_for,
    )
    from daecore.memory.erasure_selection import capture_forget_plan, reject_classifier_selectors
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        MemoryStoreIntegrityError,
        StoreNotProvisionedError,
    )
    from daecore.storage.database import DB_ERRORS

    if sum((reference is not None, workspace is not None, bool(all_records), filters is not None)) != 1:
        raise ForgetError('choose exactly one erasure scope: a mem_ reference, --workspace, --filter, or --all')
    reject_classifier_selectors(filters)
    if reference is not None:
        require_kind(reference, EvidenceKind.MEMORY, operation='permanent erasure')
    deadline = time.monotonic() + timeout_seconds
    try:
        with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
            with store.database.metadata_snapshot(timeout_seconds=max(0, deadline-time.monotonic())) as connection:
                plan = capture_forget_plan(connection, reference=reference, workspace=workspace, filters=filters,
                                           deadline=deadline)
                floor = store.database.erasure_generation_floor(connection=connection)
            with ErasureAuthority.open(daecore_home_for(config), key_config=config,
                                       read_only=True, deadline=deadline) as authority:
                if authority.generation() != floor:
                    raise ForgetError('erasure state needs recovery before a complete impact can be approved')
                authority.require_available(plan.targets)
            if time.monotonic() >= deadline:
                raise ForgetError('erasure selection exceeded its time budget; no complete plan was produced')
            return replace(plan, exclusion_generation=floor)
    except StoreNotProvisionedError as exc:
        raise ForgetError('no owned memory store exists; nothing can be selected') from exc
    except TimeoutError as exc:
        raise ForgetError('erasure selection exceeded its time budget; no complete plan was produced') from exc
    except (*DB_ERRORS, ValueError, ErasureAuthorityError, EcsRequiredButUnavailableError, MemoryStoreIntegrityError) as exc:
        raise ForgetError(f'erasure selection could not be completed: {exc}') from exc


def _request_scope(plan: ForgetPlan) -> tuple[str, str | None]:
    kind = str(plan.scope.get('kind'))
    if kind == 'record':
        return kind, str(plan.scope['reference'])
    if kind == 'workspace':
        return kind, str(
            plan.scope.get('workspace_label') or plan.scope['workspace_id']
        )
    if kind == 'filter':
        return kind, str(plan.scope['state'])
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
            if plan.origin_selection:
                from daecore.memory.erasure_selection import resolve_forget_workspace

                token, approved_origins = plan.origin_selection
                with store.database.metadata_snapshot() as connection:
                    try:
                        current_origins, _ = resolve_forget_workspace(connection, token)
                    except ValueError as exc:
                        raise ForgetError('project links changed after approval; review and approve a new erasure impact') from exc
                if current_origins != approved_origins:
                    raise ForgetError('project links changed after approval; review and approve a new erasure impact')
            current = store.database.record_incarnations(plan.record_ids)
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
                        direct_match_count=plan.direct_match_count,
                        shared_origin_count=plan.shared_origin_count,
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
    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
        return []
    try:
        with _open_authority(config) as authority:
            return authority.requests(include_closed=include_closed)
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


_REQUEST_START = re.compile(rf'fg_[0-9a-f]{{{MINIMUM_LOOKUP_LENGTH},32}}')


def _resolve_request(authority: ErasureAuthority, request_id: str) -> str:
    """The one stored request whose id starts with ``request_id``: the full id, or any start of it with at least
    eight characters after ``fg_``. A start several requests share is refused with their full ids."""
    text = str(request_id).strip()
    if _REQUEST_START.fullmatch(text) is None:
        raise ForgetError(f'{text!r} is not a forget request id: an id is fg_ and at least '
                          f'{MINIMUM_LOOKUP_LENGTH} more of its letters and digits')
    matches = [request.request_id for request in authority.requests(include_closed=True)
               if request.request_id.startswith(text)]
    if not matches:
        raise ForgetError(f'no forget request matches {text}')
    if len(matches) > 1:
        raise ForgetError(f'{text} matches {len(matches)} forget requests; give more of the id: '
                          + ', '.join(matches))
    return matches[0]


def short_request_ids(request_ids: Iterable[str]) -> dict[str, str]:
    """Each id as a person reads it: ``fg_`` and its first 16 characters, as agent tools show memory ids,
    lengthened while another of these ids starts the same way. Sorted neighbours are the only ids that can
    share an id's longest start."""
    ordered = sorted(set(request_ids))
    shown = {}
    for index, request_id in enumerate(ordered):
        neighbours = ordered[max(index - 1, 0):index] + ordered[index + 1:index + 2]
        width = max([DISPLAY_BODY_LENGTH, *(len(os.path.commonprefix([request_id, peer])) - 2
                                           for peer in neighbours)])
        shown[request_id] = request_id[:3 + width]
    return shown


def request_ids(config) -> tuple[str, ...]:
    """Every stored request's id, closed ones included, for shortening them on screen."""
    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
        return ()
    try:
        with _open_authority(config) as authority:
            return tuple(request.request_id for request in authority.requests(include_closed=True))
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def find_request(config, request_id: str) -> ForgetRequest:
    """The request ``request_id`` names, in full or by a start only it has."""
    try:
        with _open_authority(config) as authority:
            return authority.request(_resolve_request(authority, request_id))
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
            request = authority.undo_request(_resolve_request(authority, request_id), at=at)
        _invalidate_watermark(config)
        return request
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def unresolved_forget_requests(config) -> tuple[Any, ...]:
    """Erasure requests that are scheduled or executing but not yet applied.

    Read-only: a caller that must not mutate the store (continuity transfer
    opens the source read-only) uses this to refuse rather than converge.
    """
    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
        return ()
    with ErasureAuthority.open(
        _home(config),
        key_config=config,
        read_only=True,
    ) as authority:
        return tuple(authority.requests())


def forget_watermark(config, *, now: datetime | None = None) -> bool:
    """Whether encrypted state proves work is due now."""

    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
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
        with ErasureAuthority.open(_home(config), key_config=config, read_only=True) as authority:
            # Opening or closing SQLite readers can change WAL bookkeeping.
            # Bind the observation while this reader remains open, so its own
            # lifetime is not mistaken for a newly requested erasure.
            observed_stamp = _ledger_stamp(path)
            requests = authority.requests()
            executing = bool(authority.pending_cancellations()) or any(request.status == 'executing' for request in requests)
            deadlines = [
                request.execute_after
                for request in requests
                if request.status == 'pending'
            ]
            next_deadline = min(deadlines) if deadlines else None
            if _ledger_stamp(path) != observed_stamp:
                # A concurrent authority write invalidates this observation.
                # Never label stale rows with a newer ledger stamp.
                return True
        with _watermark_lock:
            _watermark_cache[str(path)] = (
                observed_stamp, next_deadline, executing,
            )
        return executing or (
            next_deadline is not None and next_deadline <= at
        )
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def erasure_convergence_required(
    config,
    *,
    store: MemoryStore | None,
    now: datetime | None = None,
) -> bool:
    """Whether a live store needs mutation before it may escape."""

    floor = store.database.erasure_generation_floor() if store is not None else 0
    if forget_watermark(config, now=now):
        return True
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
    return _execute_forgets(config, now=now, store=store)


class ForgetStillPending(ForgetError):
    def __init__(self, count: int) -> None:
        self.count = count
        super().__init__('permanent forget requests are still outstanding')


def _enabled_here(config) -> bool:
    from daecore.enablement import sentinel_state_any
    from daecore.paths import home

    # The child operation's admission and both disable sentinels belong to the active home.
    return _home(config).resolve() == home().resolve() and sentinel_state_any(project_root=Path.cwd()) == 'enabled'


def _check_approved_set(authority: ErasureAuthority, approvals, store: MemoryStore) -> None:
    offers = authority.execution_offers()
    if not _enabled_here(store.authority_config) or offers != tuple(a.offer for a in approvals):
        raise ForgetStillPending(len(offers))
    if authority.generation() < store.database.erasure_generation_floor():
        raise ForgetError('the forget ledger is older than the memory store')


def offer_outstanding_forgets(config, *, master_key: bytes, ask: Callable[[ForgetRequest], bool],
                             progress: Callable[[int, int], None]) -> None:
    """Collect all answers without a writer, then admit only those exact requests."""
    from daecore import exception_text
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.correction_dependencies import CorrectionIsolationError
    from daecore.memory.store import (
        MemoryStore,
        MemoryStoreIntegrityError,
        MemoryStoreWriteError,
        StoreNotProvisionedError,
    )
    from daecore.security.key_material import derive_memory_key
    from daecore.storage.database import EncryptedDbUnavailable, StoreFsUnsafeError

    with ErasureAuthority.open(_home(config), master_key=master_key, read_only=True) as authority:
        offers = authority.execution_offers()
    if not offers:
        return
    approvals = []
    for offer in offers:
        if not _enabled_here(config) or (approval := offer.confirm(ask)) is None:
            raise ForgetStillPending(len(offers))
        approvals.append(approval)
    progress(0, len(approvals))
    with due_forget_mutation_unit() as admitted:
        if not admitted or not _enabled_here(config):
            raise ForgetStillPending(len(offers))
        # An ordinary active open sweeps due work on construction. This executor
        # takes publication and the store writer itself before admitting the set.
        try:
            with closing(MemoryStore(config, create=False, encryption_key=derive_memory_key(master_key))) as store:
                _execute_forgets(config, store=store, approvals=approvals, master_key=master_key, progress=progress)
        except (StoreAccessBusyError, StoreNotProvisionedError, StoreFsUnsafeError, MemoryStoreIntegrityError,
                MemoryStoreWriteError, CorrectionIsolationError, EncryptedDbUnavailable, OSError, *DB_ERRORS) as exc:
            raise ForgetError(f'this device could not finish permanent erasure: {exception_text.reason(exc)}') from exc


def _execute_forgets(config, *, now: datetime | None = None, store: MemoryStore | None = None,
                     approvals=None, master_key: bytes | None = None,
                     progress: Callable[[int, int], None] | None = None) -> list[ForgetExecutionResult]:
    from daecore.memory.publication import exclusive_publication

    at = now or _utc_now()
    owned_store = store is None
    store = store or _open_store(config)
    results: list[ForgetExecutionResult] = []
    first_error: Exception | None = None
    try:
        with ExitStack() as resources:
            try:
                resources.enter_context(exclusive_publication(timeout_seconds=store.lock_wait_seconds()))
            except TimeoutError as exc:
                raise ForgetError('content publication is busy; retry permanent erasure') from exc
            authority = resources.enter_context(_open_authority(config, master_key=master_key))
            needs_recovery = bool(authority.pending_cancellations())
            if approvals is not None:
                # This private handle skipped ordinary open-time convergence. Apply
                # any older sealed exclusions before a new execution advances its floor.
                needs_recovery |= authority.generation() > store.database.erasure_generation_floor()
            if needs_recovery and approvals is not None:
                with store._locked():
                    _check_approved_set(authority, approvals, store)
            if needs_recovery:
                reconcile_erasure_publication(config, store=store)
            with store._locked():
                if approvals is None:
                    selected = ((r, None) for r in authority.due_requests(at=at))
                else:
                    _check_approved_set(authority, approvals, store)
                    selected = ((a.offer.request, a) for a in approvals)
                for request, approval in selected:
                    try:
                        targets = approval.offer.targets if approval is not None else authority.targets(request.request_id)

                        def admit(prepared, request_id=request.request_id, targets=targets, approval=approval):
                            observed = dict(prepared.successions)
                            if approval is not None and not _enabled_here(config):
                                raise ForgetStillPending(len(approvals))
                            executing, _targets = authority.begin_execution(
                                request_id, at=_utc_now() if approval is not None else at,
                                successions=observed, approval=approval,
                            )
                            if executing.generation is None:
                                raise ForgetError(f'{request_id} has no erasure generation')
                            return authority.permission_for(targets, observed,
                                                            referenced_instances=prepared.referenced_instances)

                        counts = store.database.commit_erasure(
                            {
                                target.record_id: target.incarnation_id
                                for target in targets
                            },
                            retained_successions=authority.successions_for(targets),
                            admit=admit,
                        )
                    except Exception as exc:  # noqa: BLE001 - the sweep raises its first failure after the rest run
                        if approvals is not None:
                            raise
                        _record_request_error(authority, request.request_id, exc)
                        _invalidate_watermark(config)
                        if first_error is None:
                            first_error = exc
                        continue
                    try:
                        authority.complete_request(request.request_id, at=_utc_now() if approval is not None else at)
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
                    if progress is not None:
                        progress(len(results), len(approvals))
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
    config, *, store: MemoryStore | None = None,
    store_factory: Callable[[], MemoryStore] | None = None, dependency_view=None,
) -> int:
    """Converge durable exclusions and inverses before any candidate is published.

    A restore supplies its unpublished source view. An ordinary live store pins
    the currently published source generation. Both use the same canonical
    dependency proof, inverse and erasure writer.
    """
    from daecore.memory.correction_dependencies import CorrectionIsolationError, dependency_scope
    from daecore.memory.exclusion_recovery import converge_exclusions
    from daecore.memory.publication import exclusive_publication
    from daecore.time_utils import parse_time

    path = erasure_ledger_path(_home(config))
    if not file_probe.path_exists(path):
        if store is not None and store.database.erasure_generation_floor():
            raise ForgetError('The exclusion authority is missing; restore its protected state before serving content.')
        return 0
    owned_store = store is None and store_factory is None
    if store is None:
        store = store_factory() if store_factory else _open_store(config)
    try:
        with ExitStack() as resources:
            try:
                resources.enter_context(exclusive_publication(timeout_seconds=store.lock_wait_seconds()))
            except TimeoutError as exc:
                raise CorrectionIsolationError('Content publication is busy; retry exclusion recovery.',
                                               unavailable=True, retryable=True) from exc
            with _open_authority(config) as observer:
                has_cancellations = bool(observer.exclusions().cancellations)
            # Content publication is held here, so waiting for the index lease would hold up every
            # save. A busy index still refuses at once, retryably, as it always has.
            proof = ((dependency_view if dependency_view is not None else dependency_scope(store, wait_for_lease=False))
                     if has_cancellations else nullcontext((None, None)))
            source_references, deadline = resources.enter_context(proof)
            with store._locked(), _open_authority(config) as authority:
                floor = store.database.erasure_generation_floor()
                if authority.generation() < floor:
                    raise ForgetError('The exclusion authority is older than the canonical store; restore its protected state.')
                if authority.generation() == 0:
                    return 0
                exclusions = authority.exclusions()
                counts = converge_exclusions(store, exclusions, source_references=source_references,
                                             deadline=deadline, admit=authority.import_exclusions)
                for identity in authority.pending_cancellations():
                    decision = authority.exclusions().cancellations[identity]
                    authority.complete_cancellation(identity, at=max(_utc_now(), parse_time(decision.canceled_at)))
                _invalidate_watermark(config)
                return counts.records_deleted
    finally:
        if owned_store:
            store.close()


def ensure_erasure_ready(
    config,
    *,
    store: MemoryStore,
    now: datetime | None = None,
) -> list[ForgetExecutionResult]:
    """Synchronous admission gate for a live canonical store."""

    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
        return []
    results = (
        execute_due_forgets(config, now=now, store=store)
        if forget_watermark(config, now=now)
        else []
    )
    reconcile_erasure_publication(config, store=store)
    return results


__all__ = [
    'plan_forget',
    'ERASURE_LEDGER_FILENAME',
    'FORGET_DELAY',
    'ForgetExecutionResult',
    'ForgetRequest',
    'ForgetStillPending',
    'ForgetSweepPartialError',
    'due_forget_mutation_unit',
    'erasure_convergence_required',
    'ensure_erasure_ready',
    'execute_due_forgets',
    'find_request',
    'forget_watermark',
    'list_requests',
    'offer_outstanding_forgets',
    'reconcile_erasure_publication',
    'schedule_forget',
    'undo_forget',
]
