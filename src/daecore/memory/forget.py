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
import time
from collections.abc import Callable, Iterable
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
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
    erasure_ledger_path,
)
from daecore.memory.erasure_selection import ForgetError, ForgetPlan
from daecore.storage.database import DB_ERRORS
from daecore.time_utils import utc_now

if TYPE_CHECKING:
    from daecore.memory.store import MemoryStore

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


def _record_request_error(authority, request_id: str, exc: Exception) -> None:
    """Note a request's failure on its ledger row unless the ledger itself is failing."""
    try:
        authority.set_request_error(request_id, exc)
    except DB_ERRORS:
        pass


def _require_one_scope(reference, workspace, all_records, filters) -> None:
    from daecore.evidence_identity import EvidenceKind, require_kind

    if sum((reference is not None, workspace is not None, bool(all_records), filters is not None)) != 1:
        raise ForgetError('choose exactly one erasure scope: a mem_ reference, --workspace, --filter, or --all')
    if reference is not None:
        require_kind(reference, EvidenceKind.MEMORY, operation='permanent erasure')


def _require_selectable(config, plan: ForgetPlan, floor: int, deadline: float) -> None:
    """Refuse a plan the ledger cannot take: its state needs recovery, or a request already owns a target."""
    with ErasureAuthority.open(_home(config), key_config=config, read_only=True, deadline=deadline) as authority:
        if authority.generation() != floor:
            raise ForgetError('erasure state needs recovery before a complete impact can be approved')
        authority.require_available(plan.targets)


def plan_forget(config, *, reference=None, workspace=None, all_records=False, filters=None,
                timeout_seconds: float = 5.0) -> ForgetPlan:
    """Freeze one exact snapshot; planning never creates or converges canonical state."""
    from daecore.memory.erasure_selection import capture_forget_plan
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        MemoryStoreIntegrityError,
        StoreNotProvisionedError,
    )

    _require_one_scope(reference, workspace, all_records, filters)
    deadline = time.monotonic() + timeout_seconds
    try:
        with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
            with store.database.metadata_snapshot(timeout_seconds=max(0, deadline-time.monotonic())) as connection:
                plan = capture_forget_plan(connection, reference=reference, workspace=workspace, filters=filters,
                                           deadline=deadline)
                floor = store.database.erasure_generation_floor(connection=connection)
            _require_selectable(config, plan, floor, deadline)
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


def _require_unchanged(store, plan: ForgetPlan) -> None:
    """Refuse a plan whose memories or project links changed after a person approved it."""
    if plan.origin_selection and _current_origins(store, plan.origin_selection[0]) != plan.origin_selection[1]:
        raise ForgetError('project links changed after approval; review and approve a new erasure impact')
    current = store.database.record_incarnations(plan.record_ids)
    if current != dict(zip(plan.record_ids, plan.incarnation_ids, strict=True)):
        raise ForgetError(
            'memory changed after approval; review and approve a new '
            'erasure impact'
        )


def _current_origins(store, token):
    from daecore.memory.erasure_selection import resolve_forget_workspace

    with store.database.metadata_snapshot() as connection:
        try:
            return resolve_forget_workspace(connection, token)[0]
        except ValueError as exc:
            raise ForgetError('project links changed after approval; review and approve a new erasure impact') from exc


def _store_request(authority: ErasureAuthority, plan: ForgetPlan, at: datetime) -> ForgetRequest:
    """Schedule the approved plan under an id no other request has."""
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
            unattributable_held_count=plan.unattributable_held_count,
            status='pending',
            created_at=at,
            execute_after=at + FORGET_DELAY,
        )
        try:
            authority.create_request(request, plan.targets)
        except ErasureRequestCollisionError:
            continue
        return request
    raise ForgetError(
        'could not mint a unique forget request id; retry'
    )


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
            _require_unchanged(store, plan)
            with _open_authority(config, create=True) as authority:
                return _store_request(authority, plan, at)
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


def _work_is_due(authority: ErasureAuthority, at: datetime) -> bool:
    """Whether a forget has started or reached its time, or an undo is unfinished."""
    return bool(authority.pending_cancellations()) or any(
        request.status == 'executing' or request.execute_after <= at for request in authority.requests())


def forget_watermark(config, *, now: datetime | None = None) -> bool:
    """Whether encrypted state proves work is due now."""

    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
        return False
    try:
        with ErasureAuthority.open(_home(config), key_config=config, read_only=True) as authority:
            return _work_is_due(authority, now or _utc_now())
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def erasure_convergence_required(
    config,
    *,
    store: MemoryStore | None,
    now: datetime | None = None,
) -> bool:
    """Whether a live store needs mutation before it may escape.

    Every call reads the requests and the generation from the ledger itself. The store's reader spares only
    the full check of a ledger that has not changed since.
    """

    floor = store.database.erasure_generation_floor() if store is not None else 0
    if floor == 0 and not file_probe.path_exists(erasure_ledger_path(_home(config))):
        return False
    try:
        with (store.database.ledger.read(_home(config), key_config=config) if store is not None
              else ErasureAuthority.open(_home(config), key_config=config, read_only=True)) as authority:
            return _work_is_due(authority, now or _utc_now()) or authority.generation_from(floor) > floor
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


def execute_due_forgets(
    config,
    *,
    now: datetime | None = None,
    store: MemoryStore | None = None,
) -> list[ForgetExecutionResult]:
    sweep = partial(_DueSweep, at=now or _utc_now())
    if store is not None:
        return _run_exclusively(config, store, sweep)
    with closing(_open_store(config)) as owned:
        return _run_exclusively(config, owned, sweep)


class ForgetStillPending(ForgetError):
    def __init__(self, count: int) -> None:
        self.count = count
        super().__init__('permanent forget requests are still outstanding')


def _enabled_here(config) -> bool:
    from daecore.enablement import sentinel_state_any
    from daecore.paths import home

    # The child operation's admission and both disable sentinels belong to the active home.
    return _home(config).resolve() == home().resolve() and sentinel_state_any(project_root=Path.cwd()) == 'enabled'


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
                _run_exclusively(config, store, partial(_ApprovedSet, approvals=approvals, progress=progress),
                                 master_key=master_key)
        except (StoreAccessBusyError, StoreNotProvisionedError, StoreFsUnsafeError, MemoryStoreIntegrityError,
                MemoryStoreWriteError, CorrectionIsolationError, EncryptedDbUnavailable, OSError, *DB_ERRORS) as exc:
            raise ForgetError(f'this device could not finish permanent erasure: {exception_text.reason(exc)}') from exc


def _run_exclusively(config, store: MemoryStore, execution: Callable[..., _Execution], *,
                     master_key: bytes | None = None) -> list[ForgetExecutionResult]:
    """Hold content publication and the ledger for one whole run."""
    from daecore.memory.publication import exclusive_publication

    try:
        with ExitStack() as resources:
            try:
                resources.enter_context(exclusive_publication(timeout_seconds=store.lock_wait_seconds()))
            except TimeoutError as exc:
                raise ForgetError('content publication is busy; retry permanent erasure') from exc
            authority = resources.enter_context(_open_authority(config, master_key=master_key))
            return execution(config, store, authority).run()
    except ErasureAuthorityError as exc:
        raise ForgetError(str(exc)) from exc


class _Execution:
    """Erase one request after another. Each kind of run says which requests, and what a failure means."""

    def __init__(self, config, store: MemoryStore, authority: ErasureAuthority) -> None:
        self.config, self.store, self.authority = config, store, authority
        self.results: list[ForgetExecutionResult] = []

    def run(self) -> list[ForgetExecutionResult]:
        if self.owes_recovery():
            self.before_recovery()
            _reconcile(self.config, self.store)
        with self.store._locked():
            for request, approval in self.selection():
                self._execute(request, approval)
        return self.outcome()

    def owes_recovery(self) -> bool:
        return bool(self.authority.pending_cancellations())

    def _execute(self, request: ForgetRequest, approval) -> None:
        try:
            erased = self._erase(request, approval)
        except Exception as exc:  # noqa: BLE001 - the kind of run decides whether the others still run
            if not self.continues_after(request, exc):
                raise
            return
        try:
            self.authority.complete_request(request.request_id, at=self.now())
        except Exception as exc:  # noqa: BLE001 - erasure is committed; its receipt is retried
            # The irreversible marker and canonical deletion are
            # already committed. A receipt-finalization failure is
            # retryable housekeeping, not grounds to expose a
            # deleted incarnation or wedge every unrelated read.
            _record_request_error(self.authority, request.request_id, exc)
            return
        self.results.append(ForgetExecutionResult(request_id=request.request_id, records_erased=request.record_count,
                                                  events_deleted=erased.events_deleted))
        self.completed()

    def _erase(self, request: ForgetRequest, approval):
        targets = approval.offer.targets if approval is not None else self.authority.targets(request.request_id)
        return self.store.database.commit_erasure(
            {target.record_id: target.incarnation_id for target in targets},
            retained_successions=self.authority.successions_for(targets),
            admit=partial(self._admit, request.request_id, targets, approval),
        )

    def _admit(self, request_id: str, targets, approval, prepared):
        """Cross the irreversible boundary once the store has prepared this erasure."""
        observed = dict(prepared.successions)
        self.before_start()
        executing, _targets = self.authority.begin_execution(request_id, at=self.now(), successions=observed,
                                                             approval=approval)
        if executing.generation is None:
            raise ForgetError(f'{request_id} has no erasure generation')
        return self.authority.permission_for(targets, observed, referenced_instances=prepared.referenced_instances)


class _DueSweep(_Execution):
    """Every request whose time has come. A failure is noted on its request, and the others still run."""

    def __init__(self, config, store: MemoryStore, authority: ErasureAuthority, *, at: datetime) -> None:
        super().__init__(config, store, authority)
        self.at = at
        self.first_error: Exception | None = None

    def before_recovery(self) -> None:
        """A sweep takes what is due when it runs, so it has nothing to check again."""

    def selection(self):
        return [(request, None) for request in self.authority.due_requests(at=self.at)]

    def now(self) -> datetime:
        return self.at

    def before_start(self) -> None:
        """The caller's own admission covers a sweep."""

    def continues_after(self, request: ForgetRequest, exc: Exception) -> bool:
        _record_request_error(self.authority, request.request_id, exc)
        if self.first_error is None:
            self.first_error = exc
        return True

    def completed(self) -> None:
        """Nobody watches a sweep."""

    def outcome(self) -> list[ForgetExecutionResult]:
        if self.first_error is None:
            return self.results
        if self.results:
            raise ForgetSweepPartialError(
                f'{len(self.results)} due erasure(s) completed before one '
                f'failed: {self.first_error}',
                results=self.results,
                cause=self.first_error,
            )
        raise self.first_error


class _ApprovedSet(_Execution):
    """Exactly the requests a person approved. The first failure ends the run."""

    def __init__(self, config, store: MemoryStore, authority: ErasureAuthority, *, approvals,
                 progress: Callable[[int, int], None]) -> None:
        super().__init__(config, store, authority)
        self.approvals, self.progress = approvals, progress

    def owes_recovery(self) -> bool:
        # This private handle skipped ordinary open-time convergence. Apply
        # any older sealed exclusions before a new execution advances its floor.
        pending = super().owes_recovery()
        return self.authority.generation() > self.store.database.erasure_generation_floor() or pending

    def before_recovery(self) -> None:
        with self.store._locked():
            self._require_unchanged_set()

    def selection(self):
        self._require_unchanged_set()
        return [(approval.offer.request, approval) for approval in self.approvals]

    def _require_unchanged_set(self) -> None:
        offers = self.authority.execution_offers()
        if not _enabled_here(self.store.authority_config) or offers != tuple(a.offer for a in self.approvals):
            raise ForgetStillPending(len(offers))
        if self.authority.generation() < self.store.database.erasure_generation_floor():
            raise ForgetError('the forget ledger is older than the memory store')

    def now(self) -> datetime:
        return _utc_now()

    def before_start(self) -> None:
        if not _enabled_here(self.config):
            raise ForgetStillPending(len(self.approvals))

    def continues_after(self, request: ForgetRequest, exc: Exception) -> bool:
        return False

    def completed(self) -> None:
        self.progress(len(self.results), len(self.approvals))

    def outcome(self) -> list[ForgetExecutionResult]:
        return self.results


def _reconcile(config, store: MemoryStore) -> None:
    """Apply every decision the ledger holds, so the store serves nothing that was forgotten or undone."""
    from daecore.memory.correction_dependencies import CorrectionIsolationError
    from daecore.memory.publication import exclusive_publication

    if not file_probe.path_exists(erasure_ledger_path(_home(config))):
        if store.database.erasure_generation_floor():
            raise ForgetError('The exclusion authority is missing; restore its protected state before serving content.')
        return
    with ExitStack() as resources:
        try:
            resources.enter_context(exclusive_publication(timeout_seconds=store.lock_wait_seconds()))
        except TimeoutError as exc:
            raise CorrectionIsolationError('Content publication is busy; retry exclusion recovery.',
                                           unavailable=True, retryable=True) from exc
        source_references, deadline = resources.enter_context(_dependency_proof(config, store))
        with store._locked(), _open_authority(config) as authority:
            _apply_exclusions(store, authority, source_references, deadline)


def _dependency_proof(config, store: MemoryStore):
    """What cancellations need to know about dependent work, or nothing when there are none."""
    from daecore.memory.correction_dependencies import dependency_scope

    with _open_authority(config) as observer:
        has_cancellations = bool(observer.exclusions().cancellations)
    if not has_cancellations:
        return nullcontext((None, None))
    # Content publication is held here, so waiting for the index lease would hold up every
    # save. A busy index still refuses at once, retryably, as it always has.
    return dependency_scope(store, wait_for_lease=False)


def _apply_exclusions(store: MemoryStore, authority: ErasureAuthority, source_references, deadline) -> None:
    from daecore.memory.exclusion_recovery import converge_exclusions

    floor = store.database.erasure_generation_floor()
    if authority.generation() < floor:
        raise ForgetError('The exclusion authority is older than the canonical store; restore its protected state.')
    if authority.generation() == 0:
        return
    converge_exclusions(store, authority.exclusions(), source_references=source_references, deadline=deadline,
                        admit=authority.import_exclusions)
    authority.complete_pending_cancellations()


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
    _reconcile(config, store)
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
    'schedule_forget',
    'undo_forget',
]
