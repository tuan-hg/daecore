"""One bounded, typed operating snapshot shared by status renderers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.artifact_observation import ARTIFACT_TIMES

STATUS_SCHEMA_VERSION = 29

# The instants in the daemon's watcher snapshot, as key paths for ``time_utils.shown_times``: status
# carries the snapshot as ``live_updates``, and sources and sync as ``watcher``.
LIVE_UPDATE_TIMES = (
    ('corpus', 'index_rebuild', 'started_at'), ('corpus', 'pause', 'latched_at'),
    ('corpus', 'pauses', '[]', 'latched_at'),
    ('workspace_lifecycle', 'workspaces', '[]', 'missing_since'),
    ('workspace_lifecycle', 'workspaces', '[]', 'removal_eligible_after'),
)
# The instants ``status --json`` shows in local time, epoch numbers and UTC text alike.
STATUS_TIMES = (
    ('observed_at',), ('daemon', 'started_at'),
    ('daemon', 'document_review', 'observed_at'), ('daemon', 'document_review', 'retry_at'),
    ('daemon', 'search_timeouts', 'last_at'),
    ('daemon', 'execution_profile', 'verification', 'verified_at'),
    ('daemon', 'execution_profile', 'acceleration_unfinished', 'recorded_at'),
    ('daemon', 'execution_profile', 'pending', 'recorded_at'),
    ('daemon', 'execution_profile', 'suspect', '*', 'recorded_at'),
    ('daemon', 'execution_profile', 'provider_circuits', '*', 'degradation', 'recorded_at'),
    ('acceleration_check', 'measured_at'),
    ('index', 'last_flip'), ('workspaces', '[]', 'missing_since'), ('workspaces', '[]', 'removal_eligible_after'),
    ('background_tasks', 'failed_tasks', '*', 'failed_at'), ('background_tasks', 'failed_tasks', '*', 'retry_at'),
    ('maintenance', 'frozen_at'), ('inventory', '*', 'observed_at'),
    ('operations', 'recent', '[]', 'recorded_at'), ('operations', 'last', '*', 'recorded_at'),
    ('operations', 'last', '*', 'succeeded_at'),
    ('resources', 'disk', 'observed_at'), ('resources', 'disk', 'last_complete', 'observed_at'),
    *(('resources', 'artifacts', *path) for path in ARTIFACT_TIMES),
    ('tool_usage', 'started_at'), ('tool_usage', 'observed_at'), ('tool_usage', 'recent', 'last_call', 'at'),
    *(('live_updates', *path) for path in LIVE_UPDATE_TIMES),
)


@dataclass(frozen=True, slots=True)
class DaemonStatus:
    state: str
    host: str | None
    port: int | None
    accelerator: str | None
    recall_ready: bool | None
    attachments: dict[str, Any] | None
    readiness: dict[str, Any] | None
    locked: bool
    execution_profile: dict[str, Any] | None
    pid: int | None = None
    started_at: float | None = None
    device: str | None = None
    # The GPU driver version the running service read, when it could.
    driver: str | None = None
    uptime_sec: float | None = None
    # RAM of the service, its workers and agent connections; see status.process_memory.
    process_memory: dict[str, Any] | None = None
    labeling: dict[str, Any] | None = None
    # Each model's live state in the running daemon; None while it is not running.
    models: dict[str, Any] | None = None
    document_review: dict[str, Any] | None = None
    # Searches that ran out of time in a row; None while the service is not running.
    search_timeouts: dict[str, Any] | None = None
    # Why memory and document tools refuse now, each with its reason and fix; None while the
    # service is not running or does not say.
    read_refusals: tuple[dict[str, str], ...] | None = None


@dataclass(frozen=True, slots=True)
class SyncStatus:
    automatic: bool
    source: str
    error: str | None


@dataclass(frozen=True, slots=True)
class WorkspaceStatus:
    requested_root: str
    workspace_id: str | None
    name: str | None
    root: str | None
    user_disabled: bool
    workspace_disabled: bool | None
    user_sentinel_state: str
    workspace_sentinel_state: str | None


@dataclass(frozen=True, slots=True)
class IndexStatus:
    generation: int | None
    last_flip: float | None
    rebuild_deferred: bool


@dataclass(frozen=True, slots=True)
class ModelStatus:
    posture: str
    detail: str | None
    roles: tuple[dict[str, str | None], ...]


@dataclass(frozen=True, slots=True)
class RuntimeStatus:
    state: str
    repair_needed: bool
    rollback_error: str | None


@dataclass(frozen=True, slots=True)
class SystemStatusSnapshot:
    daemon: DaemonStatus
    runtime: RuntimeStatus
    sync: SyncStatus
    workspace: WorkspaceStatus
    index: IndexStatus
    models: ModelStatus | None
    background_tasks: dict[str, Any]
    maintenance: dict[str, Any]
    current_operation: str | None
    degradation: tuple[str, ...]
    daecore_home: str
    memory_store_present: bool
    workspaces: tuple[dict[str, Any], ...] = ()
    inventory: dict[str, Any] = field(default_factory=dict)
    observed_at: str | None = None
    operations: dict[str, Any] = field(default_factory=dict)
    live_updates: dict[str, Any] = field(default_factory=dict)
    version: str | None = None
    resources: dict[str, Any] = field(default_factory=dict)
    tool_usage: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    old_folder: dict[str, Any] | None = None
    """The folder the last move left, while it is still being removed or still holds other files."""
    last_update: dict[str, Any] | None = None
    """How the newest update ended when it did not commit (outcome, cause and fix); a later success clears it."""
    startup_block: dict[str, Any] | None = None
    """The uninstall record that stops Daecore from starting, with the sentence that names its fix."""
    acceleration_check: dict[str, Any] | None = None
    """The last automatic GPU comparison and why it is due again."""

    schema_version = STATUS_SCHEMA_VERSION

    def as_dict(self) -> dict[str, Any]:
        daemon = asdict(self.daemon)
        if daemon['labeling'] is None:
            daemon.pop('labeling')
        return {
            "daemon": daemon,
            "runtime": asdict(self.runtime),
            "sync": asdict(self.sync),
            "workspace": asdict(self.workspace),
            "workspaces": list(self.workspaces),
            "index": asdict(self.index),
            "models": None if self.models is None else asdict(self.models),
            "background_tasks": self.background_tasks,
            "maintenance": self.maintenance,
            "current_operation": self.current_operation,
            "degradation": list(self.degradation),
            "daecore_home": self.daecore_home,
            "memory_store_present": self.memory_store_present,
            "inventory": self.inventory,
            "observed_at": self.observed_at,
            "operations": self.operations,
            "live_updates": self.live_updates,
            "version": self.version,
            "resources": self.resources,
            "tool_usage": self.tool_usage,
            "settings": self.settings,
            "old_folder": self.old_folder,
            "last_update": self.last_update,
            "startup_block": self.startup_block,
            "acceleration_check": self.acceleration_check,
        }


def _served_generation() -> tuple[int | None, float | None, str | None]:
    from daecore.storage.index.generations import (
        capture_generation_snapshot,
        observed_index_base,
    )

    try:
        snapshot = capture_generation_snapshot(observed_index_base())
        return snapshot.generation, snapshot.pointer_created_at, None
    except Exception as exc:  # noqa: BLE001 - status reports an unreadable generation by its error type
        return None, None, exception_text.type_name(exc)


def _managed_runtime_status() -> tuple[RuntimeStatus, str | None]:
    from daecore.daemon.runtime import RuntimeState, health

    try:
        snapshot = health()
    except Exception as exc:  # noqa: BLE001 - status reports an unreadable runtime by its error type
        return RuntimeStatus("unavailable", True, None), exception_text.type_name(exc)
    return RuntimeStatus(
        state=snapshot.state.value,
        repair_needed=snapshot.state is RuntimeState.BROKEN,
        rollback_error=snapshot.rollback_error,
    ), None


def _home_unsafe(path: Path) -> bool:
    """True when control writes would refuse this existing home."""
    from daecore.private_files import control_refusal

    return file_probe.path_is_dir(path) and control_refusal(path) is not None


def _old_folder() -> dict[str, Any] | None:
    """The folder the last move left, when there is something to say about it."""
    from daecore.daemon.relocation.last_move import old_folder

    folder = old_folder()
    return folder.as_dict() if folder is not None and folder.visible else None


def _startup_block() -> dict[str, Any] | None:
    """Read, never recover: status must not change the uninstall record it reports."""
    from daecore.daemon.uninstall_transaction import RecoveryStatus, inspect_uninstall_transaction
    from daecore.relay_support.startup import refusal_sentence

    recovery = inspect_uninstall_transaction()
    if recovery.spawn_allowed:
        return None
    detail = (f'the uninstall record could not be read: {recovery.reason}'
              if recovery.status is RecoveryStatus.FAILED else refusal_sentence(recovery.as_dict()))
    return {'status': recovery.status.value, 'detail': detail}


def _acceleration_check(daemon: DaemonStatus) -> dict[str, Any] | None:
    """The GPU timing under ``auto``, and why to run it again: the running service's adapter, driver and
    search pace against what was timed. A stopped service leaves those unknown, not changed."""
    from daecore.inference import profile
    from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND

    record = profile.load_state().record
    if record is None or record.requested_mode != 'auto':
        return None
    check = profile.load_speed_check()
    pace = ((daemon.models or {}).get('reranker') or {}).get('pace')
    due = profile.gpu_recheck_due(record, check, adapter=daemon.device, driver=daemon.driver)
    if check is None and due is None:
        return None
    return {'outcome': check and check.outcome, 'kept': check and check.kept, 'reason': check and check.reason,
            'measured_at': check and check.measured_at, 'recheck_due': due,
            'pace_note': check.pace_note(pace) if check and not due else None,
            'fix': ACCELERATOR_RECHECK_COMMAND if due else None}


def _last_update(operations: dict) -> dict[str, Any] | None:
    from daecore.daemon.relocation.state import RelocationStateError, read_final_receipt
    from daecore.daemon.update.artifacts import last_update_problem
    from daecore.observability.operation_status import runtime_settled_at
    from daecore.paths import home

    # Only reporting may read a move's history. Reuse and cleanup still require this home.
    root = home()
    try:
        move = read_final_receipt(root)
    except (OSError, RelocationStateError, ValueError):
        move = None
    origin = move.source if move and move.target == str(root.resolve()) else None
    return last_update_problem(root, settled_at=runtime_settled_at(operations), moved_from=origin)


def _home_location_degradation() -> list[str]:
    """Whether the record of the home's location is damaged or contradicted by ``DAECORE_HOME``."""
    from daecore.home_pointer import inspect_location

    location = inspect_location()
    if location.damaged is not None:
        return ['home_location_record_damaged']
    return ['home_location_override_disagrees'] if location.disagreeing else []


def setup_absent() -> bool:
    """True before setup created this account's configuration or memory store."""
    from daecore.config import authority_config_path
    from daecore.paths import home, memory_store_present

    return not file_probe.path_exists(authority_config_path()) and not memory_store_present(home())


def _settings(registry) -> dict[str, Any]:
    """Whether the settings file is valid as every consumer reads it, and the
    keys it carries that this release ignores."""
    from daecore.config import (
        AuthorityConfigError,
        authority_config_path,
        load_authority_document,
        validate_authority_document,
    )

    path = authority_config_path()
    unknown: list[str] = []
    try:
        doc = load_authority_document(path)
        unknown = list(doc.unknown_keys)
        if registry is not None:
            validate_authority_document(doc, registry)
    except (AuthorityConfigError, OSError) as exc:
        return {'path': str(path), 'error': exception_text.reason(exc), 'unknown_keys': unknown}
    return {'path': str(path), 'error': None, 'unknown_keys': unknown}


def build_status_snapshot(
    *,
    requested_root: Path | str | None = None,
    inventory_reader=None,
    recent_returns: bool = False,
    now: datetime | None = None,
) -> SystemStatusSnapshot:
    """Read each bounded owner once without starting or mutating anything."""
    from daecore import __version__
    from daecore.daemon.scheduler import read_status as read_task_status
    from daecore.daemon.status import build_snapshot as build_daemon_snapshot
    from daecore.enablement import status as lifecycle_status
    from daecore.observability.operation_status import read_operation_status
    from daecore.observability.rolling import search_timeouts_block
    from daecore.observability.usage import read_usage
    from daecore.resources import read_resources
    from daecore.status.inventory import read_inventory
    from daecore.status.process_memory import measure_process_memory
    from daecore.time_utils import utc_now

    now = now or utc_now()
    try:
        requested = Path(requested_root or Path.cwd()).resolve()
    except OSError:
        requested = Path(requested_root or Path.cwd()).absolute()
    registry_error: str | None = None
    workspace_rows = ()
    registry = None
    try:
        from daecore.workspace.availability import status_rows
        from daecore.workspace.registry import load_registry_cached

        registry = load_registry_cached()
        workspace = registry.workspace_for_path(requested)
        workspace_rows = status_rows(registry)
    except (OSError, ValueError) as exc:
        workspace = None
        registry_error = f"workspace registry unreadable: {exc}"
    if workspace is None:
        root = None
    else:
        root = Path(workspace.root_path)
    lifecycle = lifecycle_status(project_root=root)
    daemon_raw = build_daemon_snapshot()
    background_tasks = read_task_status(Path(lifecycle.daecore_home) / 'scheduler_state.json')

    accelerator_raw = daemon_raw.get("accelerator")
    accelerator = (
        str(accelerator_raw.get("label") or "CPU")
        if isinstance(accelerator_raw, dict)
        else None
    )
    alive = bool(daemon_raw.get("alive"))
    locked_raw = daemon_raw.get("locked")
    readiness = (
        dict(daemon_raw["readiness"])
        if alive and isinstance(daemon_raw.get("readiness"), dict)
        else None
    )
    readiness_phase = (
        str(readiness.get("phase"))
        if readiness is not None and readiness.get("phase") is not None
        else None
    )
    # Only the readiness block decides; a reply without one stays unknown.
    recall_ready = readiness_phase == "ready" if readiness_phase is not None else None
    # Agent connections can outlive a stopped service, so they are measured either way.
    memory = measure_process_memory(daemon_raw.get('pid') if alive else None, Path(lifecycle.daecore_home))
    daemon = DaemonStatus(
        state="running" if alive else "starting" if daemon_raw.get("starting") else "stopped",
        host=str(daemon_raw.get("host")) if alive and daemon_raw.get("host") else None,
        port=int(daemon_raw.get("port")) if alive and daemon_raw.get("port") else None,
        accelerator=accelerator if alive else None,
        recall_ready=recall_ready,
        attachments=(
            dict(daemon_raw["attachments"])
            if alive and isinstance(daemon_raw.get("attachments"), dict)
            else None
        ),
        readiness=readiness,
        locked=bool(isinstance(locked_raw, dict) and locked_raw.get("active")),
        execution_profile=(
            dict(daemon_raw["execution_profile"])
            if isinstance(daemon_raw.get("execution_profile"), dict)
            else None
        ),
        pid=daemon_raw.get('pid'),
        started_at=daemon_raw.get('started_at'),
        device=accelerator_raw.get('device') if alive and isinstance(accelerator_raw, dict) else None,
        driver=accelerator_raw.get('driver') if alive and isinstance(accelerator_raw, dict) else None,
        uptime_sec=daemon_raw.get('uptime_sec') if alive else None,
        process_memory=memory,
        labeling=daemon_raw.get('labeling') if alive else None,
        models=dict(daemon_raw['models']) if alive and isinstance(daemon_raw.get('models'), dict) else None,
        document_review=daemon_raw.get('document_review') if alive else None,
        search_timeouts=search_timeouts_block(daemon_raw.get('search_timeouts')) if alive else None,
        read_refusals=(tuple(daemon_raw['read_refusals'])
                       if alive and daemon_raw.get('read_refusals') is not None else None),
    )

    from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

    try:
        policy = read_sync_policy()
        sync = SyncStatus(policy.automatic, policy.source, None)
    except SyncPolicyError as exc:
        sync = SyncStatus(False, "unreadable", str(exc))

    maintenance = dict(daemon_raw["maintenance"])
    generation, last_flip, generation_error = _served_generation()
    runtime, runtime_error = _managed_runtime_status()
    from daecore.retrieval.resource_posture import read_daemon_residency_skip

    deferred = isinstance(read_daemon_residency_skip(None), dict)
    try:
        from daecore.inference.model_status import serving_summary

        summary = serving_summary()
        models = ModelStatus(
            posture=summary.posture,
            detail=summary.detail or None,
            roles=tuple(
                asdict(state)
                for state in summary.roles
            ),
        )
    except Exception:  # noqa: BLE001 - status leaves out a model summary it cannot read
        models = None

    not_set_up = setup_absent()
    settings = {} if not_set_up else _settings(registry)
    degradation: list[str] = ['not_set_up'] if not_set_up else []
    if settings.get('error'):
        degradation.append('settings_invalid')
    if _home_unsafe(Path(lifecycle.daecore_home)):
        degradation.append('home_unsafe')
    degradation.extend(_home_location_degradation())
    if registry_error:
        degradation.append("workspace_registry_unreadable")
    if sync.error:
        degradation.append("sync_policy_unreadable")
    if background_tasks['error']:
        degradation.append('background_task_status_unreadable')
    elif background_tasks['failed_tasks']:
        degradation.append('background_tasks_failed')
    if daemon.locked:
        degradation.append("store_locked")
    # Each reason the service refuses its tools, under the code the gate gives it.
    degradation.extend(refusal['code'] for refusal in daemon.read_refusals or ())
    daemon_health_error = daemon_raw.get("health_error")
    if daemon_health_error == "daemon_identity_mismatch":
        degradation.append("daemon_identity_mismatch")
    elif daemon_health_error:
        degradation.append("daemon_health_unavailable")
    if lifecycle.user_sentinel_state == "indeterminate":
        degradation.append("user_disable_state_unreadable")
    if lifecycle.project_sentinel_state == "indeterminate":
        degradation.append("workspace_disable_state_unreadable")
    if generation_error:
        degradation.append("index_generation_unreadable")
    if runtime_error:
        degradation.append("runtime_state_unreadable")
    elif runtime.repair_needed:
        degradation.append("runtime_pointer_broken")
    if runtime.rollback_error:
        degradation.append("runtime_rollback_unreadable")
    if deferred:
        degradation.append("index_rebuild_deferred")
    if maintenance.get("integrity") == "control_unsafe":
        degradation.append("control_unsafe")
    elif maintenance.get("integrity") not in {None, "ok"}:
        degradation.append("maintenance_evidence_invalid")
    if models is None or models.posture == "unavailable":
        degradation.append("models_unavailable")
    current_operation = (
        str(maintenance.get("operation"))
        if maintenance.get("active") and maintenance.get("operation")
        else None
    )
    if inventory_reader is not None:
        inventory = inventory_reader.sample(now=now, offline_review=not alive)
    else:
        inventory = read_inventory(recent_returns=recent_returns, now=now, offline_review=not alive)
    corpus = inventory['corpus'].get('data')
    if alive and corpus is not None:
        counts = ((daemon.document_review or {}).get('flagged_files') or {})
        rows = [dict(row, flagged_files=counts.get(row['workspace_id'])) for row in corpus['workspaces']]
        inventory = {**inventory, 'corpus': {**inventory['corpus'], 'data': {**corpus, 'workspaces': rows}}}
    operations = read_operation_status()
    return SystemStatusSnapshot(
        version=daemon_raw.get('version') or __version__,
        resources=read_resources(Path(lifecycle.daecore_home)),
        tool_usage=read_usage(Path(lifecycle.daecore_home)),
        inventory=inventory,
        observed_at=now.isoformat(),
        operations=operations,
        live_updates=dict(daemon_raw.get('live_updates') or {}),
        settings=settings,
        old_folder=_old_folder(),
        startup_block=_startup_block(),
        acceleration_check=_acceleration_check(daemon),
        last_update=_last_update(operations),
        workspaces=workspace_rows,
        daemon=daemon,
        runtime=runtime,
        sync=sync,
        workspace=WorkspaceStatus(
            requested_root=str(requested),
            workspace_id=(
                str(workspace.workspace_id) if workspace is not None else None
            ),
            name=(str(workspace.display_name) if workspace is not None else None),
            root=str(root) if root is not None else None,
            user_disabled=bool(lifecycle.user_disabled),
            workspace_disabled=(
                bool(lifecycle.project_disabled) if root is not None else None
            ),
            user_sentinel_state=str(lifecycle.user_sentinel_state),
            workspace_sentinel_state=(
                str(lifecycle.project_sentinel_state) if root is not None else None
            ),
        ),
        index=IndexStatus(generation, last_flip, deferred),
        models=models,
        background_tasks=background_tasks,
        maintenance=maintenance,
        current_operation=current_operation,
        degradation=tuple(dict.fromkeys(degradation)),
        daecore_home=str(lifecycle.daecore_home),
        memory_store_present=bool(lifecycle.memory_store_present),
    )
__all__ = [
    "STATUS_SCHEMA_VERSION",
    "RuntimeStatus",
    "SystemStatusSnapshot",
    "build_status_snapshot",
    "setup_absent",
]
