"""A complete installation snapshot for CLI output contracts."""
from daecore.status.snapshot import (
    DaemonStatus,
    IndexStatus,
    ModelStatus,
    RuntimeStatus,
    SyncStatus,
    SystemStatusSnapshot,
    WorkspaceStatus,
)


def status_snapshot() -> SystemStatusSnapshot:
    from daecore.memory.store import empty_inventory_counts

    return SystemStatusSnapshot(
        daemon=DaemonStatus(
            state="running",
            host="127.0.0.1",
            port=7424,
            accelerator="CPU",
            recall_ready=True,
            attachments={"keep_running": False},
            readiness={"phase": "ready", "posture": "model-free"},
            locked=False,
            execution_profile={"active_profile": "cpu.r4"},
        ),
        runtime=RuntimeStatus(state="up", repair_needed=False, rollback_error=None),
        sync=SyncStatus(automatic=True, source="default", error=None),
        workspace=WorkspaceStatus(
            requested_root="C:/work/repo/src",
            workspace_id="ws-example",
            name="repo",
            root="C:/work/repo",
            user_disabled=False,
            workspace_disabled=False,
            user_sentinel_state="enabled",
            workspace_sentinel_state="enabled",
        ),
        index=IndexStatus(generation=7, last_flip=42.0, rebuild_deferred=True),
        models=ModelStatus(
            posture="model-free",
            detail=None,
            roles=({"role": "embedder", "state": "unavailable"},),
        ),
        background_tasks={'state': 'absent', 'tasks': 0, 'failed_tasks': {}, 'error': None},
        maintenance={
            "active": False,
            "integrity": "ok",
            "operation": None,
            "phase": "open",
            "recovery_required": False,
            "action": None,
        },
        current_operation=None,
        degradation=(),
        daecore_home="C:/state/daecore",
        memory_store_present=True,
        inventory={
            'memory': {'state': 'available', 'observed_at': None,
                       'data': {**empty_inventory_counts(), 'returned_in_last_30_days': 0}, 'error': None},
            'corpus': {'state': 'available', 'observed_at': None, 'data': {'generation': 7, 'chunks': 0, 'files': 0, 'workspaces': []}, 'error': None},
        },
    )
