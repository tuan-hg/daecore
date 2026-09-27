"""Version and one-shot operating-status command adapters."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes, machine
from daecore.status import STATUS_SCHEMA_VERSION, build_status_snapshot


def _daecore_version() -> str:
    try:
        from daecore._version import __version__

        return __version__
    except ImportError:
        return "unknown"


def cmd_version(args):
    """Print the active Daecore version."""
    import daecore.cli.daemon_commands as _pkg

    data.emit(f"daecore {_pkg._daecore_version()}", flush=True)
    return exit_codes.OK


def _sentinel_state(value: str | None) -> str:
    if value is None:
        return "not applicable"
    return value.replace("_", " ")


def _recall_state(daemon) -> str:
    phase = (
        str(daemon.readiness.get("phase"))
        if daemon.readiness and daemon.readiness.get("phase") is not None
        else None
    )
    if phase == "failed":
        return "unavailable"
    if daemon.recall_ready is True:
        return "ready"
    if phase in {"pending", "warming"} or daemon.recall_ready is False:
        return "warming"
    return "unknown"


def cmd_status(args) -> int:
    """Render one bounded observation; never wait, repair, or start services."""
    as_json = bool(getattr(args, "json", False))
    ok, snapshot = machine.guard_json_call(
        lambda: build_status_snapshot(
            requested_root=getattr(args, "project_root", None)
        ),
        enabled=as_json,
        schema_version=STATUS_SCHEMA_VERSION,
    )
    if not ok or snapshot is None:
        return exit_codes.FAILED
    if as_json:
        machine.emit_success(
            snapshot.as_dict(),
            schema_version=STATUS_SCHEMA_VERSION,
        )
        return exit_codes.OK

    term.header("System status", snapshot.daecore_home, stream=sys.stdout)
    daemon = snapshot.daemon
    daemon_rows = [("state", daemon.state)]
    if daemon.state == "running":
        daemon_rows.extend((
            ("bind", f"{daemon.host}:{daemon.port}"),
            ("accelerator", daemon.accelerator or "unknown"),
            (
                "recall",
                _recall_state(daemon),
            ),
            (
                "lifetime",
                "resident"
                if daemon.attachments and daemon.attachments.get("keep_running")
                else "demand-lived",
            ),
        ))
    term.panel("daemon", daemon_rows, stream=sys.stdout)
    term.panel(
        "installation",
        [
            (
                "runtime",
                (
                    f"{snapshot.runtime.state} — update required"
                    if snapshot.runtime.repair_needed
                    else snapshot.runtime.state
                ),
            ),
            *(
                (("rollback", f"{snapshot.runtime.rollback_error}; model cleanup paused"),)
                if snapshot.runtime.rollback_error
                else ()
            ),
            (
                "user scope",
                _sentinel_state(snapshot.workspace.user_sentinel_state),
            ),
            ("workspace", snapshot.workspace.name or "not registered here"),
            (
                "workspace scope",
                _sentinel_state(snapshot.workspace.workspace_sentinel_state),
            ),
            ("memory store", "present" if snapshot.memory_store_present else "absent"),
            (
                "index generation",
                str(snapshot.index.generation)
                if snapshot.index.generation is not None
                else "not published",
            ),
            *(
                (("index rebuild", "pending"),)
                if snapshot.index.rebuild_deferred
                else ()
            ),
            ("automatic sync", "on" if snapshot.sync.automatic else "off"),
            (
                "models",
                snapshot.models.posture if snapshot.models is not None else "unavailable",
            ),
            (
                "execution profile",
                str(
                    (daemon.execution_profile or {}).get("label")
                    or (daemon.execution_profile or {}).get("active_profile")
                    or "unknown"
                ),
            ),
        ],
        stream=sys.stdout,
    )
    if snapshot.maintenance.get("active"):
        term.panel(
            "maintenance",
            [
                ("operation", snapshot.maintenance.get("operation") or "unknown"),
                ("phase", snapshot.maintenance.get("phase") or "unknown"),
                ("integrity", snapshot.maintenance.get("integrity") or "unknown"),
                (
                    "recovery",
                    "blocked"
                    if snapshot.maintenance.get("recovery_required")
                    else "owned",
                ),
                ("action", snapshot.maintenance.get("action") or "none"),
            ],
            stream=sys.stdout,
        )
    if snapshot.workspaces:
        term.panel('workspaces', [
            (item['name'], f"{'disabled' if item['disabled'] else item['availability']} · {item['root']}")
            for item in snapshot.workspaces
        ], stream=sys.stdout)
        for item in snapshot.workspaces:
            if not item['disabled'] and item['availability'] in {'missing', 'inaccessible'}:
                term.step('info', f"Locate {item['name']} if it moved",
                          detail=f"daecore absorb <new-path> --reattach {item['workspace_id']}",
                          stream=sys.stdout)
    if snapshot.background_tasks['failed_tasks']:
        term.panel(
            'background tasks',
            [(name.replace('_', ' '), f"last run failed ({failure['error_type']}); automatic retry planned")
             for name, failure in snapshot.background_tasks['failed_tasks'].items()],
            stream=sys.stdout,
        )
    if snapshot.degradation:
        term.step(
            "warn",
            "degraded",
            detail=", ".join(item.replace("_", " ") for item in snapshot.degradation),
            stream=sys.stdout,
        )
        term.fix_hint("daecore doctor", stream=sys.stdout)
    term.summary(
        "status ready",
        ok=True if not snapshot.degradation else None,
        stream=sys.stdout,
    )
    return exit_codes.OK


__all__ = ["_daecore_version", "cmd_status", "cmd_version"]
