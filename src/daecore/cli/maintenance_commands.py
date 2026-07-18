"""Operator status and evidence-bound recovery for installation maintenance."""

from __future__ import annotations

import sys

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config
from daecore.daemon.maintenance.adjudication import (
    MaintenanceRecoveryAdjudicationError,
)
from daecore.daemon.maintenance.fence import MaintenanceFenceError
from daecore.daemon.maintenance.intent import MaintenanceIntentError
from daecore.daemon.maintenance.manifest import MaintenanceManifestError
from daecore.daemon.maintenance.recovery import recover_offline_maintenance
from daecore.daemon.maintenance.status import read_maintenance_status


def cmd_maintenance_status(args) -> int:
    from daecore.daemon.maintenance.intent import maintenance_intent_path
    from daecore.daemon.maintenance.manifest import maintenance_manifest_path

    status = read_maintenance_status()
    intent_path = maintenance_intent_path()
    manifest_path = maintenance_manifest_path()
    if bool(getattr(args, "json", False)):
        data.emit_json({
            **status.as_dict(),
            "intent_path": str(intent_path),
            "manifest_path": str(manifest_path),
        })
        return exit_codes.DRIFT if status.recovery_required else exit_codes.OK

    term.header("daecore maintenance status", stream=sys.stdout)
    rows = [
        ("state", "active" if status.active else "open"),
        ("integrity", status.integrity),
        ("operation", status.operation or "none"),
        ("posture", status.posture or "none"),
        ("phase", status.phase),
        ("recovery", "required" if status.recovery_required else "not required"),
    ]
    if status.detail:
        rows.append(("detail", status.detail))
    # Durable artifact locations belong on the inspection surface: when
    # recovery dead-ends, the operator runbook is quarantine-then-remove of
    # exactly these files, and nothing else prints their names.
    if status.active or status.integrity != "ok":
        rows.append(("intent", str(intent_path)))
        rows.append(("manifest", str(manifest_path)))
    term.panel("maintenance", rows, stream=sys.stdout)
    if status.recovery_required:
        term.fix_hint("daecore maintenance recover", stream=sys.stdout)
    term.summary("maintenance status ready", stream=sys.stdout)
    return exit_codes.DRIFT if status.recovery_required else exit_codes.OK


def _recovery_config(args):
    """The config whose identity capture matches the fenced operation.

    Home relocation fences under a synthetic identity config rooted at the
    source home, not the loaded installation config — reconstructing it is
    the only way adjudication can compare against the sealed frozen
    identity. Every other operation fenced under the ordinary installation
    config.
    """
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest

    manifest = read_maintenance_manifest()
    if (
        manifest is not None
        and manifest.operation_type == "daecore.cli.store.relocate.apply"
        and manifest.operation_journal_kind == "home-relocation-v1"
    ):
        from daecore.cli.relocate_commands import _relocation_identity_config

        return _relocation_identity_config(
            _relocation_source_home(manifest.operation_journal_id)
        )
    return _load_config(args)


def _relocation_source_home(journal_id: str):
    """Resolve the interrupted relocation's SOURCE home.

    Before the move flips anything, DAECORE_HOME still names the source.
    After a crash beyond the profile/marker flip, a fresh shell resolves the
    TARGET instead — but the target then carries `relocation.json` naming
    the exact source spelling the fence entered under, and the journal-bound
    pre-move backup sits next to that source. Prefer whichever candidate
    actually has the journal-bound backup; when neither does, fall back to
    the current home so the adapter's refusal names the searched location.
    """
    import json as _json
    from pathlib import Path

    from daecore.cli.relocate_commands import _journal_bound_backups
    from daecore.paths import home as daecore_home

    current = daecore_home()
    candidates = [current]
    marker = current / "relocation.json"
    if marker.is_file():
        try:
            payload = _json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            payload = None
        recorded = (
            payload.get("source") if isinstance(payload, dict) else None
        )
        if isinstance(recorded, str) and recorded:
            candidates.append(Path(recorded))
    for candidate in candidates:
        if _journal_bound_backups(candidate, journal_id):
            return candidate
    return current


def cmd_maintenance_recover(args) -> int:
    apply = bool(getattr(args, "apply", False))
    as_json = bool(getattr(args, "json", False))
    try:
        config = _recovery_config(args)
        decision = recover_offline_maintenance(config, apply=apply)
    except (
        MaintenanceFenceError,
        MaintenanceIntentError,
        MaintenanceManifestError,
        MaintenanceRecoveryAdjudicationError,
        OSError,
    ) as exc:
        if as_json:
            data.emit_json({
                "recovered": False,
                "applied": apply,
                "error": str(exc),
            })
        else:
            term.step(
                "fail",
                "maintenance recovery refused",
                detail=str(exc),
                stream=sys.stderr,
            )
            term.fix_hint("daecore maintenance status", stream=sys.stderr)
        return exit_codes.FAILED

    payload = {
        **decision.as_dict(),
        "applied": apply,
        "recovered": apply,
    }
    if as_json:
        data.emit_json(payload)
    else:
        term.header("daecore maintenance recover", stream=sys.stdout)
        term.panel("recovery decision", [
            ("operation", decision.operation_type),
            ("disposition", payload["disposition"] or payload["kind"]),
            ("reason", decision.reason),
            ("action", "applied" if apply else "preview only"),
        ], stream=sys.stdout)
        if not apply:
            term.fix_hint(
                "daecore maintenance recover --apply",
                stream=sys.stdout,
            )
        term.summary(
            "maintenance recovered" if apply else "recovery decision ready",
            ok=True,
            stream=sys.stdout,
        )
    return exit_codes.OK if apply else exit_codes.DRIFT


def cmd_maintenance(args) -> int:
    return args.maintenance_func(args)


__all__ = [
    "cmd_maintenance",
    "cmd_maintenance_recover",
    "cmd_maintenance_status",
]
