"""Read-only installation maintenance status."""

from __future__ import annotations

from dataclasses import dataclass

from daecore.daemon.maintenance.intent import (
    MaintenanceIntentIntegrityError,
    read_maintenance_intent,
)
from daecore.daemon.maintenance.manifest import (
    MaintenanceManifestIntegrityError,
    read_maintenance_manifest,
)
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.lifecycle_gate import (
    LifecycleMode,
    MaintenanceDecision,
    read_lifecycle_decision,
)
from daecore.time_utils import parse_time, utc_now


@dataclass(frozen=True)
class MaintenanceStatus:
    active: bool
    integrity: str
    operation: str | None
    posture: str | None
    daemon_was_running: bool | None
    phase: str
    frozen_at: str | None
    recovery_required: bool
    age_seconds: int | None
    detail: str | None
    action: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


def _age_seconds(created_at: str) -> int | None:
    parsed = parse_time(created_at)
    if parsed is None:
        return None
    return max(0, int((utc_now() - parsed).total_seconds()))


def _unreadable(exc: BaseException, detail: str, *, operation: str | None = None) -> MaintenanceStatus:
    """A record that cannot be read: a control folder other accounts can
    change says so and names its fix; anything else is an invalid record."""
    from daecore.private_files import custody_cause, custody_refusal

    custody = custody_cause(exc)
    if custody is None:
        return _invalid(detail, operation=operation)
    problem, remedy = custody_refusal(custody)
    return MaintenanceStatus(
        active=True,
        integrity="control_unsafe",
        operation=None,
        posture=None,
        daemon_was_running=None,
        phase="unknown",
        frozen_at=None,
        recovery_required=True,
        age_seconds=None,
        detail=f"{problem}: {custody.path}",
        action=f"{remedy}, then run the command again",
    )


def _invalid(detail: str, *, operation: str | None = None) -> MaintenanceStatus:
    return MaintenanceStatus(
        active=True,
        integrity="invalid",
        operation=operation,
        posture=None,
        daemon_was_running=None,
        phase="unknown",
        frozen_at=None,
        recovery_required=True,
        age_seconds=None,
        detail=detail,
        action=_owner_action(operation),
    )


def _owner_action(operation: str | None) -> str:
    actions = {
        "daecore.cli.store.restore": (
            "Retry the same `daecore memory restore` command with its trusted checkpoint."
        ),
        "daecore.cli.store.relocate.apply": (
            "Retry `daecore relocate --to TARGET` from the source installation."
        ),
        "daecore.internal.continuity.transfer.publication": (
            "Run the same `daecore memory receive RECEIVE_FILE --listen HOST[:PORT]` "
            "command again; it resumes the pending transfer."
        ),
        "daecore.cli.memory.reclassify.apply": "Run `daecore memory reclassify`.",
        "daecore.cli.refresh.offline": "Run `daecore refresh --all`.",
    }
    return actions.get(
        operation,
        (
            "Preserve the maintenance artifacts and use the owning command "
            f"for `{operation}` with its original input."
            if operation
            else "Preserve the maintenance artifacts; this runtime cannot identify their owner."
        ),
    )


def _owner_is_live(
    decision: MaintenanceDecision,
    *,
    operation: str,
    owner_pid: int,
    owner_start_identity: str,
    correlation_id: str,
) -> bool:
    return (
        decision.active
        and decision.mode is LifecycleMode.MAINTENANCE
        and decision.operation == operation
        and decision.owner_pid == owner_pid
        and decision.owner_start_identity == owner_start_identity
        and decision.correlation_id == correlation_id
    )


def maintenance_custody_refusal():
    """Why other accounts' access keeps a maintenance record unreadable, if it
    does: the folder or the record file, exactly as the reader refused it."""
    from daecore.private_files import custody_cause

    for read in (read_maintenance_intent, read_maintenance_manifest):
        try:
            read()
        except (MaintenanceIntentIntegrityError, MaintenanceManifestIntegrityError) as exc:
            custody = custody_cause(exc)
            if custody is not None:
                return custody
    return None


def read_maintenance_status() -> MaintenanceStatus:
    """Read durable maintenance records without mutating or repairing them."""
    try:
        intent = read_maintenance_intent()
    except MaintenanceIntentIntegrityError as exc:
        return _unreadable(exc, f"maintenance intent is invalid: {exc}")
    try:
        manifest = read_maintenance_manifest()
    except MaintenanceManifestIntegrityError as exc:
        return _unreadable(
            exc,
            f"maintenance operation manifest is invalid: {exc}",
            operation=None if intent is None else intent.operation,
        )
    if intent is None and manifest is None:
        return MaintenanceStatus(
            active=False,
            integrity="ok",
            operation=None,
            posture=None,
            daemon_was_running=None,
            phase="open",
            frozen_at=None,
            recovery_required=False,
            age_seconds=None,
            detail=None,
            action=None,
        )
    if intent is None:
        return _invalid("maintenance operation manifest has no matching intent")
    lifecycle = read_lifecycle_decision()
    if manifest is None:
        owner_live = _owner_is_live(
            lifecycle,
            operation=intent.operation,
            owner_pid=intent.owner_pid,
            owner_start_identity=intent.owner_start_identity,
            correlation_id=intent.correlation_id,
        )
        return MaintenanceStatus(
            active=True,
            integrity="ok",
            operation=intent.operation,
            posture=None,
            daemon_was_running=None,
            phase="entering",
            frozen_at=None,
            recovery_required=not owner_live,
            age_seconds=_age_seconds(intent.created_at),
            detail=(
                "maintenance intent is awaiting its initial operation manifest"
                if owner_live
                else "maintenance owner exited before publishing its operation manifest"
            ),
            action=None if owner_live else _owner_action(intent.operation),
        )
    if (
        manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
        or manifest.operation != intent.operation
    ):
        return _invalid(
            "maintenance intent and operation manifest identities do not match",
            operation=intent.operation,
        )
    frozen_at = (
        None
        if manifest.frozen_identity is None
        else manifest.frozen_identity.captured_at
    )
    if manifest.recovery_lineage:
        latest_owner = manifest.recovery_lineage[-1]
        owner_pid = latest_owner.adopter_pid
        owner_start_identity = latest_owner.adopter_start_identity
        owner_correlation_id = latest_owner.correlation_id
    else:
        owner_pid = manifest.original_owner_pid
        owner_start_identity = manifest.original_owner_start_identity
        owner_correlation_id = manifest.intent_correlation_id
    owner_live = _owner_is_live(
        lifecycle,
        operation=manifest.operation,
        owner_pid=owner_pid,
        owner_start_identity=owner_start_identity,
        correlation_id=owner_correlation_id,
    )
    recovery_required = (
        manifest.phase is MaintenancePhase.RECOVERY_REQUIRED or not owner_live
    )
    return MaintenanceStatus(
        active=True,
        integrity="ok",
        operation=intent.operation,
        posture=manifest.posture,
        daemon_was_running=manifest.daemon_was_running,
        phase=manifest.phase.value,
        frozen_at=frozen_at,
        recovery_required=recovery_required,
        age_seconds=_age_seconds(intent.created_at),
        detail=(
            "maintenance recovery requires operation-journal evidence"
            if manifest.phase is MaintenancePhase.RECOVERY_REQUIRED
            else "maintenance owner exited while the durable barrier remained armed"
            if not owner_live
            else None
        ),
        action=(
            _owner_action(intent.operation) if recovery_required else None
        ),
    )


__all__ = ["MaintenanceStatus", "maintenance_custody_refusal", "read_maintenance_status"]
