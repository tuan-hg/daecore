"""Setup-template and sentinel-orphan recovery actions."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from daecore.assurance.repair.actions.contracts import (
    RemediationContext,
    RemediationOutcome,
)


@dataclass(frozen=True)
class _OrphanBackupPlan:
    target: Path
    backup: Path
    payload: bytes
    target_hash: str


def _resolve_setup_plan(
    ctx: RemediationContext,
    *,
    hosts: tuple[str, ...] = (),
    owned_only: bool = True,
):
    """Resolve doctor's setup repair through setup's public plan boundary."""
    from daecore.setup.cli import CliOptions, resolve_setup_plan

    options = CliOptions(
        hosts=hosts,
        plan_file=None,
        yes=True,
        force=False,
        refresh_templates=False,
        check=False,
        emit_plan=False,
        scope=None,
        project_root=ctx.project_root.resolve(),
        interactive=False,
        prompt_on_tty=False,
        migrate=True,
        # Doctor dry-run stops after validating the resolved plan, so it is
        # safe to inspect source-backed wiring. Real repairs retain setup's
        # normal isolation gate.
        allow_editable_runtime=ctx.dry_run,
        owned_only=owned_only,
    )
    return resolve_setup_plan(options, connected=True)

# Built-in remediation functions.
# ----------------------------------------------------------------------
# These are intentionally small wrappers over the existing setup verbs.
# Each remediation is idempotent — running it against a healthy state is
# a no-op; running it against a known drift state re-converges the
# install onto the current template.


def _remediate_setup_drift(ctx: RemediationContext) -> RemediationOutcome:
    """Re-run setup's hidden cleanup path to clear drift findings.

    Covers the host-templates arms whose root cause is a stale template +
    stale dispatcher reference combo from a prior install. This deliberately
    uses normal setup semantics, not ``--refresh-templates`` or ``--force``:
    the repair may create, merge, or refresh sentinel-owned non-customized
    content, but CUSTOMIZED regions remain untouched for an
    operator-directed repair.
    """
    try:
        plan = _resolve_setup_plan(ctx)
    except Exception as exc:  # noqa: BLE001 - remediation planning fails closed
        return RemediationOutcome(
            status='error',
            detail=f'setup repair planning failed: {type(exc).__name__}: {exc}',
        )
    if isinstance(plan, int):
        return RemediationOutcome(
            status='error',
            detail=f'setup repair planning exited with code {plan}',
        )
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail=(
                'dry-run: would refresh setup and remove stale project-scope '
                'Daecore hook refs'
            ),
        )

    from daecore.setup.cli import apply_setup_plan

    rc = apply_setup_plan(plan)
    if rc == 0:
        return RemediationOutcome(
            status='fixed',
            detail='setup re-render succeeded',
        )
    return RemediationOutcome(
        status='error',
        detail=f'setup re-render exited with code {rc}',
    )


def _remediate_setup_sentinel_orphans(ctx: RemediationContext) -> RemediationOutcome:
    """Back up orphaned hook targets, then re-run setup.

    This is intentionally narrower than ``_remediate_setup_drift``.
    A hook target with no parseable Daecore ownership line blocks the
    setup engine, so rerendering alone cannot fix it. Conversely, a
    target carrying a different/unknown key or content-hash drift may
    be user-modified; those are surfaced for operator action instead
    of being overwritten.
    """
    from daecore.setup.sentinel_drift import (
        SentinelFixAction,
        collect_setup_sentinel_issues,
    )

    issues = collect_setup_sentinel_issues(ctx.project_root)
    if not issues:
        return RemediationOutcome(status='noop', detail='no setup sentinel issues found')

    blockers = [issue for issue in issues if issue.action is SentinelFixAction.BLOCK]
    if blockers:
        return RemediationOutcome(
            status='prompt-required',
            detail='; '.join(issue.detail for issue in blockers[:3]),
        )

    to_backup = [issue for issue in issues if issue.action is SentinelFixAction.BACKUP_THEN_SETUP]
    setup_only = [issue for issue in issues if issue.action is SentinelFixAction.SETUP_ONLY]

    backups: list[_OrphanBackupPlan] = []
    try:
        for issue in to_backup:
            payload = issue.path.read_bytes()
            target_hash = hashlib.sha256(payload).hexdigest()
            backups.append(_OrphanBackupPlan(
                target=issue.path,
                backup=_orphan_backup_path(issue.path, target_hash),
                payload=payload,
                target_hash=target_hash,
            ))
    except OSError as exc:
        return RemediationOutcome(
            status='error',
            detail=f'orphan backup planning failed: {exc}',
        )

    try:
        # The repair probe already classified these exact canonical Claude hook
        # paths as safe legacy orphans. Freeze the owning host explicitly;
        # after backup there is intentionally no sentinel left for the generic
        # ownership-derived selector to rediscover.
        setup_plan = _resolve_setup_plan(
            ctx,
            hosts=('claude',),
            owned_only=False,
        )
    except Exception as exc:  # noqa: BLE001 - remediation planning fails closed
        return RemediationOutcome(
            status='error',
            detail=f'setup repair planning failed: {type(exc).__name__}: {exc}',
        )
    if isinstance(setup_plan, int):
        return RemediationOutcome(
            status='error',
            detail=f'setup repair planning exited with code {setup_plan}',
        )

    # Setup correctly refuses sentinel-less files. The probe independently
    # classified these exact paths as safe to back up, so freeze the same
    # absent-file CREATE payload while retaining the current target CAS.
    from daecore import _version

    backup_paths = {backup.target for backup in backups}
    planned_targets = {
        item.target_path
        for host_plan in setup_plan.host_plans
        for item in host_plan.items
    }
    retired_backups = [
        backup for backup in backups if backup.target not in planned_targets
    ]
    for host_plan in setup_plan.host_plans:
        for item in host_plan.items:
            if item.target_path not in backup_paths:
                continue
            create_plan = item.engine.plan(
                None,
                item.template_text,
                _version.__version__,
                template_hash=item.template_hash,
            )
            create_plan.target_path = item.target_path
            item.merge_plan = create_plan

    from daecore.setup.cli import apply_setup_plan, validate_setup_plan

    stale = validate_setup_plan(setup_plan)
    if stale:
        return RemediationOutcome(status='error', detail=f'setup repair plan is stale: {stale}')
    for backup in backups:
        try:
            current = backup.target.read_bytes()
        except OSError as exc:
            return RemediationOutcome(status='error', detail=f'orphan target changed: {exc}')
        if hashlib.sha256(current).hexdigest() != backup.target_hash:
            return RemediationOutcome(
                status='error', detail=f'orphan target changed: {backup.target}',
            )
        if backup.backup.exists():
            try:
                existing_backup = backup.backup.read_bytes()
            except OSError as exc:
                return RemediationOutcome(
                    status='error', detail=f'orphan backup is unreadable: {exc}',
                )
            if existing_backup != backup.payload:
                return RemediationOutcome(
                    status='error', detail=f'orphan backup content conflicts: {backup.backup}',
                )

    if not ctx.dry_run:
        from daecore._atomic_file import atomic_write_bytes

        for backup in backups:
            if backup.backup.exists():
                continue
            if not atomic_write_bytes(backup.backup, backup.payload):
                return RemediationOutcome(
                    status='error', detail=f'could not publish orphan backup: {backup.backup}',
                )

    rc = 0 if ctx.dry_run else apply_setup_plan(setup_plan)
    if rc != 0:
        return RemediationOutcome(
            status='error', detail=f'setup re-render exited with code {rc}',
        )
    if not ctx.dry_run:
        for backup in retired_backups:
            try:
                current = backup.target.read_bytes()
            except OSError as exc:
                return RemediationOutcome(
                    status='error',
                    detail=f'retired orphan target changed: {exc}',
                )
            if hashlib.sha256(current).hexdigest() != backup.target_hash:
                return RemediationOutcome(
                    status='error',
                    detail=f'retired orphan target changed: {backup.target}',
                )
            try:
                backup.target.unlink()
            except OSError as exc:
                return RemediationOutcome(
                    status='error',
                    detail=f'could not retire orphan hook: {exc}',
                )
    parts: list[str] = []
    if backups:
        parts.append(
            f'{"would back up" if ctx.dry_run else "backed up"} '
            f'{len(backups)} orphan hook file(s)'
        )
    if setup_only:
        parts.append(
            f'{"would repair" if ctx.dry_run else "repaired"} '
            f'{len(setup_only)} partial sentinel file(s)'
        )
    parts.append(
        'would refresh setup and remove stale project-scope Daecore hook refs'
        if ctx.dry_run else 'setup re-render succeeded'
    )
    return RemediationOutcome(
        status='fixed',
        detail=('dry-run: ' if ctx.dry_run else '') + '; '.join(parts),
    )


def _orphan_backup_path(path: Path, target_hash: str) -> Path:
    """Return the stable backup identity for one exact orphan payload."""
    return path.with_name(
        f'{path.name}.daecore-orphan-backup.{target_hash[:12]}',
    )
