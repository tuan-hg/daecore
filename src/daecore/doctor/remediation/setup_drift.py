"""Setup-template and sentinel-orphan drift remediations."""

from __future__ import annotations

from pathlib import Path

from daecore.doctor.remediation._common import (
    RemediationContext,
    RemediationOutcome,
)
from daecore.doctor.setup_drift import SentinelFixAction, collect_setup_sentinel_issues

# Built-in remediation functions.
# ----------------------------------------------------------------------
# These are intentionally small wrappers over the existing setup verbs.
# Each remediation is idempotent — running it against a healthy state is
# a no-op; running it against a known drift state re-converges the
# install onto the current template.


def _remediate_setup_drift(ctx: RemediationContext) -> RemediationOutcome:
    """Re-run setup's hidden cleanup path to clear drift findings.

    Covers ``setup-split-scope`` and ``setup-sentinel-orphans`` style
    findings whose root cause is a stale template + stale dispatcher
    reference combo from a prior install.  The setup engine refuses to
    overwrite CUSTOMIZED files so the AUTO tier here is safe: a
    customized file surfaces as a sidecar in the per-host plan, not as
    a destructive overwrite.
    """
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would refresh setup and remove stale project-scope Daecore hook refs',
        )
    from daecore.setup import cli as setup_cli

    argv = [
        '--host', 'all',
        '--refresh-templates',
        '--migrate',
        '--yes',
        '--project-root', str(ctx.project_root),
    ]
    rc = setup_cli.main(argv)
    if rc == 0:
        return RemediationOutcome(status='fixed', detail='setup re-render succeeded')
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

    if ctx.dry_run:
        parts: list[str] = []
        if to_backup:
            parts.append(f'would back up {len(to_backup)} orphan hook file(s)')
        if setup_only:
            parts.append(f'would repair {len(setup_only)} partial sentinel file(s)')
        parts.append('would refresh setup and remove stale project-scope Daecore hook refs')
        return RemediationOutcome(status='fixed', detail='dry-run: ' + '; '.join(parts))

    backups: list[tuple[Path, Path]] = []
    try:
        for issue in to_backup:
            backup = _next_orphan_backup_path(issue.path)
            issue.path.replace(backup)
            backups.append((issue.path, backup))

        outcome = _remediate_setup_drift(ctx)
        if outcome.status == 'fixed':
            detail = outcome.detail
            if backups:
                detail += f'; backed up {len(backups)} orphan hook file(s)'
            if setup_only:
                detail += f'; repaired {len(setup_only)} partial sentinel file(s)'
            return RemediationOutcome(status='fixed', detail=detail)

        restored = _restore_backups(backups)
        return RemediationOutcome(
            status='error',
            detail=f'{outcome.detail}; restored {restored} backed-up orphan hook file(s)',
        )
    except OSError as exc:
        restored = _restore_backups(backups)
        return RemediationOutcome(
            status='error',
            detail=f'orphan backup failed: {exc}; restored {restored} file(s)',
        )


def _next_orphan_backup_path(path: Path) -> Path:
    base = path.with_name(path.name + '.daecore-orphan-backup')
    candidate = base
    idx = 1
    while candidate.exists():
        candidate = path.with_name(f'{path.name}.daecore-orphan-backup.{idx}')
        idx += 1
    return candidate


def _restore_backups(backups: list[tuple[Path, Path]]) -> int:
    restored = 0
    for target, backup in reversed(backups):
        if target.exists() or not backup.exists():
            continue
        try:
            backup.replace(target)
            restored += 1
        except OSError:
            continue
    return restored
