"""Install filesystem safety: path probe and virtualization preflight."""
from __future__ import annotations

import sys

from daecore import term
from daecore.paths import home
from daecore.setup.bootstrap.types import (
    FsInstallPlan,
    FsRefusal,
    InstallOptions,
)
from daecore.storage import database


def _resolve_fs_install_plan(opts: InstallOptions) -> FsInstallPlan:
    """Resolve filesystem safety without persisting the advisory acknowledgement."""
    from daecore.storage.database import probe_path_safety

    verdict = probe_path_safety(home())
    if verdict.status == 'safe':
        return FsInstallPlan()
    finding = None if verdict.status == 'indeterminate' or not verdict.overridable else (
        database.detect_virtualized_path(verdict.final_path))
    if finding is not None:
        if opts.force_virtualized_fs:
            return FsInstallPlan(finding=finding)
        return FsInstallPlan(refusal=FsRefusal("Daecore's folder is in a synced cloud folder", finding.detail,
                                               fix=finding.action_hint.rstrip('.')))
    # --force-virtualized-fs accepts only a known synced folder, never a network drive or a drive setup could not
    # check, so the one fix is to move the folder.
    reason = f'{verdict.final_path}: {verdict.detail}'
    return FsInstallPlan(refusal=FsRefusal(
        "Daecore's folder is on a network or cloud drive" if verdict.status == 'unsafe' and not verdict.overridable
        else "Daecore could not check the drive its folder is on",
        f'{reason}; --force-virtualized-fs does not apply here' if opts.force_virtualized_fs else reason,
        fix='daecore relocate <folder on a fixed local drive>',
    ))


def _validate_fs_install_plan(plan: FsInstallPlan, opts: InstallOptions) -> FsRefusal | None:
    """Recheck properties after approval rather than trusting a cached verdict."""
    from daecore.storage.database import invalidate_path

    invalidate_path(home())
    current = _resolve_fs_install_plan(opts)
    if current.refusal:
        return current.refusal
    if current != plan:
        return FsRefusal("Daecore's folder changed after the review", 'its drive is not the one setup checked',
                         fix='run `daecore setup` again')
    return None


def refuse(refusal: FsRefusal) -> None:
    """Name why Daecore's folder cannot hold its store, once."""
    term.step('fail', refusal.problem, detail=refusal.reason, fix=refusal.fix, stream=sys.stderr)


def _apply_fs_install_plan(plan: FsInstallPlan) -> int | None:
    """Apply only the acknowledgement frozen into a safe filesystem plan."""
    if plan.refusal:
        refuse(plan.refusal)
        return 1
    if plan.finding is None:
        return None
    try:
        ack_path = database.write_virtualization_ack(plan.finding)
    except OSError as exc:
        term.step('fail', 'Filesystem acknowledgement could not be saved', detail=str(exc), stream=sys.stderr)
        return 1
    term.step(
        'warn',
        'Virtualized filesystem risk acknowledged',
        detail=f'{plan.finding.kind}; doctor signal: {ack_path}',
        stream=sys.stdout,
    )
    return None
