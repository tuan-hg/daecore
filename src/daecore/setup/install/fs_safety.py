"""Install filesystem safety: path probe and virtualization preflight."""
from __future__ import annotations

import sys

from daecore import term
from daecore.paths import home
from daecore.setup.install.types import (
    FsInstallPlan,
    InstallOptions,
)
from daecore.storage.database import fs_probe


def _resolve_fs_install_plan(opts: InstallOptions) -> FsInstallPlan:
    """Resolve filesystem safety without persisting the advisory acknowledgement."""
    from daecore.storage.database.fs_safety import probe_path_safety

    verdict = probe_path_safety(home())
    if verdict.status == 'safe':
        return FsInstallPlan()

    if verdict.status == 'indeterminate':
        return FsInstallPlan(refusal=(
            '  Refusing install: could not verify the Daecore home filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            '--force-virtualized-fs does not override an indeterminate probe. '
            'Move it with `daecore store relocate --to <local path>`.'
        ))

    if not verdict.overridable:
        return FsInstallPlan(refusal=(
            '  Refusing install: Daecore home is on a network/cloud-backed or '
            'otherwise hard-refused filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            'The --force-virtualized-fs override does not apply to '
            'network/cloud-backed locations. Move it with '
            '`daecore store relocate --to <local path>`.'
        ))

    finding = fs_probe.detect_virtualized_path(verdict.final_path)
    if finding is None:
        return FsInstallPlan(refusal=(
            '  Refusing install: filesystem probe returned an overridable '
            f'{verdict.rule} verdict without a matching advisory finding. '
            f'{verdict.detail}'
        ))
    if opts.force_virtualized_fs:
        return FsInstallPlan(finding=finding)
    return FsInstallPlan(refusal=(
        '  Refusing install: Daecore home is under a known virtualized filesystem. '
        f'{finding.detail} Pass --force-virtualized-fs to acknowledge data-integrity '
        f'risk and continue. {finding.action_hint}'
    ))


def _validate_fs_install_plan(plan: FsInstallPlan, opts: InstallOptions) -> str | None:
    """Recheck properties after approval rather than trusting a cached verdict."""
    from daecore.storage.database.fs_safety import invalidate_path

    invalidate_path(home())
    current = _resolve_fs_install_plan(opts)
    if current.refusal:
        return current.refusal.strip()
    if current != plan:
        return 'filesystem properties changed after approval; prepare a new install plan'
    return None


def _apply_fs_install_plan(plan: FsInstallPlan) -> int | None:
    """Apply only the acknowledgement frozen into a safe filesystem plan."""
    if plan.refusal:
        term.step(
            'fail',
            'filesystem safety refused install',
            detail=plan.refusal.strip(),
            stream=sys.stderr,
        )
        return 1
    if plan.finding is None:
        return None
    try:
        ack_path = fs_probe.write_virtualization_ack(plan.finding)
    except OSError as exc:
        term.step('fail', 'filesystem acknowledgement could not be saved', detail=str(exc), stream=sys.stderr)
        return 1
    term.step(
        'warn',
        'virtualized filesystem risk acknowledged',
        detail=f'{plan.finding.kind}; doctor signal: {ack_path}',
        stream=sys.stdout,
    )
    return None
