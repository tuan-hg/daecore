"""Install filesystem safety: path probe and virtualization preflight

Sibling module of :mod:`daecore.setup.install`. The facade re-exports every
name defined here, and bodies resolve patchable collaborators back through
``daecore.setup.install`` at call time, so patches applied to the facade
keep reaching the moved implementations.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import term
from daecore.paths import home
from daecore.setup.fs_probe import detect_virtualized_path

if TYPE_CHECKING:
    from daecore.setup.install import (
        FsInstallPlan,
        InstallOptions,
    )


def probe_path_safety(path: Path):
    """Lazy test seam for the active-store filesystem probe."""
    from daecore.storage.fs_safety import probe_path_safety as _probe

    return _probe(path)


def _resolve_fs_install_plan(opts: InstallOptions) -> FsInstallPlan:
    """Resolve filesystem safety without persisting the advisory acknowledgement."""
    import daecore.setup.install as _install
    verdict = _install.probe_path_safety(home())
    if verdict.status == 'safe':
        return _install.FsInstallPlan()

    if verdict.status == 'indeterminate':
        return _install.FsInstallPlan(refusal=(
            '  Refusing install: could not verify the Daecore home filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            '--force-virtualized-fs does not override an indeterminate probe. '
            'Move it with `daecore store relocate --to <local path>`.'
        ))

    if not verdict.overridable:
        return _install.FsInstallPlan(refusal=(
            '  Refusing install: Daecore home is on a network/cloud-backed or '
            'otherwise hard-refused filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            'The --force-virtualized-fs override does not apply to '
            'network/cloud-backed locations. Move it with '
            '`daecore store relocate --to <local path>`.'
        ))

    finding = detect_virtualized_path(verdict.final_path)
    if finding is None:
        return _install.FsInstallPlan(refusal=(
            '  Refusing install: filesystem probe returned an overridable '
            f'{verdict.rule} verdict without a matching advisory finding. '
            f'{verdict.detail}'
        ))
    if opts.force_virtualized_fs:
        return _install.FsInstallPlan(finding=finding)
    return _install.FsInstallPlan(refusal=(
        '  Refusing install: Daecore home is under a known virtualized filesystem. '
        f'{finding.detail} Pass --force-virtualized-fs to acknowledge data-integrity '
        f'risk and continue. {finding.action_hint}'
    ))


def _apply_fs_install_plan(plan: FsInstallPlan) -> int | None:
    """Apply only the acknowledgement frozen into a safe filesystem plan."""
    import daecore.setup.install as _install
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
    ack_path = _install.write_virtualization_ack(plan.finding)
    term.step(
        'warn',
        'virtualized filesystem risk acknowledged',
        detail=f'{plan.finding.kind}; doctor signal: {ack_path}',
        stream=sys.stdout,
    )
    return None


def _run_fs_virtualization_preflight(opts: InstallOptions) -> int | None:
    """Compatibility wrapper for the resolve-then-apply filesystem gate."""
    import daecore.setup.install as _install
    return _install._apply_fs_install_plan(_install._resolve_fs_install_plan(opts))
