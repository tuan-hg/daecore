"""Apply frozen install subplans through their existing product owners."""
from __future__ import annotations

import argparse
import sys
from typing import Any

import daecore.setup.bootstrap.planning as planning
from daecore import term
from daecore.setup.bootstrap.types import (
    InstallCommands,
    InstallOptions,
    RefreshInstallPlan,
    RuntimeConfigPlan,
)


def apply_models(plan: RuntimeConfigPlan, commands: InstallCommands) -> int:
    """Prepare the exact approved model ids without reloading configuration."""
    stale = planning._validate_runtime_config_plan(plan)
    if stale:
        term.step('fail', 'Runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    return _safe_call(
        lambda args: commands.prepare_models(
            args,
            config_override=plan.config,
            connected=True,
        ),
        argparse.Namespace(config=None),
    )



def record_location() -> int:
    """Record the folder a setup run with ``DAECORE_HOME`` chose, so nothing needs to stay set.

    Every later program then finds the installation through that record. A setup without the
    variable changes nothing here: the recorded location already applies.
    """
    from daecore.home_pointer import record_override

    try:
        record_override()
    except (OSError, RuntimeError, ValueError) as exc:
        term.step('fail', "Daecore's location was not recorded", detail=term.reason(exc), stream=sys.stderr)
        return 1
    return 0



def apply_authority(plan: RuntimeConfigPlan) -> int:
    """Provision the approved base authority only when planning found none."""
    if plan.source_exists:
        return 0
    if plan.authority_payload is None:
        term.step(
            'fail',
            'Configuration authority provisioning failed',
            detail='approved authority bytes are unavailable',
            stream=sys.stderr,
        )
        return 1
    from daecore.workspace.config_transaction import provision_authority

    try:
        provision_authority(plan.authority_payload)
    except (OSError, ValueError, TimeoutError) as exc:
        term.step(
            'fail',
            'Configuration authority provisioning failed',
            detail=str(exc),
            stream=sys.stderr,
        )
        return 1
    return 0



def apply_hosts(
    plan: Any | None,
    *,
    allow_completed_uninstall: bool = False,
) -> int:
    """Apply the exact setup object covered by install's top-level approval."""
    if plan is None:
        term.step(
            'skip',
            'Host setup',
            detail='no supported agent hosts resolved during preflight; nothing to wire',
            stream=sys.stdout,
        )
        return 0
    from daecore.setup.cli import apply_setup_plan

    if not plan.has_actions:
        term.step(
            'skip',
            'Host setup',
            detail='already current; nothing to do',
            stream=sys.stdout,
        )
        # NOOP host artifacts remain required postconditions. The shared
        # apply boundary revalidates their frozen preimages without writing.
        return apply_setup_plan(
            plan,
            connected=True,
            allow_completed_uninstall=allow_completed_uninstall,
        )
    return apply_setup_plan(
        plan,
        connected=True,
        allow_completed_uninstall=allow_completed_uninstall,
    )



def apply_refresh(
    plan: RefreshInstallPlan | None,
    opts: InstallOptions,
) -> int:
    """Refresh approved inputs; the enclosing install owns their lifetime."""
    if plan is None:
        term.step('skip', 'Workspace refresh', detail='not planned', stream=sys.stdout)
        return 0
    config_stale = planning._validate_runtime_config_plan(plan.runtime_config)
    if config_stale:
        term.step(
            'fail', 'Runtime config is stale', detail=config_stale, stream=sys.stderr,
        )
        return 1
    from daecore.workspace.registry import load_registry
    registry = load_registry()
    if plan.registry is not None and registry != plan.registry:
        term.step(
            'fail',
            'Workspace registry changed after install approval',
            detail='rerun install to resolve a new refresh plan',
            stream=sys.stderr,
        )
        return 1
    if plan.action == 'unavailable':
        term.step('fail', 'Workspace repair unavailable', detail=plan.detail, stream=sys.stderr)
        return 1
    if plan.action == 'no-work':
        term.step('skip', 'Workspace repair', detail=plan.detail, stream=sys.stdout)
        return 0
    if plan.frozen_inputs is not None:
        from daecore.retrieval.build.discovery import validated_source_snapshots

        try:
            # The approved snapshot is indexed. Host files written into a
            # workspace after planning are later changes for the next sync.
            plan.frozen_inputs.validate()
            for _workspace_id, workspace_config in plan.workspace_configs:
                if workspace_config is not None:
                    validated_source_snapshots(workspace_config)
        except Exception as exc:  # noqa: BLE001 - uncertain approval inputs fail closed
            term.step(
                'fail',
                'Refresh inputs could not be verified against install approval',
                detail=f'{term.reason(exc)}; rerun install',
                stream=sys.stderr,
            )
            return 1
    if plan.action == 'skip-current':
        current_now, detail, _indexable = planning._refresh_install_plan_currentness(plan)
        if not current_now:
            term.step(
                'fail',
                'Workspace index changed after install approval',
                detail=f'{detail}; rerun install to approve the refresh',
                stream=sys.stderr,
            )
            return 1
        term.step(
            'skip',
            'Workspace index already current',
            detail=detail,
            stream=sys.stdout,
        )
        return 0

    # An approved repair is installation-wide and reuses valid build artifacts.
    # Unavailable inputs are refused above, preserving the last usable index.
    refresh_args = argparse.Namespace(full=False, dry_run=False, verbose=False,
                                      workspace_root=None, delta=False, sources=None,
                                      rebuild_global=True)
    with term.suspend_live_output(stream=sys.stderr):
        return _safe_call(
            lambda args: opts.commands.refresh(
                args, config_override=plan.runtime_config.config, connected=True,
                workspace_config_overrides=dict(plan.workspace_configs), registry_override=plan.registry,
            ), refresh_args,
        )



def _safe_call(fn, ns) -> int:
    """Coerce non-int return values to 0/1 so the orchestrator stays uniform.

    Strict policy:
    - a command argument error -> 1 + warn on stderr
    - None  -> 0  (idiomatic "no explicit return == success")
    - int   -> int as-is
    - other -> 1 + warn on stderr (treat unexpected return as failure)
    """
    try:
        rc = fn(ns)
    except AttributeError as exc:
        term.step(
            'warn',
            f"Step {getattr(fn, '__name__', fn)!r} raised AttributeError",
            detail=f'argparse namespace shape: {exc}; treating as failure',
            stream=sys.stderr,
        )
        return 1
    if rc is None:
        return 0
    if isinstance(rc, int) and not isinstance(rc, bool):
        return rc
    term.step(
        'warn',
        f"Step {getattr(fn, '__name__', fn)!r} returned unexpected type",
        detail='treating it as a failure',
        stream=sys.stderr,
    )
    return 1
