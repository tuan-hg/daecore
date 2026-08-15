"""Install plan application: step runners and per-step apply functions.

Sibling module of :mod:`daecore.setup.install`. The facade re-exports every
name defined here, and bodies resolve patchable collaborators back through
``daecore.setup.install`` at call time, so patches applied to the facade
keep reaching the moved implementations.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import term
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.paths import home

if TYPE_CHECKING:
    from daecore.setup.install import (
        AcceleratorApplyOutcome,
        AcceleratorInstallPlan,
        DriftAuditPlan,
        InstallOptions,
        PlanApplyOutcome,
        RefreshInstallPlan,
        RuntimeConfigPlan,
        WorkspaceIntakePlan,
    )


def _apply_drift_audit_plan(
    project_root: Path,
    plan: DriftAuditPlan,
) -> PlanApplyOutcome:
    """Apply the frozen best-effort repair and return its honest outcome."""
    import daecore.setup.install as _install
    audit_entry: dict = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_root': str(project_root),
        'scrubbed_settings_blocks': [],
        'scrubbed_dispatcher_lines': [],
        'errors': [],
    }
    if plan.error:
        audit_entry['errors'].append(plan.error)
        term.step(
            'warn',
            'drift-audit aborted',
            detail=plan.error,
            stream=sys.stderr,
        )
    else:
        try:
            if plan.orphan_names:
                blocks, lines = _install._autofix_orphans(
                    project_root,
                    list(plan.orphan_names),
                )
            else:
                blocks, lines = [], []
            audit_entry['scrubbed_settings_blocks'] = blocks
            audit_entry['scrubbed_dispatcher_lines'] = lines
            if blocks or lines:
                term.step(
                    'ok',
                    'drift-audit auto-fixed',
                    detail=(
                        f'{len(blocks)} settings.json block(s) + '
                        f'{sum(c for _, c in lines)} dispatcher line(s)'
                    ),
                    stream=sys.stdout,
                )
        except Exception as exc:  # noqa: BLE001 — drift-audit is best-effort
            audit_entry['errors'].append(f'{type(exc).__name__}: {exc}')
            term.step(
                'warn',
                'drift-audit aborted',
                detail=str(exc),
                stream=sys.stderr,
            )

    if (audit_entry['scrubbed_settings_blocks']
            or audit_entry['scrubbed_dispatcher_lines']
            or audit_entry['errors']):
        _append_audit_log(audit_entry)
    if audit_entry['errors']:
        return _install.PlanApplyOutcome(
            False,
            'best-effort audit did not complete: '
            + '; '.join(audit_entry['errors']),
        )
    blocks = audit_entry['scrubbed_settings_blocks']
    lines = audit_entry['scrubbed_dispatcher_lines']
    if blocks or lines:
        return _install.PlanApplyOutcome(
            True,
            f'auto-fixed {len(blocks)} settings block(s) and '
            f'{sum(count for _, count in lines)} dispatcher line(s)',
        )
    return _install.PlanApplyOutcome(True, 'no orphan host wiring found')


def _drift_audit(project_root: Path) -> PlanApplyOutcome:
    """Compatibility wrapper for the resolve-then-apply automatic repair."""
    import daecore.setup.install as _install
    return _install._apply_drift_audit_plan(
        project_root,
        _install._resolve_drift_audit_plan(project_root),
    )


def _autofix_orphans(
    project_root: Path, orphan_names: list[str],
) -> tuple[list[str], list[tuple[str, int]]]:
    """Delegate scrubbing to the migrate auto-repair helpers.

    Builds synthetic `Path` objects for every known hook subdirectory; the
    paths don't need to exist (they were just deleted, which is the whole
    point of this audit), but exact-path matching still needs the correct
    project-anchored candidates.
    """
    from daecore.setup.auto_repair import (
        scrub_dispatcher_orphan_entries,
        scrub_settings_json_orphan_blocks,
    )
    synth_paths = [
        project_root / '.claude' / 'hooks' / subdir / name
        for name in orphan_names
        for subdir in ('session', 'prompt', 'stop', 'pre')
    ]
    block_count = scrub_settings_json_orphan_blocks(project_root, synth_paths)
    line_count = scrub_dispatcher_orphan_entries(project_root, synth_paths)
    blocks = orphan_names if block_count else []
    lines = [('<aggregate>', line_count)] if line_count else []
    return blocks, lines


def _append_audit_log(entry: dict) -> None:
    """Append `entry` to `~/.daecore/install_audit.jsonl`. Best-effort —
    silent on write failures so audit never blocks install."""
    log_dir = home()
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / 'install_audit.jsonl'
        _rotate_append(log_path, json.dumps(entry) + '\n')
    except OSError:
        pass


def _apply_accelerator_install_plan(
    plan: AcceleratorInstallPlan,
    opts: InstallOptions,
) -> AcceleratorApplyOutcome:
    """Apply the approved provider change without discarding the install DAG.

    ONNX-loaded steps run later in explicit cold subprocesses. The parent keeps
    every already-resolved setup, intake, and import object alive, so a runtime
    provider swap cannot turn into a second install-plan resolution.
    """
    import daecore.setup.install as _install
    if plan.refusal is not None:
        return _install.AcceleratorApplyOutcome(False, detail=plan.refusal)
    if plan.runtime_plan is None:
        return _install.AcceleratorApplyOutcome(True)

    from daecore.assurance.repair.actions.contracts import RemediationContext
    from daecore.assurance.repair.actions.runtime import _apply_gpu_runtime_plan

    if plan.notice:
        term.step(
            'info',
            'Accelerator',
            detail=plan.notice,
            stream=sys.stdout,
        )
    outcome = _apply_gpu_runtime_plan(
        RemediationContext(project_root=opts.project_root, yes=True),
        plan.runtime_plan,
    )
    if outcome.status == 'noop':
        term.step('ok', 'Accelerator', detail=outcome.detail, stream=sys.stdout)
        return _install.AcceleratorApplyOutcome(True, detail=outcome.detail)
    if outcome.status != 'fixed':
        term.step(
            'fail',
            'Accelerator remediation did not complete',
            detail=f'{outcome.status} -- {outcome.detail}',
            stream=sys.stderr,
        )
        return _install.AcceleratorApplyOutcome(False, detail=outcome.detail)
    term.step('ok', 'Accelerator', detail=outcome.detail, stream=sys.stdout)
    term.step(
        'info',
        'Accelerator runtime changed',
        detail='warm and refresh will run in a fresh interpreter',
        stream=sys.stdout,
    )
    return _install.AcceleratorApplyOutcome(
        True,
        fresh_runtime_required=True,
        detail=outcome.detail,
    )


def _run_step_in_fresh_runtime(
    name: str,
    opts: InstallOptions,
    *,
    expected_workspace_id: str | None = None,
    runtime_config: RuntimeConfigPlan | None = None,
    refresh_inputs=None,
) -> int:
    """Run an ONNX-loading approved node in a cold interpreter."""
    import daecore.setup.install as _install
    argv = [sys.executable, '-m', 'daecore']
    if name == 'warm':
        argv.extend(['runtime', 'warm'])
    elif name == 'refresh':
        argv.append('refresh')
    else:
        raise ValueError(f'unsupported fresh-runtime install step: {name}')
    env = os.environ.copy()
    if expected_workspace_id is not None:
        env[_install._REFRESH_WORKSPACE_ID_ENV] = expected_workspace_id
    if runtime_config is not None and runtime_config.fingerprint:
        env[_install._INSTALL_CONFIG_FINGERPRINT_ENV] = runtime_config.fingerprint
    if refresh_inputs is not None:
        env['DAECORE_INSTALL_REFRESH_SNAPSHOT'] = str(
            refresh_inputs.manifest_path
        )
        env['DAECORE_INSTALL_REFRESH_SNAPSHOT_SHA256'] = (
            refresh_inputs.manifest_sha256
        )
    try:
        with term.suspend_live_output(stream=sys.stdout):
            completed = subprocess.run(
                argv,
                cwd=opts.project_root,
                env=env,
                check=False,
            )
    except (OSError, subprocess.SubprocessError) as exc:
        term.step(
            'fail',
            f'fresh-runtime {name} failed to start',
            detail=str(exc),
            stream=sys.stderr,
        )
        return 1
    return int(completed.returncode)


def _apply_warm_install_plan(plan: RuntimeConfigPlan) -> int:
    """Warm the exact approved model ids without reloading configuration."""
    import daecore.setup.install as _install
    stale = _install._validate_runtime_config_plan(plan)
    if stale:
        term.step('fail', 'runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    from daecore.cli.retrieval_commands.warm import cmd_warm

    return _safe_call(
        lambda args: cmd_warm(
            args,
            config_override=plan.config,
            connected=True,
        ),
        argparse.Namespace(config=None),
        required_attrs=_install._CMD_WARM_REQUIRED_ATTRS,
    )


def _apply_authority_install_plan(plan: RuntimeConfigPlan) -> int:
    """Provision the approved base authority only when planning found none."""
    if plan.source_exists:
        return 0
    if plan.authority_payload is None:
        term.step(
            'fail',
            'configuration authority provisioning failed',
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
            'configuration authority provisioning failed',
            detail=str(exc),
            stream=sys.stderr,
        )
        return 1
    return 0


def _apply_resolved_setup_plan(
    plan: Any | None,
    *,
    allow_completed_uninstall: bool = False,
) -> int:
    """Apply the exact setup object covered by install's top-level approval."""
    if plan is None:
        term.step(
            'skip',
            'host setup',
            detail='no supported agent hosts resolved during preflight; nothing to wire',
            stream=sys.stdout,
        )
        return 0
    from daecore.setup.cli import apply_setup_plan

    if not plan.has_actions:
        term.step(
            'skip',
            'host setup',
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


def _apply_workspace_intake_plan(
    plan: WorkspaceIntakePlan,
) -> int:
    """Apply the exact workspace registration frozen into the install plan."""
    if plan.status == 'register' and plan.entry is not None:
        # Registration and stanza authorship are one recoverable intake:
        # the workspace's declared sources (legacy repo toml, if any) import
        # into the configuration authority alongside the registry entry.
        from daecore.cli.absorb_commands import perform_workspace_intake

        try:
            perform_workspace_intake(
                plan.entry,
                declared_config=plan.declared_config,
                expected_registry=plan.registry,
                ignore_patterns=plan.ignore_patterns,
                expected_authority_existed=(
                    plan.intake_authority_existed
                    if plan.intake_authority_existed is not None
                    else plan.authority_existed
                ),
                expected_authority_sha256=(
                    plan.intake_authority_hash
                    if plan.intake_authority_existed is not None
                    else plan.authority_hash
                ),
            )
        except Exception as exc:  # noqa: BLE001 - the journal converges any partial intake
            term.step(
                'fail',
                'workspace intake could not be persisted',
                detail=str(exc),
                stream=sys.stderr,
            )
            return 1
        term.step(
            'ok',
            'registered workspace',
            detail=f'{plan.entry.workspace_id} ({plan.entry.display_name})',
            stream=sys.stdout,
        )
        return 0
    if plan.status == 'already-registered':
        term.step(
            'skip',
            'workspace already registered',
            detail=f'{plan.detail}; skipping intake',
            stream=sys.stdout,
        )
        return 0
    if plan.status == 'not-indexable':
        term.step(
            'skip',
            plan.detail,
            detail='skipping workspace intake',
            stream=sys.stdout,
        )
        return 0
    if plan.status == 'error':
        term.step(
            'fail',
            'workspace intake preflight failed',
            detail=plan.detail,
            stream=sys.stderr,
        )
        return 1
    return 1


def _runtime_config_after_intake(runtime_config: RuntimeConfigPlan):
    """Project the approved config onto the registry produced by intake.

    Workspace registration is an approved predecessor action. Its only
    downstream config effect is the derived global registry signature; model,
    source, path, and environment choices remain the exact frozen values.
    """
    config = runtime_config.config
    if config is None or not getattr(config, 'is_global', False):
        return config
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    return _runtime_config_for_registry(runtime_config, registry)


def _runtime_config_for_registry(runtime_config: RuntimeConfigPlan, registry):
    """Project only the derived registry signature onto a frozen config."""
    config = runtime_config.config
    if config is None or not getattr(config, 'is_global', False):
        return config
    from daecore.config.loader import _compute_registry_signature
    from daecore.storage import DEFAULT_RERANKER_MODEL

    signature = _compute_registry_signature(
        registry,
        config.embedder_model,
        getattr(config, 'reranker_model', DEFAULT_RERANKER_MODEL),
        authority_geometry_hash=getattr(
            config, 'authority_geometry_hash', None,
        ),
    )
    if signature == config.registry_signature:
        return config
    return replace(config, registry_signature=signature)


def _apply_refresh_install_plan(
    plan: RefreshInstallPlan | None,
    opts: InstallOptions,
    *,
    fresh_runtime: bool,
) -> int:
    """Apply the approved single-workspace refresh ceiling."""
    try:
        return _apply_refresh_install_plan_inner(
            plan,
            opts,
            fresh_runtime=fresh_runtime,
        )
    finally:
        _cleanup_install_refresh_inputs(plan)


def _cleanup_install_refresh_inputs(plan) -> None:
    """Release an install plan's private source copies; safe after any branch."""
    import daecore.setup.install as _install
    refresh = getattr(plan, 'refresh', None)
    if refresh is None and isinstance(plan, _install.RefreshInstallPlan):
        refresh = plan
    frozen_inputs = getattr(refresh, 'frozen_inputs', None)
    if frozen_inputs is not None:
        frozen_inputs.cleanup()


def _apply_refresh_install_plan_inner(
    plan: RefreshInstallPlan | None,
    opts: InstallOptions,
    *,
    fresh_runtime: bool,
) -> int:
    """Apply one plan while the wrapper owns snapshot cleanup."""
    import daecore.setup.install as _install
    if plan is None:
        term.step('skip', 'workspace refresh', detail='not planned', stream=sys.stdout)
        return 0
    config_stale = _install._validate_runtime_config_plan(plan.runtime_config)
    if config_stale:
        term.step(
            'fail', 'runtime config is stale', detail=config_stale, stream=sys.stderr,
        )
        return 1
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import load_registry

    current = identify_workspace(plan.root)
    if current.workspace_id != plan.workspace_id:
        term.step(
            'fail',
            'workspace identity changed after install approval',
            detail=f'approved={plan.workspace_id}; current={current.workspace_id}',
            stream=sys.stderr,
        )
        return 1
    registry = load_registry()
    if registry is None or registry.get(plan.workspace_id) is None:
        if plan.action == 'skip-current':
            term.step(
                'fail',
                'workspace registration changed after install approval',
                detail='the approved current-index no-op is stale; rerun install',
                stream=sys.stderr,
            )
            return 1
        term.step(
            'skip',
            'approved workspace is not registered',
            detail='absorb declined or found no indexable content; skipping refresh',
            stream=sys.stdout,
        )
        return 0
    if plan.registry is not None and registry != plan.registry:
        term.step(
            'fail',
            'workspace registry changed after install approval',
            detail='rerun install to resolve a new refresh plan',
            stream=sys.stderr,
        )
        return 1
    if plan.frozen_inputs is not None:
        try:
            plan.frozen_inputs.validate()
            from daecore.retrieval.indexer import _validated_build_source_plan

            for _workspace_id, workspace_config in plan.workspace_configs:
                _validated_build_source_plan(workspace_config)
        except Exception as exc:  # noqa: BLE001 - uncertain approval inputs fail closed
            term.step(
                'fail',
                'refresh inputs changed after install approval',
                detail=f'{type(exc).__name__}: {exc}; rerun install',
                stream=sys.stderr,
            )
            return 1
    if plan.action == 'skip-current':
        current_now, detail = _install._refresh_install_plan_currentness(plan)
        if not current_now:
            term.step(
                'fail',
                'workspace index changed after install approval',
                detail=f'{detail}; rerun install to approve the refresh',
                stream=sys.stderr,
            )
            return 1
        term.step(
            'skip',
            'workspace index already current',
            detail=detail,
            stream=sys.stdout,
        )
        return 0

    config = (
        _runtime_config_for_registry(plan.runtime_config, plan.registry)
        if plan.registry is not None
        else _runtime_config_after_intake(plan.runtime_config)
    )
    if fresh_runtime:
        return _install._run_step_in_fresh_runtime(
            'refresh',
            opts,
            expected_workspace_id=plan.workspace_id,
            runtime_config=replace(plan.runtime_config, config=config),
            refresh_inputs=plan.frozen_inputs,
        )
    # Refresh/indexer internals still emit a small amount of direct stderr.
    # Suspend the stdout lifecycle rail across the inherited command so those
    # legacy diagnostics cannot write through its active row.
    refresh_kwargs = {
        'expected_workspace_id': plan.workspace_id,
        'config_override': config,
        'connected': True,
    }
    if plan.workspace_configs:
        refresh_kwargs.update(
            workspace_config_overrides=dict(plan.workspace_configs),
            registry_override=plan.registry,
        )
    with term.suspend_live_output(stream=sys.stderr):
        return _install._run_refresh(opts, **refresh_kwargs)


def _run_refresh(
    opts: InstallOptions,
    *,
    expected_workspace_id: str | None = None,
    config_override=None,
    connected: bool = False,
    workspace_config_overrides=None,
    registry_override=None,
) -> int:
    """Index only the install plan's approved workspace."""
    import daecore.setup.install as _install
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import load_registry

    identity = identify_workspace(opts.project_root)
    if expected_workspace_id is not None and identity.workspace_id != expected_workspace_id:
        term.step(
            'fail',
            'workspace identity changed after install approval',
            detail=f'approved={expected_workspace_id}; current={identity.workspace_id}',
            stream=sys.stderr,
        )
        return 1
    registry = load_registry()
    if registry is None or registry.get(identity.workspace_id) is None:
        term.step(
            'skip',
            'approved workspace is not registered',
            detail=(
                'absorb declined or skipped; skipping refresh; run '
                '`daecore absorb` to index this workspace'
            ),
            stream=sys.stdout,
        )
        return 0
    from daecore.cli.retrieval_commands.refresh import cmd_refresh
    # Refresh resolves the workspace through the configuration authority;
    # workspace_root only selects WHICH registered workspace is rebuilt.
    refresh_args = argparse.Namespace(
        full=False,
        dry_run=False,
        verbose=False,
        workspace_root=opts.project_root,
        delta=False,
        sources=None,
        rebuild_global=False,
    )
    refresh_kwargs = {
        'config_override': config_override,
        'connected': connected,
    }
    if workspace_config_overrides is not None:
        refresh_kwargs['workspace_config_overrides'] = workspace_config_overrides
    if registry_override is not None:
        refresh_kwargs['registry_override'] = registry_override
    return _safe_call(
        lambda args: cmd_refresh(args, **refresh_kwargs),
        refresh_args,
        required_attrs=_install._CMD_REFRESH_REQUIRED_ATTRS,
    )


def _apply_doctor_install_plan(
    opts: InstallOptions,
    runtime_config: RuntimeConfigPlan,
) -> int:
    """Run final doctor on the approved config's post-intake projection."""
    import daecore.setup.install as _install
    stale = _install._validate_runtime_config_plan(runtime_config)
    if stale:
        term.step('fail', 'runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    from daecore.cli.daemon_commands.doctor import cmd_doctor

    doctor_args = argparse.Namespace(
        json=False,
        config=None,
        project_root=opts.project_root,
    )
    config = _runtime_config_after_intake(runtime_config)
    return _safe_call(
        lambda args: cmd_doctor(
            args,
            config_override=config,
            connected=True,
        ),
        doctor_args,
        required_attrs=_install._CMD_DOCTOR_REQUIRED_ATTRS,
    )


def _safe_call(fn, ns, *, required_attrs: tuple[str, ...] = ()) -> int:
    """Coerce non-int return values to 0/1 so the orchestrator stays uniform.

    Strict policy:
    - missing required Namespace attrs -> 1 + warn on stderr
    - None  -> 0  (idiomatic "no explicit return == success")
    - int   -> int as-is
    - other -> 1 + warn on stderr (treat unexpected return as failure)
    """
    missing = [name for name in required_attrs if not hasattr(ns, name)]
    if missing:
        term.step(
            'warn',
            f"step {getattr(fn, '__name__', fn)!r} received incomplete argparse namespace",
            detail=f'missing {missing!r}; treating as failure',
            stream=sys.stderr,
        )
        return 1
    try:
        rc = fn(ns)
    except AttributeError as exc:
        term.step(
            'warn',
            f"step {getattr(fn, '__name__', fn)!r} raised AttributeError",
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
        f"step {getattr(fn, '__name__', fn)!r} returned unexpected type",
        detail=f'{type(rc).__name__!r}: {rc!r}; treating as failure',
        stream=sys.stderr,
    )
    return 1
