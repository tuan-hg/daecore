"""Install plan application: step runners and per-step apply functions.

Sibling module of :mod:`daecore.setup.install`. The facade re-exports every
name defined here, and bodies resolve patchable collaborators back through
``daecore.setup.install`` at call time, so patches applied to the facade
keep reaching the moved implementations.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import term
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.paths import home

if TYPE_CHECKING:
    from daecore.setup.install import (
        InstallOptions,
        RefreshInstallPlan,
        RuntimeConfigPlan,
        WorkspaceIntakePlan,
    )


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


def _apply_acceleration_install_plan(plan, runtime_config) -> str | None:
    """Establish the resolved execution profile; ``None`` on success.

    A non-``None`` return is the acceleration-unfinished note: the core
    installation continues on the CPU floor, the profile record carries the
    resolved-but-unfinished target with its one exact repair command, and the
    install verdict reports partial rather than ready. Never raises and never
    fails the install.
    """
    import subprocess

    from daecore.cli import exit_codes
    from daecore.inference import profile as execution_profile
    from daecore.inference.accelerator import inspect_runtime_identity
    from daecore.subprocesses import no_window_kwargs

    if plan.action not in ('record', 'activate', 'unfinished'):
        return None

    def _record(profile, *, reason: str, unfinished: dict | None = None) -> str | None:
        try:
            from daecore.daemon.runtime import current_target

            target = current_target()
            try:
                realized_mode, runtime_version = inspect_runtime_identity(sys.executable)
            except Exception as exc:  # noqa: BLE001 - unfinished state stays honest
                if unfinished is None:
                    return (
                        f'active ONNX runtime could not be verified ({exc}); '
                        'run `daecore update --accelerator auto`'
                    )
                runtime_version = 'unverified'
            else:
                if realized_mode != profile.mode:
                    return (
                        f'active runtime realizes {realized_mode!r}, not the '
                        f'resolved {profile.mode!r} profile; run '
                        '`daecore update --accelerator auto`'
                    )
            execution_profile.write_activation(
                requested_mode=plan.requested_mode,
                requested_source=plan.requested_source,
                profile=profile,
                runtime_target=str(target) if target is not None else None,
                onnx_runtime_version=runtime_version,
                selection_reason=reason,
                verification_detail=(
                    'install recorded the resolved profile'
                    if unfinished is None
                    else 'accelerated setup did not complete; safe profile retained'
                ),
                acceleration_unfinished=unfinished,
            )
        except Exception as exc:  # noqa: BLE001 - the note carries the repair
            return (
                f'execution-profile record was not written ({exc}); run '
                '`daecore update --accelerator auto`'
            )
        return None

    if plan.action == 'record':
        profile = execution_profile.get_profile(plan.profile_id)
        if profile is None:
            return (
                f'resolved profile {plan.profile_id!r} is not registered; run '
                '`daecore update --accelerator auto`'
            )
        return _record(profile, reason=plan.selection_reason)

    def _unfinished(reason: str) -> str | None:
        import datetime as _dt

        note = (
            f'acceleration unfinished: {reason}; the installation kept its '
            'safe active profile. Repair: `daecore update --accelerator auto`'
        )
        current = execution_profile.active_profile()
        safe_profile = (
            current.profile
            if current.provenance == 'record'
            else execution_profile.FLOOR_PROFILE
        )
        record_error = _record(
            safe_profile,
            reason=plan.selection_reason,
            unfinished={
                'profile': plan.profile_id,
                'reason': reason[:500],
                'repair': 'daecore update --accelerator auto',
                'recorded_at': _dt.datetime.now(_dt.UTC).isoformat(),
            },
        )
        return note if record_error is None else f'{note}; {record_error}'

    if plan.action == 'unfinished':
        return _unfinished(plan.notice or 'execution-profile resolution failed')

    # The runtime change runs through the one update-owned transition: the
    # candidate is staged, provider-verified, and its models prepared before
    # activation. This runs after the base install work, so update also owns
    # the real-daemon verification and automatic rollback. ``-m daecore.cli``
    # is the private direct-dispatch boundary: the child must run THIS
    # interpreter's update, not whatever ``runtime/current`` names.
    command = [
        sys.executable, '-m', 'daecore.cli', 'update',
        '--accelerator', str(plan.mode),
    ]
    try:
        from daecore.daemon.update import direct_artifact_origin

        origin = direct_artifact_origin()
    except Exception:  # noqa: BLE001 - origin detection is advisory
        origin = None
    if origin is not None:
        origin_path = Path(str(origin))
        if origin_path.is_dir():
            command += ['--source', str(origin_path)]
        else:
            return _unfinished(
                f'this runtime came from {origin} and the source tree is '
                'required to rebuild it with a provider overlay; run '
                f'`daecore update --source <local-tree> --accelerator {plan.mode}`'
            )
    with term.task(
        f'Installing the {plan.label} runtime', stream=sys.stdout,
    ) as task:
        try:
            completed = subprocess.run(command, check=False, **no_window_kwargs())
        except (OSError, subprocess.SubprocessError) as exc:
            task.stop('fail', detail=str(exc))
            return _unfinished(f'runtime transition could not start ({exc})')
        if completed.returncode != 0:
            task.stop('fail', detail=f'update exited {completed.returncode}')
            if _acceleration_profile_settled(plan.profile_id):
                return (
                    'acceleration is active, but update convergence is '
                    f'unfinished (exit {completed.returncode}). Repair: '
                    '`daecore update`'
                )
            return _unfinished(
                f'accelerated runtime transition exited {completed.returncode}'
            )
        # A corpus-realization change stages a candidate rather than switching
        # it over the current index. Complete that vector rebuild through the
        # candidate now; the paired activation owns both pointers and rollback.
        active = execution_profile.load_state().record
        if active is not None and active.pending is not None:
            try:
                completed = subprocess.run(
                    [sys.executable, '-m', 'daecore.cli', 'refresh'],
                    check=False,
                    **no_window_kwargs(),
                )
            except (OSError, subprocess.SubprocessError) as exc:
                task.stop('fail', detail=str(exc))
                return (
                    'accelerated runtime is staged, but its index rebuild '
                    f'could not start ({exc}). Repair: `daecore refresh`'
                )
            if completed.returncode not in (exit_codes.OK, exit_codes.DRIFT):
                task.stop(
                    'fail', detail=f'refresh exited {completed.returncode}',
                )
                return (
                    'accelerated runtime is staged, but its index rebuild '
                    f'exited {completed.returncode}. Repair: `daecore refresh`'
                )
        if not _acceleration_profile_settled(plan.profile_id):
            task.stop('fail', detail='profile did not become active')
            return _unfinished('accelerated profile did not become active')
        task.stop(detail=f'{plan.label} profile active')
    return None


def _acceleration_profile_settled(profile_id: str | None) -> bool:
    from daecore.inference import profile as execution_profile

    settled = execution_profile.active_profile()
    return bool(
        settled.provenance == 'record'
        and settled.profile.profile_id == profile_id
        and settled.record is not None
        and settled.record.pending is None
        and settled.record.acceleration_unfinished is None
        and settled.record.verification.get('result') == 'pass'
    )


def _apply_models_install_plan(plan: RuntimeConfigPlan) -> int:
    """Prepare the exact approved model ids without reloading configuration."""
    import daecore.setup.install as _install
    stale = _install._validate_runtime_config_plan(plan)
    if stale:
        term.step('fail', 'runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    from daecore.cli.models_commands import cmd_models_prepare

    return _safe_call(
        lambda args: cmd_models_prepare(
            args,
            config_override=plan.config,
            connected=True,
        ),
        argparse.Namespace(config=None),
        required_attrs=_install._CMD_MODELS_REQUIRED_ATTRS,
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
        # Registration and stanza authorship are one recoverable intake. The
        # convention-derived policy lands beside the registry entry.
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
            detail=(
                f'{plan.entry.workspace_id} ({plan.entry.display_name})'
                + (
                    '; nothing to index yet'
                    if plan.indexable is False
                    else ''
                )
            ),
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
) -> int:
    """Apply the approved single-workspace refresh ceiling."""
    try:
        return _apply_refresh_install_plan_inner(plan, opts)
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
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    if plan.workspace_id is None:
        term.step(
            'skip',
            'workspace refresh not needed',
            detail='workspace intake was skipped or registered no indexable content',
            stream=sys.stdout,
        )
        return 0
    registry = load_registry()
    # Identity is not re-derived; what must still hold is that the approved
    # workspace is the one registered at this root.
    owner = workspace_at_root(registry, plan.root)
    if owner is not None and owner.workspace_id != plan.workspace_id:
        term.step(
            'fail',
            'another workspace was registered at this root after install approval',
            detail=f'approved={plan.workspace_id}; registered={owner.workspace_id}',
            stream=sys.stderr,
        )
        return 1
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
            detail='the approved registration did not complete; skipping refresh',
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
        from daecore.retrieval.indexer import (
            DiscoveryInputsDriftedError,
            _validated_build_source_plan,
        )
        try:
            plan.frozen_inputs.validate()
            for _workspace_id, workspace_config in plan.workspace_configs:
                _validated_build_source_plan(workspace_config)
        except DiscoveryInputsDriftedError as exc:
            # The same check the build runs at its own entry, only earlier and
            # under a message that names install. Rerunning install repeats the
            # sequence that caused this -- the snapshot is resolved during
            # planning, and the approved host files are written into the same
            # workspace afterwards -- so the next action is the refresh, which
            # resolves a fresh snapshot against a tree nothing is still writing.
            term.step(
                'fail',
                'workspace sources changed after install approval',
                detail=(
                    f'{exc}; setup writes host files into this workspace, so the '
                    'approved snapshot no longer describes it'
                ),
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh', stream=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001 - uncertain approval inputs fail closed
            term.step(
                'fail',
                'refresh inputs could not be verified against install approval',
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
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    if expected_workspace_id is None:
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
    registry = load_registry()
    registered = workspace_at_root(registry, opts.project_root)
    if (
        registered is not None
        and registered.workspace_id != expected_workspace_id
    ):
        term.step(
            'fail',
            'another workspace was registered at this root after install approval',
            detail=(
                f'approved={expected_workspace_id}; '
                f'registered={registered.workspace_id}'
            ),
            stream=sys.stderr,
        )
        return 1
    if registered is None:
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
    """Produce current evidence, then render Doctor on the approved config."""
    import daecore.setup.install as _install
    stale = _install._validate_runtime_config_plan(runtime_config)
    if stale:
        term.step('fail', 'runtime config is stale', detail=stale, stream=sys.stderr)
        return 1
    from daecore.cli.daemon_commands.doctor import cmd_doctor
    from daecore.doctor.deep import run_deep_doctor
    from daecore.doctor.standard.contracts import DoctorVerdict
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import DEEP_DOCTOR_ADMISSION_TIMEOUT_SEC
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    doctor_args = argparse.Namespace(
        json=False,
        config=None,
        project_root=opts.project_root,
    )
    config = _runtime_config_after_intake(runtime_config)
    # Install owns a live shared admission lease. Deep Doctor needs the
    # registered exclusive observation posture so the assurance monitor cannot
    # change its evidence subject midway through the campaign.
    with yield_operation_admission():
        with operation_scope(
            'daecore.cli.doctor.deep',
            initiator=Initiator.CLI,
            timeout_sec=DEEP_DOCTOR_ADMISSION_TIMEOUT_SEC,
        ):
            deep = run_deep_doctor(
                config_override=config,
                show_progress=False,
            )
    if (
        not deep.completed
        or not deep.evidence_persisted
        or deep.verdict is DoctorVerdict.FAILED
    ):
        term.step(
            'fail',
            'doctor evidence did not complete',
            detail=(
                'run `daecore doctor --deep` after resolving the reported '
                'blocker'
            ),
            stream=sys.stdout,
        )
        return 1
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
