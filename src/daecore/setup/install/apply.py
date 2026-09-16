"""Install plan application: step runners and per-step apply functions."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import daecore.setup.install.fs_safety as fs_safety
import daecore.setup.install.native_memory as native_memory
import daecore.setup.install.planning as planning
import daecore.setup.install.readiness as readiness_steps
from daecore import term
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.paths import home
from daecore.setup.hosts import HOST_INTEGRATIONS
from daecore.setup.install.types import (
    STEP_NAMES,
    HostActivationReceipt,
    InstallOptions,
    InstallPlan,
    InstallReadiness,
    InstallResult,
    RefreshInstallPlan,
    RuntimeConfigPlan,
    StepResult,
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
    from daecore.operations.runtime import yield_operation_admission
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
            with yield_operation_admission():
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
                with yield_operation_admission():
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
    stale = planning._validate_runtime_config_plan(plan)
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
        stale = planning._validate_workspace_intake_plan(plan)
        if stale:
            term.step('fail', 'workspace registration changed', detail=stale, stream=sys.stderr)
            return 1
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


def _apply_refresh_install_plan(
    plan: RefreshInstallPlan | None,
    opts: InstallOptions,
) -> int:
    """Refresh approved inputs; the enclosing install owns their lifetime."""
    if plan is None:
        term.step('skip', 'workspace refresh', detail='not planned', stream=sys.stdout)
        return 0
    config_stale = planning._validate_runtime_config_plan(plan.runtime_config)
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
        term.step(
            'fail', 'workspace registration changed after install approval',
            detail='the approved workspace is missing; rerun install', stream=sys.stderr,
        )
        return 1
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
                if workspace_config is not None:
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
        current_now, detail, _indexable = planning._refresh_install_plan_currentness(plan)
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
        planning._runtime_config_for_registry(plan.runtime_config, plan.registry)
        if plan.registry is not None
        else planning._runtime_config_after_intake(plan.runtime_config)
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
        return _run_refresh(opts, **refresh_kwargs)


def _run_refresh(
    opts: InstallOptions,
    *,
    expected_workspace_id: str,
    config_override=None,
    connected: bool = False,
    workspace_config_overrides=None,
    registry_override=None,
) -> int:
    """Index only the install plan's approved workspace."""
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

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
        term.step('fail', 'approved workspace is no longer registered',
                  detail='rerun install to approve the current workspace', stream=sys.stderr)
        return 1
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
    )


def _apply_doctor_install_plan(
    opts: InstallOptions,
    runtime_config: RuntimeConfigPlan,
) -> int:
    """Produce current evidence, then render Doctor on the approved config."""
    stale = planning._validate_runtime_config_plan(runtime_config)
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
    config = planning._runtime_config_after_intake(runtime_config)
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


def apply_install(plan: InstallPlan, *, flow) -> InstallResult:
    """Apply this exact approved plan, verify it, and release its input copies."""
    try:
        return _apply_install(plan, flow=flow)
    finally:
        plan.close()


def _apply_install(plan: InstallPlan, *, flow) -> InstallResult:
    opts = plan.options
    config_stale = planning._validate_runtime_config_plan(plan.runtime_config)
    if config_stale:
        detail = config_stale
        term.step(
            'fail',
            'approved install plan is stale',
            detail=f'{detail}; install made no changes',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='approved install plan no longer matches disk; nothing changed',
        )
        return InstallResult(1)
    filesystem_stale = fs_safety._validate_fs_install_plan(plan.fs, opts)
    if filesystem_stale:
        term.step('fail', 'filesystem safety refused install', detail=filesystem_stale, stream=sys.stderr)
        flow.finish('failed', detail='filesystem safety changed; install made no changes')
        return InstallResult(1)
    workspace_stale = planning._validate_workspace_intake_plan(plan.workspace_intake)
    if workspace_stale:
        term.step(
            'fail',
            'approved workspace intake is stale',
            detail=f'{workspace_stale}; install made no changes',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='approved workspace intake no longer matches disk; nothing changed',
        )
        return InstallResult(1)
    if plan.setup is not None:
        from daecore.setup.cli import validate_setup_plan

        setup_stale = validate_setup_plan(plan.setup)
        if setup_stale:
            term.step(
                'fail',
                'approved setup subplan is stale',
                detail=f'{setup_stale}; install made no changes',
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='approved host plan no longer matches disk; nothing changed',
            )
            return InstallResult(1)
    flow.stage('apply', 'Applying approved plan', detail='unchanged intent DAG')
    authority_rc = _apply_authority_install_plan(plan.runtime_config)
    if authority_rc != 0:
        flow.finish('failed', detail='configuration authority was not provisioned')
        return InstallResult(1)
    # The notice is already on the preflight stage and in the printed plan;
    # install applies nothing here, so a third rendering says nothing new.
    results: list[StepResult] = []
    fs_rc = fs_safety._apply_fs_install_plan(plan.fs)
    results.append(StepResult(
        name='filesystem',
        status='ok' if fs_rc is None else 'failed',
        rc=0 if fs_rc is None else fs_rc,
    ))
    if fs_rc is not None:
        flow.finish('failed', detail='filesystem acknowledgement was not saved')
        return InstallResult(1, steps=tuple(results))
    approved_opts = replace(plan.options, yes=True)
    from daecore.cli import exit_codes

    def execute_step(name: str) -> StepResult:
        _print_step_header(name)
        acceleration_note: str | None = None
        try:
            if name == 'models':
                # A runtime replacement cannot change this already-running
                # Python process. Prepare the safe current profile first, then
                # perform any required side-by-side acceleration after setup,
                # intake, and refresh have finished. The candidate prepares
                # its own exact models before it can activate. A record-only
                # profile is published only after this preparation returns an
                # accepted ready/degraded verdict; a hard model failure must
                # not leave a success-shaped profile record behind.
                rc = _apply_models_install_plan(plan.runtime_config)
                if (
                    plan.accelerator.action not in ('activate', 'unfinished')
                    and rc in (0, exit_codes.PARTIAL)
                ):
                    acceleration_note = _apply_acceleration_install_plan(
                        plan.accelerator, plan.runtime_config,
                    )
            elif name == 'absorb':
                rc = _apply_workspace_intake_plan(plan.workspace_intake)
            elif name == 'setup':
                rc = _apply_resolved_setup_plan(
                    plan.setup,
                    allow_completed_uninstall=True,
                )
            elif name == 'refresh':
                rc = _apply_refresh_install_plan(plan.refresh, approved_opts)
            elif name == 'doctor':
                rc = _apply_doctor_install_plan(
                    approved_opts,
                    plan.runtime_config,
                )
            else:
                raise ValueError(f'unknown install step {name!r}')
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception as exc:  # noqa: BLE001 — surface anything as a step failure
            term.step(
                'fail',
                f'step {name!r} raised',
                detail=str(exc),
                stream=sys.stderr,
            )
            return StepResult(name=name, status='failed', rc=1, note=str(exc))
        if name == 'models' and acceleration_note is not None and rc in (
            0, exit_codes.PARTIAL,
        ):
            # Core installation completed on the CPU floor, but the resolved
            # accelerated profile did not: the whole install reports partial
            # — automation must be able to distinguish this from a fully
            # ready accelerated installation — and the note names the one
            # exact repair command.
            return StepResult(
                name=name,
                status='unfinished',
                rc=0,
                note=acceleration_note,
            )
        if name == 'models' and rc == exit_codes.PARTIAL:
            # PARTIAL (4) is the preparation command's documented supported
            # degradation (no reranker accelerator, classifier unstageable):
            # search serves fusion order and stamping stays deterministic.
            # The embedder — the only bundle later steps require — verified,
            # so dependants proceed and the note carries the honest state.
            return StepResult(
                name=name,
                status='advisory',
                rc=0,
                note='degraded: a documented model fallback is in effect',
            )
        if name == 'setup' and rc == 0:
            preserved, refused = planning._install_setup_unmet_postconditions(plan.setup)
            if refused:
                return StepResult(
                    name=name,
                    status='failed',
                    rc=1,
                    note=(
                        'selected host targets were refused because ownership '
                        f'could not be proven: {", ".join(refused)}'
                    ),
                )
            if preserved:
                return StepResult(
                    name=name,
                    status='skipped',
                    rc=4,
                    note=(
                        'approved preservation of customized host content: '
                        f'{", ".join(preserved)}; rerun with --refresh-templates'
                    ),
                )
        return StepResult(
            name=name,
            status='ok' if rc == 0 else 'failed',
            rc=rc,
        )

    # Doctor is deliberately delayed until after the daemon + MCP proof so it
    # checks the final live topology rather than a pre-start intermediate state.
    for name in (step for step in STEP_NAMES if step != 'doctor'):
        if name in opts.skip:
            results.append(StepResult(name=name, status='skipped',
                                       note='--skip flag'))
            _print_step_skipped(name)
            continue
        blockers = planning._blocked_install_dependencies(plan, name, results)
        if blockers:
            detail = f'blocked by prerequisite: {", ".join(blockers)}'
            results.append(StepResult(
                name=name,
                status='blocked',
                rc=1,
                note=detail,
            ))
            _print_step_blocked(name, blockers)
            continue
        results.append(execute_step(name))

    absorb_result = next(
        (result for result in results if result.name == 'absorb'),
        None,
    )
    if (
        plan.workspace_intake.status in {'register', 'error'}
        and (
            absorb_result is None
            or absorb_result.status not in {'ok', 'advisory', 'unfinished'}
        )
    ):
        results.append(StepResult(
            name='native-memory',
            status='blocked',
            rc=1,
            note='blocked because the approved workspace identity was not registered',
        ))
    else:
        native_outcome = native_memory._apply_native_memory_plan(
            plan.native_memory,
            project_root=plan.options.project_root,
        )
        results.append(StepResult(
            name='native-memory',
            status='ok' if native_outcome.ok else 'failed',
            rc=0 if native_outcome.ok else 1,
            note=native_outcome.detail,
        ))

    if (
        'models' not in opts.skip
        and plan.accelerator.action in ('activate', 'unfinished')
        and not any(result.status in {'failed', 'blocked'} for result in results)
    ):
        acceleration_note = _apply_acceleration_install_plan(
            plan.accelerator, plan.runtime_config,
        )
        if acceleration_note is not None:
            for index, result in enumerate(results):
                if result.name == 'models':
                    results[index] = StepResult(
                        name='models',
                        status='unfinished',
                        rc=0,
                        note=acceleration_note,
                    )
                    break

    install_transaction_id, tombstone_error = readiness_steps._install_tombstone_for_readiness()
    if 'doctor' not in opts.skip:
        flow.stage(
            'verify',
            'Verifying live readiness',
            detail='daemon -> MCP -> doctor',
        )

    dependency_blockers = list(
        planning._blocked_install_dependencies(plan, 'daemon+mcp', results)
    )
    requested_skips = [
        result.name for result in results if result.status == 'skipped'
    ]
    if 'doctor' in opts.skip:
        requested_skips.append('doctor')
    if dependency_blockers or requested_skips or tombstone_error is not None:
        reasons: list[str] = []
        if dependency_blockers:
            reasons.append(
                'blocked by prerequisite: '
                f'{", ".join(dependency_blockers)}'
            )
        if requested_skips:
            reasons.append(
                'live readiness withheld by requested skip: '
                f'{", ".join(requested_skips)}'
            )
        if tombstone_error is not None:
            reasons.append('blocked by uninstall recovery')
        detail = '; '.join(reasons)
        results.append(StepResult(
            name='daemon+mcp',
            status='blocked',
            rc=1,
            note=detail,
        ))
        term.step('skip', 'daemon+mcp', detail=detail, stream=sys.stdout)
    if 'doctor' in opts.skip:
        results.append(StepResult(name='doctor', status='skipped', note='--skip flag'))
        _print_step_skipped('doctor')

    readiness = (
        InstallReadiness(
            'failed',
            False,
            1,
            tombstone_error,
            readiness_steps._install_retry_command(plan.options),
        )
        if tombstone_error is not None
        else readiness_steps._verify_install_readiness(
            plan.options,
            results,
            corpus_applicable=planning._install_corpus_applicability(plan),
            runtime_config=plan.runtime_config,
            install_transaction_id=install_transaction_id,
        )
    )
    if not any(result.name == 'daemon+mcp' for result in results):
        daemon_ok = (
            readiness.status in {'ready', 'memory-ready'}
            and readiness.verified
            and readiness.exit_code == 0
        )
        if daemon_ok or (readiness.status == 'partial' and readiness.verified):
            # An unfinished-acceleration partial still carries a COMPLETE
            # daemon + MCP proof (readiness only downgrades the verdict), so
            # the node records the truth: the daemon verified.
            daemon_status, daemon_rc = 'ok', 0
        elif readiness.status == 'partial':
            # Live readiness was withheld, not disproven (a requested skip),
            # so the node records the withheld state and the install exits
            # PARTIAL — a 'failed' record here would collapse the
            # automation-visible distinction between partial and a
            # required-stage failure.
            daemon_status, daemon_rc = 'blocked', 1
        else:
            daemon_status, daemon_rc = 'failed', 1
        results.append(StepResult(
            name='daemon+mcp',
            status=daemon_status,
            rc=daemon_rc,
            note=readiness.detail,
        ))

    if 'doctor' not in opts.skip:
        if readiness.status in {'ready', 'memory-ready'} and readiness.exit_code == 0:
            doctor_blockers = planning._blocked_install_dependencies(
                plan,
                'doctor',
                results,
            )
            if doctor_blockers:
                doctor_result = StepResult(
                    name='doctor',
                    status='blocked',
                    rc=1,
                    note=(
                        'blocked by prerequisite: '
                        f'{", ".join(doctor_blockers)}'
                    ),
                )
                _print_step_blocked('doctor', doctor_blockers)
            else:
                doctor_result = execute_step('doctor')
        else:
            doctor_result = StepResult(
                name='doctor',
                status='blocked',
                rc=1,
                note=f'blocked by live readiness: {readiness.status}',
            )
            _print_step_blocked('doctor', ('daemon+mcp',))
        results.append(doctor_result)
        if doctor_result.status == 'failed':
            readiness = InstallReadiness(
                'failed',
                False,
                1,
                f'doctor exited {doctor_result.rc}; readiness not established',
                'daecore doctor',
            )

    finalization = native_memory._finalize_orphaned_bundle(plan.orphan_manifest, readiness)
    if finalization is not None and not finalization.ok:
        readiness = InstallReadiness(
            'failed',
            readiness.verified,
            1,
            f'live readiness verified, but {finalization.detail}',
            readiness_steps._install_retry_command(plan.options),
        )
    if (
        install_transaction_id is not None
        and readiness.status in {'ready', 'memory-ready'}
        and readiness.exit_code == 0
    ):
        tombstone_error = readiness_steps._release_uninstall_tombstone_after_readiness(
            install_transaction_id,
        )
        if tombstone_error is not None:
            readiness = InstallReadiness(
                'failed',
                readiness.verified,
                1,
                tombstone_error,
                readiness_steps._install_retry_command(plan.options),
            )
    host_activations = _build_host_activation_receipts(plan.setup, results)
    _print_summary(
        plan.options,
        results,
        readiness,
        render_verdict=False,
        host_activations=host_activations,
    )
    flow.finish(readiness.status, detail=readiness.detail)
    return InstallResult(
        1 if any(result.status == 'failed' for result in results) else readiness.exit_code,
        steps=tuple(results), readiness=readiness, host_activations=host_activations,
    )


def _print_step_header(name: str) -> None:
    # A lightweight step marker, not a second banner: the wordmark banner owns
    # the one header for the whole command (the house one-header-per-verb
    # style); each step is a `[name]` line above its delegated output. Install
    # deliberately does not use `term.section` — that renders a titled band
    # with a rule, which is for grouping many rows (doctor's checklist), not
    # for introducing a single step's output.
    term.step('info', f'[{name}]', stream=sys.stdout)


def _print_step_skipped(name: str) -> None:
    term.step('skip', name, detail='--skip flag', stream=sys.stdout)


def _print_step_blocked(name: str, blockers: tuple[str, ...]) -> None:
    term.step(
        'skip',
        name,
        detail=f'blocked by prerequisite: {", ".join(blockers)}',
        stream=sys.stdout,
    )


_HOST_ACTIVATION_LABELS = {
    integration.key: integration.title for integration in HOST_INTEGRATIONS
}

_HOST_NEW_SESSION_ACTIONS = {
    integration.key: f'start a new {integration.title} session'
    for integration in HOST_INTEGRATIONS
}

def _host_plan_changes_configuration(setup_plan: Any, host_plan: Any) -> bool:
    """Return whether successful apply changes startup-loaded host content."""
    from daecore.setup.merge import MergeAction

    changed_actions = {
        MergeAction.CREATE,
        MergeAction.MERGE_SECTION,
        MergeAction.MERGE_KEYS,
        MergeAction.STALE_REFRESH,
    }
    if any(item.merge_plan.action in changed_actions for item in host_plan.items):
        return True
    return bool(
        (setup_plan.options.refresh_templates or setup_plan.options.force)
        and any(
            item.merge_plan.action is MergeAction.CUSTOMIZED
            for item in host_plan.items
        )
    )


def _build_host_activation_receipts(
    setup_plan: Any | None,
    results: list[StepResult],
) -> tuple[HostActivationReceipt, ...]:
    """Build one truthful activation facet per selected setup host.

    The setup plan indicates whether startup-loaded configuration changed; it
    does not indicate whether an external IDE or agent session reloaded it.
    Install has no evidence that an external host session has reloaded it.
    """
    if setup_plan is None:
        return ()
    setup_result = next(
        (result for result in results if result.name == 'setup'),
        None,
    )
    receipts: list[HostActivationReceipt] = []
    for host_plan in setup_plan.host_plans:
        if not host_plan.enabled:
            continue
        host = host_plan.host
        session_action = _HOST_NEW_SESSION_ACTIONS.get(
            host,
            f'start a new {host} session',
        )
        if setup_result is None or setup_result.status != 'ok':
            customized_preserved = bool(
                setup_result is not None
                and setup_result.status == 'skipped'
                and '--refresh-templates' in setup_result.note
            )
            receipts.append(HostActivationReceipt(
                host=host,
                activation='unknown',
                evidence_class=(
                    'customized_content_preserved'
                    if customized_preserved
                    else 'setup_failed'
                    if setup_result is not None and setup_result.status == 'failed'
                    else 'setup_not_applied'
                ),
                next_action=(
                    f'run `daecore install --host {host} --refresh-templates`'
                    if customized_preserved
                    else f'rerun `daecore install --host {host}`'
                ),
            ))
            continue
        if _host_plan_changes_configuration(setup_plan, host_plan):
            receipts.append(HostActivationReceipt(
                host=host,
                activation='restart_required',
                evidence_class='configuration_changed',
                next_action=session_action,
            ))
            continue
        receipts.append(HostActivationReceipt(
            host=host,
            activation='unknown',
            evidence_class='host_session_unobserved',
            next_action=f'{session_action} and verify Daecore tools',
        ))
    return tuple(receipts)


def _print_host_activation_receipts(
    receipts: tuple[HostActivationReceipt, ...],
) -> None:
    """Render a compact, evidence-labelled host activation receipt."""
    if not receipts:
        return
    term.step('info', 'host activation', stream=sys.stdout)
    status_by_activation = {
        'active': 'ok',
        'restart_required': 'warn',
        'unknown': 'info',
    }
    for receipt in receipts:
        label = _HOST_ACTIVATION_LABELS.get(receipt.host, receipt.host)
        term.step(
            status_by_activation.get(receipt.activation, 'info'),
            label,
            detail=(
                f'{receipt.activation} · {receipt.evidence_class} · '
                f'{receipt.next_action}'
            ),
            persistent=True,
            stream=sys.stdout,
        )


def _print_summary(
    opts: InstallOptions,
    results: list[StepResult],
    readiness: InstallReadiness,
    *,
    render_verdict: bool = True,
    host_activations: tuple[HostActivationReceipt, ...] = (),
) -> None:
    # No second banner — the wordmark banner owns the only header. A light step
    # marker introduces the consolidated roll-up; the `✔`/`✗` summary footer
    # below closes the command.
    term.step('info', 'install summary', stream=sys.stdout)
    _status_map = {
        'ok': 'ok',
        'advisory': 'warn',
        'unfinished': 'warn',
        'skipped': 'skip',
        'blocked': 'skip',
        'failed': 'fail',
    }
    for r in results:
        term.step(
            _status_map.get(r.status, 'info'),
            r.name,
            detail=(r.note or None),
            stream=sys.stdout,
        )
    _print_host_activation_receipts(host_activations)
    failed = [r for r in results if r.status == 'failed']
    if failed or readiness.exit_code:
        if render_verdict:
            term.summary(
                f'partial — {readiness.detail}',
                ok=False,
                stream=sys.stdout,
            )
        if readiness.retry_command:
            term.fix_hint(readiness.retry_command, stream=sys.stdout)
    elif readiness.status == 'partial':
        if render_verdict:
            term.summary(f'partial — {readiness.detail}', stream=sys.stdout)
    elif readiness.status == 'memory-ready':
        if render_verdict:
            term.summary(f'memory-ready — {readiness.detail}', stream=sys.stdout)
        term.step(
            'info',
            'next',
            detail='add indexable workspace docs, then run `daecore refresh`',
            persistent=True,
            stream=sys.stdout,
        )
    else:
        if render_verdict:
            term.summary(
                f'ready — {readiness.detail}',
                stream=sys.stdout,
            )
        if 'setup' not in opts.skip:
            term.step(
                'info',
                'host session',
                detail='restart only already-open agent sessions to load changed MCP config',
                persistent=True,
                stream=sys.stdout,
            )
