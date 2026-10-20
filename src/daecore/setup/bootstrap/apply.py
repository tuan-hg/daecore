"""Install plan application: step runners and per-step apply functions."""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import replace
from typing import Any

import daecore.setup.bootstrap.fs_safety as fs_safety
import daecore.setup.bootstrap.native_memory as native_memory
import daecore.setup.bootstrap.planning as planning
import daecore.setup.bootstrap.readiness as readiness_steps
from daecore import term
from daecore.setup import STEP_NAMES
from daecore.setup.bootstrap.types import (
    STEP_LABELS,
    HostActivationReceipt,
    InstallCommands,
    InstallOptions,
    InstallPlan,
    InstallReadiness,
    InstallResult,
    RefreshInstallPlan,
    RuntimeConfigPlan,
    StepResult,
)
from daecore.setup.hosts import HOST_INTEGRATIONS


def _apply_acceleration_install_plan(plan) -> str | None:
    """Establish the resolved execution profile; ``None`` on success.

    A non-``None`` return is the acceleration-unfinished note: the core
    installation continues on the CPU floor, the profile record carries the
    resolved-but-unfinished target with its one exact repair command, and the
    install verdict reports partial rather than ready. Never raises and never
    fails the install.
    """
    from daecore.inference import profile as execution_profile
    from daecore.inference.hardware import inspect_runtime_identity
    from daecore.operations.runtime import yield_operation_admission

    if plan.action not in ('record', 'activate', 'unfinished'):
        return None
    # Repeating the request this plan resolved is the exact repair.
    repair = f'daecore setup --accelerator {plan.requested_mode}'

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
                        f'run `{repair}`'
                    )
                runtime_version = 'unverified'
            else:
                if realized_mode != profile.mode:
                    return (
                        f'active runtime realizes {realized_mode!r}, not the '
                        f'resolved {profile.mode!r} profile; run '
                        f'`{repair}`'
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
                f'`{repair}`'
            )
        return None

    if plan.action == 'record':
        profile = execution_profile.get_profile(plan.profile_id)
        if profile is None:
            return (
                f'resolved profile {plan.profile_id!r} is not registered; run '
                f'`{repair}`'
            )
        return _record(profile, reason=plan.selection_reason)

    def _unfinished(reason: str) -> str | None:
        import datetime as _dt

        note = (
            f'acceleration unfinished: {reason}; the installation kept its '
            f'safe active profile. Repair: `{repair}`'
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
                'repair': repair,
                'recorded_at': _dt.datetime.now(_dt.UTC).isoformat(),
            },
        )
        return note if record_error is None else f'{note}; {record_error}'

    if plan.action == 'unfinished':
        return _unfinished(plan.notice or 'execution-profile resolution failed')

    from daecore.daemon.profile_setup import configure_accelerator
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    # The shared transaction stages and verifies the same installed package.
    # Its lifecycle owns output; a second live task would obscure its progress.
    try:
        with yield_operation_admission():
            with operation_scope('daecore.cli.setup.accelerator', initiator=Initiator.CLI):
                rc = configure_accelerator(plan.requested_mode, expected_profile=plan.profile_id,
                                           requested_source=plan.requested_source)
    except (OSError, RuntimeError, ValueError) as exc:
        return _unfinished(f'runtime configuration could not finish ({exc})')
    if rc != 0:
        if _acceleration_profile_settled(plan.profile_id):
            return ('acceleration is active, but verification or cleanup is unfinished. '
                    f'Repair: `daecore setup --accelerator {plan.requested_mode}`')
        return _unfinished(f'accelerated runtime configuration exited {rc}')
    if not _acceleration_profile_settled(plan.profile_id):
        return _unfinished('accelerated profile did not become active')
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


def _apply_models_install_plan(plan: RuntimeConfigPlan, commands: InstallCommands) -> int:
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


def _apply_authority_install_plan(plan: RuntimeConfigPlan) -> int:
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


def _apply_resolved_setup_plan(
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


def _apply_refresh_install_plan(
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
        from daecore.retrieval.build.discovery import (
            DiscoveryInputsDriftedError,
            validated_build_source_plan,
        )
        try:
            plan.frozen_inputs.validate()
            for _workspace_id, workspace_config in plan.workspace_configs:
                if workspace_config is not None:
                    validated_build_source_plan(workspace_config)
        except DiscoveryInputsDriftedError as exc:
            # The same check the build runs at its own entry, only earlier and
            # under a message that names install. Rerunning install repeats the
            # sequence that caused this -- the snapshot is resolved during
            # planning, and the approved host files are written into the same
            # workspace afterwards -- so the next action is the refresh, which
            # resolves a fresh snapshot against a tree nothing is still writing.
            term.step(
                'fail',
                'Workspace sources changed after install approval',
                detail=(
                    f'{exc}; review the changed sources before retrying'
                ),
                stream=sys.stderr,
            )
            term.fix_hint('daecore refresh', stream=sys.stderr)
            return 1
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


def apply_install(plan: InstallPlan, *, flow, on_step=None) -> InstallResult:
    """Apply this exact approved plan, verify it, and release its input copies."""
    try:
        return _apply_install(plan, flow=flow, on_step=on_step)
    finally:
        plan.close()


def _apply_install(plan: InstallPlan, *, flow, on_step=None) -> InstallResult:
    opts = plan.options
    config_stale = planning._validate_runtime_config_plan(plan.runtime_config)
    if config_stale:
        detail = config_stale
        term.step(
            'fail',
            'Approved install plan is stale',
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
        term.step('fail', 'Filesystem safety refused install', detail=filesystem_stale, stream=sys.stderr)
        flow.finish('failed', detail='filesystem safety changed; install made no changes')
        return InstallResult(1)
    if plan.refresh is not None:
        from daecore.workspace.registry import load_registry
        if load_registry() != plan.refresh.registry:
            term.step('fail', 'Registered workspaces changed after approval', stream=sys.stderr)
            flow.finish('failed', detail='review a new plan; install made no changes')
            return InstallResult(1)
    if plan.setup is not None:
        from daecore.setup.cli import validate_setup_plan

        setup_stale = validate_setup_plan(plan.setup)
        if setup_stale:
            term.step(
                'fail',
                'Approved setup subplan is stale',
                detail=f'{setup_stale}; install made no changes',
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='approved host plan no longer matches disk; nothing changed',
            )
            return InstallResult(1)
    flow.stage('apply', 'Applying approved plan', detail='reviewed choices')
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
    if on_step is not None:
        on_step('Local storage', results[-1])
    if fs_rc is not None:
        flow.finish('failed', detail='filesystem acknowledgement was not saved')
        return InstallResult(1, steps=tuple(results))
    approved_opts = replace(plan.options, yes=True)
    from daecore import exit_codes

    prepare_in_candidate = (
        plan.accelerator.action == 'activate'
        and not plan.native_memory.selected
        and (plan.refresh is None or plan.refresh.action == 'no-work')
    )
    activated_during_models = False

    def execute_step(name: str) -> StepResult:
        nonlocal activated_during_models
        if on_step is not None:
            on_step(f'{"Verifying" if name == "doctor" else "Preparing"} {STEP_LABELS[name].lower()}')
        _print_step_header(name)
        acceleration_note: str | None = None
        try:
            if name == 'models':
                # An empty first install needs no inference in this interpreter.
                # The transaction proves models in the runtime that will serve
                # agents. Source work and selected imports still need the seed's
                # models: activation cannot replace this running Python process.
                if prepare_in_candidate:
                    stale = planning._validate_runtime_config_plan(plan.runtime_config)
                    if stale:
                        raise ValueError(f'Approved runtime configuration changed: {stale}')
                    if plan.refresh is not None:
                        from daecore.workspace.registry import load_registry
                        if load_registry() != plan.refresh.registry:
                            raise ValueError('Workspace registry changed after install approval')
                    if plan.setup is not None:
                        from daecore.setup.cli import validate_setup_plan
                        stale = validate_setup_plan(plan.setup)
                        if stale:
                            raise ValueError(f'Approved host configuration changed: {stale}')
                    # The runtime transaction seals a recovery checkpoint before
                    # the daemon starts. Establish durable key custody first;
                    # later daemon bootstrap must resolve that same key.
                    from daecore.security.key_material import bootstrap_master
                    bootstrap_master(config=plan.runtime_config.config)
                    activated_during_models = True
                    acceleration_note = _apply_acceleration_install_plan(plan.accelerator)
                if prepare_in_candidate and (
                    acceleration_note is None or _acceleration_profile_settled(plan.accelerator.profile_id)
                ):
                    rc = 0
                else:
                    # A failed activation retains the existing safe profile.
                    # Its models must actually prepare before readiness proceeds.
                    rc = _apply_models_install_plan(plan.runtime_config, opts.commands)
                if (
                    plan.accelerator.action not in ('activate', 'unfinished')
                    and rc in (0, exit_codes.PARTIAL)
                ):
                    acceleration_note = _apply_acceleration_install_plan(
                        plan.accelerator,
                    )
            elif name == 'setup':
                setup_plan = plan.setup
                if activated_during_models and setup_plan is not None and setup_plan.relay is not None:
                    relay = setup_plan.relay
                    # Activation can publish the exact relay already approved
                    # for host setup. Accept only those bytes as its completed
                    # action; keep every host preimage and any differing relay
                    # subject to the original frozen-plan guards.
                    if relay.payload is not None:
                        try:
                            published = relay.destination.read_bytes() == relay.payload
                        except FileNotFoundError:
                            published = False
                        if published:
                            setup_plan = replace(setup_plan, relay=replace(
                                relay, needs_write=False, destination_exists=True,
                                destination_hash=hashlib.sha256(relay.payload).hexdigest()))
                rc = _apply_resolved_setup_plan(
                    setup_plan,
                    allow_completed_uninstall=True,
                )
            elif name == 'refresh':
                rc = _apply_refresh_install_plan(plan.refresh, approved_opts)
            elif name == 'doctor':
                from daecore.setup.bootstrap.doctor import verify
                return verify(plan.runtime_config)
            else:
                raise ValueError(f'unknown install step {name!r}')
        except SystemExit as exc:
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception as exc:  # noqa: BLE001 — surface anything as a step failure
            term.step(
                'fail',
                f'Step {name!r} raised',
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
        result = execute_step(name)
        results.append(result)
        if on_step is not None:
            on_step(STEP_LABELS[name], result)

    if on_step is not None:
        on_step('Connecting agent memory')
    native_outcome = native_memory._apply_native_memory_plan(plan.native_memory, config=plan.runtime_config.config)
    results.append(StepResult(name='native-memory', status='ok' if native_outcome.ok else 'failed',
                              rc=0 if native_outcome.ok else 1, note=native_outcome.detail))
    if on_step is not None:
        on_step('Agent memory', results[-1])

    if (
        'models' not in opts.skip
        and not activated_during_models
        and plan.accelerator.action in ('activate', 'unfinished')
        and not any(result.status in {'failed', 'blocked'} for result in results)
    ):
        if on_step is not None:
            on_step('Verifying acceleration')
        acceleration_note = _apply_acceleration_install_plan(
            plan.accelerator,
        )
        if on_step is not None:
            on_step('Execution profile', StepResult('acceleration', 'unfinished' if acceleration_note else 'ok',
                                                    note=acceleration_note or ''))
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
            detail='Daecore, then MCP, then doctor',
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
        term.step('skip', 'Daecore and MCP readiness', detail=detail, stream=sys.stdout)
    if 'doctor' in opts.skip:
        results.append(StepResult(name='doctor', status='skipped', note='--skip flag'))
        _print_step_skipped('doctor')

    if on_step is not None:
        on_step('Verifying memory service')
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

    if on_step is not None:
        service = next(result for result in results if result.name == 'daemon+mcp')
        on_step('Memory service online' if service.status == 'ok' else 'Memory service', service)

    if 'doctor' not in opts.skip:
        if readiness.verified:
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
        if on_step is not None:
            on_step('Full diagnostics', doctor_result)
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
    result = InstallResult(
        1 if any(result.status == 'failed' for result in results) else readiness.exit_code,
        steps=tuple(results), readiness=readiness, host_activations=host_activations,
    )
    from daecore.setup.bootstrap.receipt import close_flow

    close_flow(plan, result, flow, stream=sys.stdout)
    return result


def _print_step_header(name: str) -> None:
    # A lightweight step marker, not a second header: the rail's header owns
    # the one header for the whole command (the house one-header-per-verb
    # style); each step is a `[name]` line above its delegated output. Install
    # deliberately does not use `term.section` — that renders a titled band
    # with a rule, which is for grouping many rows (doctor's checklist), not
    # for introducing a single step's output.
    term.step('info', STEP_LABELS[name], stream=sys.stdout)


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
    from daecore.setup.merge.types import MergeAction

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
        if not host_plan.enabled or host_plan.host not in _HOST_ACTIVATION_LABELS:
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
                    f'run `daecore setup --host {host} --refresh-templates`'
                    if customized_preserved
                    else f'rerun `daecore setup --host {host}`'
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
