"""Install plan resolution: dependency freezing, step plan builders, validation."""
from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import daecore.setup.bootstrap.fs_safety as fs_safety
import daecore.setup.bootstrap.native_memory as native_memory
from daecore import file_probe, term
from daecore.setup import STEP_NAMES
from daecore.setup.bootstrap.types import (
    AcceleratorInstallPlan,
    InstallBack,
    InstallOptions,
    InstallPlan,
    InstallPreparationError,
    RefreshInstallPlan,
    RuntimeConfigPlan,
    StepResult,
)


def _freeze_install_dependencies(
    nodes: tuple[str, ...],
    *,
    models_proven: bool,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Freeze only edges whose endpoints exist in this selected plan. On an
    installation whose models already passed, the agents' files and agent
    memory do not wait for this run's model check."""
    selected = set(nodes)
    return tuple(
        (
            node,
            tuple(
                dependency
                for dependency in _INSTALL_NODE_DEPENDENCIES.get(node, ())
                if dependency in selected
                and not (models_proven and dependency == 'models' and node in _FIRST_MODELS_GATE)
            ),
        )
        for node in nodes
    )


def _blocked_install_dependencies(
    plan: InstallPlan,
    node: str,
    results: list[StepResult],
) -> tuple[str, ...]:
    """Return selected prerequisites that did not complete successfully."""
    observed = {result.name: result.status for result in results}
    return tuple(
        dependency
        for dependency in plan.dependency_map.get(node, ())
        if observed.get(dependency) not in {'ok', 'advisory', 'unfinished'}
    )


def _install_setup_unmet_postconditions(
    setup_plan: Any | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return (approved_preserves, unsafe_refusals, awaited_host_files) for selected host files."""
    if setup_plan is None:
        return (), (), ()
    from daecore.setup.merge.types import MergeAction

    preserved: list[str] = []
    refused: list[str] = []
    awaited: list[str] = []
    for host_plan in setup_plan.host_plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            target = str(getattr(
                item,
                'target_path',
                getattr(item.merge_plan, 'target_path', '(unknown target)'),
            ))
            if action is MergeAction.ORPHAN_FILE_NO_MARKER:
                refused.append(target)
            elif action is MergeAction.AWAITS_HOST_FILE:
                awaited.append(target)
            elif (
                action is MergeAction.CUSTOMIZED
                and not setup_plan.options.refresh_templates
            ):
                preserved.append(target)
    return tuple(preserved), tuple(refused), tuple(awaited)


def _resolve_setup_plan(opts: InstallOptions, *, select_hosts=None) -> tuple[Any | None, str | None]:
    """Freeze install-time setup targets, payloads, and relay actions."""
    if 'setup' in opts.skip:
        return None, None
    try:
        from daecore.config import build_setup_config, load_authority
        from daecore.setup.cli import (
            CliOptions,
            resolve_setup_plan,
        )

        authority = load_authority('install')
        setup_config = build_setup_config(authority.raw.get('setup') or {})

        resolved = resolve_setup_plan(
            CliOptions(
                hosts=opts.host,
                plan_file=opts.plan_file,
                yes=True,
                refresh_templates=opts.refresh_templates,
                check=False,
                interactive=opts.interactive_host_selection,
                prompt_on_tty=False,
            ),
            connected=True,
            setup_config=setup_config,
            select_hosts=select_hosts,
        )
        if isinstance(resolved, int):
            if resolved == 130:
                raise InstallPreparationError(130)
            return None, f'setup plan resolution exited {resolved}'
        return resolved, None
    except (InstallPreparationError, InstallBack):
        raise
    except Exception as exc:  # noqa: BLE001 - preflight becomes a refusal
        return None, term.reason(exc)




def _print_install_plan(plan: InstallPlan) -> None:
    """Render the frozen choices, blast-radius ceilings, and postconditions."""
    selected_sources = plan.native_memory.selected
    frozen_workspace_configs = (
        dict(plan.refresh.workspace_configs)
        if plan.refresh is not None and plan.refresh.workspace_configs
        else {}
    )
    source_ceiling = sum(
        len(config.selection.files) for config in frozen_workspace_configs.values()
        if config is not None
    )
    rows: list[tuple[str, str]] = [
        ('steps', ' -> '.join(plan.nodes) if plan.nodes else '(none)'),
        (
            'models',
            f'{plan.runtime_config.config.embedder_model} / '
            f'{plan.runtime_config.config.reranker_model}',
        ),
        (
            'source ceiling',
            term.count(source_ceiling, 'approved file'),
        ),
        ('hosts', ', '.join(plan.setup_hosts) if plan.setup_hosts else '(none)'),
        (
            'host actions',
            term.count(plan.setup.write_count, 'file')
            if plan.setup is not None
            else '(none)',
        ),
        ('scope', 'user'),
        (
            'execution profile',
            # The preflight stage already showed the full notice; a table
            # cell gets its lead sentence so one row cannot swallow the
            # approval table.
            (
                plan.accelerator.notice
                or plan.accelerator.label or 'unavailable'
            ).partition('. ')[0],
        ),
        ('external memory', term.count(len(selected_sources), 'selected source')),
        ('workspace repair', plan.refresh.detail if plan.refresh is not None else '(skipped)'),
        (
            'template policy',
            'restore marked content; approve displayed unmarked replacements'
            if plan.options.refresh_templates
            else 'restore marked content; keep unmarked content for review',
        ),
        ('postconditions', 'Daecore start, then MCP initialize/tools/health, then doctor'),
    ]
    if plan.fs.finding is not None:
        rows.append(('filesystem advisory', f'acknowledge {plan.fs.finding.kind}'))
    if plan.orphan_manifest is not None:
        rows.append(('recovery bundle', 'retain marker until readiness is verified'))
    term.panel('Resolved plan', rows, stream=sys.stdout)
    if lines := install_review(plan):
        term.section('Document review', stream=sys.stdout)
        for line in lines:
            term.paragraph(line, stream=sys.stdout)


def _approve_install_plan(plan: InstallPlan) -> tuple[bool, int]:
    """Approve the frozen install intent; source selection has already occurred."""
    from daecore.approval import ApprovalStatus, approve_binary

    decision = approve_binary(
        prompt='Apply this resolved install plan?',
        assume_yes=plan.options.yes,
        dry_run=False,
        stream=sys.stderr,
    )
    if decision.approved:
        return True, 0
    if decision.detail:
        term.step(
            'fail',
            'Install approval refused',
            detail=decision.detail,
            stream=sys.stderr,
        )
    term.cancelled('the install plan was not applied', stream=sys.stderr)
    return False, 2 if decision.status == ApprovalStatus.REFUSED else 1


def _resolve_acceleration_plan() -> AcceleratorInstallPlan:
    """Resolve the execution profile this installation will establish.

    Deterministic release rules over one hardware snapshot; no benchmarking
    and no competing-runtime downloads. A resolution failure degrades to the
    CPU floor with a visible note — acceleration must never turn an otherwise
    valid installation into no installation — while an EXPLICIT unsupported
    override is a plan-time refusal.
    """
    from daecore.inference import profile as execution_profile

    requested, requested_source = 'auto', 'auto'
    hardware = None
    try:
        hardware = execution_profile.probe_hardware()
        recorded = execution_profile.load_state_strict()
        if (recorded is not None and recorded.requested_source == 'explicit'
                and recorded.pending is None and recorded.verification.get('result') == 'pass'
                and recorded.acceleration_unfinished is None):
            selected, requested, requested_source, reason = execution_profile.select_update_target(
                None, recorded, sys.executable,
            )
            resolution = execution_profile.Resolution(selected, reason)
        else:
            resolution = execution_profile.resolve_requested(requested, hardware)
    except execution_profile.ProfileNotSupported as exc:
        return AcceleratorInstallPlan(
            action='refused',
            requested_mode=requested,
            requested_source=requested_source,
            notice=str(exc),
            hardware=hardware,
        )
    except Exception as exc:  # noqa: BLE001 - degrade to the visible floor
        floor = execution_profile.FLOOR_PROFILE
        return AcceleratorInstallPlan(
            action='unfinished',
            requested_mode=requested,
            requested_source=requested_source,
            profile_id=floor.profile_id,
            mode=floor.mode,
            label=floor.label,
            selection_reason=f'resolution failed ({term.reason(exc)})',
            notice=(
                'execution-profile resolution failed '
                f'({term.reason(exc)}); installing on CPU'
            ),
            hardware=hardware,
        )
    profile = resolution.profile
    from daecore.daemon import runtime
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )
    from daecore.package_install import runtime_executable

    target = runtime.current_target()
    already = target is not None and verify_runtime_provider(
        runtime_install_plan(profile.mode),
        python_executable=str(runtime_executable(target, 'python')),
    )[0]
    action = 'record' if already else 'activate'
    notice = (
        f'{profile.label} profile ({resolution.reason}); '
        + (
            'the current runtime already serves it'
            if already
            else (
                'a matching runtime will be installed and verified'
                if profile.mode == 'cpu'
                else 'an accelerated runtime will be installed and verified'
            )
        )
    )
    return AcceleratorInstallPlan(
        action=action,
        requested_mode=requested,
        requested_source=requested_source,
        profile_id=profile.profile_id,
        mode=profile.mode,
        label=profile.label,
        selection_reason=resolution.reason,
        notice=notice,
        hardware=hardware,
    )


def _install_corpus_applicability(plan: InstallPlan) -> bool | None:
    """Classify whether this approved install owed a populated corpus index.
    """
    return plan.refresh.corpus_applicable if plan.refresh is not None else None


def _read_path_preimage(path: Path) -> tuple[bool, str | None, bytes | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return False, None, None
    return True, hashlib.sha256(payload).hexdigest(), payload


def _resolve_runtime_config_plan() -> RuntimeConfigPlan:
    """Freeze the config, model ids, and source globs used downstream.

    The runtime config comes only from the global configuration authority.
    """
    try:
        from daecore.config import (
            config_from_authority,
            load_authority,
        )
        from daecore.paths import home
        from daecore.workspace.registry import load_registry

        with term.suspend_live_output(stream=sys.stderr):
            document = load_authority('install')
            config = config_from_authority(
                document,
                home(),
                registry=load_registry(),
            )

        source_path = getattr(config, 'config_path', None)
        source_exists = False
        source_hash = None
        if source_path is not None:
            source_path = Path(source_path).resolve()
            source_exists, source_hash, authority_payload = _read_path_preimage(
                source_path
            )
            if not source_exists:
                raise OSError(f'resolved config disappeared: {source_path}')
        else:
            from daecore.config import (
                authority_config_path,
                packaged_authority_template_bytes,
            )

            source_path = authority_config_path().resolve()
            authority_payload = packaged_authority_template_bytes()

        from daecore.storage.index import model_policy

        model_policy.check_model_allowed(
            config.embedder_model,
            model_policy.ALLOWED_EMBEDDER_MODELS,
            'embedder',
        )
        model_policy.check_model_allowed(
            config.reranker_model,
            model_policy.ALLOWED_RERANKER_MODELS,
            'reranker',
        )
        return RuntimeConfigPlan(
            config=config,
            source_path=source_path,
            source_exists=source_exists,
            source_hash=source_hash,
            authority_payload=authority_payload,
            approved_postimage_hashes=tuple(dict.fromkeys(
                value
                for value in (
                    source_hash,
                    hashlib.sha256(authority_payload).hexdigest(),
                )
                if value is not None
            )),
        )
    except Exception as exc:  # noqa: BLE001 - config failure is a hard preflight
        return RuntimeConfigPlan(
            refusal=term.reason(exc),
        )


def _validate_runtime_config_plan(plan: RuntimeConfigPlan) -> str | None:
    if plan.refusal:
        return plan.refusal
    if plan.source_path is None:
        return 'approved runtime configuration has no authority path'
    try:
        from daecore.config import authority_config_path

        if authority_config_path().resolve() != plan.source_path:
            return 'the Daecore home changed after approval'
        exists, content_hash, _payload = _read_path_preimage(plan.source_path)
    except (OSError, RuntimeError) as exc:
        return f'could not validate runtime config: {exc}'
    approved_hashes = plan.approved_postimage_hashes or tuple(
        value for value in (plan.source_hash,) if value is not None
    )
    approved_states = {(plan.source_exists, plan.source_hash)} | {
        (True, content_hash) for content_hash in approved_hashes
    }
    if (exists, content_hash) not in approved_states:
        return f'{plan.source_path}: runtime config changed after approval'
    return None


def _refresh_install_plan_currentness(
    plan: RefreshInstallPlan,
) -> tuple[bool, str, bool | None]:
    """Prove whether install can skip a workspace rebuild without mutation.

    The proof is deliberately conservative: the serving generation must exist,
    its document contracts must match, and the workspace's current source bytes
    must match the file ledger under the current workspace policy. Any
    read or schema error resolves to a refresh, never to a false no-op.
    Only a proved current result also establishes whether sources are present.
    """
    config = plan.runtime_config.config
    if config is None:
        return False, 'runtime config is unavailable', None
    try:
        from contextlib import closing
        from datetime import UTC, datetime

        from daecore.config import load_authority, resolve_workspace_policy
        from daecore.retrieval import sweep
        from daecore.retrieval.build.ledger_candidate import CandidateWorkspace
        from daecore.retrieval.freshness import index_contracts_current
        from daecore.storage.index.connections import open_db_readonly
        from daecore.storage.index.pointer import resolve_index_path
        from daecore.workspace.registry import load_registry

        serving = resolve_index_path(Path(config.index_path))
        if not file_probe.path_exists(serving):
            return False, 'no serving index exists', None
        if not index_contracts_current(config):
            return False, 'serving index config or document contracts are stale', None
        registry = load_registry()
        if registry != plan.registry:
            return False, 'workspace registration changed', None
        indexable = False
        authority = load_authority('exact')
        with closing(open_db_readonly(serving, allow_wal=True, require_current_schema=True)) as conn:
            for entry in registry.enabled_workspaces():
                policy = resolve_workspace_policy(authority, entry.workspace_id)
                workspace = CandidateWorkspace.from_policy(config, entry, policy)
                survey = workspace.survey()
                if (entry.availability != 'available' or
                        not sweep.matches_survey(conn, workspace.workspace_id, workspace.root, policy, survey, datetime.now(UTC))):
                    return False, f'{entry.display_name}: sources changed or could not be verified', None
                indexable = indexable or bool(survey.files)
        return True, 'registered workspace indexes already match their sources and config', indexable
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return False, f'index currentness could not be proven: {term.reason(exc)}', None


# The models are part of Daecore: no agent is connected and no agent memory
# is synced until they pass their check, so an agent never reaches a Daecore
# that cannot search. An installation with an execution-profile record has
# passed that check before, so there a later setup keeps working on the
# agents' files whatever this run's check finds.
_FIRST_MODELS_GATE = ('setup', 'native-memory')
_INSTALL_NODE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    'filesystem': (),
    'native-memory': ('filesystem', 'models'),
    'models': ('filesystem',),
    'setup': ('filesystem', 'models'),
    'refresh': ('models',),
    'daemon+mcp': ('models', 'setup', 'refresh', 'native-memory'),
    'doctor': ('daemon+mcp',),
}


def refuse_user_site_install(flow=None) -> bool:
    """Refuse, before any change, a package from pip's per-user folder with no managed runtime.

    pip falls back there when the interpreter's own folder is not writable.
    Setup builds the managed runtime from an interpreter's own installation,
    so it cannot start from that copy. Returns whether setup must stop.
    """
    import site

    import daecore
    from daecore.daemon import runtime

    if not site.ENABLE_USER_SITE or runtime.current_target() is not None:
        return False
    if not Path(daecore.__file__).resolve().is_relative_to(Path(site.getusersitepackages()).resolve()):
        return False
    if flow is not None:
        flow.stage('preflight', 'Verifying the installed package', detail='refused')
    term.step(
        'fail',
        "Daecore was installed into Python's per-user folder",
        detail='setup cannot build its managed runtime from there; nothing was changed',
        fix=('run `pip uninstall daecore daecore-core`, then reinstall with `pipx install daecore` '
             'or `uv tool install daecore`'),
        stream=sys.stderr,
    )
    return True


def _measure_model_memory(config, accelerator_plan):
    """What the planned profile's models need in memory beside this device, or None when unknown."""
    from daecore.inference import profile as execution_profile
    from daecore.inference.model_preparation import processor_memory_need

    planned = None
    if accelerator_plan.action != 'unfinished' and accelerator_plan.profile_id:
        planned = execution_profile.get_profile(accelerator_plan.profile_id)
    try:
        return processor_memory_need(config, planned or execution_profile.FLOOR_PROFILE)
    except Exception:  # noqa: BLE001 - a reading that fails is no reason to refuse a device
        return None


def _check_model_memory(config, accelerator_plan, flow):
    """Compare what the models need in memory with this device, before any
    download. A device whose installed memory is below the models' own need
    is refused: no wait can help it. Free memory that is low right now is a
    warning only, because the model check waits for memory. Returns the
    reading for the screens, or None when the planned profile keeps both
    models off the processor or the device could not be read."""
    need = _measure_model_memory(config, accelerator_plan)
    if need is None:
        return None
    needed = term.format_bytes(need.needed_bytes)
    if need.device_too_small:
        flow.stage('preflight', 'Checking memory for the models', detail='refused')
        term.step(
            'fail',
            "This device does not have enough memory for Daecore's models",
            detail=(f'the models need about {needed} and this device has '
                    f'{term.format_bytes(need.installed_bytes)}; nothing was downloaded'),
            stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    if need.low_now:
        flow.stage('preflight', 'Checking memory for the models', detail='free memory is low')
        term.step(
            'warn',
            'Free memory is low for the model check',
            detail=(f'the models need about {needed} and {term.format_bytes(need.free_bytes)} is free now; '
                    'setup waits for memory at the check'),
            fix='close other programs that use memory',
            stream=sys.stdout,
        )
    else:
        flow.stage('preflight', 'Checking memory for the models', detail='passed')
    return need


def prepare_install(opts: InstallOptions, *, flow, wizard=None) -> InstallPlan:
    """Inspect and freeze one complete plan before any new approved mutation.

    Prior uninstall recovery belongs to the command before this interface.
    The returned source copies remain leased until application or plan.close().
    """
    if refuse_user_site_install(flow):
        raise InstallPreparationError(1)
    fs_plan = fs_safety._resolve_fs_install_plan(opts)
    if fs_plan.refusal:
        flow.stage('preflight', 'Verifying local storage', detail='refused')
        term.step(
            'fail',
            'Filesystem safety preflight refused install',
            detail=fs_plan.refusal.strip(),
            stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    flow.stage('preflight', 'Verifying local storage', detail='passed')
    # Adopt an orphaned memory bundle (from a prior `daecore uninstall`) BEFORE
    # provisioning. Discovery is not proof of completed recovery.
    orphan_manifest = native_memory._adopt_orphaned_bundle()
    try:
        memory_notice = native_memory._detect_and_report_memory_store(quiet=orphan_manifest is not None)
    except Exception as exc:  # noqa: BLE001 - safety preflight fails closed
        flow.stage('preflight', 'Verifying memory compatibility', detail='refused')
        term.step(
            'fail',
            'Memory-store detection failed',
            detail=f'{term.reason(exc)}; nothing was changed',
            stream=sys.stderr,
        )
        raise InstallPreparationError(1) from exc
    flow.stage('preflight', 'Verifying memory compatibility', detail='passed')

    runtime_config = _resolve_runtime_config_plan()
    if runtime_config.refusal:
        flow.stage('preflight', 'Validating runtime configuration', detail='refused')
        term.step(
            'fail', 'Runtime config preflight failed',
            detail=runtime_config.refusal, stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    flow.stage(
        'preflight',
        'Validating runtime configuration',
        detail=f'{runtime_config.config.embedder_model}; authority validated',
    )

    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(runtime_config.config.resources.gpu_reserve_mb)

    accelerator_plan = _resolve_acceleration_plan()
    if accelerator_plan.action == 'refused':
        flow.stage(
            'preflight',
            'Resolving execution profile',
            detail=accelerator_plan.notice or 'refused',
        )
        term.step(
            'fail',
            'Requested accelerator is not supported on this machine',
            detail=accelerator_plan.notice or '',
            stream=sys.stderr,
        )
        from daecore.inference.profile import PROFILE_STATE_REPAIR

        term.fix_hint(PROFILE_STATE_REPAIR, stream=sys.stderr)
        raise InstallPreparationError(2)
    flow.stage(
        'preflight',
        'Resolving execution profile',
        detail=accelerator_plan.notice or 'cpu profile',
    )
    model_memory = _check_model_memory(runtime_config.config, accelerator_plan, flow)
    if wizard is not None:
        measured = [model_memory]

        def measure_again():
            # The page's own key: read the device again, keeping the newest reading for the plan.
            measured[0] = _measure_model_memory(runtime_config.config, accelerator_plan)
            return measured[0]

        wizard.system(accelerator_plan, memory_notice, model_memory, remeasure=measure_again)
        model_memory = measured[0]

    if opts.interactive_host_selection:
        flow.stage(
            'resolved',
            'Selecting agent hosts',
            detail='space toggles selection · enter confirms',
        )
    setup_plan, setup_error = _resolve_setup_plan(
        opts, **({'select_hosts': wizard.hosts} if wizard is not None else {}),
    )
    if setup_error:
        flow.stage('preflight', 'Verifying agent configuration', detail='refused')
        term.step(
            'fail',
            'Setup preflight failed',
            detail=setup_error,
            stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    setup_hosts = setup_plan.selected_hosts if setup_plan is not None else ()

    from daecore.workspace.registry import load_registry

    registry = load_registry()
    native_plan = native_memory._resolve_native_memory_plan(
        opts, registry=registry,
        **({'select_sources': wizard.memory} if wizard is not None else {}),
    )
    refresh_plan = None
    if 'refresh' not in opts.skip:
        refresh_plan = _resolve_refresh_plan(runtime_config, registry)
    resolved_opts = replace(opts, host=setup_hosts)
    selected_steps = tuple(name for name in STEP_NAMES if name not in opts.skip)
    nodes: tuple[str, ...] = ('filesystem', 'native-memory')
    nodes += tuple(
        name
        for name in selected_steps
        if name != 'doctor'
    )
    nodes += ('daemon+mcp',)
    if 'doctor' in selected_steps:
        nodes += ('doctor',)
    from daecore.inference.profile import active_profile

    # The record is written only once the models pass their check.
    models_proven = active_profile().provenance == 'record'
    dependencies = _freeze_install_dependencies(nodes, models_proven=models_proven)
    from daecore.setup.record import record_path

    plan = InstallPlan(
        options=resolved_opts,
        fs=fs_plan,
        runtime_config=runtime_config,
        accelerator=accelerator_plan,
        native_memory=native_plan,
        orphan_manifest=orphan_manifest,
        setup=setup_plan,
        setup_hosts=setup_hosts,
        refresh=refresh_plan,
        nodes=nodes,
        dependencies=dependencies,
        existing_setup=file_probe.path_is_file(record_path()) and orphan_manifest is None,
        models_proven=models_proven,
        model_memory=model_memory,
    )
    return plan


def install_review(plan):
    """Preview just the workspaces this setup is about to refresh. Setup never registers its launch folder."""
    from daecore.config import parse_authority_document, resolve_workspace_policy
    from daecore.workspace.intake import intake_review_lines, review_intake

    refresh = plan.refresh
    if refresh is None or plan.options.yes or not sys.stdin.isatty():
        return ()
    if not refresh.registry.enabled_workspaces():
        return ('When you add your first workspace, daecore add lets you review suggested exclusions before indexing.',)
    if refresh.action != 'refresh':
        return ()
    if stale := _validate_runtime_config_plan(refresh.runtime_config):
        return (f'Workspace preview unavailable: {stale}',)
    authority = parse_authority_document(refresh.runtime_config.authority_payload, source=refresh.runtime_config.source_path)
    lines = []
    for wsid, approval in refresh.workspace_configs:
        if approval is None or not approval.selection.files:
            continue
        entry = refresh.registry.get(wsid)
        report = review_intake(approval, entry, resolve_workspace_policy(authority, wsid))
        lines.extend((entry.display_name, *intake_review_lines(report)))
        lines.extend(f"Suggested ignore line: {g['ignore_line']}" for g in report['groups'] if g['ignore_line'])
    return tuple(lines)


def _resolve_refresh_plan(runtime_config, registry):
    """Reuse current generations; freeze every enabled source before approving repair."""
    from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
    from daecore.storage.index.pointer import resolve_index_path

    plan = RefreshInstallPlan(runtime_config=runtime_config, registry=registry)
    entries = registry.enabled_workspaces()
    if not entries:
        return replace(plan, action='no-work', detail='no enabled workspaces to repair', corpus_applicable=False)
    current, detail, indexable = _refresh_install_plan_currentness(plan)
    if current:
        return replace(plan, action='skip-current', detail=detail, corpus_applicable=indexable)
    try:
        with term.task('Reviewing registered workspace sources', stream=sys.stderr):
            frozen = resolve_frozen_refresh_inputs(
                registry, tuple(entry.workspace_id for entry in entries),
                embedder_model=runtime_config.config.embedder_model,
                authority_payload=runtime_config.authority_payload,
            )
    except Exception as exc:
        term.step('fail', 'Workspace repair could not be planned', detail=str(exc), stream=sys.stderr)
        raise InstallPreparationError(1) from exc
    try:
        missing = [registry.get(key).display_name for key, config in frozen.workspace_configs.items()
                   if config is None]
        indexable = any(approved.selection.files for approved in frozen.workspace_configs.values() if approved is not None)
        action = 'refresh'
        if missing:
            action = 'unavailable'
            detail = 'repair blocked by unavailable workspaces: ' + ', '.join(missing) + '; existing index retained'
            indexable = None
        elif not indexable and not file_probe.path_exists(resolve_index_path(runtime_config.config.index_path)):
            action, detail = 'no-work', 'no indexable content or previous index'
        return replace(plan, action=action, detail=detail, corpus_applicable=indexable,
                       workspace_configs=tuple(frozen.workspace_configs.items()), frozen_inputs=frozen)
    except BaseException:
        frozen.cleanup()
        raise
