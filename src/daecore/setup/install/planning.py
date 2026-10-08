"""Install plan resolution: dependency freezing, step plan builders, validation."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import daecore.setup.install.fs_safety as fs_safety
import daecore.setup.install.native_memory as native_memory
from daecore import term
from daecore.setup.install.types import (
    STEP_NAMES,
    AcceleratorInstallPlan,
    InstallOptions,
    InstallPlan,
    InstallPreparationError,
    NativeMemoryPlan,
    RefreshInstallPlan,
    RuntimeConfigPlan,
    StepResult,
    WorkspaceIntakePlan,
)


def _freeze_install_dependencies(
    nodes: tuple[str, ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Freeze only edges whose endpoints exist in this selected plan."""
    selected = set(nodes)
    return tuple(
        (
            node,
            tuple(
                dependency
                for dependency in _INSTALL_NODE_DEPENDENCIES.get(node, ())
                if dependency in selected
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
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (approved_preserves, unsafe_refusals) for selected host files."""
    if setup_plan is None:
        return (), ()
    from daecore.setup.merge.types import MergeAction

    preserved: list[str] = []
    refused: list[str] = []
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
            elif (
                action is MergeAction.CUSTOMIZED
                and not (
                    setup_plan.options.refresh_templates
                    or setup_plan.options.force
                )
            ):
                preserved.append(target)
    return tuple(preserved), tuple(refused)


def _resolve_setup_plan(opts: InstallOptions) -> tuple[Any | None, str | None]:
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
        setup_config = build_setup_config(
            authority.raw.get('setup') or {},
            approval_source=authority.path or Path('daecore.toml'),
        )

        resolved = resolve_setup_plan(
            CliOptions(
                hosts=opts.host,
                plan_file=opts.plan_file,
                yes=True,
                force=False,
                refresh_templates=opts.refresh_templates,
                check=False,
                emit_plan=False,
                interactive=opts.interactive_host_selection,
                prompt_on_tty=False,
                allow_editable_runtime=opts.allow_editable_runtime,
            ),
            connected=True,
            setup_config=setup_config,
        )
        if isinstance(resolved, int):
            return None, f'setup plan resolution exited {resolved}'
        return resolved, None
    except Exception as exc:  # noqa: BLE001 - preflight becomes a refusal
        return None, f'{type(exc).__name__}: {exc}'




def _print_install_plan(plan: InstallPlan) -> None:
    """Render the frozen choices, blast-radius ceilings, and postconditions."""
    selected_sources = plan.native_memory.selected
    frozen_workspace_configs = (
        dict(plan.refresh.workspace_configs)
        if plan.refresh is not None and plan.refresh.workspace_configs
        else {}
    )
    source_ceiling = sum(
        len(config.sources) for config in frozen_workspace_configs.values()
        if config is not None
    )
    if not frozen_workspace_configs:
        source_ceiling = len(
            tuple(
                getattr(plan.workspace_intake.declared_config, 'sources', ())
                or ()
            )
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
            f'{source_ceiling} approved workspace source(s)',
        ),
        ('hosts', ', '.join(plan.setup_hosts) if plan.setup_hosts else '(none)'),
        (
            'host actions',
            f'{plan.setup.write_count} concrete target(s)'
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
                or 'not established (models step skipped)'
            ).partition('. ')[0],
        ),
        ('native memory', f'{len(selected_sources)} selected source(s)'),
        (
            'workspace intake',
            f'{plan.workspace_intake.status}: {plan.workspace_intake.detail}',
        ),
        (
            'refresh target',
            (
                f'{plan.refresh.workspace_id} ({plan.refresh.root}); '
                f'{plan.refresh.action}: {plan.refresh.detail}'
                if plan.refresh is not None
                else '(skipped)'
            ),
        ),
        (
            'template policy',
            'approve displayed managed replacements'
            if plan.options.refresh_templates
            else 'preserve customized managed regions',
        ),
        ('postconditions', 'guarded daemon -> MCP initialize/tools/health -> doctor'),
    ]
    if plan.fs.finding is not None:
        rows.append(('filesystem advisory', f'acknowledge {plan.fs.finding.kind}'))
    if plan.orphan_manifest is not None:
        rows.append(('recovery bundle', 'retain marker until readiness is verified'))
    term.panel('resolved plan', rows, stream=sys.stdout)


def _approve_install_plan(plan: InstallPlan) -> tuple[bool, int]:
    """Approve the frozen install intent; source selection has already occurred."""
    from daecore.cli.approval import ApprovalStatus, approve_binary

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
            'install approval refused',
            detail=decision.detail,
            stream=sys.stderr,
        )
    term.aborted(
        'install aborted; no planned mutation was applied.',
        stream=sys.stderr,
    )
    return False, 2 if decision.status == ApprovalStatus.REFUSED else 1


def _resolve_acceleration_plan(options) -> AcceleratorInstallPlan:
    """Resolve the execution profile this installation will establish.

    Deterministic release rules over one hardware snapshot; no benchmarking
    and no competing-runtime downloads. A resolution failure degrades to the
    CPU floor with a visible note — acceleration must never turn an otherwise
    valid installation into no installation — while an EXPLICIT unsupported
    override is a plan-time refusal.
    """
    from daecore.inference import profile as execution_profile

    requested = str(getattr(options, 'accelerator', 'auto') or 'auto')
    requested_source = 'auto' if requested == 'auto' else 'explicit'
    try:
        resolution = execution_profile.resolve_requested(requested)
    except execution_profile.ProfileNotSupported as exc:
        return AcceleratorInstallPlan(
            action='refused',
            requested_mode=requested,
            requested_source=requested_source,
            notice=str(exc),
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
            selection_reason=f'resolution failed ({type(exc).__name__}: {exc})',
            notice=(
                'execution-profile resolution failed '
                f'({type(exc).__name__}: {exc}); installing on CPU'
            ),
        )
    profile = resolution.profile
    from daecore.inference.accelerator import (
        runtime_install_plan,
        verify_runtime_provider,
    )

    already, _detail = verify_runtime_provider(
        runtime_install_plan(profile.mode),
    )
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
    )


def _install_corpus_applicability(plan: InstallPlan) -> bool | None:
    """Classify whether this approved install owed a populated corpus index.
    """
    if plan.workspace_intake.indexable is False:
        return False
    status = plan.workspace_intake.status
    if status in {'skipped', 'error'}:
        return None
    return True


def _read_path_preimage(path: Path) -> tuple[bool, str | None, bytes | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return False, None, None
    return True, hashlib.sha256(payload).hexdigest(), payload


def _resolve_runtime_config_plan(
    opts: InstallOptions,
) -> RuntimeConfigPlan:
    """Freeze the config, model ids, and source globs used downstream.

    The runtime config is the global configuration authority. A leftover
    repository ``daecore.toml`` is refused at first intake and never
    redirects this resolution.
    """
    try:
        from daecore.config import (
            config_from_authority,
            load_authority,
        )
        from daecore.workspace.registry import load_registry

        with term.suspend_live_output(stream=sys.stderr):
            document = load_authority('install')
            config = config_from_authority(
                document,
                opts.project_root,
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
            refusal=f'{type(exc).__name__}: {exc}',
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


def _resolve_workspace_intake_plan(opts: InstallOptions) -> WorkspaceIntakePlan:
    """Resolve workspace identity and indexability without registering it."""
    root = opts.project_root
    # Leftover repository-local files are refused, not imported. The path is
    # kept so apply can prove they remained absent after approval.
    config_path = root / 'daecore.toml'
    from daecore.workspace.identity import (
        WorkspaceIdentity,
        default_display_name,
        describe_root,
        mint_workspace_id,
        normalize_root,
    )
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from daecore.workspace.scope import display_label, workspace_at_root

    existing = load_registry()
    registered = workspace_at_root(existing, root)
    if registered is not None:
        return WorkspaceIntakePlan(
            'already-registered',
            root,
            f'{display_label(registered, existing)} ({registered.root_path})',
            registry=existing,
        )

    # Mint ONCE, here, and carry it through approval and apply. Re-deriving at
    # apply time would produce a different identity for the same approved plan.
    resolved_root = normalize_root(root)
    identity = WorkspaceIdentity(
        workspace_id=mint_workspace_id(
            {w.workspace_id for w in existing.workspaces}
        ),
        display_name=default_display_name(resolved_root),
        root_path=str(resolved_root),
        provenance=describe_root(resolved_root),
    )

    def entry() -> WorkspaceEntry:
        from daecore.workspace.filesystem import root_identity

        return WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            added_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            root_identity=root_identity(resolved_root),
        )

    leftover = [
        name
        for name in ('daecore.toml', '.daecoreignore')
        if (root / name).exists()
    ]
    if leftover:
        return WorkspaceIntakePlan(
            'error',
            root,
            'repository-local source configuration is no longer read: '
            + ', '.join(leftover)
            + '; remove or archive those files, then rerun `daecore install`',
        )
    # Leftover files were refused. They must stay absent through apply.
    config_exists, config_hash, _config_payload = _read_path_preimage(config_path)
    ignore_path = root / '.daecoreignore'
    ignore_exists, ignore_hash, _ignore_payload = _read_path_preimage(ignore_path)
    declared_config = None
    from daecore.admission.cascade import classify_workspace
    from daecore.admission.prototypes import admission_bands
    from daecore.cli.absorb_commands import prospective_workspace_policy
    from daecore.config import load_authority
    from daecore.storage.index.model_policy import EMBED_MODEL

    try:
        policy = prospective_workspace_policy(
            load_authority('install'),
            identity.workspace_id,
            (),
            None,
            ignore_patterns=(),
        )
        report = classify_workspace(
            root,
            bands=admission_bands(EMBED_MODEL),
            embed_fn=None,
            ignore_rules=policy.ignore_rules,
            policy_hash=policy.policy_hash,
        )
    except Exception as exc:  # noqa: BLE001 - discovery failure becomes the plan's error
        return WorkspaceIntakePlan(
            'error',
            root,
            f'convention discovery failed: {exc}',
        )
    indexable = bool(report.admitted)
    new_entry = entry()
    from daecore.cli.absorb_commands import preview_workspace_intake
    from daecore.workspace.registry import project_registry_with_entry

    projected_registry, new_entry = project_registry_with_entry(existing, new_entry)
    try:
        preview = preview_workspace_intake(
            new_entry,
            declared_config=declared_config,
            registry=projected_registry,
            ignore_patterns=(),
        )
    except Exception as exc:  # noqa: BLE001 - postimage must be approval-safe
        return WorkspaceIntakePlan(
            'error', root, f'workspace intake postimage is invalid: {exc}',
        )
    return WorkspaceIntakePlan(
        'register',
        root,
        (
            f'{identity.workspace_id} ({identity.display_name})'
            if indexable
            else (
                f'{identity.workspace_id} ({identity.display_name}); '
                'no indexable docs yet'
            )
        ),
        new_entry,
        registry=existing,
        declared_config=declared_config,
        ignore_patterns=(),
        config_path=config_path,
        config_exists=config_exists,
        config_hash=config_hash,
        ignore_path=ignore_path,
        ignore_exists=ignore_exists,
        ignore_hash=ignore_hash,
        authority_existed=preview.authority_existed,
        authority_hash=preview.authority_sha256,
        projected_authority_payload=preview.payload,
        indexable=indexable,
    )


def _validate_workspace_intake_plan(plan: WorkspaceIntakePlan) -> str | None:
    """Verify every approved intake input and required absence before writing."""
    if plan.status in {'register', 'already-registered'}:
        from daecore.workspace.registry import load_registry

        try:
            if plan.registry is None or load_registry() != plan.registry:
                return 'workspace registry changed after approval'
        except (OSError, ValueError) as exc:
            return f'could not validate workspace registry: {exc}'
    if plan.status != 'register':
        return None
    for label, path, expected_exists, expected_hash in (
        ('daecore.toml', plan.config_path, plan.config_exists, plan.config_hash),
        (
            '.daecoreignore', plan.ignore_path,
            plan.ignore_exists, plan.ignore_hash,
        ),
    ):
        if path is None:
            continue
        try:
            exists, content_hash, _payload = _read_path_preimage(path)
        except OSError as exc:
            return f'could not validate {label}: {exc}'
        if exists != expected_exists or content_hash != expected_hash:
            return f'{path}: {label} changed after approval'

    from daecore.config import authority_config_path

    authority = authority_config_path()
    try:
        exists, content_hash, _payload = _read_path_preimage(authority)
    except OSError as exc:
        return f'could not validate configuration authority: {exc}'
    if exists != plan.authority_existed or content_hash != plan.authority_hash:
        return f'{authority}: configuration authority changed after approval'
    return None


def _refresh_install_plan_currentness(
    plan: RefreshInstallPlan,
) -> tuple[bool, str, bool | None]:
    """Prove whether install can skip a workspace rebuild without mutation.

    The proof is deliberately conservative: the serving generation must exist,
    its config/timestamp freshness check must pass, and this workspace's stored
    corpus source-path set must exactly match the currently resolved set. Any
    read or schema error resolves to a refresh, never to a false no-op.
    Only a proved current result also establishes whether sources are present.
    """
    config = plan.runtime_config.config
    if config is None:
        return False, 'runtime config is unavailable', None
    if plan.workspace_id is None:
        return False, 'no workspace was approved for refresh', None
    try:
        from daecore.retrieval.build.discovery import (
            discovery_candidate_inventory,
            ws_discovery_inventory_key,
        )
        from daecore.retrieval.freshness import (
            current_source_file_map,
            index_is_stale,
            indexed_at_threshold,
        )
        from daecore.retrieval.workspace_resolution import resolve_workspace_config
        from daecore.storage.index import connections, metadata
        from daecore.storage.index.pointer import resolve_index_path
        from daecore.workspace.registry import load_registry

        serving = resolve_index_path(Path(config.index_path))
        if not serving.exists():
            return False, 'no serving index exists', None
        if index_is_stale(config):
            return False, 'serving index config or source timestamps are stale', None
        registry = load_registry()
        entry = registry.get(plan.workspace_id) if registry is not None else None
        if entry is None:
            return False, 'workspace is not registered', None
        workspace_config = resolve_workspace_config(
            entry,
            embedder_model=config.embedder_model,
            embed_for_admission=False,
            manifest_index_path=serving,
        )
        if workspace_config is None:
            return False, 'workspace source set could not be resolved', None
        current_file_map = current_source_file_map(workspace_config)
        current_paths = set(current_file_map)
        # Install runs beside a serving daemon, whose WAL is live. Read the
        # committed snapshot; the forensic default would refuse it, and the
        # proof would fail for as long as the daemon is up.
        conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
        try:
            indexed_at = indexed_at_threshold(conn)
            rows = conn.execute(
                "SELECT DISTINCT source_path FROM chunks "
                "WHERE memory_id IS NULL "
                "AND invalid_at IS NULL AND workspace_id = ? "
                "AND source_path IS NOT NULL AND source_path <> ''",
                (plan.workspace_id,),
            ).fetchall()
            stored_discovery_inventory = (
                metadata.get_meta(
                    conn,
                    ws_discovery_inventory_key(plan.workspace_id),
                )
                if bool(getattr(
                    getattr(workspace_config, 'discovery', None),
                    'cascade',
                    False,
                ))
                else None
            )
        finally:
            conn.close()
        if indexed_at is None:
            return False, 'serving index freshness timestamp is unavailable', None
        indexed_paths = {str(row['source_path']) for row in rows}
        added = current_paths - indexed_paths
        removed = indexed_paths - current_paths
        if added or removed:
            return False, (
                f'workspace source set changed '
                f'(added={len(added)}, removed={len(removed)})'
            ), None
        modified = 0
        for path in current_file_map.values():
            try:
                if path.stat().st_mtime > indexed_at:
                    modified += 1
            except OSError:
                return False, f'workspace source could not be revalidated: {path}', None
        if modified:
            return False, f'{modified} workspace source file(s) changed after indexing', None
        discovery_changed, discovery_detail = _new_discovery_inputs_since_indexed(
            workspace_config,
            stored_inventory=stored_discovery_inventory,
            inventory_fn=discovery_candidate_inventory,
        )
        if discovery_changed:
            return False, discovery_detail, None
        return True, 'serving index already matches sources and config', bool(current_paths)
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return False, f'index currentness could not be proven: {type(exc).__name__}: {exc}', None


def _new_discovery_inputs_since_indexed(
    workspace_config,
    *,
    stored_inventory: str | None,
    inventory_fn,
) -> tuple[bool, str]:
    """Compare the live walker inputs with the build-persisted exact inventory.

    The serving generation's source manifest is the authoritative, exact set
    that build-time admission selected. Re-running embed-gated admission during
    install planning would load models and may populate the persistent prototype
    cache before approval. The candidate inventory is captured before Stage-2,
    so stable rejected inputs remain a no-op while added, removed, or
    content-changed candidates force authoritative admission regardless of
    their preserved mtimes.
    """
    discovery = getattr(workspace_config, 'discovery', None)
    if not bool(getattr(discovery, 'cascade', False)):
        return False, ''
    try:
        stored = json.loads(stored_inventory) if stored_inventory else None
    except (TypeError, ValueError):
        stored = None
    if (
        not isinstance(stored, dict)
        or stored.get('schema_version') != 2
        or stored.get('complete') is not True
        or not isinstance(stored.get('candidates'), list)
    ):
        return True, 'workspace discovery candidate inventory is unavailable'
    try:
        current = inventory_fn(workspace_config)
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return True, (
            'workspace discovery candidate inventory could not be revalidated: '
            f'{type(exc).__name__}: {exc}'
        )
    if current.get('ignore_sha256') != stored.get('ignore_sha256'):
        return True, 'workspace ignore policy changed after indexing'
    if (
        current.get('schema_version') != 2
        or current.get('complete') is not True
        or not isinstance(current.get('candidates'), list)
    ):
        return True, 'workspace discovery candidate inventory could not be proven complete'
    try:
        stored_candidates = {
            str(item['path']): str(item['sha256'])
            for item in stored['candidates']
        }
        current_candidates = {
            str(item['path']): str(item['sha256'])
            for item in current['candidates']
        }
    except (KeyError, TypeError, ValueError):
        return True, 'workspace discovery candidate inventory is unavailable'
    added = current_candidates.keys() - stored_candidates.keys()
    removed = stored_candidates.keys() - current_candidates.keys()
    content_changed = sum(
        stored_candidates[path] != current_candidates[path]
        for path in stored_candidates.keys() & current_candidates.keys()
    )
    if added or removed or content_changed:
        detail = f'added={len(added)}, removed={len(removed)}'
        if content_changed:
            detail += f', content={content_changed}'
        return True, (
            'workspace discovery candidate inventory changed '
            f'({detail})'
        )
    return False, ''


_INSTALL_NODE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    'filesystem': (),
    'native-memory': ('filesystem',),
    'models': ('filesystem',),
    'setup': ('filesystem',),
    'absorb': ('filesystem',),
    'refresh': ('models', 'absorb'),
    'daemon+mcp': ('models', 'setup', 'absorb', 'refresh', 'native-memory'),
    'doctor': ('daemon+mcp',),
}


def prepare_install(opts: InstallOptions, *, flow) -> InstallPlan:
    """Inspect and freeze one complete plan before any new approved mutation.

    Prior uninstall recovery belongs to the command before this interface.
    The returned source copies remain leased until application or plan.close().
    """
    fs_plan = fs_safety._resolve_fs_install_plan(opts)
    if fs_plan.refusal:
        flow.stage('preflight', 'Checking filesystem safety', detail='refused')
        term.step(
            'fail',
            'filesystem safety preflight refused install',
            detail=fs_plan.refusal.strip(),
            stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    flow.stage('preflight', 'Checking filesystem safety', detail='passed')
    # Adopt an orphaned memory bundle (from a prior `daecore uninstall`) BEFORE
    # provisioning. Suppress the ordinary presence banner once adoption has
    # already announced the restore.
    orphan_manifest = native_memory._adopt_orphaned_bundle()
    try:
        native_memory._detect_and_report_memory_store(quiet=orphan_manifest is not None)
    except Exception as exc:  # noqa: BLE001 - safety preflight fails closed
        flow.stage('preflight', 'Checking memory-store compatibility', detail='refused')
        term.step(
            'fail',
            'memory-store detection failed',
            detail=f'{type(exc).__name__}: {exc}; nothing was changed',
            stream=sys.stderr,
        )
        raise InstallPreparationError(1) from exc
    flow.stage('preflight', 'Checking memory-store compatibility', detail='passed')

    runtime_config = _resolve_runtime_config_plan(opts)
    if runtime_config.refusal:
        flow.stage('preflight', 'Validating runtime configuration', detail='refused')
        term.step(
            'fail', 'runtime config preflight failed',
            detail=runtime_config.refusal, stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    flow.stage(
        'preflight',
        'Validating runtime configuration',
        detail=f'{runtime_config.config.embedder_model}; authority validated',
    )

    # Resolve the execution profile only when the models lane is selected.
    # The approval preview covers the later side-by-side transition too.
    accelerator_needed = 'models' if 'models' not in opts.skip else None
    accelerator_plan = (
        _resolve_acceleration_plan(opts)
        if accelerator_needed is not None
        else AcceleratorInstallPlan()
    )
    if accelerator_plan.action == 'refused':
        flow.stage(
            'preflight',
            'Resolving execution profile',
            detail=accelerator_plan.notice or 'refused',
        )
        term.step(
            'fail',
            'requested accelerator is not supported on this machine',
            detail=accelerator_plan.notice or '',
            stream=sys.stderr,
        )
        term.fix_hint('daecore install --accelerator auto', stream=sys.stderr)
        raise InstallPreparationError(2)
    flow.stage(
        'preflight',
        'Resolving execution profile',
        detail=accelerator_plan.notice or 'cpu profile',
    )

    if opts.interactive_host_selection:
        flow.stage(
            'resolved',
            'Selecting agent hosts',
            detail='space toggles selection · enter confirms',
        )
    setup_plan, setup_error = _resolve_setup_plan(opts)
    if setup_error:
        flow.stage('preflight', 'Checking host setup', detail='refused')
        term.step(
            'fail',
            'setup preflight failed',
            detail=setup_error,
            stream=sys.stderr,
        )
        raise InstallPreparationError(1)
    setup_hosts = setup_plan.selected_hosts if setup_plan is not None else ()

    workspace_plan = (
        WorkspaceIntakePlan('skipped', opts.project_root, '--skip flag')
        if 'absorb' in opts.skip
        else _resolve_workspace_intake_plan(opts)
    )
    # Native source selection is intentionally separate from binary approval.
    # It resolves against the prospective registry but stays read-only until
    # the whole plan below is approved.
    native_registry = workspace_plan.registry
    if workspace_plan.status == 'register' and workspace_plan.entry is not None:
        from daecore.workspace.registry import project_registry_with_entry

        native_registry, _ = project_registry_with_entry(
            workspace_plan.registry,
            workspace_plan.entry,
        )
    native_plan = (
        NativeMemoryPlan()
        if workspace_plan.status == 'error'
        else native_memory._resolve_native_memory_plan(opts, registry=native_registry)
    )
    if (
        workspace_plan.status == 'register'
        and workspace_plan.projected_authority_payload is not None
    ):
        import hashlib

        base_payload = runtime_config.authority_payload
        if base_payload is None:
            flow.stage(
                'preflight',
                'Checking configuration authority',
                detail='refused',
            )
            term.step(
                'fail',
                'configuration authority preflight failed',
                detail='approved base authority bytes are unavailable',
                stream=sys.stderr,
            )
            raise InstallPreparationError(1)
        projected_hash = hashlib.sha256(
            workspace_plan.projected_authority_payload
        ).hexdigest()
        base_hash = hashlib.sha256(base_payload).hexdigest()
        runtime_config = replace(
            runtime_config,
            approved_postimage_hashes=tuple(dict.fromkeys((
                *runtime_config.approved_postimage_hashes,
                base_hash,
                projected_hash,
            ))),
        )
        workspace_plan = replace(
            workspace_plan,
            intake_authority_existed=True,
            intake_authority_hash=(
                workspace_plan.authority_hash
                if workspace_plan.authority_existed
                else base_hash
            ),
        )
    refresh_plan = None
    if 'refresh' not in opts.skip:
        from daecore.workspace.registry import load_registry as _load_registry
        from daecore.workspace.scope import workspace_at_root as _at_root

        # The refresh leg targets exactly the workspace this install will
        # register (or the one already registered at this root). Identity comes
        # from the intake plan rather than from a second derivation, so approval
        # and apply name the same workspace.
        _registered = _at_root(_load_registry(), opts.project_root)
        refresh_workspace_id = (
            _registered.workspace_id if _registered is not None
            else (
                workspace_plan.entry.workspace_id
                if (
                    workspace_plan.entry is not None
                    and workspace_plan.indexable is not False
                )
                else None
            )
        )
        refresh_plan = RefreshInstallPlan(
            root=opts.project_root,
            workspace_id=refresh_workspace_id,
            runtime_config=runtime_config,
        )
        refresh_current, refresh_detail, current_indexable = _refresh_install_plan_currentness(
            refresh_plan,
        )
        if current_indexable is not None:
            workspace_plan = replace(workspace_plan, indexable=current_indexable)
        refresh_plan = replace(
            refresh_plan,
            action='skip-current' if refresh_current else 'refresh',
            detail=refresh_detail,
        )
        if refresh_plan.action == 'refresh':
            from daecore.retrieval.build.workspace_build import workspace_refresh_requires_global
            from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
            from daecore.workspace.registry import Registry, load_registry

            registry = load_registry()
            intake_entry = workspace_plan.entry
            if (
                intake_entry is not None
                and workspace_plan.status == 'register'
                and registry.get(intake_entry.workspace_id) is None
            ):
                registry = Registry(
                    workspaces=(*registry.workspaces, intake_entry),
                    registry_version=registry.registry_version,
                )
            target_entry = (
                registry.get(refresh_plan.workspace_id)
                if refresh_plan.workspace_id is not None
                else None
            )
            if target_entry is not None:
                projected_config = _runtime_config_for_registry(runtime_config, registry)
                global_build = workspace_refresh_requires_global(
                    projected_config,
                    registry,
                    refresh_plan.workspace_id,
                )
                if not global_build and target_entry.disabled:
                    # A scoped refresh for a disabled workspace would be
                    # refused by the build core; skip the refresh leg rather
                    # than freeze a root the operator turned off. (The
                    # dispatch fence normally refuses earlier via the mirror;
                    # this covers mirror drift. A due GLOBAL rebuild still
                    # runs below — its enabled-only freeze excludes the
                    # disabled target on its own.)
                    term.step(
                        'skip',
                        'index refresh skipped',
                        detail=(
                            f'workspace {target_entry.display_name} is '
                            f'disabled — re-enable with `daecore enable '
                            f'{target_entry.display_name}` and run '
                            f'`daecore refresh`'
                        ),
                        stream=sys.stderr,
                    )
                    target_entry = None
            if target_entry is not None:
                # A global refresh freezes sources for ENABLED workspaces only:
                # the build excludes disabled ones, and resolving a disabled
                # (possibly broken or unplugged) root here would walk it — and
                # fail the whole install — for a workspace that contributes
                # nothing to the published generation.
                workspace_ids = tuple(
                    entry.workspace_id
                    for entry in (
                        registry.enabled_workspaces()
                        if global_build
                        else (target_entry,)
                    )
                )
                try:
                    with term.task(
                        'Freezing approved refresh sources',
                        stream=sys.stderr,
                    ):
                        frozen_inputs = resolve_frozen_refresh_inputs(
                            registry,
                            workspace_ids,
                            embedder_model=projected_config.embedder_model,
                            authority_payload=(
                                workspace_plan.projected_authority_payload
                                if workspace_plan.status == 'register'
                                else runtime_config.authority_payload
                            ),
                        )
                except Exception as exc:  # noqa: BLE001 - approval must fail closed
                    flow.stage(
                        'preflight',
                        'Verifying refresh source snapshot',
                        detail='refused',
                    )
                    term.step(
                        'fail',
                        'refresh source snapshot failed',
                        detail=f'{type(exc).__name__}: {exc}',
                        stream=sys.stderr,
                    )
                    raise InstallPreparationError(1) from exc
                source_stores = tuple(
                    config.discovery_content_snapshot_store
                    for config in frozen_inputs.workspace_configs.values()
                    if config is not None
                )
                if any(store is None or not store.has_source_plan for store in source_stores):
                    frozen_inputs.cleanup()
                    term.step('fail', 'approved workspace source snapshot is incomplete', stream=sys.stderr)
                    raise InstallPreparationError(1)
                workspace_plan = replace(workspace_plan, indexable=any(store.source_inventory for store in source_stores))
                refresh_plan = replace(
                    refresh_plan,
                    registry=registry,
                    workspace_configs=tuple(frozen_inputs.workspace_configs.items()),
                    frozen_inputs=frozen_inputs,
                    build_mode='global' if global_build else 'scoped',
                    detail=(
                        f'{refresh_plan.detail}; frozen {len(workspace_ids)} '
                        f'workspace source plan(s)'
                    ),
                )
    if refresh_plan is not None and workspace_plan.indexable is False:
        from daecore.storage.index.pointer import resolve_index_path

        if not resolve_index_path(runtime_config.config.index_path).exists():
            refresh_plan = replace(refresh_plan, workspace_id=None, detail='no indexable content or previous index')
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
    dependencies = _freeze_install_dependencies(nodes)
    plan = InstallPlan(
        options=resolved_opts,
        fs=fs_plan,
        runtime_config=runtime_config,
        accelerator=accelerator_plan,
        native_memory=native_plan,
        orphan_manifest=orphan_manifest,
        setup=setup_plan,
        setup_hosts=setup_hosts,
        workspace_intake=workspace_plan,
        refresh=refresh_plan,
        nodes=nodes,
        dependencies=dependencies,
    )
    return plan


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
    from daecore.config import registry_signature
    from daecore.storage.index.model_policy import DEFAULT_RERANKER_MODEL

    signature = registry_signature(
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
