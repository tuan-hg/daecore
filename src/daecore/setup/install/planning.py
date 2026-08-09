"""Install plan resolution: dependency freezing, step plan builders, validation.

Sibling module of :mod:`daecore.setup.install`. The facade re-exports every
name defined here, and bodies resolve patchable collaborators back through
``daecore.setup.install`` at call time, so patches applied to the facade
keep reaching the moved implementations.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import envconf, term

if TYPE_CHECKING:
    from daecore.setup.install import (
        AcceleratorInstallPlan,
        DriftAuditPlan,
        InitInstallPlan,
        InstallOptions,
        InstallPlan,
        RefreshInstallPlan,
        RuntimeConfigPlan,
        StepResult,
        WorkspaceIntakePlan,
    )


def _freeze_install_dependencies(
    nodes: tuple[str, ...],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Freeze only edges whose endpoints exist in this selected plan."""
    import daecore.setup.install as _install
    selected = set(nodes)
    return tuple(
        (
            node,
            tuple(
                dependency
                for dependency in _install._INSTALL_NODE_DEPENDENCIES.get(node, ())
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
        if observed.get(dependency) != 'ok'
    )


def _install_setup_unmet_postconditions(
    setup_plan: Any | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return (approved_preserves, unsafe_refusals) for selected host files."""
    if setup_plan is None:
        return (), ()
    from daecore.setup.merge import MergeAction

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
    """Freeze install-time setup targets, payloads, relay, and migration actions."""
    if 'setup' in opts.skip:
        return None, None
    try:
        from daecore.setup.cli import (
            CliOptions,
            resolve_setup_plan,
        )

        resolved = resolve_setup_plan(
            CliOptions(
                hosts=opts.host,
                plan_file=opts.plan_file,
                dry_run=False,
                yes=True,
                force=False,
                refresh_templates=opts.refresh_templates,
                check=False,
                emit_plan=False,
                scope=opts.scope,
                project_root=opts.project_root,
                config_path=opts.config_path,
                interactive=opts.interactive_host_selection,
                prompt_on_tty=False,
                allow_editable_runtime=opts.allow_editable_runtime,
            ),
            connected=True,
        )
        if isinstance(resolved, int):
            return None, f'setup plan resolution exited {resolved}'
        return resolved, None
    except Exception as exc:  # noqa: BLE001 - preflight becomes a refusal
        return None, f'{type(exc).__name__}: {exc}'


def _resolve_setup_hosts(opts: InstallOptions) -> tuple[tuple[str, ...], str | None]:
    """Compatibility projection of the concrete install-time setup plan."""
    import daecore.setup.install as _install
    resolved, error = _install._resolve_setup_plan(opts)
    if error or resolved is None:
        return (), error
    return resolved.selected_hosts, None


def _print_install_plan(plan: InstallPlan) -> None:
    """Render the frozen choices, blast-radius ceilings, and postconditions."""
    selected_sources = plan.native_memory.selected
    rows: list[tuple[str, str]] = [
        ('steps', ' -> '.join(plan.nodes) if plan.nodes else '(none)'),
        (
            'workspace config',
            f'{plan.init.action}: {plan.init.path}',
        ),
        (
            'models',
            f'{plan.runtime_config.config.embedder_model} / '
            f'{plan.runtime_config.config.reranker_model}',
        ),
        (
            'source ceiling',
            f'{len(plan.runtime_config.config.sources)} configured rule(s)',
        ),
        ('hosts', ', '.join(plan.setup_hosts) if plan.setup_hosts else '(none)'),
        (
            'host actions',
            f'{plan.setup.write_count} concrete target(s)'
            if plan.setup is not None
            else '(none)',
        ),
        ('scope', plan.options.scope or 'documented host defaults'),
        (
            'accelerator',
            (
                f'install {getattr(plan.accelerator.runtime_plan, "package", "recommended runtime")}'
                if plan.accelerator.runtime_plan is not None
                else 'current runtime retained'
            ),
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
    if plan.drift_audit.orphan_names:
        rows.append(
            ('automatic repair', f'{len(plan.drift_audit.orphan_names)} orphan target(s)'),
        )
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


def _resolve_drift_audit_plan(project_root: Path) -> DriftAuditPlan:
    """Find exact orphan hook targets without mutating settings or audit logs."""
    import daecore.setup.install as _install
    try:
        return _install.DriftAuditPlan(tuple(_orphan_target_filenames(project_root)))
    except Exception as exc:  # noqa: BLE001 - fail-open automatic repair
        return _install.DriftAuditPlan(error=f'{type(exc).__name__}: {exc}')


def _orphan_target_filenames(project_root: Path) -> list[str]:
    """Discover hook-file basenames referenced by sentinel-owned blocks /
    dispatcher entries whose target no longer exists on disk."""
    # Names referenced by a sentinel-bearing settings block are owned by that
    # `_daecore_owned` sentinel — the durable ownership anchor that SURVIVES a
    # hook being retired from the canonical filename list. Names seen only in a
    # chain dispatcher carry no sentinel, so they fall back to the
    # filename-convention heuristic. Anchoring settings-sourced names on the
    # sentinel (rather than the live filename list) is what lets the audit clean
    # up a *retired* hook's orphan block instead of skipping it.
    sentinel_owned: set[str] = set()
    convention_named: set[str] = set()
    settings_path = project_root / '.claude' / 'settings.json'
    if settings_path.is_file():
        try:
            data = json.loads(settings_path.read_text(encoding='utf-8'))
            hooks_section = data.get('hooks')
            if isinstance(hooks_section, dict):
                for entries in hooks_section.values():
                    if not isinstance(entries, list):
                        continue
                    for entry in entries:
                        if not isinstance(entry, dict) or '_daecore_owned' not in entry:
                            continue
                        for cmd in entry.get('hooks', []) or []:
                            if not isinstance(cmd, dict):
                                continue
                            command = str(cmd.get('command', ''))
                            for token in command.split('"'):
                                stem = token.strip().rsplit('/', 1)[-1].rsplit('\\', 1)[-1]
                                if stem.endswith('.js'):
                                    sentinel_owned.add(stem)
        except (OSError, json.JSONDecodeError):
            pass
    chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if chains_dir.is_dir():
        try:
            for dispatcher in chains_dir.glob('*.js'):
                text = dispatcher.read_text(encoding='utf-8', errors='replace')
                for token in text.split("'"):
                    if token.startswith('../') and '/' in token:
                        stem = token.rsplit('/', 1)[-1]
                        if stem:
                            convention_named.add(stem if stem.endswith('.js') else stem + '.js')
        except OSError:
            pass

    # Orphan = referenced but no longer present at project scope.
    # The references audited here are all project-anchored:
    # settings.json uses `${CLAUDE_PROJECT_DIR}/.claude/hooks/...` and
    # chains/*.js uses `../<sub>/<stem>`. A same-named user-scope file
    # at `~/.claude/hooks/<sub>/<name>` does not satisfy these paths.
    from daecore.setup.uninstall import is_daecore_owned_hook

    orphans: list[str] = []
    for name in sentinel_owned | convention_named:
        # Sentinel-owned names need no filename check (the block sentinel proves
        # ownership even for a retired hook); sentinel-less chain refs fall back
        # to the naming-convention heuristic.
        if name not in sentinel_owned and not is_daecore_owned_hook(name):
            continue
        candidates = [
            project_root / '.claude' / 'hooks' / sub / name
            for sub in ('session', 'prompt', 'stop', 'pre')
        ]
        if not any(c.is_file() for c in candidates):
            orphans.append(name)
    return orphans


def _resolve_accelerator_install_plan(opts: InstallOptions) -> AcceleratorInstallPlan:
    """Resolve the runtime-provider node without changing the environment."""
    import daecore.setup.install as _install
    from daecore.inference.accelerator import (
        accelerator_notice,
        choose_runtime_install,
        detect_accelerator_status,
    )

    try:
        status = detect_accelerator_status()
        notice = accelerator_notice(status)
        runtime_plan = choose_runtime_install(status)
    except Exception as exc:  # noqa: BLE001 - a required preflight fails closed
        return _install.AcceleratorInstallPlan(
            refusal=f'{type(exc).__name__}: {exc}',
        )

    if runtime_plan is not None and getattr(status, 'accelerated_providers', ()):
        # An accelerated runtime is already serving. The remaining plan is an
        # optional upgrade (CUDA for the default reranker on NVIDIA+DirectML),
        # and install applies its nodes unattended (`yes=True`) — auto-swapping
        # would uninstall a working provider and fail the whole install when
        # CUDA libraries are absent. The switch stays a `daecore doctor --fix`
        # opt-in; the notice above still names it.
        runtime_plan = None

    return _install.AcceleratorInstallPlan(
        runtime_plan=runtime_plan,
        notice=notice,
    )


def _install_corpus_applicability(plan: InstallPlan) -> bool | None:
    """Classify whether this approved install owed a populated corpus index.

    ``deferred`` is the one branch whose concrete indexability exists only
    after the approved init predecessor lands. Re-resolving that read-only
    predicate is permitted by the intent DAG; it cannot widen host/source
    choices or mutate registration.
    """
    import daecore.setup.install as _install
    status = plan.workspace_intake.status
    if status == 'not-indexable':
        return False
    if status in {'skipped', 'error'}:
        return None
    if status != 'deferred':
        return True
    post_init = _install._resolve_workspace_intake_plan(plan.options)
    if post_init.status == 'not-indexable':
        return False
    if post_init.status == 'deferred':
        return None
    return True


def _read_path_preimage(path: Path) -> tuple[bool, str | None, bytes | None]:
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return False, None, None
    return True, hashlib.sha256(payload).hexdigest(), payload


def _resolve_init_install_plan(opts: InstallOptions) -> InitInstallPlan:
    """Resolve the exact config acknowledgement/backup before approval."""
    import tomllib

    import daecore.setup.install as _install

    path = (opts.config_path or (opts.project_root / 'daecore.toml')).resolve()
    try:
        exists, content_hash, payload = _read_path_preimage(path)
    except OSError as exc:
        return _install.InitInstallPlan(
            path, 'refuse', True, None,
            refusal=f'could not read {path}: {exc}',
        )
    if 'init' in opts.skip:
        return _install.InitInstallPlan(path, 'skipped', exists, content_hash)
    if not exists:
        return _install.InitInstallPlan(path, 'absent', False, None)
    assert payload is not None
    try:
        tomllib.loads(payload.decode('utf-8'))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        base = path.with_suffix(f'.toml.malformed.{time.time_ns()}')
        backup = base
        counter = 1
        while backup.exists():
            backup = Path(f'{base}.{counter}')
            counter += 1
        return _install.InitInstallPlan(
            path,
            'backup-malformed',
            True,
            content_hash,
            backup_path=backup,
            detail=f'{type(exc).__name__}: {exc}',
        )
    return _install.InitInstallPlan(path, 'keep-valid', True, content_hash)


def _default_runtime_config(project_root: Path):
    from daecore.config.loader import (
        _companion_paths_probe,
        _build_config,
        _load_default_from_package,
    )

    data = _load_default_from_package(_companion_paths_probe(project_root))
    return _build_config(data, None, project_root)


def _resolve_runtime_config_plan(
    opts: InstallOptions,
    init_plan: InitInstallPlan,
) -> RuntimeConfigPlan:
    """Freeze the config, model ids, and source globs used downstream."""
    import daecore.setup.install as _install
    ambient = envconf.get('DAECORE_CONFIG')
    embed_env = envconf.get('DAECORE_EMBED_MODEL')
    reranker_env = envconf.get('DAECORE_RERANKER')
    try:
        ambient_path = (
            Path(ambient).expanduser().resolve()
            if ambient and Path(ambient).expanduser().exists()
            else None
        )
        init_will_remove_selected_source = (
            init_plan.action == 'backup-malformed'
            and (
                opts.config_path is not None
                or ambient_path is None
                or ambient_path == init_plan.path
            )
        )
        if init_will_remove_selected_source:
            config = _default_runtime_config(opts.project_root)
        else:
            from daecore.config import load_config

            with term.suspend_live_output(stream=sys.stderr):
                config = load_config(opts.config_path, repo_root=opts.project_root)

        source_path = getattr(config, 'config_path', None)
        source_exists = False
        source_hash = None
        if source_path is not None:
            source_path = Path(source_path).resolve()
            source_exists, source_hash, _payload = _read_path_preimage(source_path)
            if not source_exists:
                raise OSError(f'resolved config disappeared: {source_path}')

        from daecore import storage

        storage._check_model_allowed(
            config.embedder_model,
            storage.ALLOWED_EMBEDDER_MODELS,
            'embedder',
        )
        storage._check_model_allowed(
            config.reranker_model,
            storage.ALLOWED_RERANKER_MODELS,
            'reranker',
        )
        from daecore.setup.config_guard import runtime_config_fingerprint

        return _install.RuntimeConfigPlan(
            config=config,
            source_path=source_path,
            source_exists=source_exists,
            source_hash=source_hash,
            ambient_config=ambient,
            embed_env=embed_env,
            reranker_env=reranker_env,
            fingerprint=runtime_config_fingerprint(config),
        )
    except Exception as exc:  # noqa: BLE001 - config failure is a hard preflight
        return _install.RuntimeConfigPlan(
            ambient_config=ambient,
            embed_env=embed_env,
            reranker_env=reranker_env,
            refusal=f'{type(exc).__name__}: {exc}',
        )


def _validate_init_install_plan(
    plan: InitInstallPlan,
    *,
    after_apply: bool = False,
) -> str | None:
    expected_exists = (
        False if after_apply and plan.action == 'backup-malformed'
        else plan.expected_exists
    )
    expected_hash = None if not expected_exists else plan.expected_hash
    try:
        actual_exists, actual_hash, _payload = _read_path_preimage(plan.path)
    except OSError as exc:
        return f'could not validate config preimage: {exc}'
    if actual_exists != expected_exists:
        return f'{plan.path}: existence changed after install plan resolution'
    if actual_hash != expected_hash:
        return f'{plan.path}: content changed after install plan resolution'
    if not after_apply and plan.backup_path is not None and plan.backup_path.exists():
        return f'{plan.backup_path}: planned backup destination is no longer free'
    return None


def _validate_runtime_config_plan(plan: RuntimeConfigPlan) -> str | None:
    if plan.refusal:
        return plan.refusal
    if envconf.get('DAECORE_CONFIG') != plan.ambient_config:
        return 'DAECORE_CONFIG changed after install plan resolution'
    if envconf.get('DAECORE_EMBED_MODEL') != plan.embed_env:
        return 'DAECORE_EMBED_MODEL changed after install plan resolution'
    if envconf.get('DAECORE_RERANKER') != plan.reranker_env:
        return 'DAECORE_RERANKER changed after install plan resolution'
    if plan.source_path is None:
        return None
    try:
        exists, content_hash, _payload = _read_path_preimage(plan.source_path)
    except OSError as exc:
        return f'could not validate runtime config: {exc}'
    if exists != plan.source_exists or content_hash != plan.source_hash:
        return f'{plan.source_path}: runtime config changed after approval'
    return None


def _resolve_workspace_intake_plan(opts: InstallOptions) -> WorkspaceIntakePlan:
    """Resolve workspace identity and indexability without registering it."""
    import daecore.setup.install as _install
    root = opts.project_root
    config_path = opts.config_path or (root / 'daecore.toml')
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import WorkspaceEntry, load_registry

    identity = identify_workspace(root)

    def entry(source_origin: str) -> WorkspaceEntry:
        return WorkspaceEntry(
            workspace_id=identity.workspace_id,
            display_name=identity.display_name,
            root_path=identity.root_path,
            git_remote=identity.git_remote,
            sources_origin=source_origin,
            added_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        )

    if config_path.exists():
        from daecore.config import load_config
        from daecore.retrieval.indexer import _collect_source_files

        try:
            with term.suspend_live_output(stream=sys.stderr):
                config = load_config(config_path, repo_root=root)
            resolved_count = len(_collect_source_files(config)) if config.sources else 0
        except Exception as exc:  # noqa: BLE001
            return _install.WorkspaceIntakePlan(
                'deferred',
                root,
                f'config must be re-evaluated after init: {exc}',
                entry('toml'),
            )
        if resolved_count == 0:
            return _install.WorkspaceIntakePlan(
                'not-indexable',
                root,
                'daecore.toml resolves to no indexable files',
            )
        source_origin = 'toml'
    else:
        from daecore.admission.cascade import classify_workspace

        try:
            report = classify_workspace(root, embed_fn=None)
        except Exception as exc:  # noqa: BLE001
            return _install.WorkspaceIntakePlan(
                'error',
                root,
                f'convention discovery failed: {exc}',
            )
        if not report.admitted:
            return _install.WorkspaceIntakePlan(
                'not-indexable',
                root,
                'no indexable docs found via convention discovery',
            )
        source_origin = 'autodetect'

    existing = load_registry()
    if existing is not None and existing.get(identity.workspace_id) is not None:
        return _install.WorkspaceIntakePlan(
            'already-registered',
            root,
            f'{identity.workspace_id} ({identity.display_name})',
        )
    return _install.WorkspaceIntakePlan(
        'register',
        root,
        f'{identity.workspace_id} ({identity.display_name})',
        entry(source_origin),
    )


def _refresh_install_plan_currentness(
    plan: RefreshInstallPlan,
) -> tuple[bool, str]:
    """Prove whether install can skip a workspace rebuild without mutation.

    The proof is deliberately conservative: the serving generation must exist,
    its config/timestamp freshness check must pass, and this workspace's stored
    corpus source-path set must exactly match the currently resolved set. Any
    read or schema error resolves to a refresh, never to a false no-op.
    """
    config = plan.runtime_config.config
    if config is None:
        return False, 'runtime config is unavailable'
    try:
        from daecore import storage
        from daecore.retrieval.indexer import (
            _current_source_file_map,
            _discovery_candidate_inventory,
            _index_is_stale,
            _indexed_at_threshold,
            _ws_discovery_inventory_key,
        )
        from daecore.retrieval.workspace_resolution import _resolve_workspace_config
        from daecore.storage.index_generations import resolve_index_path
        from daecore.workspace.registry import load_registry

        serving = resolve_index_path(Path(config.index_path))
        if not serving.exists():
            return False, 'no serving index exists'
        if _index_is_stale(config):
            return False, 'serving index config or source timestamps are stale'
        registry = load_registry()
        entry = registry.get(plan.workspace_id) if registry is not None else None
        if entry is None:
            return False, 'workspace is not registered'
        workspace_config = _resolve_workspace_config(
            entry,
            embedder_model=config.embedder_model,
            embed_for_admission=False,
            manifest_index_path=serving,
        )
        if workspace_config is None:
            return False, 'workspace source set could not be resolved'
        current_file_map = _current_source_file_map(workspace_config)
        current_paths = set(current_file_map)
        conn = storage.open_db_readonly(str(config.index_path))
        try:
            indexed_at = _indexed_at_threshold(conn)
            rows = conn.execute(
                "SELECT DISTINCT source_path FROM chunks "
                "WHERE memory_id IS NULL AND served_to IS NULL "
                "AND invalid_at IS NULL AND workspace_id = ? "
                "AND source_path IS NOT NULL AND source_path <> ''",
                (plan.workspace_id,),
            ).fetchall()
            stored_discovery_inventory = (
                storage.get_meta(
                    conn,
                    _ws_discovery_inventory_key(plan.workspace_id),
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
            return False, 'serving index freshness timestamp is unavailable'
        indexed_paths = {str(row['source_path']) for row in rows}
        added = current_paths - indexed_paths
        removed = indexed_paths - current_paths
        if added or removed:
            return False, (
                f'workspace source set changed '
                f'(added={len(added)}, removed={len(removed)})'
            )
        modified = 0
        for path in current_file_map.values():
            try:
                if path.stat().st_mtime > indexed_at:
                    modified += 1
            except OSError:
                return False, f'workspace source could not be revalidated: {path}'
        if modified:
            return False, f'{modified} workspace source file(s) changed after indexing'
        discovery_changed, discovery_detail = _new_discovery_inputs_since_indexed(
            workspace_config,
            stored_inventory=stored_discovery_inventory,
            inventory_fn=_discovery_candidate_inventory,
        )
        if discovery_changed:
            return False, discovery_detail
        return True, 'serving index already matches sources and config'
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return False, f'index currentness could not be proven: {type(exc).__name__}: {exc}'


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
        return True, '.daecoreignore changed after indexing'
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
