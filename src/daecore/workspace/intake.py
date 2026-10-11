"""Workspace intake: how a registering verb authors a workspace's configuration stanza.

Absorb and install share one stanza renderer, one overlap rule and one
corpus-policy identity check: install previews the exact postimage for
approval, and the transactional apply composes it again under the registry and
authority writer locks.
"""
from __future__ import annotations

import hashlib
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorkspaceIntakePostimage:
    """Exact authority result of one read-only workspace-intake preview."""

    payload: bytes
    authority_existed: bool
    authority_sha256: str | None
    policy_hash: str
    changed: bool


def prospective_workspace_policy(
    doc, workspace_id: str, sources, discovery, ignore_patterns=(),
):
    """Effective corpus policy this workspace has once its stanza exists.

    When the authority document already carries a stanza for the workspace
    that stanza governs. Otherwise the policy is computed against the stanza
    intake is about to author: the plan's declared sources (discovered sources
    are runtime facts, never configuration) and the workspace's explicit
    cascade choice, under the installation's global ignore layer.
    """
    import dataclasses

    from daecore.config import (
        WorkspaceStanza,
        resolve_workspace_policy,
    )

    if workspace_id in doc.stanzas:
        return resolve_workspace_policy(doc, workspace_id)
    stanza = WorkspaceStanza(
        workspace_id=workspace_id,
        sources=tuple(s for s in sources if s.origin != 'discovered'),
        ignore_patterns=tuple(ignore_patterns),
        cascade=bool(getattr(discovery, 'cascade', True)),
        cascade_explicit=bool(getattr(discovery, 'cascade_explicit', False)),
    )
    prospective = dataclasses.replace(
        doc, stanzas={**doc.stanzas, workspace_id: stanza},
    )
    return resolve_workspace_policy(prospective, workspace_id)


def _toml_value(value: Any) -> str:
    import json

    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, list | tuple):
        return '[' + ', '.join(_toml_value(item) for item in value) + ']'
    if isinstance(value, dict):
        import json as _json

        entries = ', '.join(
            f'{_json.dumps(str(key), ensure_ascii=False)} = {_toml_value(item)}'
            for key, item in value.items()
        )
        return '{ ' + entries + ' }'
    raise ValueError(f'unsupported workspace stanza value: {value!r}')


def _render_workspace_stanza(
    entry,
    sources,
    *,
    selector_label,
    cascade,
    cascade_explicit,
    ignore_patterns=(),
) -> str:
    """Render one workspace stanza block, comment-labeled for the operator."""
    workspace_id = entry.workspace_id
    label = f'{entry.display_name} — {entry.root_path}'.replace('\n', ' ')
    lines = [
        '',
        f'# {label}',
        f'# Evidence: daecore sources --workspace {selector_label}',
        f'[workspace."{workspace_id}"]',
    ]
    if ignore_patterns:
        lines += [
            '',
            f'[workspace."{workspace_id}".ignore]',
            f'patterns = {_toml_value(list(ignore_patterns))}',
        ]
    if cascade_explicit:
        lines += [
            '',
            f'[workspace."{workspace_id}".discovery]',
            f'cascade = {"true" if cascade else "false"}',
        ]
    for source in sources:
        lines += ['', f'[[workspace."{workspace_id}".sources]]']
        lines.append(f'name = {_toml_value(source.name)}')
        if source.path is not None:
            lines.append(f'path = {_toml_value(source.path)}')
        if source.path_glob is not None:
            lines.append(f'path_glob = {_toml_value(source.path_glob)}')
        if source.glob is not None:
            lines.append(f'glob = {_toml_value(source.glob)}')
        if source.recursive:
            lines.append('recursive = true')
        if source.parser_options:
            lines.append(f'parser_options = {_toml_value(source.parser_options)}')
        if source.exclude_globs:
            lines.append(f'exclude_globs = {_toml_value(list(source.exclude_globs))}')
        if source.purpose:
            lines.append(f'purpose = {_toml_value(source.purpose)}')
        if source.examples:
            lines.append(f'examples = {_toml_value(list(source.examples))}')
        if not source.embedding_eligible:
            lines.append('embedding_eligible = false')
        if source.sealed:
            lines.append('sealed = true')
        if source.sealed_globs:
            lines.append(f'sealed_globs = {_toml_value(list(source.sealed_globs))}')
    return '\n'.join(lines) + '\n'


def preview_workspace_intake(
    entry,
    *,
    declared_config,
    registry,
    ignore_patterns: tuple[str, ...],
) -> WorkspaceIntakePostimage:
    """Compose and fully validate intake without writing either authority.

    Install uses this exact postimage for approval and refresh snapshotting;
    the transactional apply path calls the same function again under the
    registry/authority writer locks.  There is therefore one stanza renderer,
    one overlap rule, and one policy-identity check for both verbs.
    """
    from daecore.config import (
        authority_config_path,
        packaged_authority_template_bytes,
        parse_authority_document,
        validate_authority_document,
        workspace_policy_hash,
    )

    sources = tuple(getattr(declared_config, 'sources', ()) or ())
    declared_sources = tuple(
        source
        for source in sources
        if getattr(source, 'origin', 'declared') == 'declared'
    )
    ignore_patterns = tuple(ignore_patterns)

    active_path = authority_config_path()
    try:
        payload = active_path.read_bytes()
        authority_existed = True
    except FileNotFoundError:
        payload = packaged_authority_template_bytes()
        authority_existed = False
    current = parse_authority_document(payload, source=active_path)
    policy = prospective_workspace_policy(
        current,
        entry.workspace_id,
        sources,
        getattr(declared_config, 'discovery', None),
        ignore_patterns=ignore_patterns,
    )
    authority_sha256 = (
        hashlib.sha256(payload).hexdigest() if authority_existed else None
    )

    if entry.workspace_id in current.stanzas:
        validate_authority_document(current, registry)
        return WorkspaceIntakePostimage(
            payload=payload,
            authority_existed=authority_existed,
            authority_sha256=authority_sha256,
            policy_hash=policy.policy_hash,
            changed=False,
        )

    discovery = getattr(declared_config, 'discovery', None)
    from daecore.workspace.scope import selector_argument

    block = _render_workspace_stanza(
        entry,
        declared_sources,
        selector_label=selector_argument(entry, registry),
        cascade=bool(getattr(discovery, 'cascade', True)),
        cascade_explicit=bool(
            getattr(discovery, 'cascade_explicit', False)
        ),
        ignore_patterns=ignore_patterns,
    )
    if payload and not payload.endswith(b'\n'):
        payload += b'\n'
    postimage = payload + block.encode('utf-8')
    new_doc = parse_authority_document(postimage, source=active_path)
    validate_authority_document(new_doc, registry)
    if workspace_policy_hash(new_doc, entry.workspace_id) != policy.policy_hash:
        raise ValueError(
            'workspace intake postimage does not reproduce its approved '
            'corpus-policy identity'
        )
    return WorkspaceIntakePostimage(
        payload=postimage,
        authority_existed=authority_existed,
        authority_sha256=authority_sha256,
        policy_hash=policy.policy_hash,
        changed=True,
    )


def perform_workspace_intake(
    entry,
    *,
    declared_config=None,
    expected_registry=None,
    ignore_patterns: tuple[str, ...] | None = None,
    expected_authority_existed: bool | None = None,
    expected_authority_sha256: str | None = None,
    expected_policy_hash: str | None = None,
):
    """Register one workspace and author its stanza as one recoverable unit.

    The shared intake boundary for every registering verb: absorb and
    install both call it with a convention-discovery config (or ``None``
    for a discovery-only workspace). Returns the updated registry.
    """
    from daecore.workspace.config_transaction import run_intake_transaction

    ignore_patterns = () if ignore_patterns is None else tuple(ignore_patterns)

    def compose(updated_registry):
        preview = preview_workspace_intake(
            entry,
            declared_config=declared_config,
            registry=updated_registry,
            ignore_patterns=ignore_patterns,
        )
        if (
            expected_authority_existed is not None
            and preview.authority_existed != expected_authority_existed
        ):
            raise ValueError(
                'configuration authority existence changed after approval'
            )
        if (
            expected_authority_existed is not None
            and preview.authority_sha256 != expected_authority_sha256
        ):
            raise ValueError(
                'configuration authority changed after approval'
            )
        if (
            expected_policy_hash is not None
            and preview.policy_hash != expected_policy_hash
        ):
            raise ValueError(
                'workspace corpus policy changed after approval'
            )
        return preview.payload if preview.changed else None

    return run_intake_transaction(
        entry,
        expected_registry=expected_registry,
        compose_authority=compose,
    )


@dataclass(frozen=True)
class WorkspaceIntakePlan:
    """Immutable workspace-registration and indexing action plan."""

    entry: Any
    target_index: Path
    is_update: bool
    source_count: int
    document_count: int
    workspace_config: Any
    resolved_files: tuple[Path, ...]
    source_preimages: tuple[tuple[Path, str], ...]
    config_path: Path
    config_exists: bool
    config_hash: str | None
    ignore_path: Path | None
    ignore_hash: str | None
    registry: Any
    pending_admission_count: int = 0


@dataclass(frozen=True)
class UnchangedIntake:
    entry: Any
    detail: str
    complete: bool = True


class WorkspaceIntakeDisabled(ValueError):
    """A registered root cannot be indexed until it is enabled."""


@contextmanager
def resolve_intake(path=None, *, reattach=None, preview=False):
    """One resolver for preview and apply; captured source bytes live through approval."""
    from daecore.config import authority_config_path, load_authority, load_config
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.discovery import collect_source_files
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import (
        default_display_name,
        describe_root,
        mint_workspace_id,
        normalize_root,
    )
    from daecore.workspace.reattach import ReattachAlreadyAtRoot, plan_reattach
    from daecore.workspace.recovery import require_settled_configuration
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from daecore.workspace.scope import (
        display_label,
        resolve_selector,
        workspace_at_root,
        workspace_owning_path,
        workspaces_under_root,
    )

    require_settled_configuration()
    registry = load_registry()
    if reattach and not path:
        raise ValueError('reattachment needs the new workspace path: daecore absorb NEW_PATH --reattach WORKSPACE')
    root = normalize_root(path or Path.cwd())
    registered = workspace_at_root(registry, root)
    if reattach or (registered and registered.root_identity and root.is_dir()
                    and root_identity(root) != registered.root_identity):
        selector = reattach or registered.workspace_id
        try:
            resolved = plan_reattach(registry, selector, str(root))
        except ReattachAlreadyAtRoot:
            entry = resolve_selector(registry, selector)
            complete = entry.availability == 'available'
            resolved = UnchangedIntake(entry, 'workspace already at that root' if complete else 'corpus catch-up is pending', complete)
        yield resolved
        return
    if not root.is_dir():
        raise ValueError(f'{root} is not a directory; choose an existing workspace directory')
    if registered and registered.disabled:
        raise WorkspaceIntakeDisabled(f'Workspace is disabled: {registered.display_name}; run daecore enable {registered.display_name}')
    if registered and workspace_has_published_manifest(registered):
        yield UnchangedIntake(registered, f'{display_label(registered, registry)} is already registered')
        return
    if registered is None:
        container = workspace_owning_path(registry, root)
        if container is not None:
            raise ValueError(f'this path is inside a registered workspace: {display_label(container, registry)} ({normalize_root(container.root_path)}); '
                             'use its registered root or move this directory outside it')
        swallowed = workspaces_under_root(registry, root)
        if swallowed:
            raise ValueError('this path contains registered workspaces: ' + ', '.join(display_label(w, registry) for w in swallowed))
        leftover = [name for name in ('daecore.toml', '.daecoreignore') if (root / name).exists()]
        if leftover:
            raise ValueError('repository-local source configuration is no longer read: ' + ', '.join(leftover) +
                             '; remove or archive those files before registering this workspace')
    entry = registered or WorkspaceEntry(
        workspace_id=mint_workspace_id({w.workspace_id for w in registry.workspaces}),
        display_name=default_display_name(root), root_path=str(root), git_remote=describe_root(root).git_remote,
        added_at=datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'), root_identity=root_identity(root),
    )
    config_path = authority_config_path() if registered else root / 'daecore.toml'
    config_payload = config_path.read_bytes() if registered else None
    root_config = load_config()
    policy = None if registered else prospective_workspace_policy(load_authority('ordinary'), entry.workspace_id, (), None)
    with ExitStack() as resources:
        kwargs = dict(embedder_model=root_config.embedder_model, embed_for_admission=not preview,
                      persistent_admission_cache=not preview, scope_label=root.name)
        if registered:
            cfg = workspace_resolution.resolve_workspace_config(registered, **kwargs)
        else:
            cfg = workspace_resolution.autodetect_workspace_config(root, **kwargs, ignore_rules=policy.ignore_rules,
                                                                  policy_hash=policy.policy_hash)
        if cfg is None:
            raise ValueError('workspace source resolution returned no configuration')
        if cfg.discovery_content_snapshot_store is not None:
            resources.callback(cfg.discovery_content_snapshot_store.close)
        cfg = replace(cfg, index_path=root_config.index_path)
        if policy is not None:
            cfg = replace(cfg, ignore_patterns=policy.ignore_patterns, policy_hash=policy.policy_hash)
        report = cfg.admission_report
        if report is not None and report.discovery_inventory is not None and not report.discovery_inventory.complete:
            raise ValueError('workspace enumeration is incomplete; no complete intake plan was produced')
        files = tuple(sorted(collect_source_files(cfg)))
        if registered and not files:
            yield UnchangedIntake(entry, f'{entry.display_name} is already registered; there is still nothing to index')
            return
        yield WorkspaceIntakePlan(
            entry=entry, target_index=Path(cfg.index_path), is_update=registered is not None,
            source_count=len(cfg.sources) if files else 0, document_count=len(files), workspace_config=cfg,
            resolved_files=files, source_preimages=tuple((file, hashlib.sha256(file.read_bytes()).hexdigest()) for file in files),
            config_path=config_path, config_exists=registered is not None,
            config_hash=hashlib.sha256(config_payload).hexdigest() if config_payload is not None else None,
            ignore_path=None if registered else root / '.daecoreignore', ignore_hash=None, registry=registry,
            pending_admission_count=sum(v.stage == 'fail-open' for v in report.admitted) if preview and report else 0,
        )


def workspace_has_published_manifest(entry: Any) -> bool:
    """Return whether a registered workspace has a published corpus.

    A missing or unreadable publication is deliberately treated as unfinished:
    repeating ``absorb`` must retry the build instead of reporting a false
    success. The index build remains the authority that explains any real
    failure once the operator approves that retry.
    """
    if entry is None:
        return False
    try:
        from daecore.config import load_config
        from daecore.retrieval.workspace_resolution import (
            workspace_manifest_envelope,
        )

        config = load_config()
        return (
            workspace_manifest_envelope(entry.workspace_id, config.index_path)
            is not None
        )
    except Exception:  # noqa: BLE001 - uncertainty must resume, never skip, repair
        return False


def validate_intake_plan(plan: WorkspaceIntakePlan) -> str | None:
    """Revalidate the identity, registry, config, and exact source file set."""
    from daecore.retrieval.build.discovery import collect_source_files
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    if plan.entry.root_identity and root_identity(Path(plan.entry.root_path)) != plan.entry.root_identity:
        return 'workspace directory changed after intake plan resolution'

    # Identity is never re-derived: it was minted for this root (new intake) or
    # read from the registry (repeat intake). What must still hold is that the
    # root's ownership has not changed under the plan.
    owner = workspace_at_root(plan.registry, plan.entry.root_path)
    if plan.is_update:
        if owner is None or owner.workspace_id != plan.entry.workspace_id:
            return 'workspace registration for this root changed after absorb plan resolution'
    elif owner is not None:
        return 'this root was registered by another operation after absorb plan resolution'
    try:
        payload = plan.config_path.read_bytes()
    except FileNotFoundError:
        payload = None
    except OSError as exc:
        return f'could not validate workspace config: {exc}'
    if (payload is not None) != plan.config_exists:
        return 'workspace configuration existence changed after absorb plan resolution'
    actual_hash = hashlib.sha256(payload).hexdigest() if payload is not None else None
    if actual_hash != plan.config_hash:
        return 'workspace configuration changed after absorb plan resolution'
    if plan.ignore_path is not None:
        try:
            ignore_payload = plan.ignore_path.read_bytes()
        except FileNotFoundError:
            ignore_payload = None
        except OSError as exc:
            return f'could not validate workspace ignore input: {exc}'
        ignore_hash = (
            hashlib.sha256(ignore_payload).hexdigest()
            if ignore_payload is not None
            else None
        )
        if ignore_hash != plan.ignore_hash:
            return 'workspace ignore input changed after absorb plan resolution'
    try:
        current_files = tuple(sorted(collect_source_files(plan.workspace_config)))
    except Exception as exc:  # noqa: BLE001 - source preflight fails closed
        return f'could not revalidate resolved source files: {exc}'
    if current_files != plan.resolved_files:
        return 'resolved source file set changed after absorb plan resolution'
    for path, expected_hash in plan.source_preimages:
        try:
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            return f'could not revalidate source file {path}: {exc}'
        if actual_hash != expected_hash:
            return f'source file content changed after absorb plan resolution: {path}'
    try:
        if load_registry() != plan.registry:
            return 'workspace registry changed after absorb plan resolution'
    except (OSError, ValueError) as exc:
        return f'could not revalidate workspace registry: {exc}'
    return None


def rebuild_registered_workspace(workspace_id: str) -> dict:
    """Build a moved workspace against its newly registered root."""
    from daecore.config import load_config
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.workspace.registry import load_registry

    return rebuild_index(load_config(), load_registry(), workspace_id=workspace_id)
