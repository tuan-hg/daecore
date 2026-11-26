"""Workspace intake: how a registering verb authors a workspace's configuration stanza.

Add previews the exact workspace policy for approval. Its transactional apply
composes that policy again under the registry and authority writer locks.
"""
from __future__ import annotations

import hashlib
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import file_probe


@dataclass(frozen=True)
class WorkspaceApproval:
    """An approved listing bound to the registration and directory that supplied it."""

    workspace_id: str
    root_path: str
    root_identity: str
    selection: Any

    @classmethod
    def listed(cls, workspace):
        from daecore.retrieval.build.ledger_candidate import Approval, ApprovalStale
        from daecore.workspace.filesystem import root_identity

        identity = root_identity(workspace.root)
        survey = workspace.survey()
        if not survey.complete or not identity or root_identity(workspace.root) != identity:
            raise ApprovalStale(f'{workspace.workspace_id}: cannot approve an incomplete or changing workspace')
        return cls(workspace.workspace_id, workspace.entry.root_path, identity, Approval.listed(workspace.policy, survey))

    def validate(self, entry):
        from daecore.retrieval.build.ledger_candidate import ApprovalStale
        from daecore.workspace.filesystem import root_identity
        from daecore.workspace.identity import root_key

        if (entry is None or self.workspace_id != entry.workspace_id or root_key(self.root_path) != root_key(entry.root_path)
                or root_identity(Path(entry.root_path)) != self.root_identity):
            raise ApprovalStale('approved workspace identity does not match its registry entry')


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
    discovery setting, under the installation's global ignore layer.
    """
    import dataclasses

    from daecore.config import (
        DiscoveryConfig,
        WorkspaceStanza,
        resolve_workspace_policy,
    )

    if workspace_id in doc.stanzas:
        return resolve_workspace_policy(doc, workspace_id)
    stanza = WorkspaceStanza(
        workspace_id=workspace_id,
        sources=tuple(s for s in sources if s.origin != 'discovered'),
        ignore_patterns=tuple(ignore_patterns),
        discovery=discovery or DiscoveryConfig(),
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
    enabled,
    enabled_explicit,
    ignore_patterns=(),
) -> str:
    """Render one workspace stanza block, comment-labeled for the operator."""
    workspace_id = entry.workspace_id
    import json

    label = json.dumps(f'{entry.display_name} — {entry.root_path}', ensure_ascii=False)[1:-1].replace('\x7f', '\\u007f')
    if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in selector_label):
        selector_label = workspace_id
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
    if enabled_explicit:
        lines += [
            '',
            f'[workspace."{workspace_id}".discovery]',
            f'enabled = {"true" if enabled else "false"}',
        ]
    for source in sources:
        lines += ['', f'[[workspace."{workspace_id}".sources]]']
        lines.append(f'name = {_toml_value(source.name)}')
        lines.append(f'path = {_toml_value(source.path)}')
        if source.files:
            lines.append(f'files = {_toml_value(list(source.files))}')
        if source.parser_options:
            lines.append(f'parser_options = {_toml_value(source.parser_options)}')
    return '\n'.join(lines) + '\n'


def preview_workspace_intake(
    entry,
    *,
    declared_config,
    registry,
    ignore_patterns: tuple[str, ...],
) -> WorkspaceIntakePostimage:
    """Compose and fully validate intake without writing either authority.

    Preview and transactional apply use the same stanza renderer, overlap
    rule and policy identity. Apply repeats the check under the writer locks.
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
        enabled=bool(getattr(discovery, 'enabled', True)),
        enabled_explicit=bool(
            getattr(discovery, 'enabled_explicit', False)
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

    Add supplies the resolved corpus policy. Returns the updated registry.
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
    approval: WorkspaceApproval
    authority_path: Path
    authority_exists: bool
    authority_hash: str | None
    registry: Any


@dataclass(frozen=True)
class UnchangedIntake:
    entry: Any
    detail: str
    complete: bool = True


class WorkspaceIntakeDisabled(ValueError):
    """A registered root cannot be indexed until it is enabled."""


@contextmanager
def resolve_intake(path=None, *, reattach=None, preview=False):
    """Resolve the registration, file list and policy covered by one intake approval."""
    from daecore.config import authority_config_path, load_authority, load_config
    from daecore.retrieval.build.ledger_candidate import CandidateWorkspace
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
        raise ValueError('reattachment needs the new workspace path: daecore add NEW_PATH --reattach WORKSPACE')
    root = normalize_root(path or Path.cwd())
    registered = workspace_at_root(registry, root)
    if reattach or (registered and registered.root_identity and file_probe.path_is_dir(root)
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
    if not file_probe.path_is_dir(root):
        raise ValueError(f'{root} is not a directory; choose an existing workspace directory')
    if registered and registered.disabled:
        from daecore.workspace.scope import selector_argument

        raise WorkspaceIntakeDisabled(f'Workspace is disabled: {registered.display_name}; run daecore enable {selector_argument(registered, registry)}')
    if registered and workspace_has_published_manifest(registered):
        # An older publication does not make a workspace that is still catching up complete.
        complete = registered.availability == 'available'
        yield UnchangedIntake(
            registered,
            f'{display_label(registered, registry)} is already registered' if complete else 'corpus catch-up is pending',
            complete,
        )
        return
    if registered is None:
        container = workspace_owning_path(registry, root)
        if container is not None:
            raise ValueError(f'this path is inside a registered workspace: {display_label(container, registry)} ({normalize_root(container.root_path)}); '
                             'use its registered root or move this directory outside it')
        swallowed = workspaces_under_root(registry, root)
        if swallowed:
            raise ValueError('this path contains registered workspaces: ' + ', '.join(display_label(w, registry) for w in swallowed))
    root_config = load_config()
    if registered is None:
        from daecore.workspace.project_membership import read_projects

        retained = read_projects(registry, config=root_config)
        taken = retained.registered.keys() | retained.descriptors.keys()
    entry = registered or WorkspaceEntry(
        workspace_id=mint_workspace_id(taken),
        display_name=default_display_name(root), root_path=str(root), git_remote=describe_root(root).git_remote,
        added_at=datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'), root_identity=root_identity(root),
    )
    authority_path = authority_config_path()
    try:
        authority_payload = authority_path.read_bytes()
    except FileNotFoundError:
        authority_payload = None
    document = load_authority('exact')
    policy = prospective_workspace_policy(document, entry.workspace_id, (), None)
    workspace = CandidateWorkspace.from_policy(root_config, entry, policy)
    approval = WorkspaceApproval.listed(workspace)
    files = tuple(sorted(root / key for key in approval.selection.files))
    if registered and not files:
        yield UnchangedIntake(entry, f'{entry.display_name} is already registered; there is still nothing to index')
        return
    yield WorkspaceIntakePlan(
        entry=entry, target_index=Path(root_config.index_path), is_update=registered is not None,
        source_count=len({(item[0], item[1]) for item in approval.selection.files.values()}),
        document_count=len(files), workspace_config=workspace.config, approval=approval, resolved_files=files,
        authority_path=authority_path, authority_exists=authority_payload is not None,
        authority_hash=hashlib.sha256(authority_payload).hexdigest() if authority_payload is not None else None,
        registry=registry,
    )


def workspace_has_published_manifest(entry: Any) -> bool:
    """Return whether a registered workspace has a published corpus.

    A missing or unreadable publication is deliberately treated as unfinished:
    repeating ``add`` must retry the build instead of reporting a false
    success. The index build remains the authority that explains any real
    failure once the operator approves that retry.
    """
    if entry is None:
        return False
    try:
        from daecore.config import load_config
        from daecore.storage.index import connections, file_ledger

        with closing(connections.open_db_readonly(load_config().index_path, require_current_schema=True,
                                                  allow_wal=True, metadata_only=True)) as conn:
            row = file_ledger.read_workspace(conn, entry.workspace_id)
            return row is not None and row.policy_sha256 is not None
    except Exception:  # noqa: BLE001 - uncertainty must resume, never skip, repair
        return False


def validate_intake_plan(plan: WorkspaceIntakePlan) -> str | None:
    """Revalidate the identity, registry and config the approval covered.

    The approved list bounds this build. Its selected files are read at build time.
    """
    from daecore.config import authority_config_path
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    if authority_config_path().resolve() != plan.authority_path.resolve():
        return 'the installation home changed after add plan resolution'

    if plan.entry.root_identity and root_identity(Path(plan.entry.root_path)) != plan.entry.root_identity:
        return 'workspace directory changed after intake plan resolution'

    # Identity is never re-derived: it was minted for this root (new intake) or
    # read from the registry (repeat intake). What must still hold is that the
    # root's ownership has not changed under the plan.
    owner = workspace_at_root(plan.registry, plan.entry.root_path)
    if plan.is_update:
        if owner is None or owner.workspace_id != plan.entry.workspace_id:
            return 'workspace registration for this root changed after add plan resolution'
    elif owner is not None:
        return 'this root was registered by another operation after add plan resolution'
    try:
        payload = plan.authority_path.read_bytes()
    except FileNotFoundError:
        payload = None
    except OSError as exc:
        return f'could not validate workspace config: {exc}'
    if (payload is not None) != plan.authority_exists:
        return 'workspace configuration existence changed after add plan resolution'
    actual_hash = hashlib.sha256(payload).hexdigest() if payload is not None else None
    if actual_hash != plan.authority_hash:
        return 'workspace configuration changed after add plan resolution'
    try:
        if load_registry() != plan.registry:
            return 'workspace registry changed after add plan resolution'
    except (OSError, ValueError) as exc:
        return f'could not revalidate workspace registry: {exc}'
    return None


def rebuild_registered_workspace(workspace_id: str) -> dict:
    """Build a moved workspace against its newly registered root."""
    from daecore.config import load_config
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.workspace.registry import load_registry

    return rebuild_index(load_config(), load_registry(), workspace_id=workspace_id)
