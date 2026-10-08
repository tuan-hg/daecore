"""Workspace intake: how a registering verb authors a workspace's configuration stanza.

Absorb and install share one stanza renderer, one overlap rule and one
corpus-policy identity check: install previews the exact postimage for
approval, and the transactional apply composes it again under the registry and
authority writer locks.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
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
        f'# Evidence: daecore reports sources --workspace {selector_label}',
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
