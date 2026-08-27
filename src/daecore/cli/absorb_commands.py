"""`daecore absorb [path]` — register a workspace into the global index.

Absorb is the intake verb: point it at any root (an explicit path, or the
current directory) and Daecore mints that root its own workspace identity,
performs a one-time import of a legacy repository `daecore.toml` when present
(otherwise using convention discovery), shows the exact plan, and on approval
appends the workspace stanza, registers the workspace in
`~/.daecore/config.toml`, and builds its corpus into the shared
`~/.daecore/index.db` tagged by `workspace_id`.

Every root is its own workspace. Two clones of one repository, or a clone and
its linked worktree, are two workspaces with two identities — they are separate
working copies with separate contents, and treating them as one made a recall
in either return the other's files. Absorbing an already-registered root is a
no-op update of that workspace, matched by the root itself.

`absorb NEW_PATH --reattach WORKSPACE` is the recovery form: it moves an
existing workspace to a new root, preserving its identity and source references
while rebuilding the corpus at the new location.
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.cli import exit_codes


@dataclass(frozen=True)
class AbsorbPlan:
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


@dataclass(frozen=True)
class WorkspaceIntakePostimage:
    """Exact authority result of one read-only workspace-intake preview."""

    payload: bytes
    authority_existed: bool
    authority_sha256: str | None
    policy_hash: str
    changed: bool


def _close_config_snapshot(config: Any) -> None:
    """Release an authoritative discovery snapshot when intake stops early."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is not None:
        snapshot_store.close()


def _prospective_workspace_policy(
    doc, workspace_id: str, sources, discovery, ignore_patterns=(),
):
    """Effective corpus policy this workspace has once its stanza exists.

    When the authority document already carries a stanza for the workspace
    that stanza governs. Otherwise the policy is computed against the stanza
    intake is about to author: the plan's declared sources (discovered
    sources are runtime facts, never configuration), the workspace's explicit
    cascade choice, and any imported legacy ignore lines, under the
    installation's global ignore layer.
    """
    import dataclasses

    from daecore.config.authority import WorkspaceStanza, resolve_workspace_policy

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


def _stamp_intake_policy(
    cfg: Any, workspace_id: str, *, ignore_patterns: tuple[str, ...],
) -> Any:
    """Carry the workspace's prospective authority policy on the intake config.

    The stamped ``ignore_patterns``/``policy_hash`` govern the discovery lane
    during resolution and are pinned into the build's inventory and ingestion
    receipts, so the absorbed index carries the same corpus-policy identity
    steady-state resolution computes from the written stanza.
    """
    import dataclasses

    from daecore.config.loader import _load_authority_or_template

    doc = _load_authority_or_template()
    policy = _prospective_workspace_policy(
        doc,
        workspace_id,
        cfg.sources,
        cfg.discovery,
        ignore_patterns=ignore_patterns,
    )
    return dataclasses.replace(
        cfg,
        ignore_patterns=policy.ignore_patterns,
        policy_hash=policy.policy_hash,
    )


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
        f'# Evidence: daecore reports ingestion --workspace {selector_label}',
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
        if source.reconstitute:
            lines.append('reconstitute = true')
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
    from daecore.config.authority import (
        authority_config_path,
        packaged_authority_template_bytes,
        parse_authority_document,
        validate_authority_document,
        workspace_policy_hash,
    )
    from daecore.config.legacy_intake import refuse_declared_ignore_widening

    sources = tuple(getattr(declared_config, 'sources', ()) or ())
    declared_sources = tuple(
        source
        for source in sources
        if getattr(source, 'origin', 'declared') == 'declared'
    )
    ignore_patterns = tuple(ignore_patterns)
    refuse_declared_ignore_widening(
        Path(entry.root_path), declared_sources, ignore_patterns,
    )

    active_path = authority_config_path()
    try:
        payload = active_path.read_bytes()
        authority_existed = True
    except FileNotFoundError:
        payload = packaged_authority_template_bytes()
        authority_existed = False
    current = parse_authority_document(payload, source=active_path)
    policy = _prospective_workspace_policy(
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

    The shared intake boundary for every registering verb: absorb calls it
    with its resolved plan config, install with a legacy repository-toml
    load (or ``None`` for a discovery-only workspace). Returns the updated
    registry.
    """
    from daecore.config.legacy_intake import load_legacy_ignore
    from daecore.workspace.config_transaction import run_intake_transaction

    if ignore_patterns is None:
        ignore_patterns = load_legacy_ignore(
            Path(entry.root_path) / '.daecoreignore'
        ).patterns
    else:
        ignore_patterns = tuple(ignore_patterns)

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


def _validate_absorb_plan(plan: AbsorbPlan) -> str | None:
    """Revalidate the identity, registry, config, and exact source file set."""
    from daecore.retrieval.indexer import _collect_source_files
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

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
        current_files = tuple(sorted(_collect_source_files(plan.workspace_config)))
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


def _reattach_corpus_builder():
    """Rebuild one workspace's corpus and publish it through the index authority."""

    def build(workspace_id: str) -> dict:
        from daecore.config import load_config
        from daecore.retrieval.indexer import build_workspace_index
        from daecore.workspace.registry import load_registry

        return build_workspace_index(
            load_config(), load_registry(), workspace_id,
        )

    return build


def _cmd_reattach(args, *, flow) -> int:
    """Move a registered workspace to a new root, preserving what it is."""
    from daecore import term
    from daecore.workspace.reattach import (
        ReattachAlreadyAtRoot,
        ReattachRefused,
        plan_reattach,
        recover_reattach,
        revalidate_plan,
        run_reattach,
    )
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import (
        AmbiguousWorkspaceError,
        ambiguity_rows,
        display_label,
    )

    selector = str(getattr(args, 'reattach', '') or '').strip()
    raw_path = getattr(args, 'path', None)
    if not raw_path:
        term.step(
            'fail', 'reattachment needs the new workspace path',
            detail='daecore absorb NEW_PATH --reattach WORKSPACE',
            stream=sys.stderr,
        )
        flow.finish('failed', detail='no destination root was given')
        return exit_codes.USAGE

    recovery = recover_reattach(build_corpus=_reattach_corpus_builder())
    if recovery.status == 'corrupt':
        term.step(
            'fail', 'a prior reattachment journal is unreadable',
            detail=recovery.detail, stream=sys.stderr,
        )
        flow.finish(
            'failed', detail='reattachment journal requires manual resolution',
        )
        return exit_codes.FAILED
    if recovery.status == 'pending':
        term.step(
            'warn', 'a prior reattachment is still pending',
            detail=recovery.detail, stream=sys.stderr,
        )
        flow.finish('partial', detail='prior corpus rebuild is still pending')
        return exit_codes.PARTIAL
    if recovery.status in ('completed', 'reverted'):
        term.step(
            'info', 'prior reattachment recovered',
            detail=recovery.detail, stream=sys.stderr,
        )

    flow.stage('preflight', 'Resolving reattachment', detail=selector)
    try:
        registry = load_registry()
    except ValueError as exc:
        term.step(
            'fail', 'workspace registry unreadable',
            detail=str(exc), stream=sys.stderr,
        )
        flow.finish('failed', detail='workspace registry could not be read')
        return exit_codes.FAILED

    try:
        plan = plan_reattach(registry, selector, raw_path)
    except ReattachAlreadyAtRoot as exc:
        # The state the user asked for already holds — the same honest no-op
        # contract as repeating absorb against a registered root, and what a
        # retry of a crash-recovered reattachment lands on.
        term.step('ok', 'workspace already at that root', detail=str(exc),
                  stream=sys.stderr)
        flow.finish('ready', detail='the workspace already lives at that root')
        return exit_codes.OK
    except ReattachRefused as exc:
        cause = exc.__cause__
        if isinstance(cause, AmbiguousWorkspaceError):
            term.panel(
                'workspaces matching that name',
                ambiguity_rows(cause.matches),
                stream=sys.stderr,
            )
        term.step(
            'fail', 'reattachment refused', detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint(
            'daecore absorb NEW_PATH --reattach WORKSPACE', stream=sys.stderr,
        )
        flow.finish('failed', detail='reattachment could not be planned')
        return exit_codes.FAILED

    entry = registry.get(plan.workspace_id)
    rows = [
        ('workspace', display_label(entry, registry)),
        ('old root', plan.old_root + ('' if plan.old_root_exists else ' (missing)')),
        ('new root', plan.new_root),
        ('provenance', plan.provenance_note),
        ('identity', 'preserved - memory attribution and history are unchanged'),
        ('source references', 'preserved - corpus rebuilt from the new root'),
    ]
    rows.extend(('changes', note) for note in plan.unpreserved)
    flow.stage('resolved', 'Resolved reattachment', detail=plan.new_root)
    term.panel('reattachment', rows, stream=sys.stderr)

    from daecore.cli.approval import approve_binary

    flow.stage(
        'approval', 'Approval',
        detail=(
            '--yes' if bool(getattr(args, 'yes', False))
            else 'interactive confirmation'
        ),
    )
    decision = approve_binary(
        prompt=(
            f"Move '{plan.display_name}' to {plan.new_root} and rebuild its "
            "corpus?"
        ),
        assume_yes=bool(getattr(args, 'yes', False)),
        dry_run=False,
        stream=sys.stderr,
    )
    if not decision.approved:
        term.step(
            'skip', 'reattachment not approved',
            detail=decision.detail or None, stream=sys.stderr,
        )
        flow.finish(
            'failed' if decision.status.value == 'refused' else 'interrupted',
            detail='reattachment was not approved',
        )
        return exit_codes.FAILED
    flow.approval_granted(
        detail=(
            '--yes approval recorded'
            if bool(getattr(args, 'yes', False))
            else 'interactive approval granted'
        ),
    )

    stale = revalidate_plan(plan)
    if stale:
        term.step(
            'fail', 'approved reattachment is stale',
            detail=f'{stale}; nothing was moved', stream=sys.stderr,
        )
        flow.finish(
            'failed', detail='approved reattachment no longer matches disk',
        )
        return exit_codes.FAILED

    flow.stage('apply', 'Moving workspace', detail=plan.new_root)
    try:
        with term.suspend_live_output(stream=sys.stderr):
            stats = run_reattach(plan, build_corpus=_reattach_corpus_builder())
    except ReattachRefused as exc:
        term.step(
            'fail', 'reattachment refused', detail=str(exc), stream=sys.stderr,
        )
        flow.finish(
            'failed', detail='reattachment was refused at the write boundary',
        )
        return exit_codes.FAILED
    except Exception as exc:  # noqa: BLE001 - the journal owns convergence
        term.step(
            'fail', 'reattachment did not complete',
            detail=f'{type(exc).__name__}: {exc}', stream=sys.stderr,
        )
        term.step(
            'warn', 'the workspace root has moved',
            detail='its corpus rebuild is incomplete and resumes on the next '
                   '`daecore absorb` (with or without --reattach)',
            stream=sys.stderr,
        )
        term.fix_hint(
            f'daecore absorb {plan.new_root} --reattach {selector}',
            stream=sys.stderr,
        )
        flow.finish(
            'partial', detail='reattachment root moved; corpus rebuild pending',
        )
        return exit_codes.PARTIAL

    detail = (
        f"{plan.display_name} now lives at {plan.new_root} "
        f"({stats.get('chunk_count', 0)} chunks)"
    )
    term.step('ok', 'workspace reattached', detail=detail, stream=sys.stderr)
    flow.finish('ready', detail=detail)
    return exit_codes.OK


def cmd_absorb(args) -> int:
    """Render the connected lifecycle register around workspace intake."""
    from daecore import term

    reattaching = bool(getattr(args, 'reattach', None))
    label = 'Workspace reattachment' if reattaching else 'Workspace intake'
    with term.lifecycle(label, stream=sys.stderr) as flow:
        rc = (
            _cmd_reattach(args, flow=flow) if reattaching
            else _cmd_absorb(args, flow=flow)
        )
        if not flow.finished:
            flow.finish(
                'complete' if rc == exit_codes.OK else 'failed',
                detail='workspace intake did not reach verified readiness',
            )
        return rc


def _cmd_absorb(args, *, flow) -> int:
    """Register a workspace and (re)build the shared global index."""
    from daecore import term
    from daecore.workspace.identity import (
        WorkspaceIdentity,
        default_display_name,
        describe_root,
        mint_workspace_id,
        normalize_root,
    )
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from daecore.workspace.scope import (
        display_label,
        workspace_at_root,
        workspace_owning_path,
        workspaces_under_root,
    )

    raw_path = getattr(args, 'path', None)
    try:
        root = normalize_root(raw_path) if raw_path else normalize_root(Path.cwd())
    except OSError as exc:
        flow.stage('preflight', 'Checking workspace path', detail='unreadable')
        term.step(
            'fail', 'workspace path could not be resolved',
            detail=str(exc), stream=sys.stderr,
        )
        term.fix_hint('daecore absorb <path>', stream=sys.stderr)
        return exit_codes.FAILED
    if not root.is_dir():
        flow.stage('preflight', 'Checking workspace path', detail='not a directory')
        term.step(
            'fail', f'{root} is not a directory',
            detail='choose an existing workspace directory',
            stream=sys.stderr,
        )
        term.fix_hint('daecore absorb <path>', stream=sys.stderr)
        return exit_codes.FAILED

    # A crashed prior intake must converge before this one plans against
    # the registry/authority pair it may still be holding apart.
    from daecore.workspace.config_transaction import recover_config_transaction

    recovery = recover_config_transaction()
    if recovery.status == 'corrupt':
        term.step(
            'fail',
            'a prior workspace intake journal is unreadable',
            detail=recovery.detail,
            stream=sys.stderr,
        )
        flow.finish('failed', detail='intake journal requires manual resolution')
        return exit_codes.FAILED
    if recovery.status in ('completed', 'reverted'):
        term.step(
            'info',
            'prior workspace intake recovered',
            detail=recovery.detail,
            stream=sys.stderr,
        )

    # A crashed reattachment converges here too, not only on the next
    # --reattach: its journal describes a finished root move whose corpus
    # rebuild is pending, and this command is about to rebuild anyway.
    from daecore.workspace.reattach import recover_reattach

    reattach_recovery = recover_reattach(build_corpus=_reattach_corpus_builder())
    if reattach_recovery.status == 'corrupt':
        term.step(
            'fail',
            'a prior reattachment journal is unreadable',
            detail=reattach_recovery.detail,
            stream=sys.stderr,
        )
        flow.finish(
            'failed', detail='reattachment journal requires manual resolution',
        )
        return exit_codes.FAILED
    if reattach_recovery.status == 'pending':
        term.step(
            'warn', 'a prior reattachment is still pending',
            detail=reattach_recovery.detail, stream=sys.stderr,
        )
        flow.finish('partial', detail='prior corpus rebuild is still pending')
        return exit_codes.PARTIAL
    if reattach_recovery.status in ('completed', 'reverted'):
        term.step(
            'info',
            'prior reattachment recovered',
            detail=reattach_recovery.detail,
            stream=sys.stderr,
        )

    existing = load_registry()
    # The ROOT identifies the workspace. A repeat absorb of the exact registered
    # root updates that workspace in place; anything else is a new root and gets
    # its own minted identity, even when it shares a remote, a first commit, or
    # a checked-out revision with one already registered.
    registered = workspace_at_root(existing, root)
    is_update = registered is not None
    flow.stage('preflight', 'Checking workspace path', detail=str(root))
    if registered is None:
        container = workspace_owning_path(existing, root)
        if container is not None:
            from daecore.workspace.scope import display_label

            term.step(
                'fail',
                'this path is inside a registered workspace',
                detail=(
                    f'{display_label(container, existing)} already owns '
                    f'{normalize_root(container.root_path)}; absorb that root, '
                    'or move this directory outside it to register it separately'
                ),
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='workspace intake cannot register a path inside a registered root',
            )
            return exit_codes.FAILED
        swallowed = workspaces_under_root(existing, root)
        if swallowed:
            # The other direction of the same overlap: registering a parent
            # over an existing workspace would index that workspace's files a
            # second time under a new identity, rows the watcher's
            # deepest-root-wins routing would then never refresh.
            from daecore.workspace.scope import display_label

            rows = ', '.join(
                f'{display_label(w, existing)} ({normalize_root(w.root_path)})'
                for w in swallowed
            )
            term.step(
                'fail',
                'this path contains registered workspaces',
                detail=(
                    f'{rows}; absorb subdirectories separately, or move the '
                    'contained workspace out first'
                ),
                stream=sys.stderr,
            )
            flow.finish(
                'failed',
                detail='workspace intake cannot register a root over a registered one',
            )
            return exit_codes.FAILED
    provenance = describe_root(root)
    if registered is not None:
        ident = WorkspaceIdentity(
            workspace_id=registered.workspace_id,
            display_name=default_display_name(root),
            root_path=str(root),
            provenance=provenance,
        )
    else:
        ident = WorkspaceIdentity(
            workspace_id=mint_workspace_id(
                {w.workspace_id for w in existing.workspaces}
            ),
            display_name=default_display_name(root),
            root_path=str(root),
            provenance=provenance,
        )
    if registered is not None and registered.disabled:
        term.state_notice(
            'Workspace is disabled',
            detail=f'{registered.display_name} is excluded from indexing',
            action_label='enable',
            action=f'daecore enable {registered.display_name}',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='workspace intake is blocked until the workspace is enabled',
        )
        return exit_codes.DISABLED

    # New intake may read repository files once. Repeat absorb is different:
    # the authority stanza is already sovereign, so repository-local config and
    # ignore files are not even opened. This prevents an inert legacy file from
    # rebuilding a corpus that contradicts the stanza's pinned policy hash.
    indexable = False
    toml_path = root / 'daecore.toml'
    ignore_input: tuple[str, ...] = ()
    if is_update:
        from daecore.config.authority import authority_config_path

        config_path = authority_config_path()
        try:
            config_payload = config_path.read_bytes()
        except OSError as exc:
            term.step(
                'fail', 'configuration authority is unreadable',
                detail=f'{config_path}: {exc}', stream=sys.stderr,
            )
            return exit_codes.FAILED
        config_exists = True
        ignore_path = None
        ignore_hash = None
    else:
        config_path = toml_path
        try:
            config_payload = toml_path.read_bytes()
        except FileNotFoundError:
            config_payload = None
        except OSError as exc:
            term.step(
                'fail', 'workspace configuration is unreadable',
                detail=f'{toml_path}: {exc}', stream=sys.stderr,
            )
            return exit_codes.FAILED
        config_exists = config_payload is not None
        ignore_path = root / '.daecoreignore'
        try:
            from daecore.config.legacy_intake import load_legacy_ignore

            legacy_ignore = load_legacy_ignore(ignore_path)
            ignore_input = legacy_ignore.patterns
            ignore_payload = legacy_ignore.payload
        except (OSError, ValueError) as exc:
            term.step(
                'fail', 'workspace ignore input is invalid',
                detail=str(exc), stream=sys.stderr,
            )
            return exit_codes.FAILED
        ignore_hash = (
            hashlib.sha256(ignore_payload).hexdigest()
            if ignore_payload is not None
            else None
        )
    config_hash = (
        hashlib.sha256(config_payload).hexdigest()
        if config_payload is not None
        else None
    )
    cfg = None
    with term.task('Resolving sources', stream=sys.stderr) as t:
        if is_update:
            source_mode = 'authority'
            try:
                import dataclasses as _dataclasses

                from daecore.config import load_config
                from daecore.retrieval import indexer as _indexer
                from daecore.retrieval.indexer import _collect_source_files

                root_config = load_config()
                current_entry = _dataclasses.replace(
                    registered,
                    display_name=ident.display_name,
                    root_path=str(root),
                    git_remote=ident.git_remote,
                )
                with term.suspend_live_output(stream=sys.stderr):
                    cfg = _indexer._resolve_workspace_config(
                        current_entry,
                        embedder_model=root_config.embedder_model,
                        embed_for_admission=True,
                        scope_label=root.name,
                    )
                if cfg is None:
                    raise RuntimeError('workspace authority resolution returned no config')
                cfg = _dataclasses.replace(
                    cfg,
                    index_path=root_config.index_path,
                )
                resolved_files = tuple(sorted(_collect_source_files(cfg)))
                n_sources = len(cfg.sources)
                indexable = n_sources > 0 and bool(resolved_files)
            except Exception as exc:  # noqa: BLE001
                _close_config_snapshot(cfg)
                t.stop('fail', detail='authority stanza invalid')
                term.step(
                    'fail', 'workspace authority resolution failed',
                    detail=f'{config_path}: {exc}', stream=sys.stderr,
                )
                return exit_codes.FAILED
        elif config_exists:
            source_mode = 'toml'
            from daecore.retrieval import indexer as _indexer
            from daecore.retrieval.indexer import _collect_source_files
            from daecore.retrieval.workspace_resolution import _merge_discovery_lane
            try:
                with term.suspend_live_output(stream=sys.stderr):
                    import dataclasses as _dataclasses

                    from daecore.config import load_config
                    from daecore.config.loader import load_legacy_workspace_policy

                    legacy_cfg = load_legacy_workspace_policy(
                        toml_path, repo_root=root,
                    )
                    cfg = _dataclasses.replace(
                        load_config(),
                        repo_root=root,
                        sources=legacy_cfg.sources,
                        discovery=legacy_cfg.discovery,
                    )
                    cfg = _stamp_intake_policy(
                        cfg, ident.workspace_id, ignore_patterns=ignore_input,
                    )
                    cfg = _merge_discovery_lane(
                        cfg,
                        embedder_model=cfg.embedder_model,
                        embed_for_admission=True,
                        scope_label=root.name,
                        skip_discovery_lane=False,
                    )
                if cfg.discovery.cascade and cfg.discovery_inventory is None:
                    raise ValueError('discovery admission snapshot is unavailable')
                cfg = _indexer._freeze_build_source_plan(cfg)
                n_sources = len(cfg.sources)
                # Indexability keys on RESOLVED files, not declared source count:
                # a `[[sources]]` over an existing-but-empty dir resolves to zero
                # files and would otherwise register a dead workspace that builds
                # a 0-chunk index (the EmptyRebuildError guard never fires on a
                # fresh N=1 absorb). Expanding the sources here -- the same
                # `expand_paths` the build uses -- rejects that at the gate.
                resolved_files = tuple(sorted(_collect_source_files(cfg)))
                n_resolved = len(resolved_files)
                if hashlib.sha256(toml_path.read_bytes()).hexdigest() != config_hash:
                    raise ValueError('workspace configuration changed while resolving sources')
            except Exception as e:  # noqa: BLE001
                _close_config_snapshot(cfg)
                t.stop('fail', detail=f'{toml_path.name} invalid')
                term.step(
                    'fail', 'workspace configuration is invalid',
                    detail=f'{toml_path}: {e}', stream=sys.stderr,
                )
                term.fix_hint(f'daecore absorb "{root}"', stream=sys.stderr)
                return exit_codes.FAILED
            indexable = n_sources > 0 and n_resolved > 0
        else:
            source_mode = 'autodetect'
            # Resolve the same embed-gated convention plan the build will use.
            # Its disk-backed source snapshot remains attached through approval
            # and is consumed by the scoped build without a second resolve.
            from daecore.retrieval import indexer as _indexer
            from daecore.retrieval.indexer import _collect_source_files

            try:
                with term.suspend_live_output(stream=sys.stderr):
                    from daecore.config import load_config
                    from daecore.config.loader import _load_authority_or_template

                    root_config = load_config()
                    intake_policy = _prospective_workspace_policy(
                        _load_authority_or_template(),
                        ident.workspace_id,
                        (),
                        None,
                        ignore_patterns=ignore_input,
                    )
                    cfg = _indexer._autodetect_workspace_config(
                        root,
                        embedder_model=root_config.embedder_model,
                        embed_for_admission=True,
                        scope_label=root.name,
                        ignore_rules=intake_policy.ignore_rules,
                        policy_hash=intake_policy.policy_hash,
                    )
                if cfg is None:
                    raise RuntimeError('workspace source resolution returned no config')
                import dataclasses as _dataclasses

                cfg = _dataclasses.replace(
                    cfg,
                    ignore_patterns=intake_policy.ignore_patterns,
                    policy_hash=intake_policy.policy_hash,
                )
                report = cfg.admission_report
                indexable = bool(report is not None and report.admitted)
                if indexable:
                    resolved_files = tuple(sorted(_collect_source_files(cfg)))
                    n_sources = len(cfg.sources)
                    indexable = n_sources > 0 and bool(resolved_files)
                else:
                    _close_config_snapshot(cfg)
                    resolved_files = ()
                    n_sources = 0
            except Exception as e:  # noqa: BLE001
                _close_config_snapshot(cfg)
                t.stop('fail', detail='autodetect failed')
                term.step(
                    'fail', 'workspace autodetect failed',
                    detail=f'{root}: {e}', stream=sys.stderr,
                )
                term.fix_hint(f'daecore absorb "{root}"', stream=sys.stderr)
                return exit_codes.FAILED
        n_docs = len(resolved_files)
        if not indexable:
            _close_config_snapshot(cfg)
            t.stop('fail', detail='nothing to index')
            if config_exists:
                why = (
                    'no [[sources]] in the workspace configuration' if n_sources == 0
                    else 'the configured [[sources]] resolve to no files '
                         '(check path / glob / recursive)'
                )
            else:
                why = 'no indexable docs found'
            term.step(
                'fail', 'workspace has nothing to index',
                detail=f'{root}: {why}; nothing was registered',
                stream=sys.stderr,
            )
            term.fix_hint('daecore absorb <path>', stream=sys.stderr)
            return exit_codes.FAILED
        try:
            source_preimages = tuple(
                (path, hashlib.sha256(path.read_bytes()).hexdigest())
                for path in resolved_files
            )
        except OSError as e:
            _close_config_snapshot(cfg)
            t.stop('fail', detail='source snapshot failed')
            term.step(
                'fail', 'workspace source is unreadable',
                detail=f'{type(e).__name__}: {e}', stream=sys.stderr,
            )
            return exit_codes.FAILED
        t.stop(detail=f'{n_sources} source(s) ({source_mode}) · {n_docs} docs')

    target_index = Path(cfg.index_path)

    provenance_label = ident.provenance.describe() or 'no git provenance'

    plan = AbsorbPlan(
        entry=WorkspaceEntry(
            workspace_id=ident.workspace_id,
            display_name=ident.display_name,
            root_path=str(root),
            git_remote=ident.git_remote,
            added_at=datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
        ),
        target_index=target_index,
        is_update=is_update,
        source_count=n_sources,
        document_count=n_docs,
        workspace_config=cfg,
        resolved_files=resolved_files,
        source_preimages=source_preimages,
        config_path=config_path,
        config_exists=config_exists,
        config_hash=config_hash,
        ignore_path=ignore_path,
        ignore_hash=ignore_hash,
        registry=existing,
    )
    flow.stage(
        'resolved',
        'Resolved workspace intake',
        detail=f'{plan.source_count} sources; {plan.document_count} docs; '
               f'{"update" if plan.is_update else "new registration"}',
    )

    term.panel(
        'context',
        [
            ('workspace', ident.display_name),
            ('root', str(root)),
            ('provenance', provenance_label),
            (
                'configuration',
                str(plan.config_path) if plan.config_exists else 'convention discovery',
            ),
            ('sources', f'{plan.source_count} ({source_mode})'),
            ('docs', str(plan.document_count)),
            ('target index', str(plan.target_index)),
        ],
        stream=sys.stderr,
    )

    name_collisions = [
        w for w in existing.workspaces
        if w.display_name == ident.display_name
        and w.workspace_id != ident.workspace_id
    ]
    if name_collisions:
        from daecore.workspace.identity import qualified_name

        term.step(
            'info',
            'another workspace shares this name',
            detail=(
                'name it as '
                f'{qualified_name(ident.display_name, ident.workspace_id)} '
                'where a command needs one exactly'
            ),
            stream=sys.stderr,
        )

    from daecore.cli.approval import approve_binary

    declared_sources = tuple(
        source
        for source in plan.workspace_config.sources
        if getattr(source, 'origin', 'declared') == 'declared'
    )
    try:
        from daecore.config.legacy_intake import refuse_declared_ignore_widening

        refuse_declared_ignore_widening(
            root, declared_sources, ignore_input,
        )
    except Exception as exc:  # ConfigError / filesystem resolution failure
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail', 'workspace intake overlap check failed',
            detail=str(exc), stream=sys.stderr,
        )
        return exit_codes.FAILED
    verb = 'Update' if plan.is_update else 'Register'
    flow.stage(
        'approval',
        'Approval',
        detail='--yes' if bool(getattr(args, 'yes', False)) else 'interactive confirmation',
    )
    decision = approve_binary(
        prompt=(
            f"{verb} '{plan.entry.display_name}' and rebuild the shared index?"
        ),
        assume_yes=bool(getattr(args, 'yes', False)),
        dry_run=False,
        stream=sys.stderr,
    )
    if not decision.approved:
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'skip', 'workspace intake not approved',
            detail=decision.detail or None, stream=sys.stderr,
        )
        if decision.status.value == 'refused':
            term.fix_hint('daecore absorb <path> --yes', stream=sys.stderr)
        flow.finish(
            'failed' if decision.status.value == 'refused' else 'interrupted',
            detail='workspace intake was not approved',
        )
        return exit_codes.FAILED
    flow.approval_granted(
        detail=(
            '--yes approval recorded'
            if bool(getattr(args, 'yes', False))
            else 'interactive approval granted'
        ),
    )

    stale = _validate_absorb_plan(plan)
    if stale:
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail',
            'approved absorb plan is stale',
            detail=f'{stale}; nothing was registered or indexed',
            stream=sys.stderr,
        )
        flow.finish(
            'failed',
            detail='approved workspace intake no longer matches disk; nothing changed',
        )
        return exit_codes.FAILED

    entry = plan.entry
    flow.stage('apply', 'Registering workspace', detail=entry.display_name)
    try:
        # One recoverable unit: the stanza append and the registry entry
        # land together or not at all (journaled; recovery converges any
        # crash between the two writes).
        registry = perform_workspace_intake(
            entry,
            declared_config=plan.workspace_config,
            expected_registry=plan.registry,
            ignore_patterns=ignore_input,
            expected_policy_hash=plan.workspace_config.policy_hash,
        )
    except (OSError, ValueError, TimeoutError) as exc:
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail', 'workspace registration failed', detail=str(exc), stream=sys.stderr,
        )
        flow.finish('failed', detail='workspace intake could not be persisted')
        return exit_codes.FAILED
    term.step(
        'ok',
        'registered workspace',
        detail=(
            f'{display_label(entry, registry)} '
            f'({ident.root_path})'
        ),
        stream=sys.stderr,
    )
    imported_ignore = ignore_input if not plan.is_update else ()
    if imported_ignore:
        term.step(
            'info',
            'imported repository ignore patterns',
            detail=(
                f'{len(imported_ignore)} pattern(s) from .daecoreignore now '
                'live in the configuration authority; the file is inert'
            ),
            stream=sys.stderr,
        )

    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.retrieval.indexer import build_workspace_index
    flow.stage('verify', 'Building and verifying index', detail=entry.display_name)
    term.step(
        'info',
        'indexing workspace',
        detail=entry.display_name,
        stream=sys.stderr,
    )
    try:
        # Registration changes the canonical registry signature. Reload the
        # root config after the transaction so the published generation is
        # stamped with the post-intake membership, never the plan's preimage.
        from daecore.config import load_config

        root_config = load_config()
        # The indexer still owns legacy direct stderr diagnostics. Clear the
        # active lifecycle row around that foreign output so progress can
        # never concatenate onto the rail's live verification stage.
        with term.suspend_live_output(stream=sys.stderr):
            stats = build_workspace_index(
                root_config,
                registry,
                ident.workspace_id,
                workspace_config_override=plan.workspace_config,
                expected_source_preimages=plan.source_preimages,
            )
    except ResidencyEscalationRequired as exc:
        # This hardware cannot host a live full index build, so the build core
        # withheld it BEFORE loading any model. Absorb has already registered
        # the workspace (its durable intake intent), and that stays done; only
        # the index build was withheld. `daecore refresh` re-resolves residency
        # and runs the build under maintenance, which stops the daemon and
        # re-probes — so it is a real remedy even for a host-memory refusal.
        # str(exc) is the decision's neutral one-sentence reason (no raw
        # hardware telemetry, no private paths), safe to show verbatim.
        _close_config_snapshot(plan.workspace_config)
        term.step(
            'fail', 'index build requires exclusive maintenance',
            detail=str(exc), stream=sys.stderr,
        )
        term.step(
            'warn', 'workspace registration retained',
            detail=f'{entry.display_name}; the index build did not run on this '
                   'hardware and completes under maintenance',
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
        flow.finish(
            'failed',
            detail='workspace registered; index build deferred to offline maintenance',
        )
        return exit_codes.FAILED
    except Exception as e:  # noqa: BLE001 — registry intent persists; index is retryable
        _close_config_snapshot(plan.workspace_config)
        # The workspace is registered (the operator's deliberate intake intent),
        # but the index build failed — typically transient (embedder OOM, model
        # download stall, Ctrl-C) on a valid root. The registry is the
        # durable record of intent and indexing is retryable, so DON'T roll back
        # the entry; a plain `daecore refresh` rebuilds it. Surface the failure
        # honestly so the earlier "registered workspace" step doesn't read as a
        # full success followed by an unhandled traceback.
        term.step(
            'fail', 'indexing failed',
            detail=f'{type(e).__name__}: {e}', stream=sys.stderr,
        )
        term.step(
            'warn', 'workspace registration retained',
            detail=f'{entry.display_name}; the index build can be retried',
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh', stream=sys.stderr)
        flow.finish(
            'failed',
            detail='workspace registered; corpus projection remains unavailable',
        )
        return exit_codes.FAILED
    _close_config_snapshot(plan.workspace_config)
    publication_incomplete = stats.get('publication_incomplete')
    if publication_incomplete:
        term.step(
            'warn',
            'publication did not complete',
            detail=(
                f'{publication_incomplete}; the workspace remains registered '
                'and a global refresh completes publication'
            ),
            stream=sys.stderr,
        )
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
        flow.finish(
            'partial',
            detail='workspace registered; index publication remains incomplete',
        )
        return exit_codes.DRIFT
    n_ws = stats.get('workspaces', 1)
    if stats.get('scoped'):
        detail = (
            f"{stats['chunk_count']} chunks in workspace "
            f"'{entry.display_name}' -> {target_index}"
        )
    else:
        detail = (
            f"{stats['chunk_count']} chunks across {n_ws} workspace(s) -> {target_index}"
        )
    term.step('ok', 'index updated', detail=detail, stream=sys.stderr)
    from daecore.workspace.scope import display_label

    term.step(
        'info',
        'ingestion evidence',
        detail=(
            'daecore reports ingestion --workspace '
            f'{display_label(entry, load_registry())}'
        ),
        stream=sys.stderr,
    )
    flow.finish('ready', detail=detail)
    return exit_codes.OK


__all__ = ['cmd_absorb', 'perform_workspace_intake']
