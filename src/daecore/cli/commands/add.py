"""Workspace intake: review one resolved plan, approve it, and report its actual outcome."""
from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.retrieval.build.results import PublicationStatus
from daecore.workspace import intake


def _plan_payload(plan) -> dict:
    from daecore.workspace.reattach import ReattachPlan

    if isinstance(plan, ReattachPlan):
        return {'change': 'reattach', 'workspace_id': plan.workspace_id, 'workspace': plan.display_name,
                'old_root': plan.old_root, 'root': plan.new_root, 'identity_preserved': True,
                'unpreserved': list(plan.unpreserved), 'index_build_required': True}
    entry = plan.entry
    common = {'workspace_id': entry.workspace_id, 'workspace': entry.display_name, 'root': entry.root_path}
    if isinstance(plan, intake.UnchangedIntake):
        return {**common, 'change': 'none', 'complete': plan.complete, 'detail': plan.detail}
    return {**common, 'change': 'resume' if plan.is_update else 'register',
            'source_count': plan.source_count, 'document_count': plan.document_count,
            'documents': [path.relative_to(entry.root_path).as_posix() for path in plan.resolved_files],
            'complete': True, 'index_build_required': _builds_index(plan),
            'agent_memory': None if plan.is_update else _agent_memory_note()}


def _builds_index(plan) -> bool:
    """Whether applying ``plan`` builds: always when an index exists to record the workspace in, even with
    nothing to index; without one, only for documents, so a folder with nothing to index makes no empty index."""
    from daecore.storage.index.generations import index_exists

    return bool(plan.document_count) or index_exists(plan.target_index)


def _agent_memory_note() -> str:
    from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS

    apps = ' and '.join(item.display_name for item in NATIVE_MEMORY_PROVIDERS if item.workspace_scoped)
    return (
        f'{apps} memory for this folder connects at the next sync, '
        'unless you disconnected it or left it unticked in setup'
    )


def _render_plan(plan, payload, out) -> None:
    from daecore.workspace.reattach import ReattachPlan

    rows = [('workspace', payload['workspace']), ('root', str(Path(payload['root'])))]
    if isinstance(plan, ReattachPlan):
        rows.extend([('old root', str(Path(plan.old_root))), ('identity', 'preserved'),
                     ('source references', 'preserved; indexed files rebuilt at the new root')])
        rows.extend(('changes', note) for note in plan.unpreserved)
    else:
        rows.extend([('provenance', plan.entry.git_remote or 'no git provenance'),
                     ('sources', str(plan.source_count)), ('documents', str(plan.document_count))])
        if payload['agent_memory']:
            rows.append(('agent memory', payload['agent_memory']))
        collisions = [w for w in plan.registry.workspaces if w.display_name == plan.entry.display_name
                      and w.workspace_id != plan.entry.workspace_id]
        if collisions:
            from daecore.workspace.identity import qualified_name

            rows.append(('name shared', qualified_name(plan.entry.display_name, plan.entry.workspace_id)))
    term.panel('Workspace', rows, stream=out)


def _apply_intake(plan, flow, out) -> tuple[int, str, dict]:
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.retrieval.rebuild import rebuild_index

    stale = intake.validate_intake_plan(plan)
    if stale:
        return exit_codes.FAILED, 'approved workspace intake no longer matches disk; nothing changed: '+stale, {}
    entry = plan.entry
    if plan.is_update:
        registry = plan.registry
    else:
        flow.stage('apply', 'Adding workspace', detail=entry.display_name, settled='Workspace registered')
        registry = intake.perform_workspace_intake(
            entry, declared_config=plan.workspace_config, expected_registry=plan.registry,
            expected_authority_existed=plan.authority_exists, expected_authority_sha256=plan.authority_hash,
            expected_policy_hash=plan.workspace_config.policy_hash,
            review=plan.review,
        )
    if not _builds_index(plan):
        return exit_codes.OK, 'workspace registered; nothing to index yet', {'registered': True}
    flow.stage('verify', 'Indexing workspace files', detail=entry.display_name, settled='Workspace files indexed')
    try:
        # The membership transaction changed the configuration signature. The
        # build runs even with nothing to index: it records the workspace and
        # any file it left out, which sync and per-file updates read.
        root_config = load_config()
        pin_gpu_reserve_mb(root_config.resources.gpu_reserve_mb)
        with term.suspend_live_output(stream=out):
            stats = rebuild_index(root_config, registry, workspace_id=entry.workspace_id,
                                  workspace_config_overrides={entry.workspace_id: plan.approval})
    except ResidencyEscalationRequired as exc:
        term.step('fail', 'Index build requires exclusive maintenance', detail=str(exc), stream=out)
        term.fix_hint('daecore refresh', stream=out)
        return (exit_codes.FAILED if plan.is_update else exit_codes.PARTIAL,
                'workspace registered; index build deferred to offline maintenance',
                {'registered': True, 'reason': str(exc), 'fix': 'daecore refresh'})
    except Exception as exc:  # noqa: BLE001 - registration is durable; corpus build is retryable
        term.step('fail', 'Indexing failed', detail=term.reason(exc), stream=out)
        term.step('warn', 'Workspace registration retained', detail=entry.display_name, stream=out)
        term.fix_hint('daecore refresh', stream=out)
        return (exit_codes.FAILED if plan.is_update else exit_codes.PARTIAL,
                'workspace registered; its files are not searchable yet',
                {'registered': True, 'reason': term.reason(exc), 'fix': 'daecore refresh'})
    pending = PublicationStatus.from_result(stats).pending_corpus_reason
    if pending:
        term.step('warn', 'Publication did not complete', detail=str(pending), stream=out)
        term.fix_hint('daecore refresh', stream=out)
        return (exit_codes.PARTIAL, 'workspace registered; index publication remains incomplete',
                {'registered': True, 'publication_complete': False, 'reason': str(pending), 'fix': 'daecore refresh'})
    from daecore.workspace.scope import selector_argument

    term.step('info', 'Ingestion evidence', detail=f'daecore sources --workspace {selector_argument(entry, registry)}', stream=out)
    # The shared total also holds other workspaces and saved or imported memory.
    workspace_chunks = stats['workspace_chunks'].get(entry.workspace_id, 0)
    detail = (f"{term.count(workspace_chunks, 'passage')} in workspace '{entry.display_name}'" if workspace_chunks
              else 'workspace registered; nothing to index yet')
    return exit_codes.OK, detail, {
        'registered': True, 'publication_complete': True, 'chunk_count': stats['chunk_count'],
        'workspace_chunk_count': workspace_chunks,
    }


def _apply_reattach(plan, flow, out) -> tuple[int, str, dict]:
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.workspace.reattach import ReattachRefused, run_reattach
    from daecore.workspace.registry import load_registry

    flow.stage('apply', 'Moving workspace', detail=plan.new_root)
    try:
        pin_gpu_reserve_mb(load_config().resources.gpu_reserve_mb)
        with term.suspend_live_output(stream=out):
            stats = run_reattach(plan, build_corpus=intake.rebuild_registered_workspace)
    except ReattachRefused as exc:
        return exit_codes.FAILED, str(exc), {}
    except Exception as exc:  # noqa: BLE001 - report whether the root move actually landed
        from daecore.workspace.identity import root_key

        current = load_registry().get(plan.workspace_id)
        # The registry stores forward slashes; the plan holds the native spelling.
        moved = current is not None and root_key(current.root_path) == root_key(plan.new_root)
        term.step('fail', 'Reattachment did not complete', detail=str(exc), stream=out)
        return (exit_codes.PARTIAL if moved else exit_codes.FAILED,
                'workspace root moved; corpus rebuild pending' if moved else 'workspace root was not moved',
                {'root_moved': moved, 'reason': str(exc)})
    pending = PublicationStatus.from_result(stats).pending_corpus_reason
    if pending:
        return exit_codes.PARTIAL, 'workspace root moved; corpus catch-up is pending', {'root_moved': True, 'publication_complete': False}
    return exit_codes.OK, f"{plan.display_name} now lives at {plan.new_root} ({term.count(stats.get('chunk_count', 0), 'passage')})", {
        'root_moved': True, 'publication_complete': True, 'chunk_count': stats.get('chunk_count', 0),
    }


def _project_offers(entry, *, preview, assume_yes, as_json, flow, out, newly_registered=False):
    from daecore.approval import approve_binary
    from daecore.cli.common import project_link_prompt
    from daecore.workspace.config_transaction import refresh_registered
    from daecore.workspace.project_membership import local_descriptor, read_projects
    from daecore.workspace.registry import load_registry

    with term.loading('Checking project links', flow=flow):
        registry = load_registry()
        descriptor = local_descriptor(entry)
        view = read_projects(registry)
        offers = view.offers(entry, descriptor.remote)
    accepted = []
    results = []
    for original, label, reason in offers:
        approved = False
        if preview and not as_json:
            term.step('info', f'{label} can link to {entry.display_name}', detail=reason, stream=out)
        if not preview and not assume_yes and not as_json:
            approved = approve_binary(prompt=project_link_prompt(label, entry.display_name, reason),
                                      assume_yes=False, dry_run=False, stream=out).approved
        if approved:
            accepted.append((original, label, reason))
        results.append(dict(project=label, reason=reason, linked=approved))
    if not preview and (accepted or (not newly_registered and view.descriptors.get(entry.workspace_id) != descriptor)):
        with term.loading('Saving project links', flow=flow):
            refresh_registered(entry, descriptor, accepted)
    return results


def _approve_intake(plan, prompt, assume_yes, out):
    from daecore.approval import ApprovalDecision, ApprovalStatus, approve_binary

    try:
        interactive = not assume_yes and sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        interactive = False
    if (interactive and isinstance(plan, intake.WorkspaceIntakePlan) and not plan.is_update
            and plan.document_count):
        if stale := intake.validate_intake_plan(plan):
            return plan, ApprovalDecision(ApprovalStatus.REFUSED, stale)
        report = intake.review_intake(plan.approval, plan.entry, plan.workspace_config)
        term.section('Document review', stream=out)
        for line in intake.intake_review_lines(report):
            term.paragraph(line, stream=out)
        patterns = tuple(g['ignore_line'] for g in report['groups'] if g['ignore_line'])
        if patterns:
            flagged = {file['path'] for group in report['groups'] if group['ignore_line'] for file in group['files']}
            changed = 'The listing changed during review. Run add again for updated ignore lines.'
            smaller = plan.excluding(patterns, flagged)
            if smaller is None:
                term.paragraph(changed, stream=out)
            else:
                term.paragraph('Lines to save in daecore.toml:', stream=out)
                term.block(smaller.review.block(plan.entry.workspace_id), stream=out)
                choice = term.choose(prompt, [('y', 'Index everything listed'), ('s', 'Save rules and exclude matches'),
                                              ('n', 'Cancel')], default='n', stream=out)
                if choice == 'n':
                    return plan, ApprovalDecision(ApprovalStatus.DECLINED, 'operator declined the plan')
                if choice == 's':
                    smaller = plan.excluding(patterns, flagged)
                    if smaller is None:
                        term.paragraph(changed, stream=out)
                        return plan, ApprovalDecision(ApprovalStatus.DECLINED, changed)
                    plan = smaller
                return plan, ApprovalDecision(ApprovalStatus.APPROVED, 'approved interactively')
    return plan, approve_binary(prompt=prompt, assume_yes=assume_yes, dry_run=False, stream=out)


def _run(args, flow, out) -> tuple[int, str, dict]:
    from daecore.workspace.reattach import ReattachPlan
    from daecore.workspace.recovery import recover_workspace_configuration

    preview, as_json = bool(getattr(args, 'dry_run', False)), bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))
    if preview and assume_yes:
        return exit_codes.USAGE, '--dry-run cannot approve intake; omit --yes', {}
    if as_json and not assume_yes and not preview:
        return exit_codes.USAGE, 'intake with --json requires --yes to approve the resolved plan', {}
    if getattr(args, 'reattach', None) and not getattr(args, 'path', None):
        return exit_codes.USAGE, 'reattachment needs the new workspace path', {}
    if not preview:
        recovery = recover_workspace_configuration()
        if recovery.status == 'pending':
            term.step('warn', 'Prior reattachment is still pending', detail=recovery.detail,
                      stream=sys.stderr if as_json else out)
    flow.stage('preflight', 'Resolving workspace intake', detail=str(getattr(args, 'path', '') or 'current directory'))
    with intake.resolve_intake(getattr(args, 'path', None), reattach=getattr(args, 'reattach', None), preview=preview) as plan:
        payload = _plan_payload(plan)
        if isinstance(plan, intake.UnchangedIntake):
            payload['project_links'] = _project_offers(plan.entry, preview=preview, assume_yes=assume_yes,
                                                      as_json=as_json, flow=flow, out=out)
            return exit_codes.OK if plan.complete else exit_codes.PARTIAL, plan.detail, payload
        flow.stage('resolved', 'Resolved workspace intake', detail=str(Path(payload['root'])))
        if not as_json:
            _render_plan(plan, payload, out)
        if preview:
            if isinstance(plan, intake.WorkspaceIntakePlan):
                payload['project_links'] = _project_offers(plan.entry, preview=True, assume_yes=assume_yes,
                                                          as_json=as_json, flow=flow, out=out)
            return exit_codes.OK, 'Preview only; nothing registered or indexed.', payload
        if isinstance(plan, intake.WorkspaceIntakePlan) and plan.is_update:
            term.step('info', 'Workspace is registered but has no published corpus',
                      detail='resuming its first index build', persistent=True, stream=out)
        prompt = (f"Move '{plan.display_name}' to {plan.new_root} and rebuild its corpus?" if isinstance(plan, ReattachPlan)
                  else f"{'Rebuild' if plan.is_update else 'Register'} '{plan.entry.display_name}'"
                  + (' and build its corpus?' if plan.document_count else '?'))
        flow.stage('approval', 'Approval', detail='--yes' if assume_yes else 'interactive confirmation')
        plan, decision = _approve_intake(plan, prompt, assume_yes, out)
        if isinstance(plan, intake.WorkspaceIntakePlan) and plan.review:
            payload = _plan_payload(plan)
        if not decision.approved:
            detail = decision.detail or 'workspace intake was not approved'
            flow.finish('skip', detail=detail, title='Workspace not moved' if isinstance(plan, ReattachPlan)
                        else 'Workspace not rebuilt' if plan.is_update else 'Workspace not added')
            return exit_codes.FAILED, detail, payload
        flow.approval_granted(detail='--yes approval recorded' if assume_yes else 'interactive approval granted')
        code, detail, result = (_apply_reattach(plan, flow, out) if isinstance(plan, ReattachPlan)
                                else _apply_intake(plan, flow, out))
        if isinstance(plan, intake.WorkspaceIntakePlan) and (result.get('registered') or plan.is_update):
            payload['project_links'] = _project_offers(plan.entry, preview=False, assume_yes=assume_yes,
                                                      as_json=as_json, flow=flow, out=out, newly_registered=not plan.is_update)
        return code, detail, {**payload, **result, 'complete': code == exit_codes.OK}


def cmd_add(args) -> int:
    as_json, preview = bool(getattr(args, 'json', False)), bool(getattr(args, 'dry_run', False))
    root = Path(getattr(args, 'path', None) or '.').absolute()
    # The JSON result owns stdout; human output keeps the flow beside the prompt there.
    with (open(os.devnull, 'w') if as_json else nullcontext(sys.stdout)) as out, (
        term.progress_output(out) if as_json else nullcontext()
    ):
        return _execute(args, out, root, as_json, preview)


def _execute(args, out, root, as_json, preview):
    with term.lifecycle(f"{'Previewing' if preview else 'Adding'} {root}", stream=out) as flow:
        try:
            code, detail, payload = _run(args, flow, out)
        except intake.WorkspaceIntakeDisabled as exc:
            code, detail, payload = exit_codes.DISABLED, str(exc), {}
        except Exception as exc:  # noqa: BLE001 - preserve the command's one result boundary
            code, detail, payload = exit_codes.FAILED, str(exc), {'fix': 'daecore add --help'}
            term.fix_hint(payload['fix'], stream=out)
        if code != exit_codes.OK and not flow.finished:
            term.step('warn' if code == exit_codes.PARTIAL else 'fail', detail, stream=out)
        flow.finish('complete' if preview and code == exit_codes.OK else 'ready' if code == exit_codes.OK
                    else 'partial' if code == exit_codes.PARTIAL else 'failed', detail=detail,
                    title='Preview only' if preview and code == exit_codes.OK else
                          'Workspace ready' if code == exit_codes.OK else 'Workspace needs attention')
    if as_json:
        payload = {'action': 'preview' if preview else 'apply', **payload}
        if code == exit_codes.OK:
            machine.emit_success({**payload, 'detail': detail})
        else:
            machine.emit_error(detail, **payload)
    return code


__all__ = ['cmd_add']
