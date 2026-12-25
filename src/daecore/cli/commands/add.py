"""Workspace intake: review one resolved plan, approve it, and report its actual outcome.

The screen and the JSON answer report the same outcome. JSON keeps its recorded
detail; the screen says each outcome once, in plain words: a problem is one row
with its cause and one fix, and the verdict says what is left.
"""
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
                'looks_like': None if plan.likeness is None else {
                    'files_found': plan.likeness.found, 'files_held': plan.likeness.held},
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
    from daecore.storage.index.pointer import index_exists

    return bool(plan.document_count) or index_exists(plan.target_index)


def _agent_memory_note() -> str:
    from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS

    apps = ' and '.join(item.display_name for item in NATIVE_MEMORY_PROVIDERS if item.workspace_scoped)
    return (
        f'{apps} memory for this folder connects at the next sync, '
        'unless you disconnected it or left it unticked in setup'
    )


_MOVE_VERDICTS = {'partial': 'Moved in part', 'failed': 'Move did not finish'}


def _flow(args, root, preview, out):
    """add's screen: its title and its verdicts in plain words."""
    if preview:
        return term.lifecycle(f'Previewing {root}', stream=out, verdicts={
            'complete': 'Preview only', 'partial': 'Added in part', 'failed': 'Preview did not finish'})
    return term.lifecycle(f'Adding {root}', stream=out, verdicts={
        'ready': 'Workspace ready', 'partial': 'Added in part', 'failed': 'Add did not finish'})


def _review_rows(report) -> list[tuple[str, str]]:
    """What the look at the files found before the question, and nothing when it found nothing: each flagged
    group with the limits of the look and where later suggestions appear, then any file it could not check."""
    rows = []
    if findings := intake.review_findings(report):
        if report['copies_only']:
            findings.append('PDF, Word, PowerPoint and HTML files are checked only for exact copies before indexing')
        findings.append('`daecore sources --review` lists any more after indexing')
        rows.extend(('Suggestions' if index == 0 else '', line) for index, line in enumerate(findings))
    rows.extend(('Not checked' if index == 0 else '', line) for index, line in enumerate(intake.review_gaps(report)))
    return rows


def _move_rows(plan) -> list[tuple[str, str]]:
    """Which workspace a move concerns, its two folders and what changes. One that only its files suggest says so."""
    old, new = str(Path(plan.old_root)), str(Path(plan.new_root))
    if plan.likeness is not None:
        found, held = plan.likeness.found, plan.likeness.held
        rows = [('Looks like', f"your {plan.display_name} workspace: {found:,} of its {term.count(held, 'file')} "
                               f"{'is' if held == 1 else 'are'} here"),
                ('Old folder', f'{old} (not found)'), ('New folder', new)]
    elif old == new:
        rows = [('Workspace', plan.display_name), ('Folder', new), ('Found', 'a different folder than before, such as a fresh clone')]
    else:
        rows = [('Workspace', plan.display_name), ('Old folder', old), ('New folder', new)]
    return rows + [('Changes', note) for note in plan.unpreserved]


def _render_plan(plan, payload, out, report=None) -> None:
    """What add does, in short, before its question and as a preview's answer. A move names both
    folders and anything that changes."""
    from daecore.workspace.reattach import ReattachPlan

    if isinstance(plan, ReattachPlan):
        term.panel('', _move_rows(plan), stream=out)
        return
    entry = plan.entry
    name = entry.display_name
    if any(other.display_name == name and other.workspace_id != entry.workspace_id
           for other in plan.registry.workspaces):
        from daecore.workspace.identity import qualified_name

        name = f"{qualified_name(name, entry.workspace_id)} {term.glyph('·', out)} another workspace is also called {name}"
    rows = [('Workspace', name)]
    if plan.is_update:
        detail = ('some files are already searchable' if intake.workspace_publication(entry) == 'partial'
                  else 'its files are not indexed yet')
        rows.append(('Added before', detail))
    if entry.git_remote:
        rows.append(('Git remote', entry.git_remote))
    rows.append(('Files', f'{plan.document_count:,} to index' if plan.document_count else 'nothing to index yet'))
    if payload['agent_memory']:
        rows.append(('Agent memory', payload['agent_memory']))
    if report is not None:
        rows.extend(_review_rows(report))
    term.panel('', rows, stream=out)


def _question(plan) -> tuple[str, str]:
    """The approval step's label and the one question add asks."""
    from daecore.workspace.reattach import ReattachPlan

    if isinstance(plan, ReattachPlan):
        if plan.likeness is not None:
            return 'Confirm the move', f'Did {plan.display_name} move to this folder?'
        return 'Approve the folder', f'Use this folder for {plan.display_name} from now on?'
    name, files = plan.entry.display_name, term.count(plan.document_count, 'file')
    if plan.is_update:
        return 'Approve indexing', f'Index the {files} in {name}?'
    return 'Approve adding', f'Add {name} and index its {files}?' if plan.document_count else f'Add {name}?'


def _apply_intake(plan, flow, out) -> tuple[int, str, dict, str | None]:
    from daecore.cli.commands.retrieval.refresh_reporting import announce_build_wait
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.inference.residency import ResidencyEscalationRequired
    from daecore.retrieval.rebuild import rebuild_index, wait_for_manual_build
    from daecore.storage.index.generations.build_priority import manual_build_priority

    stale = intake.validate_intake_plan(plan)
    if stale:
        term.step('fail', 'Files or settings changed after you approved', detail=stale, stream=out)
        return (exit_codes.FAILED, 'approved workspace intake no longer matches disk; nothing changed: '+stale, {},
                'nothing was added')
    entry = plan.entry
    unsearchable = 'the workspace is added; its files are not searchable yet'
    if plan.is_update:
        registry = plan.registry
    else:
        flow.stage('apply', 'Adding the workspace', detail=entry.display_name, settled='Workspace added')
        registry = intake.perform_workspace_intake(
            entry, declared_config=plan.workspace_config, expected_registry=plan.registry,
            expected_authority_existed=plan.authority_exists, expected_authority_sha256=plan.authority_hash,
            expected_policy_hash=plan.workspace_config.policy_hash,
            review=plan.review,
        )
    if not _builds_index(plan):
        return (exit_codes.OK, 'workspace registered; nothing to index yet', {'registered': True},
                'the workspace is added; it has nothing to index yet')
    flow.stage('verify', 'Indexing its files', detail=entry.display_name)

    def first_search(passages):
        term.step('ok', 'Search available',
                  detail=f"{term.count(passages, 'passage')} ready. Each file becomes searchable as it finishes", stream=out)

    try:
        # The membership transaction changed the configuration signature. The
        # build runs even with nothing to index: it records the workspace and
        # any file it left out, which sync and per-file updates read.
        root_config = load_config()
        pin_gpu_reserve_mb(root_config.resources.gpu_reserve_mb)
        # As refresh does: Daecore's own update pauses at its next save point, and the build waits for the index.
        with term.suspend_live_output(stream=out), manual_build_priority('workspace add'):
            stats = wait_for_manual_build(
                lambda: rebuild_index(root_config, registry, workspace_id=entry.workspace_id,
                                      workspace_config_overrides={entry.workspace_id: plan.approval},
                                      on_first_search=first_search),
                on_wait=announce_build_wait)
    except Exception as exc:  # noqa: BLE001 - registration is durable; corpus build is retryable
        deferred = isinstance(exc, ResidencyEscalationRequired)
        if deferred:
            term.step('fail', 'Indexing needs Daecore stopped',
                      detail=f'{exc} The refresh below stops Daecore while it works.', stream=out)
        else:
            term.step('fail', 'Indexing failed', detail=term.reason(exc), stream=out)
        term.fix_hint('daecore refresh', stream=out)
        publication = intake.workspace_publication(entry)
        if publication is not None:
            detail = ('completed files are searchable, but indexing did not finish' if publication == 'partial'
                      else 'the workspace index was published, but final checks did not finish')
            return (exit_codes.PARTIAL, detail, {'registered': True, 'publication_complete': False,
                                                'reason': term.reason(exc), 'fix': 'daecore refresh'}, detail)
        if deferred:
            return (exit_codes.FAILED if plan.is_update else exit_codes.PARTIAL,
                    'workspace registered; index build deferred to offline maintenance',
                    {'registered': True, 'reason': str(exc), 'fix': 'daecore refresh'}, unsearchable)
        return (exit_codes.FAILED if plan.is_update else exit_codes.PARTIAL,
                'workspace registered; its files are not searchable yet',
                {'registered': True, 'reason': term.reason(exc), 'fix': 'daecore refresh'}, unsearchable)
    pending = PublicationStatus.from_result(stats).pending_corpus_reason
    if pending:
        term.step('warn', 'The search index did not finish updating', detail=str(pending), stream=out)
        term.fix_hint('daecore refresh', stream=out)
        return (exit_codes.PARTIAL, 'workspace registered; index publication remains incomplete',
                {'registered': True, 'publication_complete': False, 'reason': str(pending), 'fix': 'daecore refresh'},
                'the workspace is added; some of its files may not be searchable yet')
    # The shared total also holds other workspaces and saved or imported memory.
    workspace_chunks = stats['workspace_chunks'].get(entry.workspace_id, 0)
    detail = (f"{term.count(workspace_chunks, 'passage')} in workspace '{entry.display_name}'" if workspace_chunks
              else 'workspace registered; nothing to index yet')
    return exit_codes.OK, detail, {
        'registered': True, 'publication_complete': True, 'chunk_count': stats['chunk_count'],
        'workspace_chunk_count': workspace_chunks,
    }, detail if workspace_chunks else 'the workspace is added; it has nothing to index yet'


def _apply_reattach(plan, flow, out) -> tuple[int, str, dict, str | None]:
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.workspace.reattach import ReattachRefused, run_reattach
    from daecore.workspace.registry import load_registry

    moved_to = 'it now uses this folder' if Path(plan.old_root) == Path(plan.new_root) else f'it now lives at {plan.new_root}'
    flow.stage('apply', 'Moving the workspace', detail=plan.new_root)
    try:
        pin_gpu_reserve_mb(load_config().resources.gpu_reserve_mb)
        with term.suspend_live_output(stream=out):
            stats = run_reattach(plan, build_corpus=intake.rebuild_registered_workspace)
    except ReattachRefused as exc:
        term.step('fail', 'The move was refused', detail=str(exc), stream=out)
        return exit_codes.FAILED, str(exc), {}, 'nothing was moved'
    except Exception as exc:  # noqa: BLE001 - report whether the root move actually landed
        from daecore.workspace.identity import root_key

        current = load_registry().get(plan.workspace_id)
        # The registry stores forward slashes; the plan holds the native spelling.
        moved = current is not None and root_key(current.root_path) == root_key(plan.new_root)
        if not moved:
            term.step('fail', 'Moving the workspace failed', detail=str(exc), stream=out)
            return exit_codes.FAILED, 'workspace root was not moved', {'root_moved': False, 'reason': str(exc)}, \
                'nothing was moved'
        term.step('fail', 'Indexing failed', detail=str(exc), stream=out)
        term.fix_hint('daecore sync', stream=out)
        return (exit_codes.PARTIAL, 'workspace root moved; corpus rebuild pending', {'root_moved': True, 'reason': str(exc)},
                f'{moved_to}; its files are not searchable yet')
    pending = PublicationStatus.from_result(stats).pending_corpus_reason
    if pending:
        term.step('warn', 'The search index did not finish updating', detail=str(pending), stream=out)
        term.fix_hint('daecore sync', stream=out)
        return (exit_codes.PARTIAL, 'workspace root moved; corpus catch-up is pending',
                {'root_moved': True, 'publication_complete': False},
                f'{moved_to}; some of its files may not be searchable yet')
    # The shared total also holds other workspaces and saved or imported memory.
    workspace_chunks = stats['workspace_chunks'].get(plan.workspace_id, 0)
    passages = term.count(workspace_chunks, 'passage')
    return exit_codes.OK, f'{plan.display_name} now lives at {plan.new_root} ({passages})', {
        'root_moved': True, 'publication_complete': True, 'chunk_count': stats['chunk_count'],
        'workspace_chunk_count': workspace_chunks,
    }, f'{moved_to} ({passages})'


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
            term.step('info', f'{label} can link to {entry.display_name}', detail=reason, persistent=True, stream=out)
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


def _interactive(assume_yes: bool) -> bool:
    try:
        return not assume_yes and sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        return False


def _reviews(plan, *, preview: bool, assume_yes: bool) -> bool:
    """A new folder's files are looked at before an interactive question; `--yes` and a preview skip the look."""
    return (not preview and _interactive(assume_yes) and isinstance(plan, intake.WorkspaceIntakePlan) and not plan.is_update
            and bool(plan.document_count))


def _ask(plan, report, flow, out, *, assume_yes, input_fn=None):
    """Ask add's one question beneath the review. Returns the plan to apply, smaller when the person chose to
    leave flagged files out and None when a folder that looks moved is another one, and the decision. ``input_fn``
    stands in for the person's answer, for previews."""
    from daecore.approval import ask

    step, prompt = _question(plan)
    chosen = plan

    def decide():
        nonlocal chosen
        chosen, decision = _approve_intake(plan, report, prompt, assume_yes, out, input_fn)
        return decision

    decision = ask(flow, decide, step=step, stream=out)
    return chosen, decision


def _approve_intake(plan, report, prompt, assume_yes, out, input_fn=None):
    """The question itself. Flagged files that ignore lines can leave out add a choice: index everything,
    save the lines and index the rest, or cancel. So does a folder that only looks like a moved workspace."""
    from daecore.approval import ANSWERED_YES, ApprovalDecision, ApprovalStatus, approve_binary
    from daecore.workspace.reattach import ReattachPlan

    if isinstance(plan, ReattachPlan) and plan.likeness is not None:
        if input_fn is None and not _interactive(assume_yes):
            # A copy or a fresh clone looks the same, so --yes cannot answer this.
            from daecore.workspace.scope import command_argument

            return plan, ApprovalDecision(ApprovalStatus.REFUSED, (
                f'only you can tell whether {plan.display_name} moved here; run this again in a terminal without --yes, '
                f'or run `daecore remove {command_argument(plan.display_name)}` first to add a new workspace'))
        choice = term.choose(prompt, [
            ('y', f'Yes, use this folder for {plan.display_name}. Its settings and memories stay'),
            ('s', 'No, this is another folder. Add it as a new workspace'),
            ('n', 'Cancel')], default='n', stream=out, input_fn=input_fn)
        if choice == 'n':
            return plan, ApprovalDecision(ApprovalStatus.DECLINED, 'operator declined the plan')
        if choice == 's':
            return None, ApprovalDecision(ApprovalStatus.APPROVED, 'you said this is another folder')
        return plan, ApprovalDecision(ApprovalStatus.APPROVED, f'you said {plan.display_name} moved here')
    patterns = tuple(g['ignore_line'] for g in report['groups'] if g['ignore_line']) if report else ()
    if patterns:
        flagged = {file['path'] for group in report['groups'] if group['ignore_line'] for file in group['files']}
        changed = 'The listing changed during review. Run add again for updated ignore lines.'
        smaller = plan.excluding(patterns, flagged)
        if smaller is None:
            term.paragraph(changed, stream=out)
        else:
            term.paragraph('Lines to save in daecore.toml:', stream=out)
            term.block(smaller.review.block(plan.entry.workspace_id), stream=out)
            choice = term.choose(prompt, [
                ('y', f"Index all {term.count(plan.document_count, 'file')}"),
                ('s', f"Save these lines and index {term.count(smaller.document_count, 'file')}"),
                ('n', 'Cancel')], default='n', stream=out, input_fn=input_fn)
            if choice == 'n':
                return plan, ApprovalDecision(ApprovalStatus.DECLINED, 'operator declined the plan')
            if choice == 's':
                smaller = plan.excluding(patterns, flagged)
                if smaller is None:
                    term.paragraph(changed, stream=out)
                    return plan, ApprovalDecision(ApprovalStatus.DECLINED, changed)
                return smaller, ApprovalDecision(ApprovalStatus.APPROVED, 'you chose to leave the flagged files out')
            return plan, ApprovalDecision(ApprovalStatus.APPROVED, ANSWERED_YES)
    return plan, approve_binary(prompt=prompt, assume_yes=assume_yes, dry_run=False, stream=out, input_fn=input_fn)


def _run(args, flow, out) -> tuple[int, str, dict, str | None]:
    """Resolve, review, approve and apply one add. Returns the exit code, the JSON detail, the JSON payload and
    the screen's verdict detail, or closes the screen itself when nothing follows."""
    from daecore.workspace.recovery import recover_workspace_configuration

    preview, as_json = bool(getattr(args, 'dry_run', False)), bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))
    if preview and assume_yes:
        return exit_codes.USAGE, '--dry-run cannot approve intake; omit --yes', {}, 'use --dry-run or --yes, not both'
    if as_json and not assume_yes and not preview:
        return (exit_codes.USAGE, 'intake with --json requires --yes to approve the resolved plan', {},
                '--json needs --yes, because it cannot ask a question')
    if not preview:
        recovery = recover_workspace_configuration()
        if recovery.status == 'pending':
            term.step('warn', 'An earlier workspace move did not finish', detail=recovery.detail,
                      stream=sys.stderr if as_json else out)
    flow.stage('preflight', 'Reading the folder', detail=str(getattr(args, 'path', '') or 'current directory'))
    return _review_and_apply(args, flow, out) or _review_and_apply(args, flow, out, separate=True)


def _review_and_apply(args, flow, out, *, separate=False) -> tuple[int, str, dict, str | None] | None:
    """One pass over a resolved plan, or None when the person says this folder is not the workspace it looks like.
    The pass after that answer adds it as any ``separate`` folder."""
    from daecore.workspace.reattach import ReattachPlan

    preview, as_json = bool(getattr(args, 'dry_run', False)), bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))
    with intake.resolve_intake(getattr(args, 'path', None), preview=preview, separate=separate) as plan:
        payload = _plan_payload(plan)
        if isinstance(plan, intake.UnchangedIntake):
            payload['project_links'] = _project_offers(plan.entry, preview=preview, assume_yes=assume_yes,
                                                      as_json=as_json, flow=flow, out=out)
            if plan.complete:
                shown = ('this folder is already added; there is still nothing to index' if plan.nothing_to_index
                         else 'this folder is already added')
                return exit_codes.OK, plan.detail, payload, shown
            term.step('warn', 'Not searchable yet', detail='its files are waiting to be indexed again', stream=out)
            term.fix_hint('daecore sync', stream=out)
            return exit_codes.PARTIAL, plan.detail, payload, None
        flow.stage('resolved', 'Checking its files', detail=str(Path(payload['root'])))
        report = None
        if _reviews(plan, preview=preview, assume_yes=assume_yes):
            if stale := intake.validate_intake_plan(plan):
                term.step('fail', 'Files or settings changed during the review', detail=stale, stream=out)
                flow.finish('failed', detail='nothing was added')
                return exit_codes.FAILED, stale, payload, None
            report = intake.review_intake(plan.approval, plan.entry, plan.workspace_config)
        if not as_json:
            _render_plan(plan, payload, out, report)
        if preview:
            if isinstance(plan, intake.WorkspaceIntakePlan):
                payload['project_links'] = _project_offers(plan.entry, preview=True, assume_yes=assume_yes,
                                                          as_json=as_json, flow=flow, out=out)
            return (exit_codes.OK, 'Preview only; nothing registered or indexed.', payload,
                    'nothing was moved' if isinstance(plan, ReattachPlan) else 'nothing was added')
        unchanged = ('nothing was added' if not isinstance(plan, ReattachPlan)
                     else 'nothing was moved or added' if plan.likeness else 'nothing was moved')
        reviewed, decision = _ask(plan, report, flow, out, assume_yes=assume_yes)
        if reviewed is None:
            return None
        if isinstance(reviewed, intake.WorkspaceIntakePlan) and reviewed.review:
            payload = _plan_payload(reviewed)
        if not decision.approved:
            from daecore.approval import close_unapproved

            close_unapproved(flow, decision, unchanged=unchanged)
            return exit_codes.FAILED, decision.detail or 'workspace intake was not approved', payload, None
        plan = reviewed
        code, detail, result, shown = (_apply_reattach(plan, flow, out) if isinstance(plan, ReattachPlan)
                                       else _apply_intake(plan, flow, out))
        if isinstance(plan, intake.WorkspaceIntakePlan) and (result.get('registered') or plan.is_update):
            payload['project_links'] = _project_offers(plan.entry, preview=False, assume_yes=assume_yes,
                                                      as_json=as_json, flow=flow, out=out, newly_registered=not plan.is_update)
        return code, detail, {**payload, **result, 'complete': code == exit_codes.OK}, shown


def cmd_add(args) -> int:
    as_json, preview = bool(getattr(args, 'json', False)), bool(getattr(args, 'dry_run', False))
    root = Path(getattr(args, 'path', None) or '.').absolute()
    # The JSON result owns stdout; human output keeps the flow beside the prompt there.
    with (open(os.devnull, 'w') if as_json else nullcontext(sys.stdout)) as out, (
        term.progress_output(out) if as_json else nullcontext()
    ):
        return _execute(args, out, root, as_json, preview)


def _execute(args, out, root, as_json, preview):
    with _flow(args, root, preview, out) as flow:
        try:
            code, detail, payload, shown = _run(args, flow, out)
        except intake.WorkspaceIntakeDisabled as exc:
            code, detail, payload, shown = exit_codes.DISABLED, str(exc), {}, None
            term.step('fail', str(exc), stream=out)
        except Exception as exc:  # noqa: BLE001 - preserve the command's one result boundary
            code, detail, payload, shown = exit_codes.FAILED, str(exc), {'fix': 'daecore add --help'}, None
            term.step('fail', detail, stream=out)
            term.fix_hint(payload['fix'], stream=out)
        status = ('complete' if preview and code == exit_codes.OK else 'ready' if code == exit_codes.OK
                  else 'partial' if code == exit_codes.PARTIAL else 'failed')
        flow.finish(status, detail=shown, title=_MOVE_VERDICTS.get(status) if payload.get('change') == 'reattach' else None)
    if as_json:
        payload = {'action': 'preview' if preview else 'apply', **payload}
        if code == exit_codes.OK:
            machine.emit_success({**payload, 'detail': detail})
        else:
            machine.emit_error(detail, **payload)
    return code


__all__ = ['cmd_add']
