"""Workspace intake: review one resolved plan, approve it, and report its actual outcome.

The screen and the JSON answer report the same outcome. JSON keeps its recorded
detail; the screen says each outcome once, in plain words: a problem is one row
with its cause and one fix, and the verdict says what is left.
"""
from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TextIO

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.add_screen import (
    Question,
    add_flow,
    agent_memory_note,
    render_plan,
)
from daecore.retrieval.build.results import PublicationStatus
from daecore.workspace import intake, intake_review, intake_settings
from daecore.workspace.reattach import ReattachPlan


@dataclass(frozen=True)
class Outcome:
    """How one add ended: its exit code, the JSON detail and payload, and the screen's verdict detail."""

    code: int
    detail: str
    payload: dict
    shown: str | None = None


def _plan_payload(plan) -> dict:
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
            'documents': plan.documents, 'not_read': [asdict(gap) for gap in plan.unread],
            'complete': True, 'index_build_required': _builds_index(plan),
            'agent_memory': None if plan.is_update else agent_memory_note()}


def _builds_index(plan) -> bool:
    from daecore.storage.index.pointer import index_exists

    return bool(plan.document_count) or index_exists(plan.target_index)


@dataclass(frozen=True)
class _Add:
    """One run of ``add`` on one folder, with the answers its options already give."""

    path: str | None
    preview: bool
    as_json: bool
    assume_yes: bool
    flow: object
    out: TextIO

    def run(self) -> Outcome:
        """Resolve, review, approve and apply one add."""
        from daecore.workspace.recovery import recover_workspace_configuration

        if refusal := self._misused():
            return refusal
        if not self.preview:
            recovery = recover_workspace_configuration()
            if recovery.status == 'pending':
                term.step('warn', 'An earlier workspace move did not finish', detail=recovery.detail,
                          stream=sys.stderr if self.as_json else self.out)
        self.flow.stage('preflight', 'Reading the folder', detail=self.path or 'current directory')
        return self._review_and_apply() or self._review_and_apply(separate=True)

    def _misused(self) -> Outcome | None:
        if self.preview and self.assume_yes:
            return Outcome(exit_codes.USAGE, '--dry-run cannot approve intake; omit --yes', {},
                           'use --dry-run or --yes, not both')
        if self.as_json and not self.assume_yes and not self.preview:
            return Outcome(exit_codes.USAGE, 'intake with --json requires --yes to approve the resolved plan', {},
                           '--json needs --yes, because it cannot ask a question')
        return None

    def _review_and_apply(self, *, separate: bool = False) -> Outcome | None:
        """One pass over a resolved plan, or None when the person says this folder is not the workspace it looks
        like. The pass after that answer adds it as any ``separate`` folder."""
        plan = intake.resolve_intake(self.path, separate=separate)
        payload = _plan_payload(plan)
        if isinstance(plan, intake.UnchangedIntake):
            return self._unchanged(plan, payload)
        self.flow.stage('resolved', 'Checking its files', detail=str(Path(payload['root'])))
        question, report = Question(self.out, self.assume_yes), None
        if self._looks_first(plan, question):
            if stale := intake.validate_intake_plan(plan):
                term.step('fail', 'Files or settings changed during the review', detail=stale, stream=self.out)
                self.flow.finish('failed', detail='nothing was added')
                return Outcome(exit_codes.FAILED, stale, payload)
            report = intake_review.review_intake(plan.approval, plan.entry, plan.workspace_config)
        if not self.as_json:
            render_plan(plan, self.out, report)
        if self.preview:
            return self._previewed(plan, payload)
        approved, decision = question.ask(self.flow, plan, report)
        if approved is None:
            return None
        if not decision.approved:
            return self._declined(plan, _plan_payload(approved), decision)
        return self._apply(approved)

    def _looks_first(self, plan, question: Question) -> bool:
        """A new folder's files are looked at before an interactive question; `--yes` and a preview skip the look."""
        new = isinstance(plan, intake.WorkspaceIntakePlan) and not plan.is_update and bool(plan.document_count)
        return new and not self.preview and question.interactive

    def _unchanged(self, plan, payload: dict) -> Outcome:
        payload['project_links'] = self._project_offers(plan.entry)
        if plan.complete:
            shown = ('this folder is already added; there is still nothing to index' if plan.nothing_to_index
                     else 'this folder is already added')
            return Outcome(exit_codes.OK, plan.detail, payload, shown)
        term.step('warn', 'Not searchable yet', detail='its files are waiting to be indexed again', stream=self.out)
        term.fix_hint('daecore sync', stream=self.out)
        return Outcome(exit_codes.PARTIAL, plan.detail, payload)

    def _previewed(self, plan, payload: dict) -> Outcome:
        moves = isinstance(plan, ReattachPlan)
        if not moves:
            payload['project_links'] = self._project_offers(plan.entry)
        return Outcome(exit_codes.OK, 'Preview only; nothing registered or indexed.', payload,
                       'nothing was moved' if moves else 'nothing was added')

    def _declined(self, plan, payload: dict, decision) -> Outcome:
        from daecore.approval import close_unapproved

        unchanged = 'nothing was added'
        if isinstance(plan, ReattachPlan):
            unchanged = 'nothing was moved or added' if plan.likeness else 'nothing was moved'
        close_unapproved(self.flow, decision, unchanged=unchanged)
        return Outcome(exit_codes.FAILED, decision.detail or 'workspace intake was not approved', payload)

    def _apply(self, plan) -> Outcome:
        payload = _plan_payload(plan)
        if isinstance(plan, ReattachPlan):
            result = _apply_reattach(plan, self.flow, self.out)
        else:
            result = _apply_intake(plan, self.flow, self.out)
            if plan.is_update or result.payload.get('registered'):
                payload['project_links'] = self._project_offers(plan.entry, newly_registered=not plan.is_update)
        return replace(result, payload={**payload, **result.payload, 'complete': result.code == exit_codes.OK})

    def _project_offers(self, entry, *, newly_registered: bool = False) -> list[dict]:
        """Offer to link projects whose memories this folder can take over, and save what was accepted."""
        from daecore.workspace.project_membership import local_descriptor, read_projects
        from daecore.workspace.registry import load_registry
        from daecore.workspace.registry_changes import refresh_registered

        with term.loading('Checking project links', flow=self.flow):
            registry = load_registry()
            descriptor = local_descriptor(entry)
            view = read_projects(registry)
            offers = view.offers(entry, descriptor.remote)
        answers = [(offer, self._links(entry, *offer[1:])) for offer in offers]
        accepted = [offer for offer, linked in answers if linked]
        details_changed = not newly_registered and view.descriptors.get(entry.workspace_id) != descriptor
        if not self.preview and (accepted or details_changed):
            with term.loading('Saving project links', flow=self.flow):
                refresh_registered(entry, descriptor, accepted)
        return [dict(project=label, reason=reason, linked=linked) for (_, label, reason), linked in answers]

    def _links(self, entry, label: str, reason: str) -> bool:
        from daecore.approval import approve_binary
        from daecore.cli.common import project_link_prompt

        if self.as_json:
            return False
        if self.preview:
            term.step('info', f'{label} can link to {entry.display_name}', detail=reason, persistent=True, stream=self.out)
            return False
        return not self.assume_yes and approve_binary(
            prompt=project_link_prompt(label, entry.display_name, reason),
            assume_yes=False, dry_run=False, stream=self.out).approved


def _apply_intake(plan, flow, out) -> Outcome:
    if stale := intake.validate_intake_plan(plan):
        term.step('fail', 'Files or settings changed after you approved', detail=stale, stream=out)
        return Outcome(exit_codes.FAILED, 'approved workspace intake no longer matches disk; nothing changed: '+stale, {},
                       'nothing was added')
    registry, name = plan.registry, plan.entry.display_name
    if not plan.is_update:
        flow.stage('apply', 'Adding the workspace', detail=name, settled='Workspace added')
        registry = intake_settings.perform_workspace_intake(plan)
    if not _builds_index(plan):
        return Outcome(exit_codes.OK, 'workspace registered; nothing to index yet', {'registered': True},
                       'the workspace is added; it has nothing to index yet')
    flow.stage('verify', 'Indexing its files', detail=name)
    try:
        stats = _index(plan, registry, out)
    except Exception as exc:  # noqa: BLE001 - registration is durable; corpus build is retryable
        return _indexing_failed(plan, exc, out)
    if pending := PublicationStatus.from_result(stats).pending_corpus_reason:
        term.step('warn', 'The search index did not finish updating', detail=str(pending), stream=out)
        term.fix_hint('daecore refresh', stream=out)
        return Outcome(exit_codes.PARTIAL, 'workspace registered; index publication remains incomplete',
                       {'registered': True, 'publication_complete': False, 'reason': str(pending), 'fix': 'daecore refresh'},
                       'the workspace is added; some of its files may not be searchable yet')
    # The shared total also holds other workspaces and saved or imported memory.
    passages = stats['workspace_chunks'].get(plan.entry.workspace_id, 0)
    found = f"{term.count(passages, 'passage')} in workspace '{name}'"
    return Outcome(
        exit_codes.OK, found if passages else 'workspace registered; nothing to index yet',
        {'registered': True, 'publication_complete': True, 'chunk_count': stats['chunk_count'],
         'workspace_chunk_count': passages},
        found if passages else 'the workspace is added; it has nothing to index yet')


def _index(plan, registry, out) -> dict:
    """Build the workspace's index. The membership transaction changed the configuration signature, so this runs even
    with nothing to index: it records the workspace and any file it left out, which sync and per-file updates read."""
    from daecore.cli.commands.retrieval.refresh_reporting import announce_build_wait
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.retrieval.rebuild import rebuild_index, wait_for_manual_build
    from daecore.storage.index.generations.build_priority import manual_build_priority

    def first_search(passages):
        term.step('ok', 'Search available', persistent=True, stream=out,
                  detail=f"{term.count(passages, 'passage')} ready. Each file becomes searchable as it finishes")

    config, workspace_id = load_config(), plan.entry.workspace_id
    pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
    # As refresh does: Daecore's own update pauses at its next save point, and the build waits for the index.
    with manual_build_priority('workspace add'):
        return wait_for_manual_build(
            lambda: rebuild_index(config, registry, workspace_id=workspace_id,
                                  workspace_config_overrides={workspace_id: plan.approval},
                                  on_first_search=first_search),
            on_wait=announce_build_wait)


def _indexing_failed(plan, exc: Exception, out) -> Outcome:
    from daecore.inference.residency import ResidencyEscalationRequired

    if deferred := isinstance(exc, ResidencyEscalationRequired):
        term.step('fail', 'Indexing needs Daecore stopped',
                  detail=f'{exc} The refresh below stops Daecore while it works.', stream=out)
    else:
        term.step('fail', 'Indexing failed', detail=term.reason(exc), stream=out)
    term.fix_hint('daecore refresh', stream=out)
    publication = intake.workspace_publication(plan.entry)
    if publication in ('partial', 'complete'):
        detail = ('completed files are searchable, but indexing did not finish' if publication == 'partial'
                  else 'the workspace index was published, but final checks did not finish')
        return Outcome(exit_codes.PARTIAL, detail, {'registered': True, 'publication_complete': False,
                                                    'reason': term.reason(exc), 'fix': 'daecore refresh'}, detail)
    return Outcome(
        exit_codes.FAILED if plan.is_update else exit_codes.PARTIAL,
        'workspace registered; index build deferred to offline maintenance' if deferred
        else 'workspace registered; its files are not searchable yet',
        {'registered': True, 'reason': str(exc) if deferred else term.reason(exc), 'fix': 'daecore refresh'},
        'the workspace is added; its files are not searchable yet')


def _apply_reattach(plan, flow, out) -> Outcome:
    from daecore.config import load_config
    from daecore.inference.memory_budget import pin_gpu_reserve_mb
    from daecore.workspace.reattach import ReattachRefused, run_reattach

    moved_to = 'it now uses this folder' if Path(plan.old_root) == Path(plan.new_root) else f'it now lives at {plan.new_root}'
    flow.stage('apply', 'Moving the workspace', detail=plan.new_root)
    try:
        pin_gpu_reserve_mb(load_config().resources.gpu_reserve_mb)
        stats = run_reattach(plan, build_corpus=intake.rebuild_registered_workspace)
    except ReattachRefused as exc:
        term.step('fail', 'The move was refused', detail=str(exc), stream=out)
        return Outcome(exit_codes.FAILED, str(exc), {}, 'nothing was moved')
    except Exception as exc:  # noqa: BLE001 - report whether the root move actually landed
        return _move_failed(plan, exc, moved_to, out)
    if pending := PublicationStatus.from_result(stats).pending_corpus_reason:
        term.step('warn', 'The search index did not finish updating', detail=str(pending), stream=out)
        term.fix_hint('daecore sync', stream=out)
        return Outcome(exit_codes.PARTIAL, 'workspace root moved; corpus catch-up is pending',
                       {'root_moved': True, 'publication_complete': False},
                       f'{moved_to}; some of its files may not be searchable yet')
    # The shared total also holds other workspaces and saved or imported memory.
    workspace_chunks = stats['workspace_chunks'].get(plan.workspace_id, 0)
    passages = term.count(workspace_chunks, 'passage')
    return Outcome(exit_codes.OK, f'{plan.display_name} now lives at {plan.new_root} ({passages})', {
        'root_moved': True, 'publication_complete': True, 'chunk_count': stats['chunk_count'],
        'workspace_chunk_count': workspace_chunks,
    }, f'{moved_to} ({passages})')


def _move_failed(plan, exc: Exception, moved_to: str, out) -> Outcome:
    from daecore.workspace.identity import root_key
    from daecore.workspace.registry import load_registry

    current = load_registry().get(plan.workspace_id)
    # The registry stores forward slashes; the plan holds the native spelling.
    if current is None or root_key(current.root_path) != root_key(plan.new_root):
        term.step('fail', 'Moving the workspace failed', detail=str(exc), stream=out)
        return Outcome(exit_codes.FAILED, 'workspace root was not moved', {'root_moved': False, 'reason': str(exc)},
                       'nothing was moved')
    term.step('fail', 'Indexing failed', detail=str(exc), stream=out)
    term.fix_hint('daecore sync', stream=out)
    return Outcome(exit_codes.PARTIAL, 'workspace root moved; corpus rebuild pending', {'root_moved': True, 'reason': str(exc)},
                   f'{moved_to}; its files are not searchable yet')


_MOVE_VERDICTS = {'partial': 'Moved in part', 'failed': 'Move did not finish'}


def cmd_add(args) -> int:
    as_json, preview = bool(getattr(args, 'json', False)), bool(getattr(args, 'dry_run', False))
    path = getattr(args, 'path', None)
    # The JSON result owns stdout; human output keeps the flow beside the prompt there.
    with (open(os.devnull, 'w') if as_json else nullcontext(sys.stdout)) as out, (
        term.progress_output(out) if as_json else nullcontext()
    ), add_flow(Path(path or '.').absolute(), preview, out) as flow:
        outcome = _finished(_Add(path, preview, as_json, bool(getattr(args, 'yes', False)), flow, out))
    if as_json:
        payload = {'action': 'preview' if preview else 'apply', **outcome.payload}
        if outcome.code == exit_codes.OK:
            machine.emit_success({**payload, 'detail': outcome.detail})
        else:
            machine.emit_error(outcome.detail, **payload)
    return outcome.code


def _finished(add: _Add) -> Outcome:
    """Run it and close its screen."""
    try:
        outcome = add.run()
    except intake.WorkspaceIntakeDisabled as exc:
        outcome = Outcome(exit_codes.DISABLED, str(exc), {})
        term.step('fail', str(exc), stream=add.out)
    except Exception as exc:  # noqa: BLE001 - preserve the command's one result boundary
        # An error with a repair of its own knows better than the help page, also when nothing helps.
        fix = getattr(exc, 'repair', 'daecore add --help')
        outcome = Outcome(exit_codes.FAILED, str(exc), {'fix': fix} if fix else {})
        term.step('fail', getattr(exc, 'problem', outcome.detail), fix=fix, stream=add.out)
    done = 'complete' if add.preview else 'ready'
    status = {exit_codes.OK: done, exit_codes.PARTIAL: 'partial'}.get(outcome.code, 'failed')
    title = _MOVE_VERDICTS.get(status) if outcome.payload.get('change') == 'reattach' else None
    add.flow.finish(status, detail=outcome.shown, title=title)
    return outcome


__all__ = ['cmd_add']
