"""`daecore sync connect` and `daecore sync disconnect`: one reviewed change to one agent memory source."""
from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from daecore import exit_codes, term
from daecore.sync.result import SyncResult


@dataclass(frozen=True)
class _Change:
    """The steps and words in which connecting and disconnecting differ."""

    mode: str
    done: str
    # The progress row to show, inside the command's flow, while each step runs.
    reading: Callable[[Any], AbstractContextManager]
    working: Callable[[Any], AbstractContextManager]
    plan: Callable[[str], Any]
    apply: Callable[[Any], Any]
    # The plan's field that says there is nothing left to do.
    settled: str
    # The review's rows and the machine payload, beyond what both share.
    rows: Callable[[Any], list[tuple[str, str]]]
    counts: tuple[str, ...]
    note: Callable[[Any, Any], str]
    unfinished: str

    def result(self, exit_code: int, summary: str, **shown) -> SyncResult:
        return SyncResult(mode=self.mode, exit_code=exit_code, summary=summary, **shown)

    def failed(self, summary: str, error: Exception, repair: str, **shown) -> SyncResult:
        return self.result(exit_codes.FAILED, summary, error=str(error), repair=repair,
                           title=f'{self.mode.capitalize()} did not finish', **shown)

    def payload(self, plan, lifecycle: str | None = None) -> dict[str, Any]:
        return {
            'source_ref': plan.source_ref,
            'source_id': plan.source_id,
            'kind': plan.kind,
            'paths': list(plan.paths),
            'mirror': plan.mirror_path,
            'lifecycle': lifecycle,
            **{field: getattr(plan, field) for field in self.counts},
        }


def _change(mode: str) -> _Change:
    from daecore.sync import consent

    if mode == 'connect':
        return _Change(
            mode='connect', done='connected', settled='already_current',
            reading=lambda flow: term.loading('Reading the source', flow=flow),
            working=lambda flow: term.loading('Connecting the source', flow=flow),
            plan=consent.plan_connect, apply=consent.apply_connect,
            rows=_connect_rows, counts=('file_count', 'scan_complete'), note=_imported,
            unfinished='Its files were not imported',
        )
    return _Change(
        mode='disconnect', done='disconnected', settled='already_disconnected',
        reading=lambda flow: term.loading('Checking what is connected', flow=flow),
        working=lambda flow: term.loading('Disconnecting the source', flow=flow),
        plan=consent.plan_disconnect, apply=consent.apply_disconnect,
        rows=_disconnect_rows, counts=('record_count',), note=_removed,
        unfinished='Its imported memories were not fully removed',
    )


def change_connection(mode: str, args, flow=None) -> SyncResult:
    """Plan, review and apply one connection change; a refusal or a no changes nothing."""
    from daecore.memory.consent import SourceConsentError

    change, source_ref = _change(mode), str(args.source_ref or '')
    unchanged = f'Nothing was {change.done}'
    try:
        with change.reading(flow):
            plan = change.plan(source_ref)
    except SourceConsentError as exc:
        return change.failed(f'cannot {mode} that source', exc, exc.repair or 'daecore sources', note=unchanged)
    if bool(getattr(args, 'dry_run', False)):
        if flow is not None:
            _review(change, plan, out=sys.stdout)
        return change.result(exit_codes.OK, f'would {mode} {plan.source_ref}', dry_run=True,
                             sources=[change.payload(plan)], note=unchanged)
    settled = getattr(plan, change.settled)
    if not settled:
        decision = _approval(change, plan, args, flow)
        if not decision.approved:
            return _not_approved(change, plan, decision, args, unchanged=unchanged)
    try:
        with change.working(flow):
            outcome = change.apply(plan)
    except SourceConsentError as exc:
        again = _command(mode, source_ref)
        if settled:
            return change.failed(f'{mode} state changed before it could be confirmed', exc, again)
        return change.failed(f'{mode} did not complete', exc, again, problem=f'The source could not be {change.done}')
    return _applied(change, plan, outcome, settled=settled)


def _applied(change: _Change, plan, outcome, *, settled: bool) -> SyncResult:
    name, sources = _source_name(plan), [change.payload(outcome.plan, outcome.lifecycle)]
    if settled:
        return change.result(exit_codes.OK, outcome.detail, sources=sources, title=f'{name} already {change.done}',
                             note='Nothing changed')
    if outcome.reconciled:
        return change.result(exit_codes.OK, outcome.detail, sources=sources, title=f'{name} {change.done}',
                             note=change.note(plan, outcome))
    return change.result(
        exit_codes.PARTIAL, outcome.detail,
        error='; '.join(outcome.errors) or outcome.detail,
        sources=sources,
        # An error only the user can clear names its own fix; the same command would meet it again.
        repair=_command(change.mode, outcome.plan.source_ref) if outcome.retry_helps else None,
        title=f'{name} {change.done} in part',
        problem=change.unfinished,
    )


def _approval(change: _Change, plan, args, flow):
    from daecore.approval import ApprovalDecision, ApprovalStatus, approve_binary, ask

    assume_yes = bool(getattr(args, 'yes', False))
    if bool(getattr(args, 'json', False)) and not assume_yes:
        return ApprovalDecision(ApprovalStatus.REFUSED, 'JSON never grants approval')
    # Human approval happens inside the command's flow; --json keeps stdout for its envelope.
    out = sys.stderr if flow is None else sys.stdout
    _review(change, plan, out=out)
    question = f'{change.mode.capitalize()} {_source_name(plan)}?'
    return ask(flow, lambda: approve_binary(prompt=question, assume_yes=assume_yes, dry_run=False, stream=out),
               step='Approve', stream=out)


def _not_approved(change: _Change, plan, decision, args, *, unchanged: str) -> SyncResult:
    """JSON names the flag, a no cancels, and a run with no terminal to ask on does not finish."""
    from daecore.approval import ApprovalStatus

    summary = f'{change.mode} was not approved'
    if bool(getattr(args, 'json', False)):
        return change.result(
            exit_codes.USAGE, summary,
            error=f'JSON never grants {"consent" if change.mode == "connect" else "approval"}; rerun with --yes after '
                  'reviewing the plan',
            repair=_command(change.mode, plan.source_ref, '--yes'))
    if decision.status is ApprovalStatus.DECLINED:
        return change.result(exit_codes.FAILED, summary, declined='Cancelled', note=unchanged)
    # A refusal has already shown its reason on the approval's own row.
    return change.result(exit_codes.FAILED, summary, title=f'{change.mode.capitalize()} did not finish', note=unchanged)


def _source_name(plan) -> str:
    """The source as `daecore sources` names it: the agent app, then the workspace its memory belongs to."""
    from daecore.memory.native_providers import provider_for_kind

    app = provider_for_kind(plan.kind).display_name
    return app if plan.display_attribution in {app, plan.source_ref} else f'{app} · {plan.display_attribution}'


def _review(change: _Change, plan, *, out) -> None:
    """The plan as aligned label and value rows, naming every folder, so the review shows what is approved."""
    paths = tuple(str(path) for path in plan.paths)
    # A source whose folders are gone has none left to name.
    folders = ('Folder', paths[0]) if len(paths) == 1 else ('Folders', paths or term.count(0, 'folder'))
    [source, *rest] = change.rows(plan)
    term.review([source, folders, *rest], stream=out)


def _connect_rows(plan) -> list[tuple[str, str]]:
    dot = term.glyph('·', sys.stdout)
    files = term.count(plan.file_count, 'file') if plan.file_count is not None else 'file count unknown'
    incomplete = f' {dot} scan incomplete' if plan.scan_complete is False else ''
    return [('Source', f'{_source_name(plan)} {dot} {files}{incomplete}')]


def _disconnect_rows(plan) -> list[tuple[str, str]]:
    return [('Source', _source_name(plan)),
            ('Removes', f'{_memories(plan.record_count)} from Daecore; the original files stay')]


def _imported(plan, outcome) -> str:
    imported = term.count(plan.file_count, 'file') + ' imported' if plan.file_count is not None else 'Imported'
    # A skipped file is named after the count, as the outcome names it.
    return imported + outcome.detail.removeprefix('consented and mirrored')


def _removed(plan, _outcome) -> str:
    return f'{_memories(plan.record_count)} removed from Daecore; the original files are unchanged'


def _memories(count: int) -> str:
    return term.count(count, 'memory', 'memories')


def _command(mode: str, source_ref: str, *flags: str) -> str:
    """One copyable command that names the source as it is on record."""
    from daecore.workspace.scope import command_argument

    return ' '.join(('daecore sync', mode, command_argument(source_ref), *flags))


__all__ = ['change_connection']
