"""The `daecore forget` command: schedule, inspect, and undo final erasure.

One leaf owns three actions. A ``mem_`` reference, ``--workspace``, or
``--all`` schedules permanent erasure after the fixed 24-hour wait; ``forget
status [REQUEST]`` reads encrypted request state without executing anything;
``forget undo REQUEST`` cancels a still-pending request. The handler is an
adapter: resolution, approval, the delay, and the state machine live in
:mod:`daecore.memory.forget`.

Approval rules are strict. Interactive scheduling renders the complete
bounded impact and requires the exact typed confirmation phrase; ``--yes``
approves that same displayed impact for explicitly unattended use and never
shortens the wait; ``--json`` never implies approval, so scheduling with
``--json`` and no ``--yes`` refuses before anything is written.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.content_output import emit_content
from daecore.config import load_config
from daecore.evidence_identity import (
    EvidenceIdentityError,
    abbreviate_many,
)
from daecore.memory.erasure_selection import (
    FILTER_INPUT_MAX_BYTES,
    ForgetError,
    ForgetPlan,
    decode_filter,
)
from daecore.memory.forget import (
    FORGET_DELAY,
    ForgetRequest,
    find_request,
    list_requests,
    plan_forget,
    schedule_forget,
    undo_forget,
)
from daecore.memory.publication import PublicationStamp

FORGET_RESULT_SCHEMA_VERSION = 3
"""Stable machine-output schema for every `forget` action's --json result."""

_PERMANENCE_DISCLOSURE = (
    'Execution is permanent: Daecore prevents its own restore, import, '
    'replay, and rebuild paths from reviving erased memory, and no recovery '
    'snapshot is kept. Copies managed outside Daecore are not affected.'
)


def _usage_error(message: str, *, json_mode: bool = False) -> int:
    if json_mode:
        # `forget` is a CONTRACTED machine surface: with --json even a shape
        # error must arrive as the stable envelope, not loose stderr text.
        machine.emit_error(
            message,
            schema_version=FORGET_RESULT_SCHEMA_VERSION,
            code='usage',
        )
    else:
        term.step('fail', message, stream=sys.stderr)
        term.fix_hint('daecore forget --help', stream=sys.stderr)
    return exit_codes.USAGE


def _render_failure(label: str, exc: Exception, *, fix: str, json_mode: bool,
                    flow=None, verdict: str = '') -> int:
    if json_mode:
        machine.emit_error(
            f'{label}: {exc}',
            schema_version=FORGET_RESULT_SCHEMA_VERSION,
        )
    elif flow is not None:
        # Inside a rail the problem keeps its fix, and the verdict closes the rail.
        term.step('fail', label, detail=str(exc), fix=fix, stream=sys.stdout)
        flow.finish('failed', title=verdict)
    else:
        term.step('fail', label, detail=str(exc), stream=sys.stderr)
        term.fix_hint(fix, stream=sys.stderr)
    return exit_codes.FAILED


def _scope_label(scope: dict) -> str:
    kind = scope.get('kind')
    if kind == 'record':
        return f'memory {scope.get("reference", "")}'
    if kind == 'workspace':
        return (
            f'workspace {scope.get("workspace_label") or scope.get("workspace_id")}'
        )
    if kind == 'filter':
        return f'filtered owned memory · {scope["state"]} revisions'
    return 'ALL owned memory'


def _request_payload(request: ForgetRequest, show) -> dict:
    return {
        'request_id': request.request_id,
        'status': request.status,
        'scope': dict(request.scope),
        'record_count': request.record_count,
        **_impact_counts(request),
        'created_at': show(request.created_at),
        'execute_after': show(request.execute_after),
        'undone_at': (
            show(request.undone_at) if request.undone_at else None
        ),
        'completed_at': (
            show(request.completed_at) if request.completed_at else None
        ),
        'last_error': request.last_error,
    }


def _impact_counts(impact: ForgetPlan | ForgetRequest) -> dict:
    return {
        'direct_match_count': impact.direct_match_count,
        'historical_count': impact.historical_count,
        'shared_origin_count': impact.shared_origin_count,
        'quarantined_count': impact.quarantined_count,
        'unattributable_held_count': impact.unattributable_held_count,
    }


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------


def _render_impact(plan: ForgetPlan) -> None:
    # Every row is the impact being approved, so each stays in the rail.
    count = plan.record_count
    noun = 'memory record' if count == 1 else 'memory records'
    term.step(
        'warn',
        'Permanent erasure request',
        detail=f'{count} {noun} · {_scope_label(plan.scope)}',
        stream=sys.stdout,
    )
    term.step('info', f"{term.count(plan.direct_match_count, 'direct match', 'direct matches')} · "
                      f"{term.count(plan.historical_count, 'additional older revision')}",
              detail='newer replacements are erased only if directly selected', persistent=True, stream=sys.stdout)
    if plan.shared_origin_count is None:
        term.step('warn', 'Shared workspace attribution is unknown for unreadable records', stream=sys.stdout)
    elif plan.shared_origin_count:
        term.step('warn', f"{term.count(plan.shared_origin_count, 'record')} shared across workspaces",
                  detail='erasure removes each one from every workspace', stream=sys.stdout)
    sample = abbreviate_many(plan.record_ids[:5])
    if sample:
        remainder = count - len(sample)
        listed = ', '.join(sample)
        if remainder > 0:
            listed += f', and {remainder} more'
        term.step('info', 'Selected records', detail=listed, persistent=True, stream=sys.stdout)
    if plan.quarantined_count:
        noun_q = 'record' if plan.quarantined_count == 1 else 'records'
        term.step(
            'info',
            f'{plan.quarantined_count} quarantined {noun_q} included',
            detail='content is unreadable but will be permanently erased',
            persistent=True,
            stream=sys.stdout,
        )
    if plan.unattributable_held_count:
        noun_q = (
            'record' if plan.unattributable_held_count == 1 else 'records'
        )
        term.step(
            'warn',
            f'{plan.unattributable_held_count} quarantined {noun_q} NOT included',
            detail=(
                'quarantined content cannot be attributed to a workspace; '
                'erase it with an exact reference or --all'
            ),
            persistent=True,
            stream=sys.stdout,
        )
    term.step(
        'info',
        f'Erasure waits {int(FORGET_DELAY.total_seconds() // 3600)} hours',
        detail='undo is available until execution begins',
        persistent=True,
        stream=sys.stdout,
    )
    term.step(
        'info',
        _PERMANENCE_DISCLOSURE,
        persistent=True,
        stream=sys.stdout,
    )
    term.step('info', 'For corrections, supersede the memory instead', persistent=True, stream=sys.stdout)


def _emit_schedule_receipt(request: ForgetRequest, *, json_mode: bool, show) -> None:
    if json_mode:
        machine.emit_success(
            {'action': 'scheduled', **_request_payload(request, show)},
            schema_version=FORGET_RESULT_SCHEMA_VERSION,
        )
        return
    term.panel(
        'Forget request',
        [
            ('request_id', request.request_id),
            ('records', str(request.record_count)),
            ('earliest_execution', show(request.execute_after)),
        ],
        stream=sys.stdout,
    )
    term.step(
        'info',
        'Undo until execution begins',
        detail=f'daecore forget undo {request.request_id}',
        persistent=True,
        stream=sys.stdout,
    )


def _schedule(args, show) -> int:
    json_mode = bool(args.json)
    reference = args.target
    if args.request is not None:
        return _usage_error(
            'a scheduling request takes one scope only; '
            f'unexpected extra argument {args.request!r}',
            json_mode=json_mode,
        )
    selectors = sum(
        1 for chosen in (reference, args.workspace, args.all, args.filter) if chosen is not None and chosen is not False
    )
    if selectors != 1:
        return _usage_error(
            'choose exactly one erasure scope: a mem_ reference, '
            '--workspace WORKSPACE, --filter JSON|@FILE, or --all',
            json_mode=json_mode,
        )
    if args.dry_run and args.yes:
        return _usage_error('--dry-run cannot approve erasure; omit --yes', json_mode=json_mode)
    if json_mode and not args.yes and not args.dry_run:
        machine.emit_error(
            'scheduling erasure with --json requires --yes: machine output '
            'never implies approval, so nothing was scheduled',
            schema_version=FORGET_RESULT_SCHEMA_VERSION,
            code='approval-required',
        )
        return exit_codes.FAILED
    config = load_config()
    title = 'Previewing permanent erasure' if args.dry_run else 'Scheduling permanent erasure'
    # Human output is one rail; --json keeps stdout for its one envelope.
    with nullcontext() if json_mode else term.lifecycle(title, stream=sys.stdout) as flow:
        try:
            raw_filter = None
            if args.filter is not None:
                if args.filter.startswith('@'):
                    with Path(args.filter[1:]).open('rb') as stream:
                        raw = stream.read(FILTER_INPUT_MAX_BYTES + 1)
                    if len(raw) > FILTER_INPUT_MAX_BYTES:
                        raise ForgetError('filter JSON must fit within 64 KiB')
                    text = raw.decode('utf-8')
                else:
                    text = args.filter
                raw_filter = decode_filter(text)
            with term.loading('Finding the selected memories', flow=flow):
                plan = plan_forget(
                    config,
                    reference=reference,
                    workspace=args.workspace,
                    all_records=bool(args.all),
                    filters=raw_filter,
                )
        except (ForgetError, EvidenceIdentityError, OSError, UnicodeError) as exc:
            return _render_failure(
                'erasure planning failed', exc,
                fix='daecore forget --help', json_mode=json_mode,
                flow=flow, verdict='Nothing scheduled',
            )
        def preview():
            if not json_mode:
                _render_impact(plan)
            elif args.dry_run:
                machine.emit_success({
                    'action': 'preview', 'scope': dict(plan.scope), 'record_count': plan.record_count,
                    **_impact_counts(plan), 'record_ids': list(plan.record_ids),
                    'delay_hours': int(FORGET_DELAY.total_seconds() // 3600),
                    'warning': ('Permanent erasure of the selected memories and all their older revisions. '
                                'Undo until execution begins; Daecore cannot restore them afterward. '
                                'For corrections, supersede the memory instead.'),
                }, schema_version=FORGET_RESULT_SCHEMA_VERSION)
            return True

        from daecore.memory.canonical.erasure_ledger import daecore_home_for

        stamp = PublicationStamp(config, daecore_home_for(config).resolve(), plan.exclusion_generation,
                                 lambda: plan.exclusion_generation)
        if not emit_content(preview, lambda: False, stamp=stamp):
            return _render_failure('erasure preview changed', ForgetError('inspect the current memory and preview again'),
                                   fix='daecore forget --help', json_mode=json_mode, flow=flow,
                                   verdict='Nothing scheduled')
        if args.dry_run:
            if not json_mode:
                flow.finish('complete', title='Preview only', detail='nothing scheduled')
            return exit_codes.OK
        if flow is not None:
            flow.stage('approval', 'Approval', detail='--yes' if args.yes else 'typed confirmation')
        if not args.yes:
            try:
                # No injected reader: the shared prompt refuses on a
                # non-interactive stdin, so piped automation can never satisfy
                # the typed phrase — unattended approval is exactly what --yes
                # exists to make explicit.
                confirmed = term.typed_confirm(
                    'Confirm permanent erasure',
                    plan.confirmation_phrase,
                    stream=sys.stdout,
                )
            except RuntimeError as exc:
                flow.finish('skip', title='Nothing scheduled',
                            detail=f'{exc}; run in an interactive terminal, or approve the same '
                                   'displayed impact explicitly with --yes')
                return exit_codes.FAILED
            if not confirmed:
                flow.finish('skip', title='Nothing scheduled',
                            detail='confirmation did not match the required phrase')
                return exit_codes.FAILED
        if flow is not None:
            flow.approval_granted(detail='--yes approval recorded' if args.yes else 'typed confirmation matched')
        try:
            with term.loading('Recording the erasure request', flow=flow):
                request = schedule_forget(config, plan)
        except (ForgetError, OSError) as exc:
            return _render_failure(
                'erasure scheduling failed', exc,
                fix='daecore forget status', json_mode=json_mode,
                flow=flow, verdict='Nothing scheduled',
            )
        _emit_schedule_receipt(request, json_mode=json_mode, show=show)
        if flow is not None:
            flow.finish('complete', title='Erasure scheduled')
        return exit_codes.OK


# ---------------------------------------------------------------------------
# Status (read-only) and undo
# ---------------------------------------------------------------------------


def _reject_schedule_flags(args, action: str) -> int | None:
    json_mode = bool(args.json)
    if args.workspace or args.all or args.filter is not None or args.dry_run:
        return _usage_error(
            f'`forget {action}` takes no scope flags; '
            'they belong to scheduling',
            json_mode=json_mode,
        )
    if args.yes:
        return _usage_error(
            f'`forget {action}` takes no --yes; nothing needs approval',
            json_mode=json_mode,
        )
    return None


def _status(args, show) -> int:
    rejected = _reject_schedule_flags(args, 'status')
    if rejected is not None:
        return rejected
    json_mode = bool(args.json)
    config = load_config()
    try:
        if args.request:
            requests = [find_request(config, args.request)]
        else:
            requests = list_requests(config)
    except (ForgetError, OSError) as exc:
        return _render_failure(
            'forget status failed', exc,
            fix='daecore forget status', json_mode=json_mode,
        )
    if json_mode:
        machine.emit_success(
            {
                'action': 'status',
                'requests': [_request_payload(request, show) for request in requests],
            },
            schema_version=FORGET_RESULT_SCHEMA_VERSION,
        )
        return exit_codes.OK
    if not requests:
        term.step('info', 'No open forget requests', stream=sys.stdout)
        term.summary('No forget requests open', stream=sys.stdout)
        return exit_codes.OK
    term.header('Forget requests', stream=sys.stdout)
    for request in requests:
        moment = (
            f'completed_at={show(request.completed_at)}'
            if request.completed_at
            else f'undone_at={show(request.undone_at)}'
            if request.undone_at
            else f'erases_after={show(request.execute_after)}'
        )
        term.step(
            'info',
            f'{request.request_id} {request.status}',
            detail=(
                f'{_scope_label(request.scope)} · '
                f'records={request.record_count} {moment}'
            ),
            stream=sys.stdout,
        )
        if request.last_error:
            term.step(
                'warn',
                f'{request.request_id} last attempt failed',
                detail=request.last_error,
                stream=sys.stdout,
            )
    term.summary(term.count(len(requests), 'forget request'), stream=sys.stdout)
    return exit_codes.OK


def _undo(args, show) -> int:
    rejected = _reject_schedule_flags(args, 'undo')
    if rejected is not None:
        return rejected
    if not args.request:
        return _usage_error(
            '`forget undo` requires the request id to cancel',
            json_mode=bool(args.json),
        )
    json_mode = bool(args.json)
    config = load_config()
    title = f'Undoing forget request {args.request}'
    with nullcontext() if json_mode else term.lifecycle(title, stream=sys.stdout) as flow:
        try:
            with term.loading('Undoing the request', flow=flow):
                request = undo_forget(config, args.request)
        except (ForgetError, OSError) as exc:
            return _render_failure(
                'forget undo failed', exc,
                fix='daecore forget status', json_mode=json_mode,
                flow=flow, verdict='Nothing undone',
            )
        if json_mode:
            machine.emit_success(
                {'action': 'undone', **_request_payload(request, show)},
                schema_version=FORGET_RESULT_SCHEMA_VERSION,
            )
            return exit_codes.OK
        flow.finish('complete', title='Forget request undone',
                    detail=f'{term.count(request.record_count, "record")} left untouched')
    return exit_codes.OK


def cmd_forget(args) -> int:
    from daecore.time_utils import calendar

    show = calendar().show
    if args.target == 'status':
        return _status(args, show)
    if args.target == 'undo':
        return _undo(args, show)
    return _schedule(args, show)
