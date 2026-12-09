"""The `daecore forget` command: schedule, inspect, and undo final erasure.

One leaf owns three actions. A ``mem_`` reference, ``--workspace``, or
``--all`` schedules permanent erasure with a 24-hour undo window; ``forget
status [REQUEST]`` reads encrypted request state without executing anything;
``forget undo REQUEST`` cancels a still-pending request. The handler is an
adapter: resolution, approval, the delay, and the state machine live in
:mod:`daecore.memory.forget`.

Scheduling shows the complete bounded impact and asks one yes-or-no
question: the 24-hour wait, with undo until erasure begins, is what makes a
mistaken yes recoverable. ``--yes`` approves that same displayed impact for
explicitly unattended use and never shortens the wait; ``--json`` never implies
approval, so scheduling with ``--json`` and no ``--yes`` refuses before
anything is written. A request id works in full or by any start of it only one
request has; screens show the short form.
"""
from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.common import forget_scope_label, shown_error
from daecore.cli.content_output import emit_content
from daecore.config import load_config
from daecore.evidence_identity import (
    EvidenceIdentityError,
    abbreviate,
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
    request_ids,
    schedule_forget,
    short_request_ids,
    undo_forget,
)
from daecore.memory.publication import PublicationStamp

_PERMANENCE = (
    "Erasure is permanent. Daecore's own restore, import, replay and rebuild never bring it back, and no "
    'recovery snapshot is kept. Copies managed outside Daecore are not affected.\n'
    'To fix a memory instead, use `daecore memory correct`.'
)


def _usage_error(message: str, *, json_mode: bool = False) -> int:
    if json_mode:
        # `forget` is a CONTRACTED machine surface: with --json even a shape
        # error must arrive as the stable envelope, not loose stderr text.
        machine.emit_error(
            message,
            code='usage',
        )
    else:
        term.step('fail', message, stream=sys.stderr)
        term.fix_hint('daecore forget --help', stream=sys.stderr)
    return exit_codes.USAGE


def _render_failure(problem: str, exc: Exception, *, fix: str, json_mode: bool, json_label: str,
                    flow=None, title: str | None = None, unchanged: str | None = None) -> int:
    """A failure told once: the problem in plain words with its cause and fix, then, inside a flow, the
    verdict saying what stayed unchanged. ``--json`` keeps its own wording of the problem."""
    detail = shown_error(exc, machine=json_mode)
    if json_mode:
        machine.emit_error(
            f'{json_label}: {detail}',
        )
    elif flow is not None:
        term.step('fail', problem, detail=detail, fix=fix, stream=sys.stdout)
        flow.finish('failed', title=title, detail=unchanged)
    else:
        term.step('fail', problem, detail=detail, stream=sys.stderr)
        term.fix_hint(fix, stream=sys.stderr)
    return exit_codes.FAILED


def _memories(count: int) -> str:
    return term.count(count, 'memory', 'memories')


def _short_ids(config) -> dict[str, str]:
    """Every stored request id as screens show it; an id this cannot read shows in full."""
    try:
        return short_request_ids(request_ids(config))
    except (ForgetError, OSError):
        return {}


def _scope(scope: dict) -> str:
    """What a request erases, with a memory id shortened as the screen shows every memory id."""
    if scope.get('kind') == 'record' and scope.get('reference'):
        scope = {**scope, 'reference': abbreviate(scope['reference'])}
    return forget_scope_label(scope)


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
    """The impact being approved, as a review: what is erased, what it includes and when, then each caution and
    the permanence, set apart."""
    dot = term.glyph('·', sys.stdout)
    rows = [
        ('Erases', f'{_memories(plan.record_count)} {dot} {_scope(plan.scope)}'),
        ('Includes', f"{term.count(plan.direct_match_count, 'direct match', 'direct matches')} {dot} "
                     f"{term.count(plan.historical_count, 'older revision')} {dot} "
                     'newer replacements only if selected directly'),
    ]
    sample = abbreviate_many(plan.record_ids[:5])
    if sample:
        remainder = plan.record_count - len(sample)
        rows.append(('Memories', ', '.join(sample) + (f', and {remainder} more' if remainder > 0 else '')))
    if plan.quarantined_count:
        rows.append(('Unreadable', f'{_memories(plan.quarantined_count)} included {dot} '
                                   'their text cannot be read, and they are erased too'))
    rows.append(('Waits', f'{int(FORGET_DELAY.total_seconds() // 3600)} hours {dot} '
                          'undo is available until erasure begins'))
    attention = []
    if plan.shared_origin_count is None:
        attention.append('Workspaces unknown\nSome selected memories cannot be read, so Daecore cannot tell '
                         'which workspaces they belong to.')
    elif plan.shared_origin_count:
        shared = _memories(plan.shared_origin_count)
        attention.append(f'Shared across workspaces\n{shared} {"belongs" if plan.shared_origin_count == 1 else "belong"}'
                         ' to more than one workspace; erasure removes '
                         f'{"it" if plan.shared_origin_count == 1 else "them"} from every one.')
    if plan.unattributable_held_count:
        attention.append(f'Not included\n{term.count(plan.unattributable_held_count, "unreadable memory", "unreadable memories")}'
                         ' cannot be linked to a workspace. An exact reference or --all erases them.')
    term.review(rows, [*attention, _PERMANENCE], stream=sys.stdout)


def _approve(plan: ForgetPlan, flow, *, assume_yes: bool, input_fn=None):
    """Ask the one question beneath the review, naming what it erases. ``input_fn`` stands in for the person's
    answer, for previews."""
    from daecore.approval import approve_binary, ask

    if plan.scope.get('kind') == 'all':
        question = f'Erase all {_memories(plan.record_count)} permanently?'
    elif plan.record_count == 1:
        question = 'Erase this memory permanently?'
    else:
        question = f'Erase these {_memories(plan.record_count)} permanently?'
    return ask(flow, lambda: approve_binary(prompt=question, assume_yes=assume_yes, dry_run=False,
                                            stream=sys.stdout, input_fn=input_fn),
               step='Approve erasure', stream=sys.stdout)


def _emit_schedule_receipt(request: ForgetRequest, *, json_mode: bool, show, flow=None, shown_id=None) -> None:
    """``--json`` returns the request; a screen closes with it, by the short id the undo command takes."""
    if json_mode:
        machine.emit_success(
            {'action': 'scheduled', **_request_payload(request, show)},
        )
        return
    shown = shown_id or request.request_id
    flow.finish('complete', title='Erasure scheduled',
                detail=f'Forget request {shown} erases {_memories(request.record_count)} after '
                       f'{term.format_when(request.execute_after)}. Until then, `daecore forget undo {shown}` '
                       'cancels it.')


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
            code='approval-required',
        )
        return exit_codes.FAILED
    config = load_config()
    title = 'Previewing permanent erasure' if args.dry_run else 'Scheduling permanent erasure'
    unfinished = 'Preview did not finish' if args.dry_run else 'Scheduling did not finish'
    # Human output is one flow; --json keeps stdout for its one envelope.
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
                'Erasure could not be planned', exc,
                fix='daecore forget --help', json_mode=json_mode, json_label='erasure planning failed',
                flow=flow, title=unfinished, unchanged='nothing was scheduled',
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
                                'To fix a memory instead, use `daecore memory correct`.'),
                })
            return True

        from daecore.memory.canonical.erasure_ledger import daecore_home_for

        stamp = PublicationStamp(config, daecore_home_for(config).resolve(), plan.exclusion_generation,
                                 lambda: plan.exclusion_generation)
        if not emit_content(preview, lambda: False, stamp=stamp):
            return _render_failure('Memories changed during the review',
                                   ForgetError('inspect the current memory and preview again'),
                                   fix='daecore forget --help', json_mode=json_mode,
                                   json_label='erasure preview changed', flow=flow, title=unfinished,
                                   unchanged='nothing was scheduled')
        if args.dry_run:
            if not json_mode:
                flow.finish('complete', title='Preview only', detail='nothing was scheduled')
            return exit_codes.OK
        if not json_mode:
            from daecore.approval import close_unapproved

            decision = _approve(plan, flow, assume_yes=args.yes)
            if not decision.approved:
                close_unapproved(flow, decision, title=unfinished, unchanged='nothing was scheduled')
                return exit_codes.FAILED
        try:
            with term.loading('Recording the forget request', flow=flow):
                request = schedule_forget(config, plan)
        except (ForgetError, OSError) as exc:
            return _render_failure(
                'Erasure could not be scheduled', exc,
                fix='daecore forget status', json_mode=json_mode, json_label='erasure scheduling failed',
                flow=flow, title=unfinished, unchanged='nothing was scheduled',
            )
        _emit_schedule_receipt(request, json_mode=json_mode, show=show, flow=flow,
                               shown_id=None if json_mode else _short_ids(config).get(request.request_id))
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
            'Forget requests could not be read', exc,
            fix='daecore forget status', json_mode=json_mode, json_label='forget status failed',
        )
    if json_mode:
        machine.emit_success(
            {
                'action': 'status',
                'requests': [_request_payload(request, show) for request in requests],
            },
        )
        return exit_codes.OK
    if not requests:
        term.summary('No forget requests open', stream=sys.stdout)
        return exit_codes.OK
    shown = _short_ids(config)
    dot = term.glyph('·', sys.stdout)
    rows = []
    for request in requests:
        what = f'{_scope(request.scope)} {dot} {_memories(request.record_count)}'
        if request.completed_at:
            detail = f'erased {term.format_when(request.completed_at)} {dot} {what}'
        elif request.undone_at:
            detail = f'undone {term.format_when(request.undone_at)} {dot} {what}'
        elif request.status == 'executing':
            detail = f'erasure started, not finished {dot} {what}'
        else:
            detail = f'waiting {dot} {what} {dot} erases after {term.format_when(request.execute_after)}'
        rows.append((shown.get(request.request_id, request.request_id), detail))
    term.panel('Forget requests', rows, stream=sys.stdout)
    failing = [request for request in requests if request.last_error]
    for request in failing:
        term.step('warn', f'{shown.get(request.request_id, request.request_id)} last attempt failed',
                  detail=request.last_error, stream=sys.stdout)
    term.summary(term.count(len(requests), 'forget request'), ok=None if failing else True, stream=sys.stdout)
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
                'Forget request could not be undone', exc,
                fix='daecore forget status', json_mode=json_mode, json_label='forget undo failed',
                flow=flow, title='Undo did not finish', unchanged='nothing changed',
            )
        if json_mode:
            machine.emit_success(
                {'action': 'undone', **_request_payload(request, show)},
            )
            return exit_codes.OK
        flow.finish('complete', title='Forget request undone',
                    detail=f'its {_memories(request.record_count)} stay saved')
    return exit_codes.OK


def cmd_forget(args) -> int:
    from daecore.time_utils import calendar

    show = calendar().show
    if args.target == 'status':
        return _status(args, show)
    if args.target == 'undo':
        return _undo(args, show)
    return _schedule(args, show)
