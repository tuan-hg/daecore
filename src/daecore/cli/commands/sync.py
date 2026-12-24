"""Operator surface for source catch-up, policy, and later consent."""
from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext
from typing import Any

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.sync.result import (
    LaneResult,
    SyncResult,
)


def _pin_accepted_gpu_reserve() -> None:
    """Native import can use the GPU even when no corpus refresh runs.

    A failure refuses the action: settings repaired while it runs must not let
    a later import start model work without the operator's reserve.
    """
    from daecore.config import load_authority, resolve_setting
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))


def cmd_sync(args) -> int:
    """Catch up sources or control automatic syncing."""
    json_mode = bool(getattr(args, 'json', False))
    action = getattr(args, 'sync_action', None)
    mode = getattr(args, 'sync_mode', 'manual')
    if action not in {None, 'connect', 'disconnect'}:
        result = SyncResult(
            mode=str(action), ok=False, exit_code=exit_codes.USAGE,
            summary='use `daecore sources` to inspect source state',
        )
        if json_mode:
            return _emit_result(result, json_mode=True)
        term.step('fail', result.summary, stream=sys.stderr)
        return result.exit_code

    # Human output is one flow; --json keeps stdout for its one envelope.
    with nullcontext() if json_mode else term.lifecycle(_title(args, action, mode), stream=sys.stdout) as flow:
        def finish(result: SyncResult) -> int:
            if json_mode:
                _attach_runtime_state(result)
            return _emit_result(result, json_mode=json_mode, flow=flow)

        try:
            if action == 'connect' or (action is None and mode != 'off'):
                _pin_accepted_gpu_reserve()
            if action == 'connect':
                return finish(_connect_result(args, flow))
            if action == 'disconnect':
                return finish(_disconnect_result(args, flow))
            if mode == 'off':
                return finish(_off_result(args))
            if mode == 'auto':
                return finish(_auto_result(args, flow))
            return finish(_manual_result(args, flow))
        except Exception as exc:  # noqa: BLE001 - contracted JSON still emits one object
            if json_mode:
                return _emit_result(
                    SyncResult(
                        mode=action or mode,
                        ok=False,
                        exit_code=exit_codes.FAILED,
                        summary='synchronization failed',
                        error=str(exc),
                    ),
                    json_mode=True,
                )
            raise


def _title(args, action: str | None, mode: str) -> str:
    if action is not None:
        source = getattr(args, 'source_ref', None) or 'a source'
        verb, noun = ('Connecting', 'connection') if action == 'connect' else ('Disconnecting', 'disconnection')
        return f'Previewing {noun} of {source}' if getattr(args, 'dry_run', False) else f'{verb} {source}'
    return {'off': 'Turning off automatic sync',
            'auto': 'Syncing sources and turning on automatic sync'}.get(mode, 'Syncing sources')


def _emit_result(result: SyncResult, *, json_mode: bool, flow=None) -> int:
    """Render one domain result without putting UI dependencies in sync.

    Human output reports each lane inside the command's ``flow``, then closes
    it with the result.
    """
    if json_mode:
        from daecore.status.snapshot import LIVE_UPDATE_TIMES
        from daecore.time_utils import calendar, shown_times

        # The instants a sync result carries, shown in local time.
        payload = shown_times(result.payload(), (
            ('sources', '[]', 'last_reconciled_at'), *(('watcher', *path) for path in LIVE_UPDATE_TIMES),
        ), calendar())
        if result.ok:
            machine.emit_success(payload)
        else:
            machine.emit_error(
                result.error or result.summary,
                **payload,
            )
        return result.exit_code
    from daecore.memory.native_folders import leaving_note

    shown = set()
    dot = term.glyph('·', sys.stdout)
    rows: list[dict] | None = None

    def label(lane: LaneResult) -> str:
        # The source list names lanes that print a row; it is read once, and only then.
        nonlocal rows
        if rows is None and lane.source_ref is not None:
            with term.loading('Reading sources', flow=flow) if flow is not None else nullcontext():
                rows = _source_rows()
        return _lane_label(lane, rows or [], dot)

    def fix(command: str) -> None:
        # Several lanes often share one repair; it is shown once.
        if command not in shown:
            shown.add(command)
            term.fix_hint(command, stream=sys.stdout)

    for lane in result.lanes:
        for warning in (*lane.warnings, *(leaving_note(path, at) for path, at in lane.leaving)):
            term.step('warn', label(lane), detail=warning, stream=sys.stdout)
        if lane.ok:
            if lane.next_action:
                # A source found but not connected is a choice, not a fault: one row says how to connect it.
                term.step('info', label(lane), detail=f'found, not connected; `{lane.next_action}` connects it',
                          persistent=True, stream=sys.stdout)
            continue
        term.step(
            'fail' if result.exit_code == exit_codes.FAILED else 'warn',
            label(lane),
            detail=_shown_detail(lane),
            stream=sys.stdout,
        )
        # A refresh that failed inside sync showed its cause and fix above; a second fix here would contradict it.
        if lane.repair and not _refresh_reported(lane):
            fix(lane.repair)
    summary = result.summary[:1].upper() + result.summary[1:]
    if result.title is not None and not result.ok and not result.declined and result.error:
        # The problem shows once on its own row; the verdict then says what it means for the command.
        term.step('fail' if result.exit_code == exit_codes.FAILED else 'warn', result.problem or summary,
                  detail=result.error, stream=sys.stdout)
    # The command's repair repeats a workspace's; one a failed refresh answered with its own fix stays unsaid.
    answered = {lane.repair for lane in result.lanes if not lane.ok and _refresh_reported(lane)}
    if result.repair and result.exit_code != exit_codes.OK and result.repair not in answered:
        fix(result.repair)
    title = result.title or summary
    detail = result.note if result.note is not None else (
        None if result.title is not None or result.error == result.summary else result.error)
    if result.declined:
        flow.finish('skip', title=result.declined, detail=result.note or result.error)
    elif result.dry_run:
        flow.finish('complete', title='Preview only', detail=result.note or result.summary)
    elif result.exit_code == exit_codes.OK:
        flow.finish('complete', title=title, detail=detail)
    elif result.exit_code in (exit_codes.PARTIAL, exit_codes.DRIFT):
        flow.finish('partial', title=title, detail=detail)
    else:
        flow.finish('failed', title=title, detail=detail)
    return result.exit_code


# A workspace lane's machine state, as a person reads it on a screen; --json keeps the state itself.
_SHOWN = {
    'missing': 'its folder is missing',
    'inaccessible': 'its folder cannot be read',
    'removing': 'its removal did not finish',
    'index-fault': 'its index needs a rebuild',
    'contract': 'its index needs a rebuild',
    'held': 'removing its missing files is on hold',
    'incomplete': 'some of its files could not be checked',
    'busy': 'its index stayed busy',
}


def _refresh_reported(lane: LaneResult) -> bool:
    """Whether the refresh inside sync ended with a failure it has already shown, with its own fix."""
    return lane.family == 'corpus' and lane.detail.startswith('catch-up publication exited')


def _shown_detail(lane: LaneResult) -> str:
    if lane.family != 'corpus':
        return lane.detail
    if _refresh_reported(lane):
        return 'indexing did not finish'
    return _SHOWN.get(lane.detail, lane.detail)


def _checked(lanes: list[LaneResult]) -> str:
    """What a catch-up looked at, as `daecore sources` counts it."""
    sources = [lane for lane in lanes if lane.applicable and lane.source_ref is not None]
    workspaces = sum(lane.family == 'corpus' for lane in sources)
    memory = len(sources) - workspaces
    parts = [term.count(workspaces, 'workspace')] if workspaces else []
    parts += [term.count(memory, 'agent memory source')] if memory else []
    return f' {term.glyph("·", sys.stdout)} '.join(parts) or 'No sources are connected'


# Lanes that stand for one step of the catch-up rather than one source.
_STEP_LABELS = {
    'registry': 'Workspaces',
    'configuration': 'Settings',
    'native-discovery': 'Agent memory folders',
    'native-config': 'Agent memory',
    'native-disconnection': 'Agent memory',
}


def _source_rows() -> list[dict]:
    """The sources as `daecore sources` lists them, for naming lanes; none when they cannot be read."""
    from daecore.sync.snapshot import load_source_snapshot

    try:
        return [record.as_dict() for record in load_source_snapshot().sources]
    except Exception:  # noqa: BLE001 - a name falls back to the source's reference, never fails the sync
        return []


def _lane_label(lane: LaneResult, rows: list[dict], dot: str) -> str:
    """What a person calls what a lane synced: the name `daecore sources` shows, or the step."""
    from daecore.cli.source_output import source_name

    if lane.source_ref is None:
        return _STEP_LABELS.get(lane.lane_id, 'Sources')
    for row in rows:
        if (row['source_id'] == lane.lane_id if lane.family == 'corpus'
                else row['kind'] == 'native' and row['source_ref'] == lane.source_ref):
            return source_name(row, dot)
    return lane.source_ref


def _attach_runtime_state(result: SyncResult) -> None:
    """Add one bounded post-operation snapshot to machine results."""

    try:
        from daecore.sync.snapshot import load_source_snapshot

        snapshot = load_source_snapshot()
    except Exception as exc:  # noqa: BLE001 - preserve the operation outcome
        result.source_state_error = term.reason(exc)
        return
    result.daemon_alive = snapshot.daemon_alive
    result.watcher = dict(snapshot.watcher)
    if result.policy_automatic is None:
        result.policy_automatic = (
            snapshot.policy.automatic if snapshot.policy_readable else None
        )
    if result.policy_source is None:
        result.policy_source = snapshot.policy.source
    result.source_state_error = snapshot.error


def _catch_up(args, flow) -> list[LaneResult]:
    from daecore.cli.commands.retrieval.refresh_reporting import announce_build_wait
    from daecore.sync.catchup import catch_up_all

    announced = []

    def waiting(limit):
        # Several workspaces can each wait; the line is shown once.
        if not announced:
            announced.append(limit)
            announce_build_wait(limit)

    with term.loading('Catching up sources', flow=flow):
        return catch_up_all(refresh=lambda entry: _refresh_for_sync(args, entry), on_wait=waiting)


def _manual_result(args, flow=None) -> SyncResult:
    return _lanes_to_result('manual', _catch_up(args, flow), success='sources are current')


def _auto_result(args, flow=None) -> SyncResult:
    from daecore.daemon.sync_policy import (
        SyncPolicyError,
        replace_sync_policy,
        restore_sync_policy_preimage,
    )

    lanes = _catch_up(args, flow)
    if any(not lane.ok for lane in lanes):
        result = _lanes_to_result('auto', lanes, success='')
        result.summary = (
            f'{result.summary}; the saved automatic-sync policy was not changed'
        )
        result.note = f'{result.note}; automatic sync was not turned on'
        return result
    try:
        transition = replace_sync_policy(automatic=True)
    except SyncPolicyError as exc:
        return SyncResult(
            mode='auto',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='could not enable automatic sync',
            error=str(exc),
            lanes=lanes,
            repair='daecore sync --auto',
            title='Automatic sync was not turned on',
            problem='The sync setting could not be saved',
        )
    policy = transition.policy
    preimage = transition.preimage
    previous = transition.previous
    prior_unreadable = not transition.previous_readable
    if _daemon_running() and _restart(args) != exit_codes.OK:
        rollback_error = None
        try:
            restore_sync_policy_preimage(preimage, expected_current=policy)
        except SyncPolicyError as exc:
            rollback_error = str(exc)
        restored = (
            'the previous unreadable policy file was restored exactly'
            if rollback_error is None and prior_unreadable
            else 'the prior policy was restored'
            if rollback_error is None
            else f'the prior policy could not be restored: {rollback_error}'
        )
        return SyncResult(
            mode='auto',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='automatic sync did not become active',
            error=f'Daecore restart failed; {restored}',
            policy_automatic=(
                previous.automatic if rollback_error is None and previous is not None else None
            ),
                policy_source=(
                    getattr(previous, 'source', 'persisted')
                    if rollback_error is None and previous is not None
                else 'unreadable'
                if rollback_error is None and prior_unreadable
                else policy.source
            ),
            lanes=lanes,
            repair='daecore restart',
            title='Automatic sync was not turned on',
        )
    return SyncResult(
        mode='auto',
        ok=True,
        exit_code=exit_codes.OK,
        summary='sources are current and automatic synchronization is on',
        policy_automatic=True,
        policy_source='operator',
        lanes=lanes,
        title='Automatic sync is on',
        note=_checked(lanes),
    )


def _off_result(args) -> SyncResult:
    from daecore.daemon.sync_policy import SyncPolicyError, replace_sync_policy
    from daecore.sync.snapshot import load_source_snapshot

    try:
        policy = replace_sync_policy(automatic=False).policy
    except SyncPolicyError as exc:
        return SyncResult(
            mode='off',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='could not disable automatic sync',
            error=str(exc),
            repair='daecore sync --off',
            title='Automatic sync was not turned off',
            problem='The sync setting could not be saved',
        )
    snapshot = load_source_snapshot()
    if _daemon_running() and _restart(args) != exit_codes.OK:
        return SyncResult(
            mode='off',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='automatic sync is off, but Daecore restart failed',
            error='Daecore rechecks the policy before new work',
            policy_automatic=False,
            policy_source=policy.source,
            sources=[record.as_dict() for record in snapshot.sources],
            pending_unknown=snapshot.pending_unknown,
            repair='daecore restart',
        )
    return SyncResult(
        mode='off',
        ok=True,
        exit_code=exit_codes.OK,
        summary='automatic source synchronization is off',
        title='Automatic sync is off',
        policy_automatic=False,
        policy_source=policy.source,
        sources=[record.as_dict() for record in snapshot.sources],
        pending_unknown=snapshot.pending_unknown,
    )


def _connect_result(args, flow=None) -> SyncResult:
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import apply_connect, plan_connect

    source_ref = str(args.source_ref or '')
    try:
        with term.loading('Reading the source', flow=flow):
            plan = plan_connect(source_ref)
    except SourceConsentError as exc:
        return SyncResult(
            mode='connect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='cannot connect that source',
            error=str(exc),
            repair='daecore sources',
            title='Connect did not finish',
            note='Nothing was connected',
        )
    name = _source_name(plan)
    if bool(getattr(args, 'dry_run', False)):
        if flow is not None:
            _review(_connect_rows(plan), out=sys.stdout)
        return SyncResult(
            mode='connect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=f'would connect {plan.source_ref}',
            dry_run=True,
            sources=[_connect_payload(plan)],
            note='Nothing was connected',
        )
    if plan.already_current:
        try:
            with term.loading('Connecting the source', flow=flow):
                outcome = apply_connect(plan)
        except SourceConsentError as exc:
            return SyncResult(
                mode='connect',
                ok=False,
                exit_code=exit_codes.FAILED,
                summary='connect state changed before it could be confirmed',
                error=str(exc),
                repair=_source_command('connect', source_ref),
                title='Connect did not finish',
            )
        return SyncResult(
            mode='connect', ok=True, exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_connect_payload(outcome.plan, outcome.lifecycle)],
            title=f'{name} already connected',
            note='Nothing changed',
        )
    decision = _approve_plan(args, flow, rows=_connect_rows(plan), question=f'Connect {name}?')
    if not decision.approved:
        return _not_approved('connect', plan, decision, args, unchanged='Nothing was connected')
    try:
        with term.loading('Connecting the source', flow=flow):
            outcome = apply_connect(plan)
    except SourceConsentError as exc:
        return SyncResult(
            mode='connect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='connect did not complete',
            error=str(exc),
            repair=_source_command('connect', source_ref),
            title='Connect did not finish',
            problem='The source could not be connected',
        )
    if outcome.reconciled:
        imported = term.count(plan.file_count, 'file') + ' imported' if plan.file_count is not None else 'Imported'
        return SyncResult(
            mode='connect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_connect_payload(outcome.plan, outcome.lifecycle)],
            title=f'{name} connected',
            # A skipped file is named after the count, as the outcome names it.
            note=imported + outcome.detail.removeprefix('consented and mirrored'),
        )
    return SyncResult(
        mode='connect',
        ok=False,
        exit_code=exit_codes.PARTIAL,
        summary=outcome.detail,
        error='; '.join(outcome.errors) or outcome.detail,
        sources=[_connect_payload(outcome.plan, outcome.lifecycle)],
        # An error only the user can clear names its own fix; connecting again would meet it again.
        repair=_source_command('connect', outcome.plan.source_ref) if outcome.retry_helps else None,
        title=f'{name} connected in part',
        problem='Its files were not imported',
    )


def _disconnect_result(args, flow=None) -> SyncResult:
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import apply_disconnect, plan_disconnect

    source_ref = str(args.source_ref or '')
    try:
        with term.loading('Checking what is connected', flow=flow):
            plan = plan_disconnect(source_ref)
    except SourceConsentError as exc:
        return SyncResult(
            mode='disconnect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='cannot disconnect that source',
            error=str(exc),
            repair='daecore sources',
            title='Disconnect did not finish',
            note='Nothing was disconnected',
        )
    name = _source_name(plan)
    if bool(getattr(args, 'dry_run', False)):
        if flow is not None:
            _review(_disconnect_rows(plan), out=sys.stdout)
        return SyncResult(
            mode='disconnect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=f'would disconnect {plan.source_ref}',
            dry_run=True,
            sources=[_disconnect_payload(plan)],
            note='Nothing was disconnected',
        )
    if plan.already_disconnected:
        try:
            with term.loading('Disconnecting the source', flow=flow):
                outcome = apply_disconnect(plan)
        except SourceConsentError as exc:
            return SyncResult(
                mode='disconnect',
                ok=False,
                exit_code=exit_codes.FAILED,
                summary='disconnect state changed before it could be confirmed',
                error=str(exc),
                repair=_source_command('disconnect', source_ref),
                title='Disconnect did not finish',
            )
        return SyncResult(
            mode='disconnect', ok=True, exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_disconnect_payload(outcome.plan, outcome.lifecycle)],
            title=f'{name} already disconnected',
            note='Nothing changed',
        )
    decision = _approve_plan(args, flow, rows=_disconnect_rows(plan), question=f'Disconnect {name}?')
    if not decision.approved:
        return _not_approved('disconnect', plan, decision, args, unchanged='Nothing was disconnected')
    try:
        with term.loading('Disconnecting the source', flow=flow):
            outcome = apply_disconnect(plan)
    except SourceConsentError as exc:
        return SyncResult(
            mode='disconnect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='disconnect did not complete',
            error=str(exc),
            repair=_source_command('disconnect', source_ref),
            title='Disconnect did not finish',
            problem='The source could not be disconnected',
        )
    if outcome.reconciled:
        return SyncResult(
            mode='disconnect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_disconnect_payload(outcome.plan, outcome.lifecycle)],
            title=f'{name} disconnected',
            note=f'{_memories(plan.record_count)} removed from Daecore; the original files are unchanged',
        )
    return SyncResult(
        mode='disconnect',
        ok=False,
        exit_code=exit_codes.PARTIAL,
        summary=outcome.detail,
        error='; '.join(outcome.errors) or outcome.detail,
        sources=[_disconnect_payload(outcome.plan, outcome.lifecycle)],
        repair=_source_command('disconnect', outcome.plan.source_ref),
        title=f'{name} disconnected in part',
        problem='Its imported memories were not fully removed',
    )


def _source_name(plan) -> str:
    """The source as `daecore sources` names it: the agent app, then the workspace its memory belongs to."""
    from daecore.memory.native_providers import provider_for_kind

    app = provider_for_kind(plan.kind).display_name
    return app if plan.display_attribution in {app, plan.source_ref} else f'{app} · {plan.display_attribution}'


def _memories(count: int) -> str:
    return term.count(count, 'memory', 'memories')


def _folders(plan) -> tuple[str, str | tuple[str, ...]]:
    """Every folder the source is read from, one per line, so the review names what is approved."""
    paths = tuple(str(path) for path in plan.paths)
    if len(paths) == 1:
        return 'Folder', paths[0]
    # A source whose folders are gone has none left to name.
    return 'Folders', paths or term.count(0, 'folder')


def _connect_rows(plan) -> list[tuple[str, str]]:
    files = term.count(plan.file_count, 'file') if plan.file_count is not None else 'file count unknown'
    incomplete = f' {term.glyph("·", sys.stdout)} scan incomplete' if plan.scan_complete is False else ''
    return [('Source', f'{_source_name(plan)} {term.glyph("·", sys.stdout)} {files}{incomplete}'), _folders(plan)]


def _disconnect_rows(plan) -> list[tuple[str, str]]:
    return [('Source', _source_name(plan)), _folders(plan),
            ('Removes', f'{_memories(plan.record_count)} from Daecore; the original files stay')]


def _review(rows, *, out) -> None:
    """The plan as aligned label and value rows, as setup's review shows its plan."""
    term.review(rows, stream=out)


def _approve_plan(args, flow, *, rows, question: str):
    from daecore.approval import ApprovalDecision, ApprovalStatus, approve_binary, ask

    assume_yes = bool(getattr(args, 'yes', False))
    if bool(getattr(args, 'json', False)) and not assume_yes:
        return ApprovalDecision(ApprovalStatus.REFUSED, 'JSON never grants approval')
    # Human approval happens inside the command's flow; --json keeps stdout for its envelope.
    out = sys.stderr if flow is None else sys.stdout
    _review(rows, out=out)
    return ask(flow, lambda: approve_binary(prompt=question, assume_yes=assume_yes, dry_run=False, stream=out),
               step='Approve', stream=out)


def _not_approved(action: str, plan, decision, args, *, unchanged: str) -> SyncResult:
    """A connect or disconnect without approval: JSON names the flag, a no cancels, and no terminal to ask on
    does not finish."""
    from daecore.approval import ApprovalStatus

    if bool(getattr(args, 'json', False)):
        return SyncResult(
            mode=action, ok=False, exit_code=exit_codes.USAGE,
            summary=f'{action} was not approved',
            error=f'JSON never grants {"consent" if action == "connect" else "approval"}; rerun with --yes after '
                  'reviewing the plan',
            repair=_source_command(action, plan.source_ref, '--yes'),
        )
    declined = decision.status is ApprovalStatus.DECLINED
    # A refusal has already shown its reason on the approval's own row.
    return SyncResult(
        mode=action, ok=False, exit_code=exit_codes.FAILED,
        summary=f'{action} was not approved',
        declined='Cancelled' if declined else None,
        title=None if declined else f'{action.capitalize()} did not finish',
        note=unchanged,
    )


def _source_command(action: str, source_ref: str, *flags: str) -> str:
    """Render one copyable sync command without changing source identity."""

    from daecore.workspace.scope import command_argument

    suffix = ''.join(f' {flag}' for flag in flags)
    return f'daecore sync {action} {command_argument(source_ref)}{suffix}'


def _lanes_to_result(mode: str, lanes: list[LaneResult], *, success: str) -> SyncResult:
    applicable = [lane for lane in lanes if lane.applicable]
    failed = [lane for lane in applicable if not lane.ok]
    if not failed:
        summary = success or 'sources are current'
        if any(lane.next_action for lane in lanes):
            summary += '; additional sources are available'
        # A found source has its own row, so the verdict names only what is current.
        return SyncResult(
            mode=mode,
            ok=True,
            exit_code=exit_codes.OK,
            summary=summary,
            lanes=lanes,
            title='Sources are current',
            note=_checked(lanes),
        )
    if len(failed) == len(applicable):
        return SyncResult(
            mode=mode,
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='no applicable source synchronized',
            lanes=lanes,
            repair=failed[0].repair,
            title='Sync did not finish',
            note='No source synced',
        )
    return SyncResult(
        mode=mode,
        ok=False,
        exit_code=exit_codes.PARTIAL,
        summary='only some applicable sources synchronized',
        lanes=lanes,
        repair=failed[0].repair,
        title='Synced in part',
        note=f'{len(applicable) - len(failed)} of {term.count(len(applicable), "source")} synced',
    )


def _connect_payload(plan, lifecycle: str | None = None) -> dict:
    payload = _source_payload(plan, lifecycle)
    payload.update({
        'file_count': plan.file_count,
        'scan_complete': plan.scan_complete,
    })
    return payload


def _source_payload(plan, lifecycle: str | None) -> dict:
    return {
        'source_ref': plan.source_ref,
        'source_id': plan.source_id,
        'kind': plan.kind,
        'paths': list(plan.paths),
        'mirror': plan.mirror_path,
        'lifecycle': lifecycle,
    }


def _disconnect_payload(plan, lifecycle: str | None = None) -> dict:
    payload = _source_payload(plan, lifecycle)
    payload['record_count'] = plan.record_count
    return payload


def _daemon_running() -> bool:
    try:
        from daecore.daemon.status import build_snapshot

        return bool(build_snapshot().get('alive'))
    except Exception:  # noqa: BLE001 - a status probe never blocks policy writes
        return False


def _restart(args) -> int:
    import contextlib

    from daecore.cli.commands.restart import cmd_restart

    if bool(getattr(args, 'json', False)):
        with contextlib.redirect_stdout(sys.stderr):
            return cmd_restart(args)
    # The restart renders inside sync's flow.
    return cmd_restart(args, flow=term.child_flow(stream=sys.stdout))


__all__ = ['cmd_sync']


def _refresh_for_sync(args: argparse.Namespace, entry: Any | None) -> int:
    """Refresh one workspace, or every workspace when ``entry`` is None."""
    import contextlib

    from daecore.cli.commands.retrieval.refresh import cmd_refresh

    child = argparse.Namespace(**dict(vars(args)))
    child.rebuild_global = entry is None
    child.cold = False
    child._skip_daemon_restart = True
    child._workspace_id = None if entry is None else entry.workspace_id
    if bool(getattr(args, 'json', False)):
        # ``sync --json`` owns stdout's single machine envelope.
        # Refresh is an internal child whose human progress remains
        # useful, but it must stay on stderr in that mode.
        with contextlib.redirect_stdout(sys.stderr):
            return cmd_refresh(child)
    # The refresh renders inside sync's flow.
    return cmd_refresh(child, flow=term.child_flow(stream=sys.stdout))
