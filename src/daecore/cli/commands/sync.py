"""Operator surface for source catch-up, policy, and later consent."""
from __future__ import annotations

import argparse
import sys
from typing import Any

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.sync.result import (
    SYNC_RESULT_SCHEMA_VERSION,
    LaneResult,
    SyncResult,
)


def _pin_accepted_gpu_reserve() -> None:
    """Native import can classify on the GPU even when no corpus refresh runs.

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
        return _emit_result(SyncResult(
            mode=str(action), ok=False, exit_code=exit_codes.USAGE,
            summary='use `daecore sources` to inspect source state',
        ), json_mode=json_mode)

    def finish(result: SyncResult) -> int:
        if json_mode:
            _attach_runtime_state(result)
        return _emit_result(result, json_mode=json_mode)

    try:
        if action == 'connect' or (action is None and mode != 'off'):
            _pin_accepted_gpu_reserve()
        if action == 'connect':
            return finish(_connect_result(args))
        if action == 'disconnect':
            return finish(_disconnect_result(args))
        if mode == 'off':
            return finish(_off_result(args))
        if mode == 'auto':
            return finish(_auto_result(args))
        return finish(_manual_result(args))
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


def _emit_result(result: SyncResult, *, json_mode: bool) -> int:
    """Render one domain result without putting UI dependencies in sync."""
    if json_mode:
        if result.ok:
            machine.emit_success(
                result.payload(),
                schema_version=SYNC_RESULT_SCHEMA_VERSION,
            )
        else:
            machine.emit_error(
                result.error or result.summary,
                schema_version=SYNC_RESULT_SCHEMA_VERSION,
                **result.payload(),
            )
        return result.exit_code
    if result.exit_code == exit_codes.OK:
        term.summary(result.summary, stream=sys.stdout)
    elif result.exit_code in (exit_codes.PARTIAL, exit_codes.DRIFT):
        term.step('warn', result.summary, stream=sys.stdout)
    else:
        term.step(
            'fail', result.summary, detail=result.error, stream=sys.stderr,
        )
    for lane in result.lanes:
        for warning in lane.warnings:
            term.step(
                'warn',
                f'{lane.family} {lane.source_ref or lane.lane_id}',
                detail=warning,
                stream=sys.stdout,
            )
        if lane.ok:
            if lane.next_action:
                term.step(
                    'info',
                    f'{lane.family} {lane.source_ref or lane.lane_id}',
                    detail=lane.detail,
                    stream=sys.stdout,
                )
                term.fix_hint(lane.next_action, stream=sys.stderr)
            continue
        stream = sys.stdout if result.exit_code != exit_codes.FAILED else sys.stderr
        term.step(
            'fail' if result.exit_code == exit_codes.FAILED else 'warn',
            f'{lane.family} {lane.source_ref or lane.lane_id}',
            detail=lane.detail,
            stream=stream,
        )
        if lane.repair:
            term.fix_hint(lane.repair, stream=sys.stderr)
    if result.repair and result.exit_code != exit_codes.OK:
        term.fix_hint(result.repair, stream=sys.stderr)
    return result.exit_code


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


def _manual_result(args) -> SyncResult:
    from daecore.sync.catchup import catch_up_all

    lanes = catch_up_all(refresh=lambda entry: _refresh_for_sync(args, entry))
    return _lanes_to_result('manual', lanes, success='sources are current')


def _auto_result(args) -> SyncResult:
    from daecore.daemon.sync_policy import (
        SyncPolicyError,
        replace_sync_policy,
        restore_sync_policy_preimage,
    )
    from daecore.sync.catchup import catch_up_all

    lanes = catch_up_all(refresh=lambda entry: _refresh_for_sync(args, entry))
    if any(not lane.ok for lane in lanes):
        result = _lanes_to_result('auto', lanes, success='')
        result.summary = (
            f'{result.summary}; the saved automatic-sync policy was not changed'
        )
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
        )
    return SyncResult(
        mode='auto',
        ok=True,
        exit_code=exit_codes.OK,
        summary='sources are current and automatic synchronization is on',
        policy_automatic=True,
        policy_source='operator',
        lanes=lanes,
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
        policy_automatic=False,
        policy_source=policy.source,
        sources=[record.as_dict() for record in snapshot.sources],
        pending_unknown=snapshot.pending_unknown,
    )


def _connect_result(args) -> SyncResult:
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import apply_connect, plan_connect

    source_ref = str(args.source_ref or '')
    try:
        plan = plan_connect(source_ref)
    except SourceConsentError as exc:
        return SyncResult(
            mode='connect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='cannot connect that source',
            error=str(exc),
            repair='daecore sources',
        )
    if bool(getattr(args, 'dry_run', False)):
        return SyncResult(
            mode='connect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=f'would connect {plan.source_ref}',
            dry_run=True,
            sources=[_connect_payload(plan)],
        )
    if plan.already_current:
        try:
            outcome = apply_connect(plan)
        except SourceConsentError as exc:
            return SyncResult(
                mode='connect',
                ok=False,
                exit_code=exit_codes.FAILED,
                summary='connect state changed before it could be confirmed',
                error=str(exc),
                repair=_source_command('connect', source_ref),
            )
        return SyncResult(
            mode='connect', ok=True, exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_connect_payload(outcome.plan, outcome.lifecycle)],
        )
    if not _approve_plan(
        args,
        title=f'Connect {plan.source_ref}',
        detail=(
            f'{plan.display_attribution} · {plan.mirror_path} · '
            f'{term.count(plan.file_count, "file") if plan.file_count is not None else "unknown file count"}'
            + ('; scan incomplete' if plan.scan_complete is False else '')
        ),
        prompt='Allow Daecore to read and maintain a local mirror of this source?',
    ):
        json_refusal = bool(getattr(args, 'json', False))
        return SyncResult(
            mode='connect',
            ok=False,
            exit_code=(exit_codes.USAGE if json_refusal else exit_codes.FAILED),
            summary='connect was not approved',
            error=(
                'JSON never grants consent; rerun with --yes after reviewing the plan'
                if json_refusal
                else 'the source was left unchanged'
            ),
            repair=(
                _source_command('connect', plan.source_ref, '--yes')
                if json_refusal
                else None
            ),
        )
    try:
        outcome = apply_connect(plan)
    except SourceConsentError as exc:
        return SyncResult(
            mode='connect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='connect did not complete',
            error=str(exc),
            repair=_source_command('connect', source_ref),
        )
    if outcome.reconciled:
        return SyncResult(
            mode='connect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_connect_payload(outcome.plan, outcome.lifecycle)],
        )
    return SyncResult(
        mode='connect',
        ok=False,
        exit_code=exit_codes.PARTIAL,
        summary=outcome.detail,
        error='; '.join(outcome.errors) or outcome.detail,
        sources=[_connect_payload(outcome.plan, outcome.lifecycle)],
        repair=_source_command('connect', outcome.plan.source_ref),
    )


def _disconnect_result(args) -> SyncResult:
    from daecore.memory.consent import SourceConsentError
    from daecore.sync.consent import apply_disconnect, plan_disconnect

    source_ref = str(args.source_ref or '')
    try:
        plan = plan_disconnect(source_ref)
    except SourceConsentError as exc:
        return SyncResult(
            mode='disconnect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='cannot disconnect that source',
            error=str(exc),
            repair='daecore sources',
        )
    if bool(getattr(args, 'dry_run', False)):
        return SyncResult(
            mode='disconnect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=f'would disconnect {plan.source_ref}',
            dry_run=True,
            sources=[_disconnect_payload(plan)],
        )
    if plan.already_disconnected:
        try:
            outcome = apply_disconnect(plan)
        except SourceConsentError as exc:
            return SyncResult(
                mode='disconnect',
                ok=False,
                exit_code=exit_codes.FAILED,
                summary='disconnect state changed before it could be confirmed',
                error=str(exc),
                repair=_source_command('disconnect', source_ref),
            )
        return SyncResult(
            mode='disconnect', ok=True, exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_disconnect_payload(outcome.plan, outcome.lifecycle)],
        )
    if not _approve_plan(
        args,
        title=f'Disconnect {plan.source_ref}',
        detail=(
            f'removes {term.count(plan.record_count, "mirrored record")} from '
            f'{plan.mirror_path}; original source files stay'
        ),
        prompt=(
            'Disconnect this source and delete Daecore\'s local mirror? '
            'Original source files stay unchanged.'
        ),
    ):
        json_refusal = bool(getattr(args, 'json', False))
        return SyncResult(
            mode='disconnect',
            ok=False,
            exit_code=(exit_codes.USAGE if json_refusal else exit_codes.FAILED),
            summary='disconnect was not approved',
            error=(
                'JSON never grants approval; rerun with --yes after reviewing the plan'
                if json_refusal
                else 'the source and its mirror were left unchanged'
            ),
            repair=(
                _source_command('disconnect', plan.source_ref, '--yes')
                if json_refusal
                else None
            ),
        )
    try:
        outcome = apply_disconnect(plan)
    except SourceConsentError as exc:
        return SyncResult(
            mode='disconnect',
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='disconnect did not complete',
            error=str(exc),
            repair=_source_command('disconnect', source_ref),
        )
    if outcome.reconciled:
        return SyncResult(
            mode='disconnect',
            ok=True,
            exit_code=exit_codes.OK,
            summary=outcome.detail,
            sources=[_disconnect_payload(outcome.plan, outcome.lifecycle)],
        )
    return SyncResult(
        mode='disconnect',
        ok=False,
        exit_code=exit_codes.PARTIAL,
        summary=outcome.detail,
        error='; '.join(outcome.errors) or outcome.detail,
        sources=[_disconnect_payload(outcome.plan, outcome.lifecycle)],
        repair=_source_command('disconnect', outcome.plan.source_ref),
    )


def _approve_plan(args, *, title: str, detail: str, prompt: str) -> bool:
    from daecore.approval import approve_binary

    if bool(getattr(args, 'json', False)) and not bool(getattr(args, 'yes', False)):
        return False
    term.step('warn', title, detail=detail, stream=sys.stderr)
    decision = approve_binary(
        prompt=prompt,
        assume_yes=bool(getattr(args, 'yes', False)),
        dry_run=False,
    )
    return decision.approved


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
        return SyncResult(
            mode=mode,
            ok=True,
            exit_code=exit_codes.OK,
            summary=summary,
            lanes=lanes,
        )
    if len(failed) == len(applicable):
        return SyncResult(
            mode=mode,
            ok=False,
            exit_code=exit_codes.FAILED,
            summary='no applicable source synchronized',
            lanes=lanes,
            repair=failed[0].repair,
        )
    return SyncResult(
        mode=mode,
        ok=False,
        exit_code=exit_codes.PARTIAL,
        summary='only some applicable sources synchronized',
        lanes=lanes,
        repair=failed[0].repair,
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
    return cmd_restart(args)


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
    return cmd_refresh(child)
