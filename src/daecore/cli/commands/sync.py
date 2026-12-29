"""`daecore sync`: catch up every source, or turn automatic syncing on and off."""
from __future__ import annotations

import argparse
import sys
from contextlib import redirect_stdout

from daecore import exit_codes, term
from daecore.cli.commands.sync_connection import change_connection
from daecore.cli.commands.sync_report import (
    attach_runtime_state,
    checked,
    emit_json,
    lanes_result,
    show_result,
)
from daecore.sync.result import LaneResult, SyncResult


def cmd_sync(args) -> int:
    """Catch up sources or control automatic syncing."""
    json_mode = bool(getattr(args, 'json', False))
    action = getattr(args, 'sync_action', None)
    mode = getattr(args, 'sync_mode', 'manual')
    if action not in {None, 'connect', 'disconnect'}:
        result = SyncResult(str(action), exit_codes.USAGE, 'use `daecore sources` to inspect source state')
        if json_mode:
            return emit_json(result)
        term.step('fail', result.summary, stream=sys.stderr)
        return result.exit_code
    if json_mode:
        return emit_json(_machine_result(args, action, mode))
    with term.lifecycle(_title(args, action, mode), stream=sys.stdout) as flow:
        return show_result(_run(args, action, mode, flow), flow)


def _machine_result(args, action: str | None, mode: str) -> SyncResult:
    try:
        result = _run(args, action, mode, None)
        attach_runtime_state(result)
        return result
    except Exception as exc:  # noqa: BLE001 - contracted JSON still emits one object
        return SyncResult(action or mode, exit_codes.FAILED, 'synchronization failed', error=str(exc))


def _run(args, action: str | None, mode: str, flow) -> SyncResult:
    if action == 'connect' or action is None and mode != 'off':
        _pin_accepted_gpu_reserve()
    if action is not None:
        return change_connection(action, args, flow)
    if mode == 'off':
        return _off_result(args)
    lanes = _catch_up(args, flow)
    return _auto_result(args, lanes) if mode == 'auto' else lanes_result('manual', lanes)


def _pin_accepted_gpu_reserve() -> None:
    """Native import can use the GPU even when no corpus refresh runs.

    A failure refuses the action: settings repaired while it runs must not let
    a later import start model work without the operator's reserve.
    """
    from daecore.config import load_authority, resolve_setting
    from daecore.inference.memory_budget import pin_gpu_reserve_mb

    pin_gpu_reserve_mb(resolve_setting(load_authority('ordinary').raw, 'resources.gpu_reserve_mb'))


def _title(args, action: str | None, mode: str) -> str:
    if action is not None:
        source = getattr(args, 'source_ref', None) or 'a source'
        verb, noun = ('Connecting', 'connection') if action == 'connect' else ('Disconnecting', 'disconnection')
        return f'Previewing {noun} of {source}' if getattr(args, 'dry_run', False) else f'{verb} {source}'
    return {'off': 'Turning off automatic sync',
            'auto': 'Syncing sources and turning on automatic sync'}.get(mode, 'Syncing sources')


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
        return catch_up_all(refresh=lambda entry: _refresh_workspace(args, entry), on_wait=waiting)


def _refresh_workspace(args: argparse.Namespace, entry) -> int:
    from daecore.cli.commands.retrieval.refresh import cmd_refresh

    child = argparse.Namespace(**vars(args))
    child.rebuild_global = child.cold = False
    child._skip_daemon_restart = True
    child._workspace_id = entry.workspace_id
    return _within_sync(cmd_refresh, args, child)


def _within_sync(command, args, child) -> int:
    """Run another command as a part of this one: inside its flow, or on stderr so that --json keeps stdout."""
    if bool(getattr(args, 'json', False)):
        with redirect_stdout(sys.stderr):
            return command(child)
    return command(child, flow=term.child_flow(stream=sys.stdout))


def _auto_result(args, lanes: list[LaneResult]) -> SyncResult:
    from daecore.daemon.sync_policy import SyncPolicyError, replace_sync_policy

    if any(not lane.ok for lane in lanes):
        result = lanes_result('auto', lanes)
        result.summary += '; the saved automatic-sync policy was not changed'
        result.note += '; automatic sync was not turned on'
        return result
    try:
        transition = replace_sync_policy(automatic=True)
    except SyncPolicyError as exc:
        return SyncResult('auto', exit_codes.FAILED, 'could not enable automatic sync', error=str(exc), lanes=lanes,
                          repair='daecore sync --auto', title='Automatic sync was not turned on',
                          problem='The sync setting could not be saved')
    if _daemon_running() and _restart(args) != exit_codes.OK:
        return _restored_policy(transition, lanes)
    return SyncResult('auto', exit_codes.OK, 'sources are current and automatic synchronization is on',
                      policy_automatic=True, policy_source='operator', lanes=lanes, title='Automatic sync is on',
                      note=checked(lanes))


def _restored_policy(transition, lanes: list[LaneResult]) -> SyncResult:
    """Automatic sync did not start, so the policy goes back to what it was."""
    from daecore.daemon.sync_policy import SyncPolicyError, restore_sync_policy_preimage

    result = SyncResult('auto', exit_codes.FAILED, 'automatic sync did not become active',
                        policy_source=transition.policy.source, lanes=lanes, repair='daecore restart',
                        title='Automatic sync was not turned on')
    try:
        restore_sync_policy_preimage(transition.preimage, expected_current=transition.policy)
    except SyncPolicyError as exc:
        restored = f'the prior policy could not be restored: {exc}'
    else:
        restored = 'the prior policy was restored'
        if not transition.previous_readable:
            restored, result.policy_source = 'the previous unreadable policy file was restored exactly', 'unreadable'
        if transition.previous is not None:
            result.policy_automatic = transition.previous.automatic
            result.policy_source = getattr(transition.previous, 'source', 'persisted')
    result.error = f'Daecore restart failed; {restored}'
    return result


def _off_result(args) -> SyncResult:
    from daecore.daemon.sync_policy import SyncPolicyError, replace_sync_policy
    from daecore.sync.snapshot import load_source_snapshot

    try:
        policy = replace_sync_policy(automatic=False).policy
    except SyncPolicyError as exc:
        return SyncResult('off', exit_codes.FAILED, 'could not disable automatic sync', error=str(exc),
                          repair='daecore sync --off', title='Automatic sync was not turned off',
                          problem='The sync setting could not be saved')
    snapshot = load_source_snapshot()
    now = {
        'policy_automatic': False,
        'policy_source': policy.source,
        'sources': [record.as_dict() for record in snapshot.sources],
        'pending_unknown': snapshot.pending_unknown,
    }
    if _daemon_running() and _restart(args) != exit_codes.OK:
        return SyncResult('off', exit_codes.FAILED, 'automatic sync is off, but Daecore restart failed',
                          error='Daecore rechecks the policy before new work', repair='daecore restart', **now)
    return SyncResult('off', exit_codes.OK, 'automatic source synchronization is off', title='Automatic sync is off',
                      **now)


def _daemon_running() -> bool:
    try:
        from daecore.daemon.status import build_snapshot

        return bool(build_snapshot().get('alive'))
    except Exception:  # noqa: BLE001 - a status probe never blocks policy writes
        return False


def _restart(args) -> int:
    from daecore.cli.commands.restart import cmd_restart

    return _within_sync(cmd_restart, args, args)


__all__ = ['cmd_sync']
