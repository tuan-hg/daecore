"""`daecore relocate`: the plan a person approves, the copy's progress, and the four-part result.

The result says what happened to the storage, the service, the agent apps' connections and
the old copy, the same in the terminal and in ``--json``. When the launcher waiting outside the
home renames it, this command runs twice: the first run prepares the move and hands it over, and
the run the launcher starts afterwards reports the result on the same screen.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from daecore import exit_codes, term
from daecore._exclusive_lock import lock_fault
from daecore.cli import data
from daecore.daemon.relocation import coordinator
from daecore.daemon.relocation.coordinator import (
    SERVICE_FAILED,
    SERVICE_ON_DEMAND,
    SERVICE_RUNNING,
    HandedToLauncher,
    MoveCommittedError,
    RelocatePlan,
    RelocateResult,
)
from daecore.daemon.relocation.state import (
    RelocationStateError,
    normalize_relocation_path,
    relocation_paths_equal,
)
from daecore.paths import home as daecore_home
from daecore.relay_support.environment import RENAME_HOME_EXIT

_SERVICE_TEXT = {
    SERVICE_ON_DEMAND: ('ok', 'starts when an agent app needs it'),
    SERVICE_FAILED: ('fail', 'did not start at the new folder'),
}


def _render_plan(plan: RelocatePlan, *, stream) -> None:
    """What a person approves, as aligned rows: where from, how it moves, the space a copy needs, the pause,
    and what is left."""
    size = f' ({term.format_bytes(plan.payload_bytes)})' if plan.payload_bytes is not None else ''
    rows = [('From', f'{plan.source}{size}')]
    if plan.method == 'rename':
        rows += [('How', 'the folder is renamed on its drive; nothing is copied'),
                 ('Pause', 'Daecore stops for a moment; agent apps reconnect by themselves')]
    else:
        if plan.capacity is not None and plan.capacity.volumes:
            volume = max(plan.capacity.volumes, key=lambda item: item.required_bytes)
            rows.append(('Space', f'needs {term.format_bytes(volume.required_bytes)} on {volume.path} '
                                  f'({term.format_bytes(volume.free_bytes)} free)'))
        rows += [('Pause', 'Daecore stops while it copies and checks the home; agent apps reconnect by themselves'),
                 ('Afterwards', 'the old copy is removed automatically once nothing uses it')]
    term.review(rows, stream=stream)


def _connections() -> tuple[tuple[Path, ...], str | None]:
    """Agent app files someone edited to start Daecore from inside a Daecore folder, or why they were not checked.

    Entries setup wrote need no change; only the person can fix one they edited.
    """
    from daecore.setup.assurance_provider import inspect_host_integrations

    try:
        inspection = inspect_host_integrations()
    except (OSError, RuntimeError, ValueError) as exc:
        return (), term.reason(exc)
    return tuple(sorted({*inspection.entries_naming_old_home, *inspection.entries_inside_home})), None


def _old_copy() -> dict | None:
    """The folder the move left, as status describes it, or None when it cannot be read."""
    from daecore.daemon.relocation.last_move import old_folder

    try:
        folder = old_folder()
    except (OSError, RuntimeError, ValueError):
        return None
    return None if folder is None else folder.as_dict()


def _render_result(result: RelocateResult, *, connections, connections_error, old, stream) -> None:
    """Storage, service, connections and old copy: the receipt of a recorded move."""
    from daecore.cli.old_folder import describe_old_folder

    renamed = result.plan is not None and result.plan.method == 'rename'
    how = (' by renaming the folder' if renamed else
           f' by copying, because the folder could not be renamed ({result.rename_refused})' if result.rename_refused
           else '')
    term.step('ok', 'Storage', detail=f'moved to {result.target}{how}', persistent=True, stream=stream)
    level, text = _SERVICE_TEXT.get(result.service, ('ok', 'running at the new folder'))
    term.step(level, 'Service', detail=text, fix='daecore restart' if level == 'fail' else None, persistent=True,
              stream=stream)
    if connections_error is not None:
        term.step('warn', 'Connections', detail=f'could not be checked ({connections_error})', fix='daecore doctor',
                  persistent=True, stream=stream)
    elif connections:
        one = len(connections) == 1
        term.step('warn', 'Connections',
                  detail=(f'{term.count(len(connections), "file")} edited by hand still '
                          f'{"points" if one else "point"} inside a Daecore folder; point '
                          f'{"it" if one else "them"} at the command `daecore setup` installs'),
                  persistent=True, stream=stream)
        # Each file beneath the warning, on its own line for copying.
        for path in connections:
            term.paragraph(str(path), indent=4, copy=True, stream=stream)
    else:
        term.step('ok', 'Connections', detail='agent apps need no change', persistent=True, stream=stream)
    if renamed:
        term.step('ok', 'Old copy', detail='none: the folder itself moved', persistent=True, stream=stream)
    elif old is not None:
        term.step('ok' if old['removed'] else 'info', 'Old copy',
                  detail=describe_old_folder(old, term.glyph('·', stream), verbose=True), persistent=True,
                  stream=stream)


def cmd_relocate_home(args) -> int:
    """Move the active Daecore home and record the destination as its location.

    The move and the record are one approved plan: every Daecore program reads
    the record again each time it looks for the home, so open terminals and
    agent apps follow the move without a restart.
    """
    from daecore.approval import close_unapproved

    source = normalize_relocation_path(daecore_home())
    target = normalize_relocation_path(Path(args.path or args.to))  # The parser takes exactly one.
    dry_run = bool(args.dry_run)
    as_json = bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))
    outcome = _launcher_outcome()

    if as_json and not dry_run and not assume_yes and outcome is None:
        # JSON is non-interactive by construction, so it can never carry an
        # approval; refusing is the only honest answer.
        data.emit_json(RelocateResult(
            source, target, moved=False, dry_run=False,
            detail='relocation with --json is non-interactive and requires --yes to approve the resolved plan',
        ).to_dict())
        return exit_codes.USAGE

    if as_json:
        if outcome is not None:
            return _json_after_launcher(outcome, source, target)
        return _run_json(source, target, dry_run=dry_run)

    with term.lifecycle(f'Moving Daecore to {target}', stream=sys.stdout, verdicts={'failed': _UNFINISHED}) as flow:
        if outcome is not None:
            return _after_launcher(outcome, source, target, flow)
        plan = coordinator.plan_relocate_home(source, target)
        if not plan.can_attempt(dry_run=dry_run):
            return _refused(plan, flow)
        if dry_run:
            return _preview(plan, flow)
        _render_plan(plan, stream=sys.stdout)
        decision = _approve(plan, flow, assume_yes=assume_yes)
        if not decision.approved:
            close_unapproved(flow, decision, title=_UNFINISHED, unchanged='nothing was moved')
            return exit_codes.FAILED
        return _apply(plan, flow)


def _approve(plan: RelocatePlan, flow, *, assume_yes: bool, input_fn=None):
    """Ask the one question beneath the plan. ``input_fn`` stands in for the person's answer, for previews."""
    from daecore.approval import approve_binary, ask

    return ask(flow, lambda: approve_binary(prompt=f'Move Daecore to {plan.target}?', assume_yes=assume_yes,
                                            dry_run=False, stream=sys.stdout, input_fn=input_fn),
               step='Approve move', stream=sys.stdout)


def _apply(plan: RelocatePlan, flow, *, rename_refused: str | None = None) -> int:
    """Run an approved plan and report it; a rename the launcher does hands this screen over to it."""
    source, target = plan.source, plan.target
    try:
        with term.task("Moving Daecore's home", stream=sys.stdout) as task:

            def copied(done: int, total: int) -> None:
                if done < total:
                    task.measure(done, total, unit='bytes')
                else:
                    task.set_note('checking the copy')

            try:
                result = coordinator.relocate_home(plan, copied_bytes=copied)
            except HandedToLauncher:
                task.stop('ok')
                flow.hand_over()
                return RENAME_HOME_EXIT
            if rename_refused is not None:
                result = replace(result, rename_refused=rename_refused)
            # A failure is told once, on this row.
            task.stop('ok' if result.storage_moved else 'fail',
                      detail=None if result.storage_moved else f'nothing was moved: {result.detail}',
                      fix='daecore status' if not result.storage_moved and result.recovery_required else None)
    except MoveCommittedError as exc:
        result = RelocateResult(source, target, moved=True, dry_run=False, detail=str(exc), activated=True,
                                service=SERVICE_FAILED, plan=plan, rename_refused=rename_refused)
    except Exception as exc:  # noqa: BLE001 -- CLI boundary
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        return _failed(exc, flow)

    if not result.storage_moved:
        flow.finish('failed', detail='Daecore still runs from its old folder')
        return exit_codes.FAILED
    connections, connections_error = _connections()
    return _finish(result, connections=connections, connections_error=connections_error, old=_old_copy(),
                   flow=flow)


def _launcher_outcome() -> dict | None:
    """What the launcher that renamed, or tried to rename, the home reports to the run it started after."""
    import json

    from daecore.relay_support.environment import RENAME_OUTCOME, handoff_value
    from daecore.relay_support.protocol import is_lower_hex

    raw = handoff_value(RENAME_OUTCOME, consume=True)
    if raw is None:
        return None
    try:
        outcome = json.loads(raw)
    except ValueError:
        outcome = None
    if (not isinstance(outcome, dict) or set(outcome) != {'journal', 'renamed', 'reason'}
            or not is_lower_hex(outcome['journal'], 32) or type(outcome['renamed']) is not bool
            or not (outcome['reason'] is None or isinstance(outcome['reason'], str))):
        raise RelocationStateError('the launcher reported a home rename this command cannot read')
    return outcome


def _moved_without_record(journal: str, target: Path, unread: Exception) -> RelocateResult:
    """The move as the saved location tells it when its record cannot be read; raises ``unread`` if it does not."""
    from daecore import home_pointer
    from daecore.daemon.maintenance_client import daemon_service_was_running

    moved_to = home_pointer.moved_by(journal)
    if moved_to is None or not relocation_paths_equal(moved_to, target):
        raise unread
    plan = RelocatePlan(None, moved_to, True, 'renamed by the launcher', '', method='rename', by_launcher=True)
    return RelocateResult(None, moved_to, moved=True, dry_run=False, activated=True, plan=plan,
                          service=SERVICE_RUNNING if daemon_service_was_running() else SERVICE_FAILED,
                          detail=f'moved to {moved_to}; the record of the move could not be read ({unread})')


def _launcher_result(outcome: dict, source: Path, target: Path) -> RelocateResult | RelocatePlan:
    """The move the launcher renamed, as this run finds it; or, after a refused rename, the copy to run.

    Starting this command let recovery finish a recorded rename, or undo one the launcher refused.
    """
    from daecore import home_pointer
    from daecore.daemon.maintenance_client import daemon_service_was_running
    from daecore.daemon.relocation.copy import RECORD_WAIT_SEC, read_relocation_record

    try:
        record = read_relocation_record(outcome['journal'], wait=RECORD_WAIT_SEC)
    except (OSError, RuntimeError, ValueError) as exc:
        return _moved_without_record(outcome['journal'], target, exc)
    if record is None or record['method'] != 'rename':
        raise RelocationStateError('the move the launcher reported has no record')
    moved_from, moved_to = Path(record['source']), Path(record['target'])
    if not outcome['renamed']:
        if record['phase'] != 'rolled-back':
            raise RelocationStateError('the refused rename is not undone yet; run `daecore status`')
        return coordinator.plan_relocate_home(source, target, method='copy')
    if home_pointer.moved_by(outcome['journal']) is None or not relocation_paths_equal(moved_to, target):
        raise RelocationStateError('the location record does not name the folder the launcher renamed')
    finished = record['phase'] == 'activated'
    running = daemon_service_was_running()
    service = (SERVICE_RUNNING if running else
               SERVICE_FAILED if record['service_was_running'] or not finished else SERVICE_ON_DEMAND)
    plan = RelocatePlan(moved_from, moved_to, True, 'renamed by the launcher', '', method='rename',
                        by_launcher=True, payload_bytes=record['payload_bytes'])
    detail = (f'renamed {moved_from} to {moved_to}' if finished else
              f'renamed {moved_from} to {moved_to}; finishing the move failed, and Daecore finishes it when it '
              'next starts')
    return RelocateResult(moved_from, moved_to, moved=True, dry_run=False, detail=detail, activated=True,
                          service=service, plan=plan)


def _after_launcher(outcome: dict, source: Path, target: Path, flow) -> int:
    """Close the screen the first run opened: the renamed move's result, or the copy a refused rename falls back to."""
    try:
        found = _launcher_result(outcome, source, target)
    except (OSError, RuntimeError, ValueError) as exc:
        return _failed(exc, flow)
    if isinstance(found, RelocateResult):
        connections, connections_error = _connections()
        return _finish(found, connections=connections, connections_error=connections_error, old=None, flow=flow)
    if not found.allowed:
        term.step('fail', 'Move refused', detail=(f'the folder could not be renamed ({outcome["reason"]}), and '
                                                  f'copying it is not possible: {found.reason}'), stream=sys.stderr)
        term.fix_hint(found.action_hint, stream=sys.stderr)
        flow.finish('failed', detail='nothing was moved')
        return exit_codes.FAILED
    return _apply(found, flow, rename_refused=outcome['reason'])


def _preview(plan: RelocatePlan, flow) -> int:
    _render_plan(plan, stream=sys.stdout)
    flow.finish('complete', title='Preview only', detail='nothing was moved')
    return exit_codes.OK


def _refused(plan: RelocatePlan, flow) -> int:
    term.step('fail', 'Move refused', detail=plan.reason, stream=sys.stderr)
    term.fix_hint(plan.action_hint, stream=sys.stderr)
    flow.finish('failed', detail='nothing was moved')
    return exit_codes.FAILED


def _finish(result: RelocateResult, *, connections, connections_error, old, flow) -> int:
    """Close a recorded move with its four-part result; a service that did not start fails the command."""
    _render_result(result, connections=connections, connections_error=connections_error, old=old,
                   stream=sys.stdout)
    if not result.successful:
        # The files moved, so the verdict says so; the Service row names the fix.
        flow.finish('failed', title='Moved, but Daecore is not running', detail=f'its files are now in {result.target}')
        return exit_codes.FAILED
    flow.finish('complete', title='Daecore moved', detail=f'Daecore now runs from {result.target}')
    return exit_codes.OK


_UNFINISHED = 'Move did not finish'


def _run_json(source: Path, target: Path, *, dry_run: bool, plan: RelocatePlan | None = None,
              rename_refused: str | None = None) -> int:
    plan = plan or coordinator.plan_relocate_home(source, target)
    if not plan.can_attempt(dry_run=dry_run) or dry_run:
        data.emit_json(RelocateResult(source, target, moved=False, dry_run=dry_run, detail=plan.reason,
                                      plan=plan, rename_refused=rename_refused).to_dict())
        return exit_codes.OK if dry_run and plan.allowed else exit_codes.FAILED
    try:
        result = coordinator.relocate_home(plan)
        if rename_refused is not None:
            result = replace(result, rename_refused=rename_refused)
    except HandedToLauncher:
        return RENAME_HOME_EXIT  # The run the launcher starts after renaming writes the one JSON document.
    except MoveCommittedError as exc:
        result = RelocateResult(source, target, moved=True, dry_run=False, detail=str(exc), activated=True,
                                service=SERVICE_FAILED, plan=plan, rename_refused=rename_refused)
    except Exception as exc:  # noqa: BLE001 -- machine boundary
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        result = RelocateResult(source, target, moved=False, dry_run=False, detail=str(exc),
                                recovery_required=coordinator.maintenance_recovery_pending(), plan=plan,
                                rename_refused=rename_refused)
    return _emit(result)


def _emit(result: RelocateResult) -> int:
    """One JSON document: a recorded move adds the connections and the old copy."""
    if result.storage_moved:
        renamed = result.plan is not None and result.plan.method == 'rename'
        connections, connections_error = _connections()
        data.emit_json(result.to_dict(connections=connections, connections_error=connections_error,
                                      old_copy=None if renamed else _old_copy()))
    else:
        data.emit_json(result.to_dict())
    return exit_codes.OK if result.successful else exit_codes.FAILED


def _json_after_launcher(outcome: dict, source: Path, target: Path) -> int:
    try:
        found = _launcher_result(outcome, source, target)
    except (OSError, RuntimeError, ValueError) as exc:
        return _emit(RelocateResult(source, target, moved=False, dry_run=False, detail=str(exc),
                                    recovery_required=coordinator.maintenance_recovery_pending()))
    if isinstance(found, RelocateResult):
        return _emit(found)
    if not found.allowed:
        return _emit(RelocateResult(source, target, moved=False, dry_run=False, plan=found,
                                    rename_refused=outcome['reason'],
                                    detail=(f'the folder could not be renamed ({outcome["reason"]}), and copying '
                                            f'it is not possible: {found.reason}')))
    return _run_json(source, target, dry_run=False, plan=found, rename_refused=outcome['reason'])


def _failed(exc: BaseException, flow) -> int:
    """A move that stopped before its location was recorded: Daecore stays at the old folder."""
    term.step('fail', 'Move failed', detail=str(exc), stream=sys.stderr)
    term.fix_hint('daecore status', stream=sys.stderr)
    if coordinator.maintenance_recovery_pending():
        # The next admitted operation first tries the journal-bound recovery adapter.
        term.step('info', 'The next Daecore command tries to recover from this move; if it cannot, keep the '
                          'files named above', stream=sys.stderr)
    flow.finish('failed', detail='Daecore still runs from its old folder')
    return exit_codes.FAILED
