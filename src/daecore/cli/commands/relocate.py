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
from typing import NamedTuple

from daecore import exit_codes, term
from daecore._exclusive_lock import lock_fault
from daecore.cli import data
from daecore.daemon.relocation import coordinator, planning
from daecore.daemon.relocation.coordinator import MoveCommittedError
from daecore.daemon.relocation.mover import HandedToLauncher
from daecore.daemon.relocation.outcome import (
    SERVICE_FAILED,
    SERVICE_ON_DEMAND,
    SERVICE_RUNNING,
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


class Connections(NamedTuple):
    """Agent app files someone edited to start Daecore from inside a Daecore folder, or why they were not checked.

    Entries setup wrote need no change; only the person can fix one they edited.
    """

    files: tuple[Path, ...]
    error: str | None = None


def _connections() -> Connections:
    from daecore.setup.assurance_provider import inspect_host_integrations

    try:
        inspection = inspect_host_integrations()
    except (OSError, RuntimeError, ValueError) as exc:
        return Connections((), term.reason(exc))
    return Connections(tuple(sorted({*inspection.entries_naming_old_home, *inspection.entries_inside_home})))


def _old_copy() -> dict | None:
    """The folder the move left, as status describes it, or None when it cannot be read."""
    from daecore.daemon.relocation.last_move import old_folder

    try:
        folder = old_folder()
    except (OSError, RuntimeError, ValueError):
        return None
    return None if folder is None else folder.as_dict()


def _left_to_report(flow, *, copied: bool) -> dict:
    """The agent entries and the old folder that a recorded move's result names."""
    with term.loading('Checking agent connections', flow=flow):
        return {'connections': _connections(), 'old': _old_copy() if copied else None}


def _render_connections(connections: Connections, *, stream) -> None:
    if connections.error is not None:
        term.step('warn', 'Connections', detail=f'could not be checked ({connections.error})', fix='daecore doctor',
                  persistent=True, stream=stream)
    elif connections.files:
        one = len(connections.files) == 1
        term.step('warn', 'Connections',
                  detail=(f'{term.count(len(connections.files), "file")} edited by hand still '
                          f'{"points" if one else "point"} inside a Daecore folder; point '
                          f'{"it" if one else "them"} at the command `daecore setup` installs'),
                  persistent=True, stream=stream)
        # Each file beneath the warning, on its own line for copying.
        for path in connections.files:
            term.paragraph(str(path), indent=4, copy=True, stream=stream)
    else:
        term.step('ok', 'Connections', detail='agent apps need no change', persistent=True, stream=stream)


def _render_result(result: RelocateResult, *, connections: Connections, old, stream) -> None:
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
    _render_connections(connections, stream=stream)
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
    source = normalize_relocation_path(daecore_home())
    target = normalize_relocation_path(Path(args.path or args.to))  # The parser takes exactly one.
    dry_run = bool(args.dry_run)
    as_json = bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))
    outcome = _launcher_outcome()

    if as_json:
        return _json(source, target, outcome, dry_run=dry_run, approved=assume_yes)
    with term.lifecycle(f'Moving Daecore to {target}', stream=sys.stdout, verdicts={'failed': _UNFINISHED}) as flow:
        if outcome is not None:
            return _after_launcher(outcome, source, target, flow)
        # The plan reads every file's size.
        with term.loading(_CHECKING, flow=flow):
            plan = planning.plan_relocate_home(source, target)
        return _on_screen(plan, flow, dry_run=dry_run, assume_yes=assume_yes)


def _on_screen(plan: RelocatePlan, flow, *, dry_run: bool, assume_yes: bool) -> int:
    """Show the plan, ask, and run it."""
    from daecore.approval import close_unapproved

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


def _recorded_unfinished(plan: RelocatePlan, exc: MoveCommittedError) -> RelocateResult:
    """A move that stands because its location is recorded, although finishing it here failed."""
    return RelocateResult(plan.source, plan.target, moved=True, dry_run=False, detail=str(exc), activated=True,
                          service=SERVICE_FAILED, plan=plan)


def _after_refusal(result: RelocateResult, rename_refused: str | None) -> RelocateResult:
    """The result of the copy that followed a rename the launcher could not do."""
    return result if rename_refused is None else replace(result, rename_refused=rename_refused)


def _move_with_progress(plan: RelocatePlan) -> RelocateResult:
    """Run the move beneath one line that shows the bytes copied, and tell a failure once, on that line."""
    with term.task("Moving Daecore's folder", stream=sys.stdout) as task:

        def copied(done: int, total: int) -> None:
            if done < total:
                task.measure(done, total, unit='bytes')
            else:
                task.set_note('checking the copy')

        try:
            result = coordinator.relocate_home(plan, copied_bytes=copied)
        except HandedToLauncher:
            task.stop('ok')
            raise
        if result.storage_moved:
            task.stop('ok')
        else:
            task.stop('fail', detail=f'nothing was moved: {result.detail}',
                      fix='daecore status' if result.recovery_required else None)
        return result


def _apply(plan: RelocatePlan, flow, *, rename_refused: str | None = None) -> int:
    """Run an approved plan and report it; a rename the launcher does hands this screen over to it."""
    try:
        result = _move_with_progress(plan)
    except HandedToLauncher:
        flow.hand_over()
        return RENAME_HOME_EXIT
    except MoveCommittedError as exc:
        result = _recorded_unfinished(plan, exc)
    except Exception as exc:  # noqa: BLE001 -- CLI boundary
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        return _failed(exc, flow)
    if not result.storage_moved:
        flow.finish('failed', detail='Daecore still runs from its old folder')
        return exit_codes.FAILED
    return _finish(_after_refusal(result, rename_refused), **_left_to_report(flow, copied=True), flow=flow)


def _is_launcher_report(value) -> bool:
    from daecore.relay_support.protocol import is_lower_hex

    if not isinstance(value, dict) or set(value) != {'journal', 'renamed', 'reason'}:
        return False
    return (is_lower_hex(value['journal'], 32) and type(value['renamed']) is bool
            and isinstance(value['reason'], str | None))


def _launcher_outcome() -> dict | None:
    """What the launcher that renamed, or tried to rename, the home reports to the run it started after."""
    import json

    from daecore.relay_support.environment import RENAME_OUTCOME, handoff_value

    raw = handoff_value(RENAME_OUTCOME, consume=True)
    if raw is None:
        return None
    try:
        outcome = json.loads(raw)
    except ValueError:
        outcome = None
    if not _is_launcher_report(outcome):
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
    from daecore.daemon.relocation.copy import RECORD_WAIT_SEC, read_relocation_record

    try:
        record = read_relocation_record(outcome['journal'], wait=RECORD_WAIT_SEC)
    except (OSError, RuntimeError, ValueError) as exc:
        return _moved_without_record(outcome['journal'], target, exc)
    if record is None or record['method'] != 'rename':
        raise RelocationStateError('the move the launcher reported has no record')
    if not outcome['renamed']:
        if record['phase'] != 'rolled-back':
            raise RelocationStateError('the refused rename is not undone yet; run `daecore status`')
        return planning.plan_relocate_home(source, target, method='copy')
    if home_pointer.moved_by(outcome['journal']) is None or not relocation_paths_equal(record['target'], target):
        raise RelocationStateError('the location record does not name the folder the launcher renamed')
    return _renamed_result(record)


def _renamed_result(record: dict) -> RelocateResult:
    """The renamed move its record describes, and whether Daecore runs from the new folder now."""
    from daecore.daemon.maintenance_client import daemon_service_was_running

    moved_from, moved_to = Path(record['source']), Path(record['target'])
    finished = record['phase'] == 'activated'
    detail = f'renamed {moved_from} to {moved_to}'
    if not finished:
        detail += '; finishing the move failed, and Daecore finishes it when it next starts'
    if daemon_service_was_running():
        service = SERVICE_RUNNING
    else:
        service = SERVICE_ON_DEMAND if finished and not record['service_was_running'] else SERVICE_FAILED
    plan = RelocatePlan(moved_from, moved_to, True, 'renamed by the launcher', '', method='rename',
                        by_launcher=True, payload_bytes=record['payload_bytes'])
    return RelocateResult(moved_from, moved_to, moved=True, dry_run=False, detail=detail, activated=True,
                          service=service, plan=plan)


def _after_launcher(outcome: dict, source: Path, target: Path, flow) -> int:
    """Close the screen the first run opened: the renamed move's result, or the copy a refused rename falls back to."""
    try:
        with term.loading(_CHECKING, flow=flow):
            found = _launcher_result(outcome, source, target)
    except (OSError, RuntimeError, ValueError) as exc:
        return _failed(exc, flow)
    if isinstance(found, RelocateResult):
        return _finish(found, **_left_to_report(flow, copied=False), flow=flow)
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


def _finish(result: RelocateResult, *, connections: Connections, old, flow) -> int:
    """Close a recorded move with its four-part result; a service that did not start fails the command."""
    _render_result(result, connections=connections, old=old, stream=sys.stdout)
    if not result.successful:
        # The files moved, so the verdict says so; the Service row names the fix.
        flow.finish('failed', title='Moved, but Daecore is not running', detail=f'its files are now in {result.target}')
        return exit_codes.FAILED
    flow.finish('complete', title='Daecore moved', detail=f'Daecore now runs from {result.target}')
    return exit_codes.OK


_UNFINISHED = 'Move did not finish'
_CHECKING = 'Checking the move'


def _json(source: Path, target: Path, outcome: dict | None, *, dry_run: bool, approved: bool) -> int:
    if outcome is not None:
        return _json_after_launcher(outcome, source, target)
    if not dry_run and not approved:
        # JSON is non-interactive by construction, so it can never carry an
        # approval; refusing is the only honest answer.
        data.emit_json(RelocateResult(
            source, target, moved=False, dry_run=False,
            detail='relocation with --json is non-interactive and requires --yes to approve the resolved plan',
        ).to_dict())
        return exit_codes.USAGE
    return _run_json(planning.plan_relocate_home(source, target), dry_run=dry_run)


def _run_json(plan: RelocatePlan, *, dry_run: bool, rename_refused: str | None = None) -> int:
    if not plan.can_attempt(dry_run=dry_run) or dry_run:
        data.emit_json(RelocateResult(plan.source, plan.target, moved=False, dry_run=dry_run, detail=plan.reason,
                                      plan=plan, rename_refused=rename_refused).to_dict())
        return exit_codes.OK if dry_run and plan.allowed else exit_codes.FAILED
    try:
        result = coordinator.relocate_home(plan)
    except HandedToLauncher:
        return RENAME_HOME_EXIT  # The run the launcher starts after renaming writes the one JSON document.
    except MoveCommittedError as exc:
        result = _recorded_unfinished(plan, exc)
    except Exception as exc:  # noqa: BLE001 -- machine boundary
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        result = RelocateResult(plan.source, plan.target, moved=False, dry_run=False, detail=str(exc),
                                recovery_required=coordinator.maintenance_recovery_pending(), plan=plan)
    return _emit(_after_refusal(result, rename_refused))


def _emit(result: RelocateResult) -> int:
    """One JSON document: a recorded move adds the connections and the old copy."""
    if result.storage_moved:
        renamed = result.plan is not None and result.plan.method == 'rename'
        connections = _connections()
        data.emit_json(result.to_dict(connections=connections.files, connections_error=connections.error,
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
    return _run_json(found, dry_run=False, rename_refused=outcome['reason'])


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
