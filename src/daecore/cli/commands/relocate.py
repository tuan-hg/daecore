"""`daecore relocate`: the plan a person approves, the copy's progress, and the four-part result.

The result says what happened to the storage, the service, the assistant apps' connections and
the old copy, the same in the terminal and in ``--json``.
"""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import exit_codes, term
from daecore._exclusive_lock import lock_fault
from daecore.cli import data
from daecore.daemon.relocation import coordinator
from daecore.daemon.relocation.coordinator import (
    SERVICE_FAILED,
    SERVICE_ON_DEMAND,
    MoveCommittedError,
    RelocatePlan,
    RelocateResult,
)
from daecore.daemon.relocation.state import normalize_relocation_path
from daecore.paths import home as daecore_home

_SERVICE_TEXT = {
    SERVICE_ON_DEMAND: ('ok', 'starts when an assistant app needs it'),
    SERVICE_FAILED: ('fail', "did not start at the new folder; run `daecore restart`"),
}


def _render_plan(plan: RelocatePlan, *, stream) -> None:
    """What a person approves: where from, how it moves, the space a copy needs, the pause, and what is left."""
    size = f' ({term.format_bytes(plan.payload_bytes)})' if plan.payload_bytes is not None else ''
    term.step('info', 'From', detail=f'{plan.source}{size}', persistent=True, stream=stream)
    if plan.method == 'rename':
        term.step('info', 'How', detail='the folder is renamed on its drive; nothing is copied', persistent=True,
                  stream=stream)
        term.step('info', 'Pause', detail='Daecore stops for a moment; assistant apps reconnect by themselves',
                  persistent=True, stream=stream)
        return
    if plan.capacity is not None and plan.capacity.volumes:
        volume = max(plan.capacity.volumes, key=lambda item: item.required_bytes)
        term.step('info', 'Space', detail=(f'needs {term.format_bytes(volume.required_bytes)} on {volume.path} '
                                           f'({term.format_bytes(volume.free_bytes)} free)'),
                  persistent=True, stream=stream)
    term.step('info', 'Pause', detail='Daecore stops while it copies and checks the home; assistant apps '
                                      'reconnect by themselves', persistent=True, stream=stream)
    term.step('info', 'Afterwards', detail='the old copy is removed automatically once nothing uses it',
              persistent=True, stream=stream)


def _connections() -> tuple[tuple[Path, ...], str | None]:
    """Assistant-app files someone edited to start Daecore from inside a Daecore folder, or why they were not checked.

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
    term.step(level, 'Service', detail=text, persistent=True, stream=stream)
    if connections_error is not None:
        term.step('warn', 'Connections', detail=f'could not be checked ({connections_error}); run `daecore doctor`',
                  persistent=True, stream=stream)
    elif connections:
        one = len(connections) == 1
        term.step('warn', 'Connections',
                  detail=(f'{term.count(len(connections), "file")} edited by hand still '
                          f'{"points" if one else "point"} inside a Daecore folder; point '
                          f'{"it" if one else "them"} at the relay script `daecore setup` installs'),
                  persistent=True, stream=stream)
        for path in connections:
            term.step('info', 'Edited by hand', path=str(path), stream=stream)
    else:
        term.step('ok', 'Connections', detail='assistant apps need no change', persistent=True, stream=stream)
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
    assistant apps follow the move without a restart.
    """
    from daecore.approval import ApprovalStatus, approve_binary

    source = normalize_relocation_path(daecore_home())
    target = normalize_relocation_path(Path(args.path or args.to))  # The parser takes exactly one.
    dry_run = bool(args.dry_run)
    as_json = bool(getattr(args, 'json', False))
    assume_yes = bool(getattr(args, 'yes', False))

    if as_json and not dry_run and not assume_yes:
        # JSON is non-interactive by construction, so it can never carry an
        # approval; refusing is the only honest answer.
        data.emit_json(RelocateResult(
            source, target, moved=False, dry_run=False,
            detail='relocation with --json is non-interactive and requires --yes to approve the resolved plan',
        ).to_dict())
        return exit_codes.USAGE

    if as_json:
        return _run_json(source, target, dry_run=dry_run)

    with term.lifecycle(f'Moving Daecore to {target}', stream=sys.stdout) as flow:
        plan = coordinator.plan_relocate_home(source, target)
        if not plan.can_attempt(dry_run=dry_run):
            return _refused(plan, flow)
        if dry_run:
            return _preview(plan, flow)
        _render_plan(plan, stream=sys.stdout)

        decision = approve_binary(prompt=f'Move Daecore to {plan.target}?', assume_yes=assume_yes, dry_run=False)
        if decision.status not in {ApprovalStatus.APPROVED, ApprovalStatus.NOT_REQUIRED}:
            term.step('fail', 'Move not approved', detail=decision.detail, stream=sys.stderr)
            flow.finish('failed', detail='nothing was moved')
            return exit_codes.FAILED

        try:
            with term.task("Moving Daecore's home", stream=sys.stdout) as task:

                def copied(done: int, total: int) -> None:
                    task.set_note('checking the copy' if done >= total else
                                  f'copying {term.format_bytes(done)} of {term.format_bytes(total)}')

                result = coordinator.relocate_home(plan, copied_bytes=copied)
                task.stop('ok' if result.storage_moved else 'fail',
                          detail=None if result.storage_moved else result.detail)
        except MoveCommittedError as exc:
            result = RelocateResult(source, target, moved=True, dry_run=False, detail=str(exc), activated=True,
                                    service=SERVICE_FAILED, plan=plan)
        except Exception as exc:  # noqa: BLE001 -- CLI boundary
            if lock_fault(exc) is not None:
                raise  # A lock fault is the operator's to repair; the command boundary reports it.
            return _failed(exc, flow)

        if not result.storage_moved:
            term.step('fail', 'Storage', detail=f'not moved: {result.detail}', persistent=True, stream=sys.stderr)
            if result.recovery_required:
                term.fix_hint('daecore status', stream=sys.stderr)
            flow.finish('failed', detail='Daecore still runs from its old folder')
            return exit_codes.FAILED
        connections, connections_error = _connections()
        return _finish(result, connections=connections, connections_error=connections_error, old=_old_copy(),
                       flow=flow)


def _preview(plan: RelocatePlan, flow) -> int:
    _render_plan(plan, stream=sys.stdout)
    flow.finish('complete', detail='dry run: nothing was moved')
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
        flow.finish('failed', detail='Storage moved; the service needs attention: daecore restart')
        return exit_codes.FAILED
    flow.finish('complete', detail=f'Daecore now runs from {result.target}')
    return exit_codes.OK


def _run_json(source: Path, target: Path, *, dry_run: bool) -> int:
    plan = coordinator.plan_relocate_home(source, target)
    if not plan.can_attempt(dry_run=dry_run) or dry_run:
        data.emit_json(RelocateResult(source, target, moved=False, dry_run=dry_run, detail=plan.reason,
                                      plan=plan).to_dict())
        return exit_codes.OK if dry_run and plan.allowed else exit_codes.FAILED
    try:
        result = coordinator.relocate_home(plan)
    except MoveCommittedError as exc:
        result = RelocateResult(source, target, moved=True, dry_run=False, detail=str(exc), activated=True,
                                service=SERVICE_FAILED, plan=plan)
    except Exception as exc:  # noqa: BLE001 -- machine boundary
        if lock_fault(exc) is not None:
            raise  # A lock fault is the operator's to repair; the command boundary reports it.
        result = RelocateResult(source, target, moved=False, dry_run=False, detail=str(exc),
                                recovery_required=coordinator.maintenance_recovery_pending(), plan=plan)
    if result.storage_moved:
        connections, connections_error = _connections()
        data.emit_json(result.to_dict(connections=connections, connections_error=connections_error,
                                      old_copy=_old_copy()))
    else:
        data.emit_json(result.to_dict())
    return exit_codes.OK if result.successful else exit_codes.FAILED


def _failed(exc: BaseException, flow) -> int:
    """A move that stopped before its location was recorded: Daecore stays at the old folder."""
    term.step('fail', 'Move failed', detail=str(exc), stream=sys.stderr)
    term.fix_hint('daecore status', stream=sys.stderr)
    if coordinator.maintenance_recovery_pending():
        # The next admitted operation first tries the journal-bound recovery adapter.
        term.step('info', 'Daecore tries the sealed recovery plan on the next command; if it refuses, keep the '
                          'reported files', stream=sys.stderr)
    flow.finish('failed', detail='Daecore still runs from its old folder')
    return exit_codes.FAILED
