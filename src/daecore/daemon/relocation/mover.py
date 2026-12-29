"""Put a home at its new place under the maintenance fence, by copying it once or by renaming its folder.

A copy is hashed as it is read, read back once, and published with a sealed receipt; the source stays
the home. A rename keeps every file and records the new location at once.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.daemon.relocation import planning
from daecore.daemon.relocation import state as relocation_state
from daecore.daemon.relocation.copy import (
    apply_copy_changes,
    bind_target_directory,
    record_copied_payload,
    record_relocation_phase,
    record_rename_rewrites,
    reserve_source_backup,
)
from daecore.daemon.relocation.outcome import RelocatePlan, RelocateResult
from daecore.daemon.relocation.state import (
    RelocationStateError,
    publish_final_receipt,
    publish_relocation_marker,
    read_final_receipt,
    relocation_staging_path,
)
from daecore.file_replace import LONG_WAIT_S, remove_file, sync_parent, while_busy
from daecore.private_files import control_directory, create_private_directory
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME
from daecore.storage.database import invalidate_path
from daecore.tree_copy import CopiedPathChange


class RenameRefused(RelocationStateError):
    """The home could not be renamed, typically because a file in it is open; nothing changed."""


class HandedToLauncher(RelocationStateError):
    """The move is prepared and its note left; the launcher waiting outside the home renames it."""

    def __init__(self, journal_id: str):
        super().__init__(f'the launcher renames the home for move {journal_id}')
        self.journal_id = journal_id


def _refused_now(plan: RelocatePlan, *, fenced: bool = True) -> RelocateResult | None:
    """Why an approved plan can no longer go ahead, checked again before anything changes; ``None`` when it can."""
    current = planning.plan_relocate_home(plan.source, plan.target, method=plan.method)
    if current != plan:
        plan = replace(plan, allowed=False,
                       reason=current.reason if not current.allowed else 'the approved relocation plan changed',
                       action_hint='Review the current relocation plan and approve it again.')
        return RelocateResult(plan.source, plan.target, False, False, plan.reason, plan=plan)
    if plan.residual is not None and not fenced:
        return RelocateResult(plan.source, plan.target, False, False,
                              'sealed relocation residual cleanup requires offline maintenance', plan=plan)
    blocked = planning.work_refusal(plan.source)
    if blocked is None:
        return None
    return RelocateResult(plan.source, plan.target, False, False, blocked[0],
                          plan=RelocatePlan(plan.source, plan.target, False, *blocked))


def _open_staging(plan: RelocatePlan, journal_id: str) -> Path:
    """Clear what planning allowed at the target, and make the marked folder the copy is written into."""
    source, target = plan.source, plan.target
    target.parent.mkdir(parents=True, exist_ok=True)
    if plan.residual is not None:
        relocation_state.remove_relocation_residual(plan.residual, source=source, target=target)
    if file_probe.path_exists(target):
        # Planning permits only an empty existing target. Removing that shell lets the
        # verified copy be renamed into place in one step.
        target.rmdir()
    staging = relocation_staging_path(target)
    create_private_directory(staging)
    bind_target_directory(source, staging, journal_id=journal_id)
    publish_relocation_marker(staging, source=source, target=target, journal_id=journal_id,
                              state='copying', payload_sha256=None)
    return staging


def _rebinding(source: Path, target: Path, copied, runtimes) -> tuple[list[CopiedPathChange], list[dict]]:
    """What the copy changes because it names a path in the old home, and the leases to add outside the home."""
    from daecore.daemon.runtime import runtime_relocation_changes
    from daecore.inference.model.cache import plan_runtime_lease_copies
    from daecore.storage.index.diagnostics import copied_diagnostic_changes

    leases = plan_runtime_lease_copies(copied, target, runtimes)
    changes, external = list(runtime_relocation_changes(source, target)), []
    for lease in leases:
        path = Path(lease['path'])
        if path.is_relative_to(source):
            changes.append(CopiedPathChange(path.relative_to(source).as_posix(), contents=lease['body'].encode('utf-8')))
        else:
            external.append(lease)
    changes.extend(copied_diagnostic_changes(source / 'index.db', copied))
    return changes, external


def _verified_digest(staging: Path, expected: dict) -> str:
    """Read the copy once: what the disk now holds must be what was read and written. Returns its digest."""
    from daecore.operations.tree_snapshot import tree_entries_sha256, tree_snapshot_entries

    staged = tree_snapshot_entries(
        staging, label='relocation payload', error=RelocationStateError,
        excluded_relative_paths=relocation_state.RELOCATION_CONTROL_PATHS, allow_empty=True)
    if {entry.relative_path: entry for entry in staged} != expected:
        raise RelocationStateError('the copy read back differently from what was copied; nothing was activated')
    return tree_entries_sha256(staged, label='relocation payload', error=RelocationStateError)


def _publish_copy(plan: RelocatePlan, staging: Path, *, journal_id: str, digest: str) -> None:
    """Rename the verified copy into place; it becomes usable only once its own receipt is sealed."""
    source, target = plan.source, plan.target
    publish_relocation_marker(staging, source=source, target=target, journal_id=journal_id,
                              state='verified', payload_sha256=digest)
    while_busy(partial(os.replace, staging, target), seconds=LONG_WAIT_S)
    receipt = publish_final_receipt(target, source=source, target=target, journal_id=journal_id, payload_sha256=digest)
    remove_file(target / SET_ASIDE_MARKER_NAME)
    invalidate_path(target)
    if not file_probe.path_is_file(target / 'relocation.json') or receipt != read_final_receipt(target):
        raise RelocationStateError('relocation receipt was not durably activated')


def move_home_payload(
    plan: RelocatePlan,
    *,
    before_move: Callable[[], None] | None = None,
    journal_id: str | None = None,
    copied_bytes: Callable[[int, int], None] | None = None,
    service_was_running: bool = False,
) -> RelocateResult:
    """Copy the home to the target as the approved ``plan`` says; the source stays the home.

    ``before_move`` runs once the move's record is durable and before the source or target
    changes. ``journal_id`` binds that record to the fenced operation that made it.
    ``copied_bytes`` is told the bytes copied so far and the total. Recording the new location
    belongs to the coordinator, after the moved home verifies.
    """
    from daecore.daemon.runtime import relocation_runtimes, runtime_copy_exclusions
    from daecore.inference.model.cache import apply_runtime_lease_copies

    if not plan.allowed:
        return RelocateResult(plan.source, plan.target, False, False, plan.reason, plan=plan)
    refused = _refused_now(plan, fenced=before_move is not None)
    if refused is not None:
        return refused
    source, target = plan.source, plan.target
    journal_id = journal_id or uuid.uuid4().hex
    runtimes = relocation_runtimes(source)
    with control_directory(source.parent, trusted=True), control_directory(target.parent, create=True, trusted=True):
        reserve_source_backup(source, target, journal_id=journal_id, service_was_running=service_was_running)
        if before_move is not None:
            before_move()
        staging = _open_staging(plan, journal_id)
        # One pass over the source: each file is hashed as it is copied, and nothing reads the
        # source again. The read-back below, and the list of what removal may later delete from
        # the old folder, both come from these entries.
        copied, entries = relocation_state.copy_relocation_payload(
            source, staging, excluded=runtime_copy_exclusions(source), copied_bytes=copied_bytes)
        changes, external = _rebinding(source, target, copied, runtimes)
        record_copied_payload(source, journal_id=journal_id, entries=entries, changes=changes, external_leases=external)
        written = apply_copy_changes(copied, changes, journal_id=journal_id)
        expected = {entry.relative_path: entry for entry in entries} | written
        digest = _verified_digest(staging, {path: entry for path, entry in expected.items() if entry is not None})
        _publish_copy(plan, staging, journal_id=journal_id, digest=digest)
        if external:
            apply_runtime_lease_copies(external, target=target)
        record_relocation_phase(source, journal_id=journal_id, phase='copied')
        detail = f'copied and verified {target}; {source} stays the home until the new location is recorded'
        return RelocateResult(source, target, moved=True, dry_run=False, detail=detail, plan=plan)


def _leave_rename_note(source: Path, target: Path, *, journal_id: str, runtimes) -> dict:
    """Prepare the rename: the target's parent, the staged location record, and the note naming both.

    The note lets the launcher rename a home this program runs from, and lets the next Daecore
    program finish a rename that stopped before its record was put in place. A target's parent
    that cannot be made, or an empty target that cannot be removed, refuses the rename.
    """
    import hashlib

    from daecore._atomic_file import publish_bytes
    from daecore.relay_support.home_location import encode_home_pointer
    from daecore.relay_support.home_rename import (
        encode_rename_note,
        read_rename_note,
        rename_note_path,
        staged_pointer_path,
    )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if file_probe.path_exists(target):
            target.rmdir()  # Planning permits only an empty existing target.
    except OSError as exc:
        raise RenameRefused(exception_text.reason(exc)) from exc
    record = encode_home_pointer(target, journal=journal_id)
    info = source.lstat()
    with control_directory(rename_note_path().parent, create=True, trusted=True):
        publish_bytes(staged_pointer_path(journal_id), record)
        publish_bytes(rename_note_path(), encode_rename_note(
            journal=journal_id, source=source, target=target, source_identity=[info.st_dev, info.st_ino],
            runtimes=list(runtimes), pointer_sha256=hashlib.sha256(record).hexdigest()))
    return read_rename_note()


def rename_home_payload(
    plan: RelocatePlan,
    *,
    before_move: Callable[[], None],
    journal_id: str,
    service_was_running: bool = False,
) -> RelocateResult:
    """Rename the home to the target on its own filesystem, and record the new location at once.

    A rename keeps every file, so nothing is copied or read back. What names an absolute path
    inside the home is recorded beforehand and rewritten afterwards. Recording the location
    right after the rename commits the move, which then only finishes forward. A rename the
    system refuses, typically because a file in the home is open, changes nothing and raises
    :class:`RenameRefused`. A plan the launcher renames stops once the move is prepared and
    raises :class:`HandedToLauncher`.
    """
    from daecore.daemon.runtime import relocation_runtimes, runtime_relocation_changes
    from daecore.inference.model.cache import plan_runtime_lease_moves
    from daecore.relay_support.home_location import home_pointer_path
    from daecore.relay_support.home_rename import rename_by_note

    refused = _refused_now(plan)
    if refused is not None:
        return refused
    source, target = plan.source, plan.target
    runtimes = relocation_runtimes(source)
    changes = runtime_relocation_changes(source, target)
    lease_moves = plan_runtime_lease_moves(source, target, runtimes)
    with control_directory(source.parent, trusted=True), control_directory(target.parent, create=True, trusted=True):
        reserve_source_backup(source, target, journal_id=journal_id, method='rename',
                              service_was_running=service_was_running)
        record_rename_rewrites(source, journal_id=journal_id, changes=changes, lease_moves=lease_moves)
        before_move()
        note = _leave_rename_note(source, target, journal_id=journal_id, runtimes=runtimes)
        if plan.by_launcher:
            raise HandedToLauncher(journal_id)
        # The same step the launcher takes: hold the runtimes, rename, and put the record in place.
        busy = rename_by_note(note)
        if busy is not None:
            raise RenameRefused(busy)
        # The folder and the record can be on different drives, which keep no order between them.
        sync_parent(target)
        sync_parent(home_pointer_path())
    invalidate_path(target)
    return RelocateResult(source, target, moved=True, dry_run=False, activated=True,
                          detail=f'renamed {source} to {target}', plan=plan)
