"""Plan, move, verify and activate a home under the shared maintenance fence.

The fence owns daemon shutdown and admission. The payload mover copies the home
once, hashing as it reads, reads the copy back once, and publishes it with a
sealed receipt. The coordinator then verifies the destination and records it as
Daecore's location. That record is the commit point: every Daecore program reads
it again each time it looks for the home, so before it is written the source is
still the home, untouched, and after it the move is only ever finished forward.
"""
from __future__ import annotations

import contextlib
import os
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

from daecore import exception_text, file_probe, home_pointer, term
from daecore.daemon.relocation import state as relocation_state
from daecore.daemon.relocation.copy import (
    apply_copy_changes,
    bind_target_directory,
    read_source_backup,
    record_copied_payload,
    record_relocation_phase,
    record_rename_rewrites,
    reserve_source_backup,
)
from daecore.daemon.relocation.state import (
    RelocationResidual,
    RelocationStateError,
    classify_relocation_residual,
    normalize_relocation_path,
    publish_final_receipt,
    publish_relocation_marker,
    read_final_receipt,
    read_relocation_marker,
    relocation_paths_equal,
    relocation_staging_path,
)
from daecore.disk_capacity import CapacityAssessment
from daecore.home_pointer import HOME_ENV_VAR
from daecore.paths import home as daecore_home
from daecore.private_files import control_directory, create_private_directory
from daecore.relay_support.startup_files import SET_ASIDE_MARKER_NAME
from daecore.storage import database
from daecore.storage.database import invalidate_path
from daecore.tree_copy import CopiedPathChange


@dataclass(frozen=True)
class RelocatePlan:
    source: Path
    target: Path
    allowed: bool
    reason: str
    action_hint: str
    residual: RelocationResidual | None = None
    capacity: CapacityAssessment | None = field(default=None, compare=False)
    # The bytes of the files the move carries, from the same walk as the capacity.
    payload_bytes: int | None = field(default=None, compare=False)
    # 'rename' on one filesystem when a program may rename the home, else 'copy'.
    method: str = 'copy'
    # The launcher waiting outside the home renames it, since this program runs from inside it.
    by_launcher: bool = False

    def can_attempt(self, *, dry_run: bool = False) -> bool:
        """Only a known space shortfall may be retried through approved cleanup."""
        return self.allowed or (not dry_run and self.capacity is not None and self.capacity.shortfall is not None)

    def to_dict(self) -> dict[str, object]:
        """The one shape both the human preview and ``--json`` render from."""
        return {
            "source": str(self.source),
            "target": str(self.target),
            "allowed": self.allowed,
            "reason": self.reason,
            "action_hint": self.action_hint,
            "capacity": self.capacity.to_dict() if self.capacity is not None else None,
            "payload_bytes": self.payload_bytes,
            "method": self.method,
            "by_launcher": self.by_launcher,
        }


# What runs Daecore at the new folder once the move is recorded.
SERVICE_RUNNING = 'running'
SERVICE_ON_DEMAND = 'on_demand'  # It was not running; an assistant app starts it when it needs it.
SERVICE_FAILED = 'failed'
_SERVICE_FINE = frozenset({SERVICE_RUNNING, SERVICE_ON_DEMAND})


class MoveCommittedError(RelocationStateError):
    """The move is recorded, so it stands, but finishing it here failed; Daecore finishes it when it next starts."""


class RenameRefused(RelocationStateError):
    """The home could not be renamed, typically because a file in it is open; nothing changed."""


class HandedToLauncher(RelocationStateError):
    """The move is prepared and its note left; the launcher waiting outside the home renames it."""

    def __init__(self, journal_id: str):
        super().__init__(f'the launcher renames the home for move {journal_id}')
        self.journal_id = journal_id


RENAME_HERE = 'here'
RENAME_BY_LAUNCHER = 'launcher'


def rename_route(source: Path, target: Path) -> str | None:
    """Who can rename the home onto ``target``: this program, the launcher waiting outside the home,
    or nobody, in which case the home is copied.

    A rename needs the target on the home's filesystem. A program running from inside the home
    would afterwards look for every module it has not imported yet at its old path, so it leaves
    the rename to a launcher that waits outside and says it can do it.
    """
    from daecore.relay_support.environment import LAUNCHER_RENAMES, handoff_value

    existing = target
    while not file_probe.path_exists(existing):
        if existing == existing.parent:
            return None
        existing = existing.parent
    if source.stat().st_dev != existing.stat().st_dev:
        return None
    if not Path(sys.prefix).resolve().is_relative_to(source.resolve()):
        return RENAME_HERE
    return RENAME_BY_LAUNCHER if handoff_value(LAUNCHER_RENAMES) == '1' else None


@dataclass(frozen=True)
class RelocateResult:
    source: Path
    target: Path
    # The copy is complete, verified and in place at the target.
    moved: bool
    dry_run: bool
    detail: str
    # The location record names the target: the move's commit point.
    activated: bool = False
    service: str | None = None
    recovery_required: bool = False
    plan: RelocatePlan | None = None
    # Why a planned rename could not happen, so the home was copied instead.
    rename_refused: str | None = None

    @property
    def storage_moved(self) -> bool:
        return self.moved and self.activated and not self.recovery_required

    @property
    def successful(self) -> bool:
        if self.dry_run:
            return self.plan is not None and self.plan.allowed
        return self.storage_moved and self.service in _SERVICE_FINE

    def to_dict(self, *, connections: tuple[Path, ...] = (), connections_error: str | None = None,
                old_copy: dict | None = None) -> dict[str, object]:
        """The four parts a move reports: storage and service from here, and from the command the
        assistant-app files someone edited to point inside a Daecore folder and the old copy's state.

        Connections that could not be checked read as null with the reason, never as an empty list.
        """
        return {
            "ok": self.successful,
            "dry_run": self.dry_run,
            "source": str(self.source),
            "target": str(self.target),
            "storage": "moved" if self.storage_moved else "not_moved",
            "method": None if self.plan is None else self.plan.method,
            "rename_refused": self.rename_refused,
            "service": self.service,
            "connections": None if connections_error is not None else [str(path) for path in connections],
            "connections_error": connections_error,
            "old_copy": old_copy,
            "recovery_required": self.recovery_required,
            "detail": self.detail,
            "plan": None if self.plan is None else self.plan.to_dict(),
        }


def _work_refusal(source: Path, target: Path, error: Exception) -> RelocatePlan:
    return RelocatePlan(
        source, target, False, f'operation work prevents relocation: {error}',
        'Finish pending operations and allow automatic cleanup to complete, then retry. '
        'Preserve any unknown work that still requires review.',
    )


_MODELS_ENV_VAR = 'DAECORE_MODELS_HOME'
_CLEAR_HERE = 'Remove it for this terminal (PowerShell: `Remove-Item Env:{name}`; other shells: `unset {name}`) and retry.'
_CLEAR_SAVED = ("Remove it from your account's saved variables (PowerShell: "
                "`[Environment]::SetEnvironmentVariable('{name}', $null, 'User')`), open a new terminal and retry.")
_RECORD_FIRST = (' If Daecore lives in the folder it names and that folder is not recorded yet, run '
                 '`daecore setup` once first.')


def _variable_refusal(source: Path) -> tuple[str, str] | None:
    """Why a set variable stops the move, and how to clear it.

    The move activates by recording the new folder, and ``DAECORE_HOME`` outranks that record
    wherever it is set, so a program holding it would keep using the old folder. A model folder
    named explicitly inside the home would likewise still point at the old folder afterwards.
    """
    if os.environ.get(HOME_ENV_VAR, '').strip():
        return (f'{HOME_ENV_VAR} is set in this terminal, and it outranks the recorded location',
                _CLEAR_HERE.format(name=HOME_ENV_VAR) + _RECORD_FIRST)
    if home_pointer.saved_variable(HOME_ENV_VAR) is not None:
        return (f'{HOME_ENV_VAR} is saved for your account, and it outranks the recorded location',
                _CLEAR_SAVED.format(name=HOME_ENV_VAR) + _RECORD_FIRST)
    for value, hint in ((os.environ.get(_MODELS_ENV_VAR), _CLEAR_HERE),
                        (home_pointer.saved_variable(_MODELS_ENV_VAR), _CLEAR_SAVED)):
        if value and value.strip() and Path(value.strip()).expanduser().resolve().is_relative_to(source.resolve()):
            return (f'{_MODELS_ENV_VAR} names a folder inside the home being moved',
                    hint.format(name=_MODELS_ENV_VAR) + ' Models inside the home then move with it.')
    return None


def _launcher_refusal() -> tuple[str, str] | None:
    """Why the installed ``daecore`` command stops the move, and what brings it up to date.

    That command finds the home before any of this version runs. One older than this version
    may not read the recorded location, and would then look in the default folder after the move.
    """
    from daecore.daemon.runtime import RuntimeCustodyError, inspect_seed_launcher

    try:
        launcher = inspect_seed_launcher()
    except RuntimeCustodyError as exc:
        return f'the installed `daecore` command could not be checked: {exc}', 'Run `daecore update`, then retry.'
    if launcher.launcher_executable is None or launcher.current:
        return None
    return (f'the installed `daecore` command would not find the moved home ({launcher.detail})',
            'Run `daecore update`, which brings that command up to date, then retry.')


def _kept_folder_refusal(target: Path) -> tuple[str, str] | None:
    """Why ``target`` overlaps the per-user folder whose files outlive every home, if it does.

    That folder holds the private Python and the relay script. A home inside it would carry them
    away on its next move, and a purge of that home would delete them.
    """
    from _daecore_entry import managed_python_root

    final, kept = target.resolve(strict=False), managed_python_root().parent.resolve(strict=False)
    if final == kept or final.is_relative_to(kept) or kept.is_relative_to(final):
        return (f"the target overlaps {kept}, which holds Daecore's private Python and the relay script",
                'Choose a folder outside it: those files stay where they are when the home moves.')
    return None


def plan_relocate_home(source: Path, target: Path, *, method: str | None = None) -> RelocatePlan:
    """Resolve the complete relocation plan, refusing before anything is copied.

    A move that some program would not follow is a stranded installation, so a variable that
    outranks the recorded location, or a command too old to read it, refuses here.
    """

    source = normalize_relocation_path(source)
    target = normalize_relocation_path(target)
    refused = _variable_refusal(source) or _launcher_refusal()
    if refused is not None:
        return RelocatePlan(source, target, False, *refused)
    source_final = source.resolve(strict=False)
    target_final = target.resolve(strict=False)
    if (
        source_final == target_final
        or target_final.is_relative_to(source_final)
        or source_final.is_relative_to(target_final)
    ):
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source and target paths overlap",
            action_hint="Choose a target outside the current Daecore home tree.",
        )
    refused = _kept_folder_refusal(target)
    if refused is not None:
        return RelocatePlan(source, target, False, *refused)
    if file_probe.path_is_symlink(source) or file_probe.path_is_junction(source) or not file_probe.path_is_dir(source):
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is missing or is not a real directory",
            action_hint=(
                "Preserve the target and retry the same relocation command; "
                "Daecore recovers only from its sealed journal."
            ),
        )
    try:
        if read_source_backup(source) is not None:
            return RelocatePlan(
                source, target, False, 'this folder is the old copy a finished move left behind',
                'Daecore runs from its new folder; this one is being removed.',
            )
        source_marker = read_relocation_marker(source)
    except RelocationStateError as exc:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"source home has invalid relocation state: {exc}",
            action_hint="Retry the same relocation command after reviewing `daecore status`.",
        )
    if source_marker is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is inert under an interrupted relocation",
            action_hint="Retry the same relocation command after reviewing `daecore status`.",
        )
    # The work area is reached only on this path, as in every other
    # command module that touches it.
    from daecore.operation_files import WorkArea, WorkError

    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        return _work_refusal(source, target, exc)
    try:
        from daecore.lifecycle_gate import lifecycle_state_dir
        from daecore.relay_support.startup_files import validate_external_control_dir

        validate_external_control_dir(lifecycle_state_dir(), (source, target))
        from daecore.daemon.relocation.capacity import assess_relocation_capacity

        # A rename asked for again by an approved plan is checked again too; one no longer
        # possible plans a copy, which differs from the approved plan and so is refused.
        route = None if method == 'copy' else rename_route(source, target)
        method = 'copy' if route is None else 'rename'
        capacity, payload_bytes = assess_relocation_capacity(source, target, renaming=method == 'rename')
    except (OSError, RuntimeError, ValueError) as exc:
        return RelocatePlan(source, target, False, f'relocation prerequisites are unavailable: {exc}',
                            'Repair the named runtime or choose a target outside lifecycle control storage.')
    try:
        residual = classify_relocation_residual(source, target)
    except RelocationStateError as exc:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"target cannot be safely restarted: {exc}",
            action_hint="Preserve the target and inspect its relocation state.",
        )
    probe_target = target.parent if residual and residual.location == "target" else target
    verdict = database.probe_path_safety(probe_target)
    if verdict.status != "safe":
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=(
                f"target filesystem refused ({verdict.rule}): {verdict.detail}; "
                f"final path: {verdict.final_path}"
            ),
            action_hint=(
                "Choose a folder on a fixed local drive that no sync client manages, and run "
                "`daecore relocate <folder>` again."
            ),
        )
    drive = database.fixed_drive_refusal(probe_target)
    if drive is not None:
        return RelocatePlan(
            source, target, False, f'the target is not on a fixed local drive: {drive}',
            'Choose a folder on a fixed local drive: Daecore stops working whenever its drive is unplugged.',
        )
    if capacity.sufficient is not True:
        shortfall, error = capacity.shortfall, capacity.error
        reason = (f'the move needs {term.format_bytes(shortfall.required_bytes)} on {shortfall.path}, and only '
                  f'{term.format_bytes(shortfall.free_bytes)} is free; nothing was changed' if shortfall is not None else
                  f'relocation capacity is unknown: {error.cause}' if error is not None else
                  'relocation storage requirements are incomplete')
        hint = ('Eligible cleanup is attempted only after approval; protected recovery files are kept.'
                if shortfall is not None else 'Resolve the missing capacity information before relocating.')
        return RelocatePlan(source, target, False, reason, hint, residual=residual, capacity=capacity,
                            payload_bytes=payload_bytes, method=method, by_launcher=route == RENAME_BY_LAUNCHER)
    if residual is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=True,
            reason=(
                "target has an empty staging directory that can be "
                "removed under offline maintenance"
            ),
            action_hint="The owned residual will be discarded and recopied.",
            residual=residual,
            capacity=capacity,
            payload_bytes=payload_bytes,
            # An interrupted copy's staging is discarded and recopied.
            method='copy',
        )
    return RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="target is local-only and available",
        action_hint="Every Daecore program finds the new folder as soon as the move is recorded.",
        capacity=capacity,
        payload_bytes=payload_bytes,
        method=method,
        by_launcher=route == RENAME_BY_LAUNCHER,
    )


def restart_daemon(target: Path) -> bool:
    """Use the shared selected-runtime spawn and readiness owner."""
    from daecore.daemon.fence import restart_daemon as restart_current

    if not relocation_paths_equal(target, daecore_home()):
        return False
    return restart_current()


def move_home_payload(
    plan: RelocatePlan,
    *,
    before_move: Callable[[], None] | None = None,
    journal_id: str | None = None,
    copied_bytes: Callable[[int, int], None] | None = None,
    service_was_running: bool = False,
) -> RelocateResult:
    """Move ``source`` (a populated Daecore home) to ``target``.

    A dry run never gets here: it is the plan alone.

    Parameters
    ----------
    plan
        The exact resolved plan approved by the caller, revalidated before copying.
    before_move
        Optional coordinator callback invoked after the rollback backup is
        durable and immediately before the source or target is changed.
    journal_id
        Maintenance journal id of the owning fenced operation, recorded in
        the backup's retired marker so a crashed move's backup binds to
        the exact operation that made it.
    copied_bytes
        Told the bytes copied so far and the total as the copy goes.
    """
    source, target = plan.source, plan.target
    if not plan.allowed:
        return RelocateResult(plan.source, plan.target, False, False, plan.reason, plan=plan)
    current = plan_relocate_home(source, target, method=plan.method)
    if current != plan:
        refused = replace(
            plan, allowed=False,
            reason=(current.reason if not current.allowed else 'the approved relocation plan changed'),
            action_hint='Review the current relocation plan and approve it again.',
        )
        return RelocateResult(source, target, False, False, refused.reason, plan=refused)
    if plan.residual is not None and before_move is None:
        return RelocateResult(
            plan.source,
            plan.target,
            False,
            False,
            "sealed relocation residual cleanup requires offline maintenance",
            plan=plan,
        )
    source = plan.source
    target = plan.target

    # The coordinator already holds the offline fence. Recheck work before
    # creating the rollback backup or changing the source.
    from daecore.operation_files import WorkArea, WorkError

    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        refusal = _work_refusal(source, target, exc)
        return RelocateResult(
            source, target, False, False, refusal.reason, plan=refusal,
        )

    from daecore.daemon.runtime import (
        relocation_runtimes,
        runtime_copy_exclusions,
        runtime_relocation_changes,
    )
    from daecore.inference.model.cache import apply_runtime_lease_copies, plan_runtime_lease_copies
    from daecore.operations.tree_snapshot import tree_entries_sha256, tree_snapshot_entries
    from daecore.storage.index.diagnostics import copied_diagnostic_changes

    move_journal_id = journal_id or uuid.uuid4().hex
    runtimes = relocation_runtimes(source)
    with control_directory(source.parent, trusted=True), control_directory(target.parent, create=True, trusted=True):
        reserve_source_backup(source, target, journal_id=move_journal_id, service_was_running=service_was_running)
        if before_move is not None:
            before_move()
        target.parent.mkdir(parents=True, exist_ok=True)
        if plan.residual is not None:
            relocation_state.remove_relocation_residual(
                plan.residual,
                source=source,
                target=target,
            )
        if file_probe.path_exists(target):
            # Preflight permits only an empty existing target. Remove that shell so
            # the verified staging directory can be renamed atomically into place.
            target.rmdir()

        staging = relocation_staging_path(target)
        create_private_directory(staging)
        bind_target_directory(source, staging, journal_id=move_journal_id)
        publish_relocation_marker(
            staging, source=source, target=target, journal_id=move_journal_id,
            state='copying', payload_sha256=None,
        )
        # One pass over the source: each file is hashed as it is copied, and nothing reads the
        # source again. The read-back below, and the list of what removal may later delete from
        # the old folder, both come from these entries.
        copied, entries = relocation_state.copy_relocation_payload(
            source, staging, excluded=runtime_copy_exclusions(source), copied_bytes=copied_bytes)
        leases = plan_runtime_lease_copies(copied, target, runtimes)
        changes = list(runtime_relocation_changes(source, target))
        external = []
        for lease in leases:
            path = Path(lease['path'])
            if path.is_relative_to(source):
                changes.append(CopiedPathChange(path.relative_to(source).as_posix(), contents=lease['body'].encode('utf-8')))
            else:
                external.append(lease)
        changes.extend(copied_diagnostic_changes(source / 'index.db', copied))
        record_copied_payload(
            source, journal_id=move_journal_id, entries=entries, changes=changes, external_leases=external)
        expected = {entry.relative_path: entry for entry in entries}
        for relative, written in apply_copy_changes(copied, changes, journal_id=move_journal_id).items():
            if written is None:
                expected.pop(relative, None)
            else:
                expected[relative] = written
        # One pass over the copy: what the disk now holds must be what was read and written.
        staged = tree_snapshot_entries(
            staging, label='relocation payload', error=RelocationStateError,
            excluded_relative_paths=relocation_state.RELOCATION_CONTROL_PATHS, allow_empty=True)
        if {entry.relative_path: entry for entry in staged} != expected:
            raise RelocationStateError('the copy read back differently from what was copied; nothing was activated')
        staged_payload_sha256 = tree_entries_sha256(staged, label='relocation payload', error=RelocationStateError)
        publish_relocation_marker(
            staging,
            source=source,
            target=target,
            journal_id=move_journal_id,
            state="verified",
            payload_sha256=staged_payload_sha256,
        )
        os.replace(staging, target)

        # Existing interpreters keep the unchanged source files through exit.
        # The target becomes usable only after its own sealed publication.
        receipt = publish_final_receipt(
            target,
            source=source,
            target=target,
            journal_id=move_journal_id,
            payload_sha256=staged_payload_sha256,
        )
        (target / SET_ASIDE_MARKER_NAME).unlink()
        invalidate_path(target)
        marker = target / "relocation.json"
        if not file_probe.path_is_file(marker) or receipt != read_final_receipt(target):
            raise RelocationStateError("relocation receipt was not durably activated")
        if external:
            apply_runtime_lease_copies(external, target=target)
        record_relocation_phase(source, journal_id=move_journal_id, phase='copied')

        # Recording the new location belongs to the fenced coordinator, after
        # the relocated identity verifies.
        detail = f"copied and verified {target}; {source} stays the home until the new location is recorded"
        return RelocateResult(source=source, target=target, moved=True, dry_run=False, detail=detail, plan=plan)


@contextlib.contextmanager
def _sole_use(runtimes, home: Path):
    """Hold every runtime in the home exclusively, which proves no program runs from one.

    Windows renames a folder with a program running from it, and that program would then look
    for its own modules at the old path. The holds are keyed by each runtime folder's identity,
    which a rename keeps, so they stay valid across it.
    """
    from daecore.runtime_use import RuntimeUsePin, runtime_use_record

    with contextlib.ExitStack() as held:
        for runtime in runtimes:
            if runtime_use_record(runtime) is None:
                raise OSError(f'nothing proves that no program is running from {runtime}')
            try:
                held.enter_context(RuntimeUsePin(runtime, exclusive=True, home=home))
            except OSError as exc:
                raise OSError(f'a program is running from {runtime} ({exception_text.reason(exc)})') from exc
        yield


def _hand_to_launcher(source: Path, target: Path, *, journal_id: str, runtimes) -> None:
    """Leave the rename to the launcher waiting outside the home, then stop.

    The location record naming the target is staged beside the current one, and the note names
    both folders, the source's identity, the runtimes to hold and the staged record's digest. The
    launcher renames and puts that record in place, which commits the move.
    """
    import hashlib

    from daecore._atomic_file import publish_bytes
    from daecore.relay_support.home_location import encode_home_pointer
    from daecore.relay_support.home_rename import (
        encode_rename_note,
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
    note = encode_rename_note(journal=journal_id, source=source, target=target,
                              source_identity=[info.st_dev, info.st_ino], runtimes=list(runtimes),
                              pointer_sha256=hashlib.sha256(record).hexdigest())
    with control_directory(rename_note_path().parent, create=True, trusted=True):
        publish_bytes(staged_pointer_path(journal_id), record)
        publish_bytes(rename_note_path(), note)
    raise HandedToLauncher(journal_id)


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
    from daecore.operation_files import WorkArea, WorkError

    source, target = plan.source, plan.target
    current = plan_relocate_home(source, target, method='rename')
    if current != plan:
        refused = replace(plan, allowed=False,
                          reason=(current.reason if not current.allowed else 'the approved relocation plan changed'),
                          action_hint='Review the current relocation plan and approve it again.')
        return RelocateResult(source, target, False, False, refused.reason, plan=refused)
    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        refusal = _work_refusal(source, target, exc)
        return RelocateResult(source, target, False, False, refusal.reason, plan=refusal)
    runtimes = relocation_runtimes(source)
    changes = runtime_relocation_changes(source, target)
    lease_moves = plan_runtime_lease_moves(source, target, runtimes)
    with control_directory(source.parent, trusted=True), control_directory(target.parent, create=True, trusted=True):
        reserve_source_backup(source, target, journal_id=journal_id, method='rename',
                              service_was_running=service_was_running)
        record_rename_rewrites(source, journal_id=journal_id, changes=changes, lease_moves=lease_moves)
        before_move()
        if plan.by_launcher:
            _hand_to_launcher(source, target, journal_id=journal_id, runtimes=runtimes)
        try:
            with _sole_use(runtimes, source):
                target.parent.mkdir(parents=True, exist_ok=True)
                if file_probe.path_exists(target):
                    target.rmdir()  # Planning permits only an empty existing target.
                os.rename(source, target)
        except OSError as exc:
            raise RenameRefused(exception_text.reason(exc)) from exc
        try:
            home_pointer.record_home(target, journal=journal_id)
        except (OSError, RuntimeError, ValueError) as exc:
            # The record is the commit point, so only what it says now decides.
            try:
                committed = home_pointer.moved_by(journal_id) is not None
            except (OSError, ValueError):
                committed = False
            if not committed:
                try:
                    os.rename(target, source)
                except OSError as back:
                    raise RelocationStateError(
                        f'{source} was renamed to {target}, but its new location could not be recorded ({exc}) '
                        f'and renaming it back failed ({exception_text.reason(back)}); run `daecore status`'
                    ) from exc
                raise RenameRefused(f'the new location could not be recorded ({exc}); the folder was renamed '
                                    'back') from exc
    invalidate_path(target)
    return RelocateResult(source, target, moved=True, dry_run=False, activated=True,
                          detail=f'renamed {source} to {target}', plan=plan)


def maintenance_recovery_pending() -> bool:
    """Report whether durable maintenance barriers remain armed."""
    try:
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal() is not None
    except Exception:  # noqa: BLE001 -- an unreadable barrier is itself a refusal state
        return True


def _relocation_identity_config(root: Path):
    root = normalize_relocation_path(root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=root / "memory",
        index_path=root / "index.db",
    )


def relocate_home(plan: RelocatePlan, *,
                  copied_bytes: Callable[[int, int], None] | None = None) -> RelocateResult:
    """Move the home as ``plan`` says, under the offline fence, and start Daecore again at the new folder.

    After the location is recorded the move stands: a failure while finishing it raises
    :class:`MoveCommittedError`, and Daecore finishes the move when it next starts. A rename the
    system refuses changed nothing: its recovery undoes the move, and the home is copied instead
    under a new journal (operator ruling, 2026-11-15).
    """
    try:
        return _relocate(plan, copied_bytes)
    except RenameRefused as refused:
        from daecore.daemon.automatic_recovery import (
            AutomaticRecoveryState,
            attempt_automatic_maintenance_recovery,
        )

        # The undo also starts a service it found running, so a copy that cannot go ahead
        # leaves Daecore as it was, and one that can stops it again and restarts it after.
        undone = attempt_automatic_maintenance_recovery()
        if undone.state is not AutomaticRecoveryState.RECOVERED:
            raise RelocationStateError(
                f'the refused rename could not be undone ({undone.reason}); run `daecore status`') from refused
        copying = plan_relocate_home(plan.source, plan.target, method='copy')
        if not copying.allowed:
            return RelocateResult(plan.source, plan.target, False, False,
                                  f'the folder could not be renamed ({refused}), and copying it is not possible: '
                                  f'{copying.reason}', plan=copying, rename_refused=str(refused))
        return replace(_relocate(copying, copied_bytes), rename_refused=str(refused))


def _relocate(plan: RelocatePlan, copied_bytes) -> RelocateResult:
    from daecore.artifact_cleanup import prepare_capacity
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    source, target = plan.source, plan.target
    current_home = normalize_relocation_path(daecore_home())
    if not relocation_paths_equal(source, current_home):
        raise RuntimeError(
            "live relocation source must match the active Daecore home; "
            "use --dry-run to inspect an inactive source"
        )
    operation_type = "daecore.cli.store.relocate.apply"
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        if not plan.can_attempt():
            return RelocateResult(source, target, False, False, plan.reason, plan=plan)

        def inspect():
            current = plan_relocate_home(source, target, method=plan.method)
            if (current.capacity is not None
                    and replace(current, allowed=plan.allowed, reason=plan.reason, action_hint=plan.action_hint) != plan):
                return replace(current, allowed=False, capacity=None, reason='the approved relocation plan changed',
                               action_hint='Review the current relocation plan and approve it again.')
            return current

        preparation = prepare_capacity(
            source, inspect=inspect,
            fits=lambda current: current.capacity.sufficient if current.capacity is not None else None,
        )
        plan = preparation.after
        if not preparation.allowed or not plan.allowed:
            return RelocateResult(source, target, False, False, plan.reason, plan=plan)
        fence = enter_offline_maintenance(
            _relocation_identity_config(source),
            operation_context=operation,
            operation_journal_kind="home-relocation-v2",
            operation_journal_id=journal_id,
        )
        with fence:
            cutover_started = False

            def before_move() -> None:
                nonlocal cutover_started
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                for authority, effect in (
                    (Authority.CONFIGURATION, Effect.REPLACE),
                    (Authority.CANONICAL_STORE, Effect.REPLACE),
                    (Authority.INDEX_GENERATION, Effect.REPLACE),
                    (Authority.RUNTIME, Effect.MUTATE),
                    (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                ):
                    fence.operation_context.require(authority, effect)
                fence.release_home_local_daemon_lock()
                cutover_started = True

            try:
                result = (rename_home_payload(plan, before_move=before_move, journal_id=journal_id,
                                              service_was_running=fence.daemon_was_running)
                          if plan.method == 'rename' else
                          move_home_payload(plan, before_move=before_move, journal_id=journal_id,
                                            copied_bytes=copied_bytes,
                                            service_was_running=fence.daemon_was_running))
            except BaseException as exc:
                if not cutover_started and fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(
                        evidence={
                            "schema_version": 1,
                            "operation_type": operation_type,
                            "journal_id": journal_id,
                            "outcome": "preflight-refused",
                            "error_type": exception_text.type_name(exc),
                        }
                    )
                raise
            if not result.moved:
                fence.verify_frozen_and_reopen(
                    evidence={
                        "schema_version": 1,
                        "operation_type": operation_type,
                        "journal_id": journal_id,
                        "outcome": "preflight-refused",
                    }
                )
                return result

            daemon_was_running = fence.daemon_was_running
            from daecore.daemon.relocation.recovery import finish_committed_move

            def verify_target() -> None:
                """The moved home serves: its runtime can be selected, and the fence records the check."""
                from daecore.daemon.candidate_checks import validate_runtime_candidate
                from daecore.operations.recovery_contracts import operation_evidence_sha256
                from daecore.relay_support.runtime_selection import select_runtime

                fence.daemon_was_running = False
                fence.config = _relocation_identity_config(target)
                selected = select_runtime(target)
                if selected.target is not None:
                    validate_runtime_candidate(selected.target)
                elif selected.managed:
                    raise RelocationStateError(f'the moved runtime cannot be selected: {selected.refusal()}')
                fence.begin_verification(
                    select_captured=True,
                    operation_verification_sha256=operation_evidence_sha256({
                        "schema_version": 1, "operation_type": operation_type, "journal_id": journal_id,
                        "outcome": "home-relocated", "activation_target": str(target),
                    }),
                )

            def started_service() -> str:
                # A disabled Daecore is never moved: the kill switch refuses the command before it starts.
                if not daemon_was_running:
                    return SERVICE_ON_DEMAND
                return SERVICE_RUNNING if restart_daemon(target) else SERVICE_FAILED

            if plan.method == 'rename':
                # The rename recorded the new location at once, which committed the move: from
                # here it only finishes forward, as recovery would, and is checked after.
                try:
                    finish_committed_move(source, journal_id=journal_id)
                    verify_target()
                    fence.reopen()
                except Exception as exc:
                    raise MoveCommittedError(
                        f'the move to {target} is recorded, but finishing it failed ({exc}); '
                        'Daecore finishes it when it next starts'
                    ) from exc
                return replace(result, service=started_service())

            # Until the location is recorded, only this process resolves the target, through
            # its own environment. Otherwise a log write during verification would land in the
            # retired source home. The variable is dropped before any service is started, so
            # nothing inherits an override that outranks the record.
            os.environ[HOME_ENV_VAR] = str(target)
            try:
                # Verify the destination before recording it as the location.
                verify_target()
                try:
                    home_pointer.record_home(target, journal=journal_id)
                except (OSError, RuntimeError, ValueError) as exc:
                    # The record is the commit point, so only what it says now decides: a write
                    # that landed before failing is a finished move.
                    try:
                        committed = home_pointer.moved_by(journal_id) is not None
                    except (OSError, ValueError):
                        committed = False
                    if committed:
                        raise MoveCommittedError(
                            f'the new location was recorded but could not be confirmed ({exc}); '
                            'Daecore finishes the move when it next starts'
                        ) from exc
                    # Returning while still VERIFYING makes the fence arm its
                    # journal-bound rollback. No daemon serves a destination
                    # that is not the recorded location, and the source was
                    # never marked or changed.
                    return replace(
                        result,
                        moved=True,
                        activated=False,
                        recovery_required=True,
                        detail=(
                            f"{result.detail}; the copy is complete but its location could not be "
                            f"recorded ({exc}). Daecore remains closed until recovery sets the copy "
                            "aside and reopens the original home."
                        ),
                    )
            finally:
                os.environ.pop(HOME_ENV_VAR, None)
            # Committed. Everything from here only finishes forward, and recovery repeats it for
            # a move that stops before the fence reopens.
            try:
                finish_committed_move(source, journal_id=journal_id)
                fence.reopen()
            except Exception as exc:
                raise MoveCommittedError(
                    f'the move to {target} is recorded, but finishing it failed ({exc}); '
                    'Daecore finishes it when it next starts'
                ) from exc
            return replace(result, activated=True, service=started_service(),
                           detail=f'copied, verified and recorded {target} as Daecore\'s folder')
