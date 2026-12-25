"""Plan a home move: refuse whatever would strand it, before anything is copied or renamed."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from daecore import file_probe, home_pointer, term
from daecore.daemon.relocation.copy import read_source_backup
from daecore.daemon.relocation.outcome import RelocatePlan
from daecore.daemon.relocation.state import (
    RelocationStateError,
    classify_relocation_residual,
    normalize_relocation_path,
    read_relocation_marker,
)
from daecore.disk_capacity import CapacityAssessment
from daecore.home_pointer import HOME_ENV_VAR
from daecore.storage import database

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


def _overlap(one: Path, other: Path) -> bool:
    """Whether two resolved folders are the same, or one is inside the other."""
    return one.is_relative_to(other) or other.is_relative_to(one)


def _kept_folder_refusal(target: Path) -> tuple[str, str] | None:
    """Why ``target`` overlaps the per-user folder whose files outlive every home, if it does.

    That folder holds the private Python and the agent connection program. A home inside it would carry them
    away on its next move, and a purge of that home would delete them.
    """
    from _daecore_entry import managed_python_root

    final, kept = target.resolve(strict=False), managed_python_root().parent.resolve(strict=False)
    if _overlap(final, kept):
        return (f"the target overlaps {kept}, which holds Daecore's private Python and the agent connection program",
                'Choose a folder outside it: those files stay where they are when the home moves.')
    return None


def _overlap_refusal(source: Path, target: Path) -> tuple[str, str] | None:
    if _overlap(source.resolve(strict=False), target.resolve(strict=False)):
        return 'source and target paths overlap', 'Choose a target outside the current Daecore home tree.'
    return None


def _is_real_directory(path: Path) -> bool:
    if file_probe.path_is_symlink(path) or file_probe.path_is_junction(path):
        return False
    return file_probe.path_is_dir(path)


def _source_refusal(source: Path) -> tuple[str, str] | None:
    """Why ``source`` is not a home that can move: missing, an old copy, or part of an interrupted move."""
    if not _is_real_directory(source):
        return ('source home is missing or is not a real directory',
                'Preserve the target and retry the same relocation command; '
                'Daecore recovers only from its sealed journal.')
    review = 'Retry the same relocation command after reviewing `daecore status`.'
    try:
        if read_source_backup(source) is not None:
            return ('this folder is the old copy a finished move left behind',
                    'Daecore runs from its new folder; this one is being removed.')
        if read_relocation_marker(source) is not None:
            return 'source home is inert under an interrupted relocation', review
    except RelocationStateError as exc:
        return f'source home has invalid relocation state: {exc}', review
    return None


def work_refusal(source: Path) -> tuple[str, str] | None:
    """Why unfinished work in ``source`` stops the move, if any does."""
    from daecore.operation_files.observation import require_no_work
    from daecore.operation_files.results import WorkError

    try:
        require_no_work(source)
    except (OSError, WorkError) as exc:
        return (f'operation work prevents relocation: {exc}',
                'Finish pending operations and allow automatic cleanup to complete, then retry. '
                'Preserve any unknown work that still requires review.')
    return None


def _drive_refusal(target: Path) -> tuple[str, str] | None:
    """Why the folder a home would live in is not on a drive that keeps it safe."""
    verdict = database.probe_path_safety(target)
    if verdict.status != 'safe':
        return (f'target filesystem refused ({verdict.rule}): {verdict.detail}; final path: {verdict.final_path}',
                'Choose a folder on a fixed local drive that no sync client manages, and run '
                '`daecore relocate <folder>` again.')
    drive = database.fixed_drive_refusal(target)
    if drive is not None:
        return (f'the target is not on a fixed local drive: {drive}',
                'Choose a folder on a fixed local drive: Daecore stops working whenever its drive is unplugged.')
    return None


def _capacity_refusal(capacity: CapacityAssessment) -> tuple[str, str] | None:
    if capacity.sufficient is True:
        return None
    if capacity.shortfall is not None:
        return (f'the move needs {term.format_bytes(capacity.shortfall.required_bytes)} on {capacity.shortfall.path}, '
                f'and only {term.format_bytes(capacity.shortfall.free_bytes)} is free; nothing was changed',
                'Eligible cleanup is attempted only after approval; protected recovery files are kept.')
    return (f'relocation capacity is unknown: {capacity.error.cause}' if capacity.error is not None else
            'relocation storage requirements are incomplete',
            'Resolve the missing capacity information before relocating.')


def _route_and_capacity(source: Path, target: Path, method: str | None
                        ) -> tuple[str | None, CapacityAssessment, int | None]:
    """Who can rename the home, or nobody for a copy, with the space the move needs and the bytes it carries."""
    from daecore.daemon.relocation.capacity import assess_relocation_capacity
    from daecore.lifecycle_gate import lifecycle_state_dir
    from daecore.relay_support.startup_files import validate_external_control_dir

    validate_external_control_dir(lifecycle_state_dir(), (source, target))
    # A rename asked for again by an approved plan is checked again too; one no longer
    # possible plans a copy, which differs from the approved plan and so is refused.
    route = None if method == 'copy' else rename_route(source, target)
    return route, *assess_relocation_capacity(source, target, renaming=route is not None)


def _home_refusal(source: Path, target: Path) -> tuple[str, str] | None:
    """The first reason this home cannot move to ``target``; later checks rely on the earlier ones."""
    for check in (lambda: _variable_refusal(source), _launcher_refusal, lambda: _overlap_refusal(source, target),
                  lambda: _kept_folder_refusal(target), lambda: _source_refusal(source), lambda: work_refusal(source)):
        refused = check()
        if refused is not None:
            return refused
    return None


def plan_relocate_home(source: Path, target: Path, *, method: str | None = None) -> RelocatePlan:
    """Resolve the complete relocation plan, refusing before anything is copied.

    A move that some program would not follow is a stranded installation, so a variable that
    outranks the recorded location, or a command too old to read it, refuses here.
    """
    source = normalize_relocation_path(source)
    target = normalize_relocation_path(target)
    refused = _home_refusal(source, target)
    if refused is not None:
        return RelocatePlan(source, target, False, *refused)
    try:
        route, capacity, payload_bytes = _route_and_capacity(source, target, method)
    except (OSError, RuntimeError, ValueError) as exc:
        return RelocatePlan(source, target, False, f'relocation prerequisites are unavailable: {exc}',
                            'Repair the named runtime or choose a target outside lifecycle control storage.')
    try:
        residual = classify_relocation_residual(source, target)
    except RelocationStateError as exc:
        return RelocatePlan(source, target, False, f'target cannot be safely restarted: {exc}',
                            'Preserve the target and inspect its relocation state.')
    # A staging copy at the target carries the set-aside marker, so its parent is judged instead.
    refused = _drive_refusal(target.parent if residual and residual.location == 'target' else target)
    if refused is not None:
        return RelocatePlan(source, target, False, *refused)

    def plan(allowed: bool, reason: str, action_hint: str, route: str | None = route) -> RelocatePlan:
        return RelocatePlan(source, target, allowed, reason, action_hint, residual=residual, capacity=capacity,
                            payload_bytes=payload_bytes, method='copy' if route is None else 'rename',
                            by_launcher=route == RENAME_BY_LAUNCHER)

    refused = _capacity_refusal(capacity)
    if refused is not None:
        return plan(False, *refused)
    if residual is not None:
        # An interrupted copy's staging is discarded and recopied.
        return plan(True, 'target has an empty staging directory that can be removed under offline maintenance',
                    'The owned residual will be discarded and recopied.', None)
    return plan(True, 'target is local-only and available',
                'Every Daecore program finds the new folder as soon as the move is recorded.')
