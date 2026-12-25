"""Describe work without taking a lock, a lease or a decision."""
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from daecore._exclusive_lock import exclusive_lock_held
from daecore.artifact_observation import (
    ArtifactObservation,
    ArtifactVerification,
    ObservationBudget,
)

from ._folders import WorkFolder
from ._identity import single_file
from ._layout import (
    ALLOCATION_LOCK,
    CONTROL,
    CURSOR,
    GROUP,
    LEASE_LOCK,
    OWNER,
    OWNER_LOCK,
    PUBLICATION_LOCK,
    REGISTRY,
    STAGED,
    interrupted_write,
)
from ._records import _WORK_SCHEMA_VERSION, MAX_CONTROL_BYTES, read_cursor, read_record
from ._registry import MAX_REGISTRY_BYTES, read_registry
from .results import WorkError
from .work_area import WORK_KINDS, WorkArea

_BOOKKEEPING = frozenset({ALLOCATION_LOCK, PUBLICATION_LOCK, CURSOR, REGISTRY, OWNER})
_LONGEST_REASON = 4096


def require_no_work(home: Path) -> None:
    """Refuse a home whose work folder holds anything but its own idle bookkeeping."""
    folder = WorkFolder(Path(home).resolve())
    try:
        folder.check()
    except FileNotFoundError:
        return
    if read_registry(folder.path, folder.home):
        raise WorkError('external work still belongs to this home')
    read_cursor(folder.path)
    locks = {ALLOCATION_LOCK, PUBLICATION_LOCK}
    with os.scandir(folder.path) as children:
        for child in children:
            path = Path(child.path)
            if child.name not in {*locks, CURSOR, REGISTRY}:
                raise WorkError(f'unfinished or unknown work remains at {path}')
            # Windows directory-entry metadata does not supply a reliable
            # link count; inspect the file itself for the ownership check.
            single_file(path, f'work bookkeeping at {path}')
            if child.name in locks and exclusive_lock_held(path):
                raise WorkError('another operation still holds the work area')
    folder.check()


def external_areas(home: Path, budget: ObservationBudget) -> tuple[WorkArea, ...]:
    """The folders outside ``home`` that an observer may look into. ``budget`` notes each one it may not."""
    folder = WorkFolder(Path(home).resolve())
    try:
        budget.require_directory(folder.path)
        folder.check()
    except FileNotFoundError:
        return ()
    areas = []
    registered = read_registry(folder.path, folder.home,
                               read=lambda path: budget.read_bytes(path, max_bytes=MAX_REGISTRY_BYTES))
    for name, identity in registered.items():
        budget.check()
        budget.remaining -= 1
        if identity is None:
            budget.note(f'{name}: external work registration is incomplete; this root was not inspected.')
            continue
        area = WorkArea.outside(folder.home, Path(name), identity=tuple(identity))
        try:
            budget.require_directory(area.root)
            area.folder.check()
        except (OSError, WorkError) as exc:
            budget.note(f'{area.root}: external work ownership unavailable ({exc})')
        else:
            areas.append(area)
    return tuple(areas)


def observe(area: WorkArea, budget: ObservationBudget) -> Iterator[ArtifactObservation]:
    """Describe everything in one area's folder that is not its own bookkeeping."""
    try:
        area.folder.check()
    except FileNotFoundError:
        return
    except (OSError, WorkError) as exc:
        budget.note(f'{area.root}: {exc}')
        return
    for path in budget.children(area.root):
        if GROUP.fullmatch(path.name):
            budget.check()
            yield _observed_group(area, path, budget)
        elif STAGED.fullmatch(path.name) or interrupted_write(path.name, CONTROL):
            yield _observed_staging(path)
        elif path.name not in _BOOKKEEPING:
            yield _observed_unknown(path)


def _observed_staging(path: Path) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path), owner='work', identity=path.name, purpose='Publication staging', role='publication_staging',
        compatibility_reason='Recognized staging name; payload and writer lease are unchecked.',
        retention_reason='Publication must finish and release its writer lease before collection.',
        cleanup='retained', blockers=(),
        next_action='The work owner rechecks the file identity and writer lease before removal.',
    )


def _observed_unknown(path: Path) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path), owner='work', identity=path.name, purpose='Unclassified work artifact', role='unknown',
        compatibility_reason='The work owner does not recognize this artifact name.',
        retention_reason='Ownership and recovery value are unknown.',
        cleanup='protected', blockers=('No verified work ownership record.',),
        next_action='Preserve for explicit ownership review before retirement.',
    )


def _observed_group(area: WorkArea, path: Path, budget: ObservationBudget) -> ArtifactObservation:
    try:
        record = read_record(path, area.home, read=lambda control: budget.read_bytes(control, max_bytes=MAX_CONTROL_BYTES))
        busy = exclusive_lock_held(path / LEASE_LOCK) or exclusive_lock_held(path / OWNER_LOCK)
    except (OSError, WorkError) as exc:
        return _unreadable_group(path, str(exc)[:_LONGEST_REASON])
    released = record['state'] == 'ready'
    # Released work of any kind is collected; held work needs an owner in this release.
    orphan = not released and record['kind'] not in WORK_KINDS
    if released:
        cleanup, blockers = ('deferred', ('A process still holds the work lease.',)) if busy else ('eligible', ())
        action = 'The work collector rechecks identity and obtains its exclusive lease before removal.'
    elif orphan:
        cleanup, blockers = 'protected', (f"No code in this release resumes or releases {record['kind']} work.",)
        action = 'Review what it holds, then remove the folder by hand once nothing needs it.'
    else:
        cleanup, blockers = 'protected', ('A process still holds the work lease.',) if busy else ()
        action = 'Keep until the owning operation releases this dependency.'
    return ArtifactObservation(
        path=str(path), owner='work', identity=path.name,
        purpose='Work no current owner will release' if orphan else 'Temporary operation files',
        role='orphaned_work' if orphan else record['state'],
        version=str(_WORK_SCHEMA_VERSION), compatibility='supported',
        compatibility_reason='Current work ownership metadata; payload contents are not inspected.',
        verification=ArtifactVerification.metadata(
            'Existing work record ownership, state and observed lease availability.'),
        retention_reason=record['reason'][:_LONGEST_REASON],
        cleanup=cleanup, blockers=blockers, next_action=action,
    )


def _unreadable_group(path: Path, failure: str) -> ArtifactObservation:
    return ArtifactObservation(
        path=str(path), owner='work', identity=path.name, purpose='Temporary operation files', role='unknown',
        version=None, compatibility='unknown', compatibility_reason=failure,
        verification=ArtifactVerification(), retention_reason='Ownership is unreadable.',
        cleanup='protected', blockers=(failure,),
        next_action='Keep until the owning operation releases this dependency.',
    )


__all__ = ['external_areas', 'observe', 'require_no_work']
