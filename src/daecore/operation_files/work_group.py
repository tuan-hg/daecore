"""One leased group of temporary files: its record while it is held, and its removal once nothing needs it."""
from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError

from ._identity import directory_identity, single_file
from ._layout import CONTROL, LEASE_LOCK, OWNER_LOCK, PAYLOAD, interrupted_write
from ._records import MAX_CONTROL_BYTES, read_record, validate_record, write_record
from ._removal import Budget, remove_directory, remove_payload, unlink
from .results import Retention, WorkError, WorkResult

if TYPE_CHECKING:
    from .work_area import WorkArea

_MOST_FILES = 16


class WorkGroup:
    """One live lease. The payload path is valid only while this lease is held."""

    def __init__(self, area: WorkArea, path: Path, record: dict) -> None:
        self.area = area
        self.path = path
        self.payload = path / PAYLOAD
        self.identity = directory_identity(path)
        # What became of the group's files when its last lease ended.
        self.cleanup: WorkResult | None = None
        self._record = record
        self._held = True

    @property
    def reference(self) -> str | None:
        """The owner's recovery reference, read within this live lease."""
        return self._current()['reference']

    @property
    def reason(self) -> str:
        """The owner's recorded retention reason, under this live lease."""
        return self._current()['reason']

    def payload_for(self, kind: str) -> Path:
        """The payload, only while this group holds the requested kind of work."""
        if self._current()['kind'] != kind:
            raise WorkError(f'expected {kind} work')
        return self.payload

    def _current(self) -> dict:
        if not self._held:
            raise WorkError('work lease is no longer held')
        self.area.folder.check()
        if directory_identity(self.path) != self.identity:
            raise WorkError('work group identity changed')
        current = read_record(self.path, self.area.home)
        if current != self._record:
            raise WorkError('work retention changed outside its lease')
        return current

    def retain(self, state: Retention, *, reason: str, reference: str | None = None) -> None:
        """Record the owner's decision on how long the files stay. Their age never changes it."""
        updated = {**self._current(), 'state': state, 'reason': reason, 'reference': reference, 'deadline': None}
        validate_record(self.path, updated, self.area.home)
        write_record(self.path, updated)
        self._record = updated

    def release(self, *, reason: str = 'the final dependency was released') -> None:
        self.retain('ready', reason=reason)

    def close(self) -> None:
        """End the use of this object. The caller ends the lease itself."""
        self._held = False

    def drain(self, budget: Budget) -> WorkResult:
        """Remove the payload of released work, and its record last, so that a stop in between stays recognizable.

        The caller holds the group's exclusive lease.
        """
        outcome = budget.outcomes(self.path)
        try:
            record = self._current()
            unexpected = record['reason'] if record['state'] != 'ready' else _unexpected_file(self.path)
            if unexpected is not None:
                return outcome('retained', unexpected)
            if not remove_payload(self.payload, budget):
                return outcome('deferred', 'removal budget exhausted')
            self._current()
            for temporary in _unfinished_records(self.path):
                single_file(temporary, 'control temporary')
                unlink(temporary, deadline=budget.deadline)
            unlink(self.path / CONTROL, deadline=budget.deadline)
            return outcome('removed', record['reason'])
        except FileNotFoundError:
            return outcome('changed', 'work changed during removal')
        except (OSError, WorkError) as exc:
            return outcome('failed', str(exc))


def _unfinished_records(path: Path) -> Iterator[Path]:
    with os.scandir(path) as children:
        for child in children:
            if interrupted_write(child.name, CONTROL):
                yield path / child.name


def _unexpected_file(path: Path) -> str | None:
    """Why a released group must stay after all: something in it that no release writes."""
    with os.scandir(path) as children:
        for count, child in enumerate(children):
            if count >= _MOST_FILES:
                return 'too many files outside the payload'
            if (child.name not in {PAYLOAD, CONTROL, LEASE_LOCK, OWNER_LOCK}
                    and not interrupted_write(child.name, CONTROL)):
                return 'unknown file outside the payload'
    return None


def collect_group(area: WorkArea, path: Path, budget: Budget, *, reference: str | None = None) -> WorkResult:
    """Remove one group if it is released and nobody uses it, and if its ``reference`` is the given one."""
    with area.folder.allocating(deadline=budget.deadline):
        identity = directory_identity(path)
        with area.folder.lease(path.name):
            drained = _drain(area, path, budget, reference)
        return retire(area, path, identity, drained, deadline=budget.deadline)


def clear_leftover(area: WorkArea, path: Path) -> None:
    """Remove this group when nothing needs it: it was released, or its creation or removal stopped halfway.

    The caller holds the allocation lock. The folder around the group stays, even when this was the last one in it.
    """
    if not file_probe.path_exists(path):
        return
    identity, budget = directory_identity(path), Budget.for_group()
    with area.folder.lease(path.name):
        drained = _drain(area, path, budget, None)
    if drained.status == 'removed':
        _remove_folder(area, path, identity, deadline=budget.deadline)


def _drain(area: WorkArea, path: Path, budget: Budget, reference: str | None) -> WorkResult:
    try:
        record = read_record(path, area.home)
    except FileNotFoundError:
        return _clear_interrupted(path, deadline=budget.deadline)
    if reference is not None and record['reference'] != reference:
        return WorkResult(path, 'changed', 'work belongs to another reference')
    return WorkGroup(area, path, record).drain(budget)


def _clear_interrupted(path: Path, *, deadline: float) -> WorkResult:
    """Remove what a group without a record can hold: locks, and a record that was never finished.

    Creation writes the record before any payload, and removal takes it after the last. Anything else needs its owner.
    The caller holds the group's exclusive lease.
    """
    unfinished = []
    with os.scandir(path) as children:
        for count, child in enumerate(children):
            if count >= _MOST_FILES:
                return WorkResult(path, 'retained', 'unrecorded group needs its owner')
            if child.name in {LEASE_LOCK, OWNER_LOCK}:
                single_file(path / child.name, 'work lock')
            elif _is_unfinished_record(path / child.name):
                unfinished.append(path / child.name)
            else:
                return WorkResult(path, 'retained', 'payload has no ownership record')
    for temporary in unfinished:
        unlink(temporary, deadline=deadline)
    return WorkResult(path, 'removed', 'empty interrupted allocation')


def _is_unfinished_record(path: Path) -> bool:
    if not interrupted_write(path.name, CONTROL):
        return False
    try:
        single_file(path, 'control temporary', max_bytes=MAX_CONTROL_BYTES)
    except WorkError:
        return False
    return True


def _remove_folder(area: WorkArea, path: Path, identity: tuple[int, int], *, deadline: float) -> None:
    """Remove the locks and the folder of a group that holds nothing else."""
    area.folder.check()
    if directory_identity(path) != identity:
        raise WorkError('group changed before final removal')
    if file_probe.path_exists(path / OWNER_LOCK):
        single_file(path / OWNER_LOCK, 'work owner lock')
        unlink(path / OWNER_LOCK, deadline=deadline)
    unlink(path / LEASE_LOCK, deadline=deadline)
    remove_directory(path, path.lstat(), deadline=deadline)


def retire(area: WorkArea, path: Path, identity: tuple[int, int], drained: WorkResult, *, deadline: float) -> WorkResult:
    """Remove a drained group, while the allocation lock keeps every opener out. The last one takes an outside folder along."""
    if drained.status != 'removed':
        return drained
    try:
        _remove_folder(area, path, identity, deadline=deadline)
        area.folder.retire(deadline=deadline)
        return drained
    except LockHeldError as exc:
        return replace(drained, status='deferred', reason=str(exc))
    except (OSError, WorkError) as exc:
        return replace(drained, status='failed', reason=str(exc))


__all__ = ['WorkGroup', 'clear_leftover', 'collect_group', 'retire']
