"""Collect what operations released or lost: each pass is bounded, and only a live lease or a record keeps work."""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError, acquire_lease, exclusive_lock_held
from daecore.file_hash import sha256_file

from ._folders import ExternalFolder, WorkFolder
from ._identity import directory_identity, regular_file, single_file
from ._layout import GROUP, LEASE_LOCK, STAGED, WITHDRAWN, interrupted_write
from ._records import read_cursor, read_record, write_cursor
from ._registry import MAX_REGISTRY_BYTES, read_registry
from ._removal import Budget, outcome_of, unlink
from .publication import restore_withdrawal
from .results import WorkError, WorkRemoval, WorkResult
from .work_area import MAX_GROUPS, WorkArea
from .work_group import WorkGroup, collect_group, retire

_RELEASED_FILE = 'released publication work'
_PREVIEWED_GROUPS = 128


def collect(home: Path) -> tuple[WorkResult, ...]:
    """Collect in the home's work folder and in every folder outside it that the home registered."""
    return (*collect_area(WorkArea(home)), *collect_external(home))


def collect_area(area: WorkArea, *, max_groups: int = 128, max_entries: int = 4096,
                 seconds: float = 2.0) -> tuple[WorkResult, ...]:
    """One pass over one folder. The next pass goes on where this one stopped, so nothing waits forever."""
    folder = area.folder
    try:
        folder.check()
    except FileNotFoundError:
        return ()
    except (OSError, WorkError) as exc:
        return (WorkResult(folder.path, 'failed', str(exc)),)
    budget = Budget(max_entries, time.monotonic() + seconds)
    results: list[WorkResult] = []
    try:
        with folder.publishing(deadline=budget.deadline):
            results.extend(_finish_withdrawal(folder))
            results.extend(_remove_unfinished_bookkeeping(folder, budget))
        with folder.allocating(deadline=budget.deadline):
            names = _next_names(folder, after=read_cursor(folder.path), deadline=budget.deadline)
    except LockHeldError:
        return (*results, WorkResult(folder.path, 'deferred', 'another operation owns work allocation'))
    except TimeoutError as exc:
        return (*results, WorkResult(folder.path, 'deferred', str(exc)))
    except (OSError, WorkError) as exc:
        return (*results, WorkResult(folder.path, 'failed', str(exc)))
    visited = None
    for name in names[:max_groups]:
        if budget.spent():
            results.append(WorkResult(folder.path, 'deferred', 'collection budget exhausted'))
            break
        visited = name
        results.append(_collect_entry(area, folder.path / name, budget))
    if visited is not None:
        results.extend(_remember(folder, visited, budget))
    return tuple(results)


def _next_names(folder: WorkFolder, *, after: str = '', deadline: float | None = None) -> list[str]:
    """The names after the cursor come first, so that retained work cannot hide what follows it."""
    return heapq.nsmallest(MAX_GROUPS, folder.names(GROUP, STAGED, deadline=deadline), key=lambda name: (name <= after, name))


def _remember(folder: WorkFolder, name: str, budget: Budget) -> Iterator[WorkResult]:
    """Move the cursor once in a pass rather than once for every group."""
    try:
        with folder.allocating(deadline=budget.deadline):
            write_cursor(folder.path, name)
    except FileNotFoundError:
        pass  # Removing the last external group retired its folder.
    except (OSError, WorkError, LockHeldError) as exc:
        yield WorkResult(folder.path, 'deferred', f'collection cursor pending: {exc}')


def _finish_withdrawal(folder: WorkFolder) -> Iterator[WorkResult]:
    if not isinstance(folder, ExternalFolder):
        return  # Exports are withdrawn beside where they were published, never into the home.
    try:
        restore_withdrawal(folder.path)
    except (OSError, WorkError) as exc:
        yield WorkResult(folder.path / WITHDRAWN, 'failed', str(exc))


def _remove_unfinished_bookkeeping(folder: WorkFolder, budget: Budget) -> Iterator[WorkResult]:
    """Remove what interrupted writes of the folder's own record left. Its writers take the same lock."""
    with os.scandir(folder.path) as children:
        for child in children:
            if budget.spent():
                return
            if not interrupted_write(child.name, folder.bookkeeping):
                continue
            path = folder.path / child.name
            try:
                info = single_file(path, 'publication registry temporary', max_bytes=MAX_REGISTRY_BYTES)
                unlink(path, deadline=budget.deadline)
            except (OSError, WorkError) as exc:
                yield WorkResult(path, 'failed', str(exc))
            else:
                budget.removed(info.st_size)
                yield WorkResult(path, 'removed', 'interrupted directory registration', info.st_size)


def _collect_entry(area: WorkArea, path: Path, budget: Budget) -> WorkResult:
    if STAGED.fullmatch(path.name):
        return outcome_of(path, lambda: _collect_staged(area, path, deadline=budget.deadline))
    return outcome_of(path, lambda: collect_group(area, path, budget))


def _collect_staged(area: WorkArea, path: Path, *, deadline: float, previewed: WorkRemoval | None = None) -> WorkResult:
    """Remove a staged file that no live process leases, and exactly the ``previewed`` one when it is given."""
    with area.folder.publishing(deadline=deadline):
        info = regular_file(path, 'publication file')
        with acquire_lease(path, exclusive=True, create=False):
            if previewed is not None and previewed != _staged_removal(path):
                return WorkResult(path, 'changed', 'publication changed since preview')
        unlink(path, deadline=deadline)
        area.folder.retire(deadline=deadline)
        return WorkResult(path, 'removed', _RELEASED_FILE, info.st_size)


def collect_external(home: Path, *, seconds: float = 2.0) -> tuple[WorkResult, ...]:
    """Collect in the folders outside ``home``, and finish registrations that stopped before their folder existed."""
    inside = WorkFolder(Path(home).resolve())
    try:
        inside.check()
    except FileNotFoundError:
        return ()
    deadline = time.monotonic() + seconds
    results: list[WorkResult] = []
    try:
        with inside.publishing(deadline=deadline):
            registered = read_registry(inside.path, inside.home)
        for name, identity in registered.items():
            if time.monotonic() >= deadline:
                results.append(WorkResult(inside.path, 'deferred', 'publication collection budget exhausted'))
                break
            area = WorkArea.outside(inside.home, Path(name), identity=None if identity is None else tuple(identity))
            results.extend(_collect_registered(area, identity, deadline))
    except (OSError, WorkError, LockHeldError) as exc:
        results.append(WorkResult(inside.path, 'failed', str(exc)))
    return tuple(results)


def _collect_registered(area: WorkArea, identity: list[int] | None, deadline: float) -> tuple[WorkResult, ...]:
    """Settle one registered folder, keeping what was removed when giving up the folder itself fails."""
    results: list[WorkResult] = []
    try:
        with area.folder.held(deadline=deadline):
            if area.folder.registered(deadline=deadline) != identity:
                return ()
            if area.folder.settle(identity, deadline=deadline):
                return (WorkResult(area.root, 'removed', 'empty interrupted publication registration'),)
        results.extend(collect_area(area, seconds=max(0.0, deadline - time.monotonic())))
        with area.folder.held(deadline=deadline):
            if file_probe.path_exists(area.root):
                area.folder.check()
                area.folder.retire(deadline=deadline)
    except LockHeldError:
        results.append(WorkResult(area.root, 'deferred', 'publication work is active'))
    except (OSError, WorkError) as exc:
        results.append(WorkResult(area.root, 'failed', str(exc)))
    if any(result.status == 'failed' for result in results) and _changed_hands(area, identity, deadline):
        results = [result for result in results if result.status != 'failed']
    return tuple(results)


def _changed_hands(area: WorkArea, identity: list[int] | None, deadline: float) -> bool:
    """Whether another process removed or remade the folder during this pass. The next pass judges what is there now."""
    try:
        return area.folder.registered(deadline=deadline) != identity
    except (OSError, WorkError, LockHeldError):
        return False


def preview(home: Path) -> tuple[list[WorkRemoval], list[WorkResult]]:
    """What a cleanup would remove, and each folder that could not be inspected. Nothing is locked or changed."""
    inside = WorkArea(home)
    areas, uninspected = [inside], []
    try:
        areas.extend(inside.external_areas())
    except (OSError, WorkError) as exc:
        uninspected.append(WorkResult(inside.root, 'failed', f'publication inspection: {exc}'))
    removals = []
    for area in areas:
        try:
            removals.extend(preview_area(area))
        except TimeoutError as exc:
            uninspected.append(WorkResult(area.root, 'deferred', f'work inspection: {exc}'))
        except (OSError, WorkError) as exc:
            uninspected.append(WorkResult(area.root, 'failed', f'work inspection: {exc}'))
    return removals, uninspected


def preview_area(area: WorkArea) -> tuple[WorkRemoval, ...]:
    """The release decisions in one folder."""
    try:
        area.folder.check()
    except FileNotFoundError:
        return ()
    removals = []
    for name in sorted(_next_names(area.folder)):
        removal = _planned(area, area.root / name)
        if removal is not None:
            removals.append(removal)
        if len(removals) >= _PREVIEWED_GROUPS:
            break
    return tuple(removals)


def _planned(area: WorkArea, path: Path) -> WorkRemoval | None:
    """The removal that a cleanup would make now. None when somebody uses the entry or something depends on it."""
    staged = STAGED.fullmatch(path.name) is not None
    try:
        if exclusive_lock_held(path if staged else path / LEASE_LOCK):
            return None
        if staged:
            return _staged_removal(path)
        record = read_record(path, area.home)
        return _group_removal(path, record) if record['state'] == 'ready' else None
    except FileNotFoundError:
        return None  # Gone since it was listed, or left by a creation or a removal that stopped halfway.
    except (OSError, WorkError) as exc:
        raise WorkError(f"{'publication' if staged else 'work'} could not be inspected: {path}: {exc}") from exc


def _group_removal(path: Path, record: dict) -> WorkRemoval:
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode('utf-8')).hexdigest()
    return WorkRemoval(path, record['reason'], (*directory_identity(path), digest))


def _staged_removal(path: Path) -> WorkRemoval:
    info = regular_file(path, 'publication file')
    return WorkRemoval(path, _RELEASED_FILE,
                       (info.st_dev, info.st_ino, f'{info.st_size}:{info.st_mtime_ns}:{sha256_file(path)}'))


def remove(home: Path, previewed: WorkRemoval) -> WorkResult:
    """Apply exactly a previewed release decision under its lifetime lease."""
    return outcome_of(previewed.path, lambda: _remove(WorkArea(home), previewed))


def _remove(inside: WorkArea, previewed: WorkRemoval) -> WorkResult:
    path, budget = previewed.path, Budget.for_group()
    area = inside if path.parent == inside.root else next(
        (area for area in inside.external_areas() if area.root == path.parent), None)
    if area is None:
        return WorkResult(path, 'changed', 'publication boundary is no longer registered')
    if STAGED.fullmatch(path.name):
        return _collect_staged(area, path, deadline=budget.deadline, previewed=previewed)
    if not GROUP.fullmatch(path.name):
        return WorkResult(path, 'changed', 'group is outside the owned work area')
    return _remove_group(area, previewed, budget)


def _remove_group(area: WorkArea, previewed: WorkRemoval, budget: Budget) -> WorkResult:
    path = previewed.path
    with area.folder.allocating(deadline=budget.deadline):
        with area.folder.lease(path.name):
            record = read_record(path, area.home)
            if _group_removal(path, record) != previewed:
                return WorkResult(path, 'changed', 'work changed since preview')
            group = WorkGroup(area, path, record)
            drained = group.drain(budget)
        return retire(area, path, group.identity, drained, deadline=budget.deadline)


__all__ = ['collect', 'collect_area', 'collect_external', 'preview', 'preview_area', 'remove']
