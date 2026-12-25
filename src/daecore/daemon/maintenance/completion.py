"""Durable proof and domain-owned cleanup after verified maintenance."""
from __future__ import annotations

import heapq
import os
import stat
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publish_bytes
from daecore._exclusive_lock import LockHeldError
from daecore.daemon.maintenance.manifest import MaintenanceManifestError, read_maintenance_manifest
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.operation_files.results import WorkError, WorkResult
from daecore.operation_files.work_area import WorkArea
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect
from daecore.operations.recovery import recovery_work_releaser
from daecore.relay_support.protocol import is_lower_hex

MAINTENANCE_RELEASE_KIND = 'maintenance-release'
_CLEANUP_PAGE_SIZE = 128
_CLEANUP_PHASE_SECONDS = 2.0
_CLEANUP_CURSOR_MAX_BYTES = 8192


def read_completed_work(group):
    """Validate the exact retired manifest while its work lease is held."""
    info = group.payload.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 1024 * 1024):
        raise WorkError('completed maintenance record was replaced or is unreadable')
    try:
        manifest = read_maintenance_manifest(group.payload)
    except MaintenanceManifestError as exc:
        raise WorkError(f'completed maintenance evidence is unreadable: {exc}') from exc
    if (manifest is None or manifest.phase is not MaintenancePhase.REOPENING
            or manifest.reopen_verification_sha256 is None
            or group.path.name != f'{MAINTENANCE_RELEASE_KIND}-{manifest.operation_id}'
            or group.reference != manifest.operation_journal_id):
        raise WorkError('completed maintenance record does not match its work owner')
    return manifest


@contextmanager
def open_completed_work(home: Path, *, operation_id: str, journal_id: str):
    """Join one exact operation in its registered physical publication area."""
    if not is_lower_hex(operation_id, 32) or not is_lower_hex(journal_id, 32):
        raise WorkError('completed maintenance identity is invalid')
    owner = WorkArea(home)
    candidates = [(area, area.root / f'{MAINTENANCE_RELEASE_KIND}-{operation_id}')
                  for area in (owner, *owner.external_areas())]
    found = [(area, path) for area, path in candidates if file_probe.path_exists(path, follow_symlinks=False)]
    if len(found) != 1:
        raise WorkError('the exact maintenance completion proof is unavailable or ambiguous')
    area, path = found[0]
    with area.open(path, timeout=0) as group:
        manifest = read_completed_work(group)
        if manifest.operation_id != operation_id or manifest.operation_journal_id != journal_id:
            raise WorkError('maintenance completion belongs to another operation')
        yield group, manifest


def release_completed_work(home: Path, group) -> tuple[WorkResult, ...]:
    """Use the retired manifest as proof; absence alone releases no snapshot."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    try:
        manifest = read_completed_work(group)
    except FileNotFoundError:
        group.release(reason='interrupted completion created no release proof')
        return ()
    release = recovery_work_releaser(manifest.operation_type, manifest.operation_journal_kind)
    if release is None:
        return (WorkResult(group.path, 'retained', 'the completed operation needs its cleanup owner'),)
    results = tuple(release(home, manifest))
    if not all(isinstance(item, WorkResult) for item in results):
        raise WorkError('operation cleanup returned an invalid result')
    if all(item.status in {'removed', 'absent'} for item in results):
        group.release(reason='completed maintenance has no remaining recovery copies')
    return results


def settle_retained_imports(home: Path) -> None:
    """Finish sealed jobs against their own terminal proofs before restore supersedes them."""
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.paths import IMPORT_WORK_KIND

    for reference in WorkArea(home).retained_references(IMPORT_WORK_KIND, deadline=time.monotonic() + 5):
        operation, separator, journal = reference.partition('/')
        if not separator:
            raise WorkError('the retained import has no maintenance completion binding')
        with open_completed_work(home, operation_id=operation, journal_id=journal) as (group, completion):
            if completion.operation_type != INTERNAL_OPERATION_TYPES['memory-import-publication']:
                raise WorkError('the completion proof belongs to another operation')
            for result in release_completed_work(home, group):
                if result.status not in {'absent', 'removed'}:
                    raise WorkError(result.reason)


def _require_work_root(root: Path) -> None:
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise WorkError('maintenance work root is linked or not a directory')


def _names_completed_work(name: str) -> bool:
    prefix = f'{MAINTENANCE_RELEASE_KIND}-'
    return name.startswith(prefix) and is_lower_hex(name.removeprefix(prefix), 32)


class _CompletedWorkPass:
    """One bounded cleanup pass, resuming after the last operation the previous pass reached.

    Every outcome lands in ``results``, so a failure stays with its own path
    and the pass carries on to the next.
    """

    def __init__(self, owner: WorkArea) -> None:
        self.owner = owner
        self.cursor_path = owner.root / '.maintenance-release-cursor'
        self.results: list[WorkResult] = []

    def run(self) -> tuple[WorkResult, ...]:
        after = self._read_cursor()
        census = self._census(self._areas(), deadline=time.monotonic() + _CLEANUP_PHASE_SECONDS)
        page = heapq.nsmallest(
            _CLEANUP_PAGE_SIZE + 1, census, key=lambda item: (str(item[1]) <= after, str(item[1])),
        )
        visited = self._release(page[:_CLEANUP_PAGE_SIZE])
        if len(page) > _CLEANUP_PAGE_SIZE:
            self.results.append(WorkResult(self.owner.root, 'deferred', 'more completed operations await cleanup'))
        if visited is not None:
            self._advance_cursor(visited)
        return tuple(self.results)

    def _read_cursor(self) -> str:
        try:
            info = self.cursor_path.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400
                    or info.st_size > _CLEANUP_CURSOR_MAX_BYTES):
                raise WorkError('maintenance cleanup cursor was replaced')
            return self.cursor_path.read_text(encoding='utf-8')
        except FileNotFoundError:
            return ''
        except (OSError, UnicodeError, WorkError) as exc:
            self.results.append(
                WorkResult(self.cursor_path, 'deferred', f'maintenance cleanup cursor unavailable: {exc}'),
            )
            return ''

    def _areas(self) -> tuple[WorkArea, ...]:
        try:
            return (self.owner, *self.owner.external_areas())
        except (OSError, WorkError) as exc:
            self.results.append(
                WorkResult(self.owner.root, 'failed', f'external maintenance work could not be inspected: {exc}'),
            )
            return (self.owner,)

    def _census(self, areas: Iterable[WorkArea], *, deadline: float) -> Iterator[tuple[WorkArea, Path]]:
        for area in areas:
            try:
                _require_work_root(area.root)
                with os.scandir(area.root) as children:
                    for child in children:
                        if time.monotonic() >= deadline:
                            self.results.append(
                                WorkResult(area.root, 'deferred', 'maintenance cleanup census budget exhausted'),
                            )
                            return
                        if _names_completed_work(child.name):
                            yield area, area.root / child.name
            except FileNotFoundError:
                continue
            except (OSError, WorkError) as exc:
                self.results.append(WorkResult(area.root, 'failed', str(exc)))

    def _release(self, page: Iterable[tuple[WorkArea, Path]]) -> Path | None:
        """Release what the budget allows; returns the last operation reached."""
        deadline = time.monotonic() + _CLEANUP_PHASE_SECONDS
        visited = None
        for area, path in page:
            if time.monotonic() >= deadline:
                self.results.append(WorkResult(path, 'deferred', 'maintenance cleanup budget exhausted'))
                break
            visited = path
            self._release_one(area, path, deadline=deadline)
        return visited

    def _release_one(self, area: WorkArea, path: Path, *, deadline: float) -> None:
        try:
            if area.retention(path) == 'ready':
                self.results.append(area.collect_released(path, seconds=max(0, deadline - time.monotonic())))
                return
            with area.open(path, timeout=0) as group:
                self.results.extend(release_completed_work(self.owner.home, group))
            if group.cleanup is not None:
                self.results.append(group.cleanup)
        except FileNotFoundError:
            self.results.append(WorkResult(path, 'absent', 'completed work was already removed'))
        except LockHeldError:
            self.results.append(WorkResult(path, 'deferred', 'the completed operation still has a live owner'))
        except Exception as exc:  # noqa: BLE001 - one failed path is reported and the rest continue
            self.results.append(WorkResult(path, 'failed', str(exc)))

    def _advance_cursor(self, visited: Path) -> None:
        try:
            publish_bytes(self.cursor_path, str(visited).encode('utf-8'), owner_home=self.owner.home)
        except OSError as exc:
            self.results.append(
                WorkResult(self.cursor_path, 'deferred', f'maintenance cleanup cursor pending: {exc}'),
            )


def collect_completed_operation_work(home: Path) -> tuple[WorkResult, ...]:
    """Retry completed owners independently, with a bounded rotating census."""
    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    owner = WorkArea(home)
    try:
        _require_work_root(owner.root)
    except FileNotFoundError:
        return ()
    except (OSError, WorkError) as exc:
        return (WorkResult(owner.root, 'failed', str(exc)),)
    return _CompletedWorkPass(owner).run()


__all__ = [
    'MAINTENANCE_RELEASE_KIND',
    'collect_completed_operation_work',
    'open_completed_work',
    'read_completed_work',
    'release_completed_work',
    'settle_retained_imports',
]
