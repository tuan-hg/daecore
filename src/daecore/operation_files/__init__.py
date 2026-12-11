"""Leased, disposable operation files with bounded, restartable removal.

Domain owners decide when a dependency ends. This module never interprets a
journal, expires a recovery copy, or follows a recorded path outside a group.
A permanent allocation guard prevents new group handles while a collector
closes and removes the group's final lease file. Separate publication coordination
keeps state writes independent of operation deletion and inventory. Fixed control
files outlive the groups; there is no growing registry of detached lock files.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import heapq
import json
import os
import stat
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import replace
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import (
    LockHeldError,
    acquire_lease,
    exclusive_lock_held,
)
from daecore.file_hash import sha256_file
from daecore.private_files import control_directory, open_private

from ._coordination import _WorkRoot
from ._files import PreimageChanged as PreimageChanged
from ._files import (
    _Budget,
    _directory_identity,
    _linked,
    _regular_identity,
    _remove_payload,
    _rmdir,
    remove_file,
    replace_file,
    sync_parent,
)
from ._files import require_preimage as require_preimage
from ._files import windows_sharing_error as windows_sharing_error
from ._records import (
    _ATOMIC,
    _CONTROL,
    _GROUP,
    _MAX_CONTROL_BYTES,
    _MAX_GROUPS,
    _PUBLICATION_OWNER,
    _PUBLICATIONS,
    _WORK_SCHEMA_VERSION,
    _control_temporary,
    publication_name,
    read_publications,
    read_record,
    validate_record,
    write_publications,
    write_record,
)
from ._records import WORK_KINDS as WORK_KINDS
from ._types import Retention, WorkError, WorkRemoval, WorkResult


class WorkGroup:
    """One live lease. The payload path is valid only while this lease is held."""

    def __init__(self, area: WorkArea, path: Path, record: dict):
        self.area = area
        self.path = path
        self.payload = path / "payload"
        self._record = record
        self._identity = _directory_identity(path)
        self._held = True
        self.cleanup: WorkResult | None = None

    @property
    def reference(self) -> str | None:
        """The owner's recovery reference, read within this live lease."""
        return self._validate()['reference']

    @property
    def reason(self) -> str:
        """The owner's recorded retention reason, under this live lease."""
        return self._validate()['reason']

    def payload_for(self, kind: str) -> Path:
        """Resolve the recorded payload only while this group holds the requested kind of work."""
        record = self._validate()
        if record['kind'] != kind:
            raise WorkError(f'expected {kind} work')
        return self.path / record['payload']

    def _validate(self) -> dict:
        if not self._held:
            raise WorkError("work lease is no longer held")
        self.area._check_root()
        if _directory_identity(self.path) != self._identity:
            raise WorkError("work group identity changed")
        current = read_record(self.path, self.area.home)
        if current != self._record:
            raise WorkError("work retention changed outside its lease")
        return current

    def retain(
        self,
        state: Retention,
        *,
        reason: str,
        reference: str | None = None,
        deadline: float | None = None,
    ) -> None:
        """Record the owner's decision; a deadline never releases a dependency."""
        current = self._validate()
        updated = {
            **current,
            "state": state,
            "reason": reason,
            "reference": reference,
            "deadline": deadline,
        }
        validate_record(self.path, updated, self.area.home)
        write_record(self.path, updated)
        self._record = updated

    def release(self, *, reason: str = "the final dependency was released") -> None:
        self.retain("ready", reason=reason)

    def _remove(self, budget: _Budget) -> WorkResult:
        before = budget.bytes_removed
        before_entries = budget.entries_removed
        try:
            current = self._validate()
            if current["state"] != "ready":
                return WorkResult(self.path, "retained", current["reason"])
            allowed = {"payload", _CONTROL, ".lease.lock", ".owner.lock"}
            with os.scandir(self.path) as children:
                for count, child in enumerate(children):
                    if count >= 16:
                        return WorkResult(
                            self.path, "retained", "too many files outside the payload"
                        )
                    if child.name not in allowed and not _control_temporary(Path(child.name)):
                        return WorkResult(self.path, "retained", "unknown file outside the payload")
            complete, removed = _remove_payload(self.payload, budget)
            if not complete:
                return WorkResult(self.path, "deferred", "removal budget exhausted", removed,
                                  entries_removed=budget.entries_removed - before_entries)
            self._validate()
            with os.scandir(self.path) as children:
                for child in children:
                    path = self.path / child.name
                    if _control_temporary(path):
                        info = path.lstat()
                        if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            raise WorkError("control temporary was replaced or linked")
                        path.unlink()
            (self.path / _CONTROL).unlink()
            return WorkResult(self.path, "removed", current["reason"], removed,
                              entries_removed=budget.entries_removed - before_entries)
        except FileNotFoundError:
            return WorkResult(
                self.path, "changed", "work changed during removal", budget.bytes_removed - before,
                entries_removed=budget.entries_removed - before_entries,
            )
        except (OSError, WorkError) as exc:
            return WorkResult(self.path, "failed", str(exc), budget.bytes_removed - before,
                              entries_removed=budget.entries_removed - before_entries)


class _PublicationFile:
    """A leased byte stream whose final move stays protected from collection."""

    def __init__(self, area, path, handle, dependencies):
        self.area, self.path, self.handle = area, path, handle
        self.dependencies = dependencies
        self.attempted = False
        self.published = None
        info = os.fstat(handle.fileno())
        self.identity = (info.st_dev, info.st_ino)

    def write(self, payload: bytes) -> None:
        self.handle.write(payload)
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def publish_new(self, destinations: Iterable[Path]) -> Path | None:
        """Fsync this stream and publish it under the first available name.

        Each attempt uses the filesystem's no-replace operation. A collision
        reuses the same complete staged file, even across competing writers.
        """
        self.handle.flush()
        os.fsync(self.handle.fileno())
        with self.publication() as path:
            try:
                with control_directory(path.parent, trusted=True) as source_parent:
                    for candidate in destinations:
                        destination = Path(candidate).absolute()
                        with control_directory(destination.parent) as parent:
                            try:
                                if os.name == 'nt':
                                    os.rename(path, destination)
                                else:
                                    os.link(path.name, destination.name, src_dir_fd=source_parent,
                                            dst_dir_fd=parent, follow_symlinks=False)
                            except FileExistsError:
                                continue
                            except OSError as exc:
                                if os.name != 'nt' and exc.errno in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS}:
                                    raise OSError(
                                        exc.errno, 'filesystem supports neither hard-link publication nor an atomic no-replace rename',
                                    ) from exc
                                raise
                            # FAT can assign a different file index at the published name.
                            self.published = destination, destination.lstat()
                            sync_parent(destination)
                            return destination
                return None
            finally:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)

    def withdraw_published(self, *, sha256: str) -> None:
        """Withdraw this stream after a failed handoff, preserving a replacement at its name."""
        self.area.withdraw_if_unchanged(*self.published, sha256=sha256)

    def discard(self, *, timeout: float = 10.0) -> None:
        """Remove this unpublished file now, for bytes that must not outlive their use.

        Leaving the context does not promise that: its cleanup waits for no one, so
        that writes stay independent, and leaves a busy file for collection. This
        waits for its turn and raises if the file cannot be removed.
        """
        started = time.monotonic()
        with self.publication(timeout=timeout) as path:
            remove_file(path, timeout=max(0.0, timeout - (time.monotonic() - started)))

    @contextlib.contextmanager
    def publication(self, *, timeout: float = 10.0):
        deadline = time.monotonic() + max(0.0, timeout)
        with self.area._publication_guard(deadline=deadline):
            if _regular_identity(self.path) != self.identity:
                raise WorkError('publication file identity changed')
            self.dependencies.close()
            self.attempted = True
            try:
                yield self.path
            finally:
                with contextlib.suppress(OSError, WorkError, LockHeldError):
                    if not file_probe.path_exists(self.path):
                        # Successful publication is already acknowledged. A
                        # busy local registry only defers empty-root cleanup.
                        self.area._retire_publication_root(deadline=time.monotonic())


class WorkArea(_WorkRoot):
    """Allocate common-lifetime groups directly below a trusted home/work root.

    An explicit root is only for an owning producer's same-volume publication
    boundary. Collectors must obtain that root from the owner, never from a
    group record. Existing resumable operations retain their original paths.
    """

    _publication_name = staticmethod(publication_name)


    @classmethod
    def for_publication(cls, home: Path, destination: Path, *, in_destination: bool = False) -> WorkArea:
        """Select a same-volume work area. File exports stage in the destination folder."""
        home = Path(home).absolute()
        destination = Path(destination).parent.resolve() / Path(destination).name
        # An absent home can be normal for an empty explicit checkpoint. Its
        # nearest existing parent still identifies the target volume.
        ancestor = home
        while not file_probe.path_exists(ancestor):
            if ancestor.parent == ancestor:
                raise WorkError(f"home volume is unavailable: {home.anchor}")
            ancestor = ancestor.parent
        home = home.resolve()
        if not in_destination and ancestor.stat().st_dev == destination.parent.stat().st_dev:
            return cls(home)
        return cls(home, root=destination.parent / cls._publication_name(home))


    def withdraw_if_unchanged(self, destination: Path, original: os.stat_result, *, sha256: str,
                              on_bytes: Callable[[int, int], None] | None = None) -> bool:
        """Withdraw the observed directory entry only if its held bytes still match."""
        from daecore.file_read import FileChangedError

        def matches_metadata(info):
            return original.st_size == info.st_size and original.st_mtime_ns == info.st_mtime_ns

        area = WorkArea.for_publication(self.home, destination, in_destination=True)
        with control_directory(destination.parent) as parent:
            name = destination if os.name == 'nt' else destination.name
            try:
                current = os.stat(name, dir_fd=parent, follow_symlinks=False)
                if not os.path.samestat(original, current) or not matches_metadata(current):
                    return False
            except FileNotFoundError:
                return False
            # Move into our guarded directory before unlinking. A last-moment
            # replacement must survive the interval between inspection and rename.
            with area._publication_guard(create=True):
                holding = area.root / '.withdrawn'
                area._restore_withdrawal(holding)
                holding.mkdir(mode=0o700)
                sync_parent(holding)
                held = holding / destination.name
                try:
                    try:
                        os.rename(name, held, src_dir_fd=parent)
                    except FileNotFoundError:
                        return False
                    sync_parent(held)
                    sync_parent(destination)
                    if not matches_metadata(held.lstat()):
                        return False
                    require_preimage(held, sha256, on_bytes=on_bytes)
                    held.unlink()
                    return True
                except (PreimageChanged, FileChangedError):
                    return False
                finally:
                    area._restore_withdrawal(holding)
                    with contextlib.suppress(OSError, WorkError, LockHeldError):
                        area._retire_publication_root(deadline=time.monotonic())

    def _restore_withdrawal(self, holding: Path) -> None:
        """Under the publication guard, return an interrupted withdrawal to its original name."""
        try:
            _directory_identity(holding)
        except FileNotFoundError:
            return
        with os.scandir(holding) as children:
            entry = next(children, None)
            if next(children, None) is not None:
                raise WorkError(f'unexpected files in the withdrawal directory: {holding}')
        if entry is not None:
            held = holding / entry.name
            destination = self.root.parent / entry.name
            try:
                with control_directory(destination.parent) as parent:
                    if os.name == 'nt':
                        os.rename(held, destination)
                    else:
                        try:
                            os.link(held, destination.name, dst_dir_fd=parent, follow_symlinks=False)
                        except FileExistsError:
                            # A previous restore may have linked the file and then stopped.
                            current = os.stat(destination.name, dir_fd=parent, follow_symlinks=False)
                            if not os.path.samestat(current, held.lstat()):
                                raise
                        held.unlink()
                sync_parent(destination)
            except OSError as exc:
                raise WorkError(f'the export file was preserved at {held}') from exc
        holding.rmdir()
        sync_parent(holding)

    def publication_areas(self, *, budget=None) -> tuple[WorkArea, ...]:
        """Read only the exact external boundaries registered by publishers."""
        coordinator = WorkArea(self.home)
        try:
            if budget is not None:
                budget.require_directory(coordinator.root)
            coordinator._check_root()
        except FileNotFoundError:
            return ()
        areas = []
        read_metadata = None if budget is None else lambda path: budget.read_bytes(path, max_bytes=65536)
        for name, identity in read_publications(coordinator.root, coordinator.home, read_metadata=read_metadata).items():
            if budget is not None:
                budget.check()
                budget.remaining -= 1
            if identity is not None:
                area = WorkArea(self.home, root=Path(name))
                area._root_identity = tuple(identity)
                if budget is not None:
                    try:
                        budget.require_directory(area.root)
                        area._check_root()
                    except (OSError, WorkError) as exc:
                        budget.note(f'{area.root}: external work ownership unavailable ({exc})')
                        continue
                areas.append(area)
            elif budget is not None:
                budget.note(f'{name}: external work registration is incomplete; this root was not inspected.')
        return tuple(areas)

    def require_relocation_ready(self) -> None:
        """Read-only refusal unless this home has only idle work bookkeeping.

        Relocation must recheck this after excluding operations and stopping
        workers. Work records and nonempty external registries do not migrate.
        """
        if self.root != self.home / 'work':
            raise WorkError('relocation must inspect the home work area')
        try:
            self._check_root()
        except FileNotFoundError:
            return
        if read_publications(self.root, self.home):
            raise WorkError('external work still belongs to this home')
        self._cursor()
        locks = {'.allocation.lock', '.publication.lock'}
        with os.scandir(self.root) as children:
            for child in children:
                path = Path(child.path)
                if child.name not in {*locks, '.cursor', _PUBLICATIONS}:
                    raise WorkError(f'unfinished or unknown work remains at {path}')
                # Windows directory-entry metadata does not supply a reliable
                # link count; inspect the file itself for the ownership check.
                info = path.lstat()
                if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise WorkError(f'work bookkeeping was replaced or linked: {path}')
                if child.name in locks and exclusive_lock_held(path):
                    raise WorkError('another operation still holds the work area')
        self._check_root()


    def _collect_publication(self, coordinator, name, identity, deadline) -> tuple[WorkResult, ...]:
        """Settle one registered root, retaining completed removals when retirement fails."""
        results = []
        try:
            with self._external_guard(deadline=deadline):
                with coordinator._guard(deadline=deadline, publication=True):
                    current = read_publications(coordinator.root, coordinator.home)
                if current.get(name) != identity or name not in current:
                    return tuple(results)
                if not file_probe.path_exists(self.root) or identity is None:
                    if file_probe.path_exists(self.root):
                        _directory_identity(self.root)
                        if next(self.root.iterdir(), None) is not None:
                            self._register_publication(coordinator, deadline=deadline)
                        else:
                            self.root.rmdir()  # No ownership proof permits descent.
                    if not file_probe.path_exists(self.root):
                        with coordinator._guard(deadline=deadline, publication=True):
                            current = read_publications(coordinator.root, coordinator.home)
                            current.pop(name, None)
                            write_publications(coordinator.root, coordinator.home, current)
                        results.append(WorkResult(self.root, 'removed', 'empty interrupted publication registration'))
                        return tuple(results)
            results.extend(self.collect(seconds=max(0.0, deadline - time.monotonic())))
            with self._external_guard(deadline=deadline):
                if file_probe.path_exists(self.root):
                    self._check_root()
                    self._retire_publication_root(deadline=deadline)
        except LockHeldError:
            results.append(WorkResult(self.root, 'deferred', 'publication work is active'))
        except (OSError, WorkError) as exc:
            results.append(WorkResult(self.root, 'failed', str(exc)))
        return tuple(results)

    def collect_publications(self, *, seconds: float = 2.0) -> tuple[WorkResult, ...]:
        """Finish external work and registration interrupted before allocation."""
        coordinator = WorkArea(self.home)
        try:
            coordinator._check_root()
        except FileNotFoundError:
            return ()
        deadline = time.monotonic() + seconds
        results = []
        try:
            with coordinator._guard(deadline=deadline, publication=True):
                roots = read_publications(coordinator.root, coordinator.home)
            for name, identity in roots.items():
                if time.monotonic() >= deadline:
                    results.append(WorkResult(coordinator.root, 'deferred', 'publication collection budget exhausted'))
                    break
                area = WorkArea(self.home, root=Path(name))
                area._root_identity = tuple(identity) if identity is not None else None
                results.extend(area._collect_publication(coordinator, name, identity, deadline))
        except (OSError, WorkError, LockHeldError) as exc:
            results.append(WorkResult(coordinator.root, 'failed', str(exc)))
        return tuple(results)


    @contextlib.contextmanager
    def atomic_file(self, *, mode: int = 0o600, readers=()):
        """Stage one leased file without scanning or allocating an operation.

        Its generated name in the registered root is the complete control
        record: always disposable once its exclusive writer lease is gone.
        The caller owns publication, acknowledgement, and any remaining temp
        after entering publication(). Collection can retry that exact file.
        """
        if self.root == self.home / 'work':
            self._ensure_root()
        path = self.root / f'atomic-file-{uuid.uuid4().hex}.tmp'
        with contextlib.ExitStack() as dependencies:
            staged = None
            created_identity = None
            try:
                with self._publication_guard(create=True):
                    fd = open_private(path, mode=mode, readers=readers, read_write=True)
                    try:
                        if os.name != 'nt':
                            # Publication mode is explicit, including preserved
                            # executable/group bits; process umask must not alter it.
                            os.fchmod(fd, mode)
                        info = os.fstat(fd)
                    except BaseException:
                        os.close(fd)
                        raise
                    created_identity = (info.st_dev, info.st_ino)
                    handle = dependencies.enter_context(acquire_lease(
                        path, exclusive=True, create=False, descriptor=fd,
                    ))
                staged = _PublicationFile(self, path, handle, dependencies)
                yield staged
            finally:
                try:
                    if staged is None or not staged.attempted:
                        deadline = time.monotonic()
                        with self._publication_guard(deadline=deadline):
                            dependencies.close()
                            if created_identity is not None and _regular_identity(path) == created_identity:
                                path.unlink()
                            self._retire_publication_root(deadline=deadline)
                except (OSError, WorkError, LockHeldError):
                    pass

    def publish_bytes(self, destination: Path, payload: bytes, *, overwrite: bool = True, mode: int = 0o600,
                      replaces: str | None = None, readers=()) -> bool:
        """Publish one leased file independently of operation allocation.

        ``replaces`` publishes only over a destination that still holds bytes
        with that SHA-256 (see :func:`replace_file`).
        """
        if replaces is not None and not overwrite:
            raise ValueError('a publication that must not overwrite cannot replace an expected file')
        destination = Path(destination).absolute()
        with self.atomic_file(mode=mode, readers=readers) as staged:
            if not overwrite:
                staged.handle.write(payload)
                return staged.publish_new((destination,)) is not None
            staged.write(payload)
            with staged.publication() as path:
                try:
                    replace_file(path, destination, replaces=replaces)
                    sync_parent(destination)
                    return True
                finally:
                    with contextlib.suppress(OSError):
                        path.unlink(missing_ok=True)

    def _atomic_removal(self, path: Path) -> WorkRemoval:
        info = path.lstat()
        if _linked(info) or not stat.S_ISREG(info.st_mode):
            raise WorkError('publication file was replaced or linked')
        return WorkRemoval(path, 'released publication work', (
            info.st_dev, info.st_ino, f'{info.st_size}:{info.st_mtime_ns}:{sha256_file(path)}',
        ))

    def _remove_atomic(self, path: Path, candidate: WorkRemoval | None = None,
                       *, deadline: float | None = None) -> WorkResult:
        """The caller holds publication coordination until the file is unlinked."""
        info = path.lstat()
        if _linked(info) or not stat.S_ISREG(info.st_mode):
            raise WorkError('publication file was replaced or linked')
        with acquire_lease(path, exclusive=True, create=False):
            if candidate is not None and candidate != self._atomic_removal(path):
                return WorkResult(path, 'changed', 'publication changed since preview')
        path.unlink()
        self._retire_publication_root(deadline=deadline)
        return WorkResult(path, 'removed', 'released publication work', info.st_size)

    def _entries(self, *, after: str = '', deadline: float | None = None,
                 publications: bool = True) -> list[str]:
        """Select a bounded page without making excess inventory uncollectable.

        The cursor orders the selection before truncation, so retained early
        names cannot hide later groups on subsequent collection passes.
        """
        end = time.monotonic() + 2.0 if deadline is None else deadline
        with os.scandir(self.root) as children:
            def names():
                for child in children:
                    if time.monotonic() >= end:
                        raise TimeoutError('work inventory exceeded its time budget; cleanup remains pending')
                    if _GROUP.fullmatch(child.name) or (publications and _ATOMIC.fullmatch(child.name)):
                        yield child.name

            return heapq.nsmallest(_MAX_GROUPS, names(), key=lambda name: (name <= after, name))


    def retained_references(self, kind: str, *, deadline: float) -> set[str]:
        """Read every retained reference of this kind, or refuse an incomplete inventory."""
        if kind not in WORK_KINDS:
            raise WorkError('unknown work kind')
        try:
            self._check_root()
        except FileNotFoundError:
            return set()
        references = set()
        with os.scandir(self.root) as children:
            for child in children:
                if time.monotonic() >= deadline:
                    raise WorkError('the retained work inventory could not finish in time')
                match = _GROUP.fullmatch(child.name)
                if match and match[1] == kind:
                    path = self.root / child.name
                    try:
                        record = read_record(path, self.home)
                    except FileNotFoundError:
                        if file_probe.path_exists(path):
                            raise WorkError('a work group has no retention record') from None
                        continue
                    if record['state'] != 'ready' and record['reference'] is not None:
                        references.add(record['reference'])
        return references

    def retention(self, path: Path) -> Retention:
        """Read the lifetime hint; domain journals still decide disposability."""
        path = Path(path).absolute()
        if path.parent != self.root:
            raise WorkError('work group is outside this area')
        self._check_root()
        return read_record(path, self.home)['state']

    def observe_artifacts(self, budget):
        """Describe existing groups without allocating guards, leases or work."""
        from daecore.artifact_observation import ArtifactObservation, ArtifactVerification

        try:
            self._check_root()
        except FileNotFoundError:
            return
        except (OSError, WorkError) as exc:
            budget.note(f'{self.root}: {exc}')
            return
        bookkeeping = {'.allocation.lock', '.publication.lock', '.cursor', _PUBLICATIONS, _PUBLICATION_OWNER}
        for path in budget.children(self.root):
            if not _GROUP.fullmatch(path.name):
                if path.name in bookkeeping:
                    continue
                staging = bool(_ATOMIC.fullmatch(path.name) or _control_temporary(path))
                yield ArtifactObservation(
                    path=str(path), owner='work', identity=path.name,
                    purpose='Publication staging' if staging else 'Unclassified work artifact',
                    role='publication_staging' if staging else 'unknown',
                    compatibility_reason='Recognized staging name; payload and writer lease are unchecked.' if staging else
                    'The work owner does not recognize this artifact name.',
                    retention_reason='Publication must finish and release its writer lease before collection.' if staging else
                    'Ownership and recovery value are unknown.',
                    cleanup='retained' if staging else 'protected',
                    blockers=() if staging else ('No verified work ownership record.',),
                    next_action='The work owner rechecks the file identity and writer lease before removal.' if staging else
                    'Preserve for explicit ownership review before retirement.',
                )
                continue
            budget.check()
            record = None
            failure = None
            busy = False
            try:
                record = read_record(path, self.home, read_metadata=lambda control: budget.read_bytes(control, max_bytes=_MAX_CONTROL_BYTES))
                busy = (exclusive_lock_held(path / '.lease.lock')
                        or exclusive_lock_held(path / '.owner.lock'))
            except (OSError, WorkError) as exc:
                failure = str(exc)[:4096]
            released = record is not None and record['state'] == 'ready'
            # Released work of any kind is collected; held work needs an owner in this release.
            orphan = (f"No code in this release resumes or releases {record['kind']} work."
                      if record is not None and not released and record['kind'] not in WORK_KINDS else None)
            yield ArtifactObservation(
                path=str(path), owner='work',
                purpose='Work no current owner will release' if orphan else 'Temporary operation files',
                role='orphaned_work' if orphan else record['state'] if record is not None else 'unknown',
                identity=path.name,
                version=str(_WORK_SCHEMA_VERSION) if record is not None else None,
                compatibility='supported' if record is not None else 'unknown',
                compatibility_reason=failure or 'Current work ownership metadata; payload contents are not inspected.',
                verification=ArtifactVerification() if record is None else ArtifactVerification.metadata(
                    'Existing work record ownership, state and observed lease availability.'),
                retention_reason=record['reason'][:4096] if record is not None else 'Ownership is unreadable.',
                cleanup='protected' if failure or not released else 'deferred' if busy else 'eligible',
                blockers=(failure,) if failure else (orphan,) if orphan else (
                    ('A process still holds the work lease.',) if busy else ()),
                next_action=(
                    'The work collector rechecks identity and obtains its exclusive lease before removal.' if released
                    else 'Review what it holds, then remove the folder by hand once nothing needs it.' if orphan
                    else 'Keep until the owning operation releases this dependency.'),
            )

    @contextlib.contextmanager
    def pin(self, kind: str, work_id: str, *, reason: str, exclusive: bool = False,
            timeout: float = 10.0) -> Iterator[None]:
        """Protect an external artifact; exclusive pins exclude every reader."""
        path = self.root / f'{kind}-{work_id}'
        # A final reader can remove the old pin while this caller is joining.
        # Retry that turnover without treating a missing pin as missing data.
        deadline = time.monotonic() + max(0.0, timeout)
        for _attempt in range(3):
            remaining = max(0.0, deadline - time.monotonic())
            context = self._reader(path, pin=True, exclusive=exclusive, timeout=remaining)
            try:
                context.__enter__()
            except FileNotFoundError:
                context = self.allocate(kind, work_id=work_id, reason=reason, exclusive=exclusive,
                                        timeout=max(0.0, deadline - time.monotonic()))
                try:
                    context.__enter__()
                except FileExistsError:
                    continue
            try:
                yield
            finally:
                context.__exit__(None, None, None)
            return
        raise LockHeldError('external readers are changing; retry the operation')

    @contextlib.contextmanager
    def read_payload(self, path: Path, *, timeout: float = 10.0, witness: bool = False,
                     reference: str | None = None) -> Iterator[Path]:
        """Pin a payload. A custody witness may inspect abandoned bytes but must never collect them."""
        with self._reader(path, timeout=timeout, witness=witness, reference=reference) as payload:
            yield payload

    @contextlib.contextmanager
    def _reader(self, path: Path, *, pin: bool = False, exclusive: bool = False, witness: bool = False,
                timeout: float = 10.0, reference: str | None = None) -> Iterator[Path]:
        path = Path(path).absolute()
        if path.parent != self.root or not _GROUP.fullmatch(path.name):
            raise WorkError('reader is outside this work area')
        with self._guard(deadline=time.monotonic() + max(0.0, timeout)):
            lease = self._lease(path.name, exclusive=exclusive)
            lease.__enter__()
            try:
                record = read_record(path, self.home)
                if reference is not None and record['reference'] != reference:
                    raise WorkError('the retained work belongs to another operation')
                if pin:
                    if record['state'] != 'ready' or file_probe.path_exists(path / 'payload'):
                        raise WorkError('external reader bookkeeping has an unexpected dependency')
                elif not witness and record['state'] == 'ready' and not exclusive_lock_held(path / '.owner.lock'):
                    raise WorkError('released work cannot acquire a new reader')
            except BaseException:
                lease.__exit__(None, None, None)
                raise
        try:
            yield path / 'payload'
        finally:
            lease.__exit__(None, None, None)
            # The final reader can finish a release deferred by its writer.
            try:
                # Readers of retained data cannot release it. Nested pins and
                # other live readers also make removal futile; the collector
                # rechecks exclusion if this cheap probe finds no reader.
                if (not witness and self.retention(path) == 'ready'
                        and not exclusive_lock_held(path / '.lease.lock')):
                    self._collect_one(path, _Budget(4096, time.monotonic() + 2.0))
            except (OSError, WorkError, LockHeldError):
                pass  # Scheduled cleanup owns retries and their diagnostics.


    def _removal(self, path: Path, record: dict) -> WorkRemoval:
        identity = _directory_identity(path)
        digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()
        return WorkRemoval(path, record["reason"], (*identity, digest))

    def planned_removals(self, *, max_groups: int = 128) -> tuple[WorkRemoval, ...]:
        """Preview release decisions without creating locks or modifying files."""
        try:
            self._check_root()
        except FileNotFoundError:
            return ()
        candidates = []
        for name in sorted(self._entries()):
            if _ATOMIC.fullmatch(name):
                path = self.root / name
                if not exclusive_lock_held(path):
                    try:
                        candidates.append(self._atomic_removal(path))
                    except (OSError, WorkError) as exc:
                        raise WorkError(f'publication could not be inspected: {path}: {exc}') from exc
                if len(candidates) >= max_groups:
                    break
                continue
            if not _GROUP.fullmatch(name):
                continue
            path = self.root / name
            if exclusive_lock_held(path / '.lease.lock'):
                continue
            try:
                record = read_record(path, self.home)
            except FileNotFoundError:
                # Allocation/deletion residue has no release record to preview.
                continue
            except (OSError, WorkError) as exc:
                raise WorkError(f'work could not be inspected: {path}: {exc}') from exc
            if record["state"] == "ready":
                candidates.append(self._removal(path, record))
            if len(candidates) >= max_groups:
                break
        return tuple(candidates)

    def remove(self, candidate: WorkRemoval) -> WorkResult:
        """Apply exactly a previewed release decision under its lifetime lease."""
        if candidate.path.parent != self.root or not (
            _GROUP.fullmatch(candidate.path.name) or _ATOMIC.fullmatch(candidate.path.name)
        ):
            return WorkResult(candidate.path, "changed", "group is outside the owned work area")
        budget = _Budget(4096, time.monotonic() + 2.0)
        try:
            if _ATOMIC.fullmatch(candidate.path.name):
                with self._publication_guard(deadline=budget.deadline):
                    return self._remove_atomic(candidate.path, candidate, deadline=budget.deadline)
            with self._guard(deadline=budget.deadline):
                lease = self._lease(candidate.path.name)
                with lease:
                    record = read_record(candidate.path, self.home)
                    if self._removal(candidate.path, record) != candidate:
                        return WorkResult(candidate.path, "changed", "work changed since preview")
                    group = WorkGroup(self, candidate.path, record)
                    result = group._remove(budget)
                    group._held = False
                return self._retire(group.path, group._identity, result, deadline=budget.deadline)
        except FileNotFoundError:
            return WorkResult(candidate.path, "absent", "already removed")
        except LockHeldError:
            return WorkResult(candidate.path, "deferred", "an owner or reader holds the lease")
        except (OSError, WorkError) as exc:
            return WorkResult(candidate.path, "failed", str(exc))

    @contextlib.contextmanager
    def allocate(
        self,
        kind: str,
        *,
        state: Retention = "ready",
        reason: str,
        reference: str | None = None,
        deadline: float | None = None,
        work_id: str | None = None,
        replace_released: bool = False,
        cleanup_on_exit: bool = True,
        exclusive: bool = False,
        timeout: float = 10.0,
    ) -> Iterator[WorkGroup]:
        """Allocate an existing unique operation id, or mint one work identity.

        A publisher with an acknowledged durability phase may defer immediate
        cleanup: the scheduler can remove ready work after its lease closes,
        without a second unlink changing that publication's acknowledgement.
        """
        if self.root == self.home / 'work':
            self._ensure_root()
        identity = uuid.uuid4().hex if work_id is None else work_id.replace("-", "")
        path = self.root / f"{kind}-{identity}"
        record = {
            "schema": _WORK_SCHEMA_VERSION,
            "home": str(self.home),
            "kind": kind,
            "id": identity,
            "payload": "payload",
            "state": state,
            "reason": reason,
            "reference": reference,
            "deadline": deadline,
        }
        validate_record(path, record, self.home)
        if replace_released and file_probe.path_exists(path):
            outcome = self._collect_one(path, _Budget(4096, time.monotonic() + 2.0))
            if outcome.status in {'retained', 'deferred'}:
                raise LockHeldError('the previous work still has an owner or dependency')
            if outcome.status not in {'removed', 'absent'}:
                raise WorkError(f'previous work could not be removed: {outcome.reason}')
        with contextlib.ExitStack() as dependencies:
            with self._guard(create=True, deadline=time.monotonic() + max(0.0, timeout)):
                if len(self._entries(publications=False)) >= _MAX_GROUPS:
                    raise WorkError("work area is full; retained work needs its owner")
                path.mkdir(mode=0o700)
                dependencies.enter_context(self._lock(f'{path.name}/.owner.lock'))
                dependencies.enter_context(self._lease(path.name, exclusive=exclusive))
                write_record(path, record)
                group = WorkGroup(self, path, record)
            try:
                yield group
            finally:
                if cleanup_on_exit:
                    self._finish(group, dependencies)
                else:
                    group._held = False

    @contextlib.contextmanager
    def open(self, path: Path, *, timeout: float = 10.0) -> Iterator[WorkGroup]:
        """Join an existing group's lifetime before opening any payload file."""
        path = Path(path).absolute()
        if path.parent != self.root or not _GROUP.fullmatch(path.name):
            raise WorkError("work group is outside this area")
        with contextlib.ExitStack() as dependencies:
            with self._guard(deadline=time.monotonic() + max(0.0, timeout)):
                _directory_identity(path)
                dependencies.enter_context(self._lock(f'{path.name}/.owner.lock'))
                dependencies.enter_context(self._lease(path.name, exclusive=False))
                record = read_record(path, self.home)
                if record["state"] == "ready":
                    raise WorkError("released work cannot acquire a new dependency")
                group = WorkGroup(self, path, record)
            try:
                yield group
            finally:
                self._finish(group, dependencies)

    def _retire(
        self, path: Path, identity: tuple[int, int], result: WorkResult, *, deadline: float | None = None,
    ) -> WorkResult:
        """Remove a drained lease only while the allocation guard excludes openers."""
        if result.status != "removed":
            return result
        try:
            self._check_root()
            if _directory_identity(path) != identity:
                raise WorkError("group changed before final removal")
            owner_path = path / '.owner.lock'
            if file_probe.path_exists(owner_path):
                info = owner_path.lstat()
                if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise WorkError('work owner lock was replaced or linked')
                owner_path.unlink()
            (path / ".lease.lock").unlink()
            _rmdir(path, path.lstat())
            if self.root != self.home / 'work':
                self._retire_publication_root(deadline=deadline)
            return result
        except LockHeldError as exc:
            return replace(result, status='deferred', reason=str(exc))
        except (OSError, WorkError) as exc:
            return replace(result, status='failed', reason=str(exc))

    def _finish(self, group: WorkGroup, dependencies: contextlib.ExitStack) -> None:
        budget = _Budget(4096, time.monotonic() + 2.0)
        try:
            with self._guard(deadline=budget.deadline):
                # No new opener crosses the allocation guard while the owner
                # closes its shared lifetime lease and requests exclusive removal.
                dependencies.close()
                with self._lease(group.path.name):
                    result = group._remove(budget)
                group.cleanup = self._retire(group.path, group._identity, result, deadline=budget.deadline)
        except LockHeldError:
            group.cleanup = WorkResult(group.path, 'deferred', 'a reader still depends on this work')
        except (OSError, WorkError) as exc:
            group.cleanup = WorkResult(group.path, 'failed', str(exc))
        finally:
            group._held = False

    def _remove_contents(self, path: Path, budget: _Budget, *, reference: str | None = None) -> WorkResult:
        """Remove eligible contents while the caller owns the exclusive lease."""
        try:
            record = read_record(path, self.home)
        except FileNotFoundError:
            # Creation publishes the control record before any payload.
            # Deletion removes it only after all payload has gone.
            leftovers = []
            with os.scandir(path) as children:
                for count, child in enumerate(children):
                    if count >= 16:
                        return WorkResult(
                            path, "retained", "unrecorded group needs its owner"
                        )
                    if child.name in {'.lease.lock', '.owner.lock'}:
                        info = (path / child.name).lstat()
                        if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                            raise WorkError('work lock was replaced or linked') from None
                        continue
                    temporary = path / child.name
                    info = temporary.lstat()
                    if (
                        not _control_temporary(temporary)
                        or _linked(info)
                        or not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or info.st_size > _MAX_CONTROL_BYTES
                    ):
                        return WorkResult(
                            path, "retained", "payload has no ownership record"
                        )
                    leftovers.append(temporary)
            for temporary in leftovers:
                temporary.unlink()
            return WorkResult(path, "removed", "empty interrupted allocation")
        if reference is not None and record['reference'] != reference:
            return WorkResult(path, 'changed', 'work belongs to another reference')
        group = WorkGroup(self, path, record)
        result = group._remove(budget)
        group._held = False
        return result

    def _collect_one(self, path: Path, budget: _Budget, *, reference: str | None = None) -> WorkResult:
        if _ATOMIC.fullmatch(path.name):
            with self._publication_guard(deadline=budget.deadline):
                return self._remove_atomic(path, deadline=budget.deadline)
        with self._guard(deadline=budget.deadline):
            identity = _directory_identity(path)
            with self._lease(path.name):
                result = self._remove_contents(path, budget, reference=reference)
            return self._retire(path, identity, result, deadline=budget.deadline)

    def _collect_registry_temporaries(self, budget: _Budget) -> tuple[WorkResult, ...]:
        """Registry publication shares the allocation guard with this sweep."""
        name = _PUBLICATIONS if self.root == self.home / 'work' else _PUBLICATION_OWNER
        results = []
        with os.scandir(self.root) as children:
            for child in children:
                if time.monotonic() >= budget.deadline:
                    break
                if not child.name.startswith('.' + name + '.') or not child.name.endswith('.tmp'):
                    continue
                if not budget.spend():
                    break
                path = self.root / child.name
                try:
                    info = path.lstat()
                    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
                        raise WorkError('publication registry temporary was replaced')
                    path.unlink()
                    results.append(WorkResult(path, 'removed', 'interrupted directory registration', info.st_size))
                except (OSError, WorkError) as exc:
                    results.append(WorkResult(path, 'failed', str(exc)))
        return tuple(results)

    def collect(
        self,
        *,
        max_groups: int = 128,
        max_entries: int = 4096,
        seconds: float = 2.0,
    ) -> tuple[WorkResult, ...]:
        """Bound direct-child scanning and retry released groups after a crash."""
        try:
            self._check_root()
        except FileNotFoundError:
            return ()
        except (OSError, WorkError) as exc:
            return (WorkResult(self.root, "failed", str(exc)),)
        results = []
        budget = _Budget(max_entries, time.monotonic() + seconds)
        try:
            with self._publication_guard(deadline=budget.deadline):
                if self.root != self.home / 'work':
                    holding = self.root / '.withdrawn'
                    try:
                        self._restore_withdrawal(holding)
                    except (OSError, WorkError) as exc:
                        results.append(WorkResult(holding, 'failed', str(exc)))
                results.extend(self._collect_registry_temporaries(budget))
            with self._guard(deadline=budget.deadline):
                names = self._entries(after=self._cursor(), deadline=budget.deadline)
        except LockHeldError:
            return (*results, WorkResult(self.root, 'deferred', 'another operation owns work allocation'))
        except TimeoutError as exc:
            return (*results, WorkResult(self.root, 'deferred', str(exc)))
        except (OSError, WorkError) as exc:
            return (*results, WorkResult(self.root, "failed", str(exc)))
        visited = None
        for name in names[:max_groups]:
            if not budget.spend():
                results.append(WorkResult(self.root, "deferred", "collection budget exhausted"))
                break
            path = self.root / name
            visited = name
            try:
                results.append(self._collect_one(path, budget))
            except FileNotFoundError:
                results.append(WorkResult(path, "absent", "already removed"))
            except LockHeldError:
                results.append(WorkResult(path, "deferred", "an owner or reader holds the lease"))
            except (OSError, WorkError) as exc:
                results.append(WorkResult(path, "failed", str(exc)))
        if visited is not None:
            try:
                # One fairness write per pass, rather than per removed group.
                with self._guard(deadline=budget.deadline):
                    self._cursor(visited)
            except FileNotFoundError:
                pass  # Removing the final external group retired its root.
            except (OSError, WorkError, LockHeldError) as exc:
                results.append(WorkResult(self.root, 'deferred', f'collection cursor pending: {exc}'))
        return tuple(results)

    def collect_released(self, path: Path, *, seconds: float = 2.0, reference: str | None = None) -> WorkResult:
        """Collect one released group, optionally requiring the owner's original reference."""
        path = Path(path).absolute()
        if path.parent != self.root or not _GROUP.fullmatch(path.name):
            return WorkResult(path, 'changed', 'group is outside this work area')
        try:
            return self._collect_one(path, _Budget(4096, time.monotonic() + max(0.0, seconds)), reference=reference)
        except FileNotFoundError:
            return WorkResult(path, 'absent', 'already removed')
        except LockHeldError:
            return WorkResult(path, 'deferred', 'an owner or reader holds the lease')
        except (OSError, WorkError) as exc:
            return WorkResult(path, 'failed', str(exc))
