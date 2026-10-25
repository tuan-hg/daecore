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
import math
import os
import re
import stat
import tempfile
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from daecore import file_probe
from daecore._exclusive_lock import (
    LockHeldError,
    acquire_lease,
    exclusive_lock_held,
)
from daecore.file_hash import sha256_file
from daecore.filesystem_walk import physical_path
from daecore.private_files import control_directory, open_private, restrict_owned_directory

Retention = Literal["resumable", "retained", "ready"]
_WORK_SCHEMA_VERSION = 1
_PUBLICATION_SCHEMA_VERSION = 1
_GROUP = re.compile(r"([a-z][a-z0-9-]{0,31})-([0-9a-f]{32}|[0-9a-f]{64})\Z")
_ATOMIC = re.compile(r'(?:atomic-file|publication-lock)-[0-9a-f]{32}\.tmp\Z')
_CONTROL = "control.json"
_STATES = {"resumable", "retained", "ready"}
_MAX_CONTROL_BYTES = 8192
_MAX_GROUPS = 4096
_PUBLICATIONS = '.publication-roots.json'
_PUBLICATION_OWNER = '.publication-owner.json'
_MAX_PUBLICATION_ROOTS = 64


class WorkError(RuntimeError):
    """A work group cannot prove its ownership or retention state."""


@dataclass(frozen=True)
class WorkResult:
    path: Path
    status: Literal["absent", "retained", "deferred", "changed", "removed", "failed"]
    reason: str
    bytes_removed: int = 0
    kind: str = 'artifact'
    entries_removed: int = 0


@dataclass(frozen=True)
class WorkRemoval:
    """A read-only preview bound to one group and its release decision."""

    path: Path
    reason: str
    identity: tuple[int, int, str]


@dataclass
class _Budget:
    entries: int
    deadline: float
    bytes_removed: int = 0
    entries_removed: int = 0

    def spend(self) -> bool:
        if self.entries <= 0 or time.monotonic() >= self.deadline:
            return False
        self.entries -= 1
        return True


def sync_parent(path: Path) -> None:
    """Best-effort directory sync on platforms that permit directory handles.

    CPython cannot normally open a Windows directory this way, so the durable
    guarantee there is limited to the fsynced file plus atomic replacement.
    """
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    try:
        fd = os.open(path.parent, flags)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)

def _is_transient_replace_error(exc: OSError) -> bool:
    """Return whether a Windows file observer may have briefly blocked replace."""
    if os.name != 'nt':
        return False
    return (
        exc.errno in {errno.EACCES, errno.EPERM, errno.EBUSY}
        or getattr(exc, 'winerror', None) in {5, 32, 33}
    )

class PreimageChanged(OSError):
    """A file no longer holds the bytes a write to it was approved against.

    ``subject`` is ``'existence'`` when the file is gone and ``'content'``
    when its bytes differ.
    """

    def __init__(self, subject: Literal['existence', 'content']):
        super().__init__(f'target {subject} changed before it was written')
        self.subject = subject


def require_preimage(path: Path, sha256: str) -> None:
    """Raise :class:`PreimageChanged` unless ``path`` holds bytes with this SHA-256."""
    path = Path(path).absolute()
    try:
        with control_directory(path.parent) as parent:
            _require_preimage(path, sha256, parent)
    except FileNotFoundError:
        raise PreimageChanged('existence') from None


def _require_preimage(path: Path, sha256: str, parent: int | None) -> None:
    """Compare the same parent entry that the following rename will replace."""
    from daecore.file_read import open_checked_regular

    try:
        with contextlib.ExitStack() as held:
            if os.name == 'nt':
                fd = held.enter_context(open_checked_regular(path))
            else:
                fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                held.callback(os.close, fd)
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode):
                raise PreimageChanged('content')
            digest = hashlib.sha256()
            remaining = before.st_size
            while remaining:
                block = os.read(fd, min(remaining, 64 * 1024))
                if not block:
                    raise PreimageChanged('content')
                digest.update(block)
                remaining -= len(block)
            current = os.stat(path if os.name == 'nt' else path.name, dir_fd=parent, follow_symlinks=False)
            if ((current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
                    != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                    or digest.hexdigest() != sha256):
                raise PreimageChanged('content')
    except FileNotFoundError:
        raise PreimageChanged('existence') from None


def replace_file(source: Path, destination: Path, *, replaces: str | None = None) -> None:
    """Replace a prepared file, with bounded retry of Windows sharing errors.

    ``replaces`` is the SHA-256 the destination must still hold; it is compared
    before every attempt, so neither staging nor a retry discards a concurrent
    save. No filesystem offers a compare-and-swap rename: the comparison narrows
    that window to the rename itself rather than closing it.
    """
    source, destination = Path(source).absolute(), Path(destination).absolute()
    with control_directory(source.parent, trusted=True) as source_parent, control_directory(destination.parent) as destination_parent:
        delays = (0.01, 0.02, 0.04, 0.08)
        for attempt in range(len(delays) + 1):
            if replaces is not None:
                _require_preimage(destination, replaces, destination_parent)
            try:
                if os.name == 'nt':
                    os.replace(source, destination)
                else:
                    os.replace(source.name, destination.name, src_dir_fd=source_parent, dst_dir_fd=destination_parent)
                return
            except OSError as exc:
                if attempt >= len(delays) or not _is_transient_replace_error(exc):
                    raise
                time.sleep(delays[attempt])

def _write_bytes(dest: Path, payload: bytes) -> bool:
    """The publication kernel; work metadata uses a sibling temporary directly."""
    fd: int | None = None
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=dest.parent,
            prefix=f'.{dest.name}.',
            suffix='.tmp',
        )
        tmp_path = Path(tmp_name)
        try:
            tmp_file = os.fdopen(fd, 'wb')
        except OSError:
            try:
                os.close(fd)
            except OSError:
                pass
            fd = None
            raise
        fd = None
        with tmp_file:
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        replace_file(tmp_path, dest)
        sync_parent(dest)
    except OSError:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        return False
    return True


def _linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _directory_identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if _linked(info) or not stat.S_ISDIR(info.st_mode):
        raise WorkError(f"work directory was replaced or linked: {path}")
    return info.st_dev, info.st_ino


def _control_temporary(path: Path) -> bool:
    return path.name.startswith(f".{_CONTROL}.") and path.name.endswith(".tmp")


def _clear_readonly(path: Path, info: os.stat_result) -> None:
    """Change the owned entry's attributes, never a symlink or junction target."""
    current = path.lstat()
    if (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
        raise WorkError('entry changed before readonly-attribute recovery')
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    set_attributes = kernel.SetFileAttributesW
    set_attributes.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    set_attributes.restype = wintypes.BOOL
    if not set_attributes(str(path), current.st_file_attributes & ~stat.FILE_ATTRIBUTE_READONLY):
        raise ctypes.WinError(ctypes.get_last_error())


def _rmdir(path: Path, info: os.stat_result) -> None:
    """Remove an owned directory or junction without changing its target."""
    try:
        path.rmdir()
    except PermissionError:
        if os.name != 'nt' or not info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            raise
        _clear_readonly(path, info)
        path.rmdir()


def _remove_payload(path: Path, budget: _Budget) -> tuple[bool, int]:
    """Iterative postorder removal: no recursion or unbounded child lists."""
    before = budget.bytes_removed
    # Windows directory enumeration reaches its path limit before file lookup.
    # Carry extended spelling through the whole traversal, including short parents.
    stack = [(physical_path(path), None, None)]
    try:
        while stack:
            current, children, identity = stack[-1]
            if time.monotonic() >= budget.deadline:
                return False, budget.bytes_removed - before
            if children is None:
                if not budget.spend():
                    return False, budget.bytes_removed - before
                try:
                    info = current.lstat()
                except FileNotFoundError:
                    stack.pop()
                    continue
                if _linked(info):
                    # The released group owns the link, never its target. On
                    # Windows a directory junction is removed with rmdir;
                    # neither operation follows the target or changes its mode.
                    if getattr(info, 'st_file_attributes', 0) & 0x10:
                        _rmdir(current, info)
                    else:
                        current.unlink()
                    budget.entries_removed += 1
                    stack.pop()
                    continue
                if not stat.S_ISDIR(info.st_mode):
                    if not stat.S_ISREG(info.st_mode):
                        raise WorkError(f"unsupported payload file type: {current}")
                    try:
                        current.unlink()
                    except PermissionError:
                        if os.name != 'nt' or info.st_mode & stat.S_IWRITE or info.st_nlink != 1:
                            raise
                        _clear_readonly(current, info)
                        current.unlink()
                    budget.bytes_removed += info.st_size
                    budget.entries_removed += 1
                    stack.pop()
                    continue
                stack[-1] = (current, os.scandir(current), (info.st_dev, info.st_ino))
                continue
            if _directory_identity(current) != identity:
                raise WorkError(f"payload directory changed during removal: {current}")
            try:
                child = next(children)
            except StopIteration:
                children.close()
                _rmdir(current, current.lstat())
                budget.entries_removed += 1
                stack.pop()
            else:
                stack.append((current / child.name, None, None))
        return True, budget.bytes_removed - before
    finally:
        for _path, children, _identity in stack:
            if children is not None:
                children.close()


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

    def _validate(self) -> dict:
        if not self._held:
            raise WorkError("work lease is no longer held")
        self.area._check_root()
        if _directory_identity(self.path) != self._identity:
            raise WorkError("work group identity changed")
        current = self.area._read(self.path)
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
        self.area._validate_record(self.path, updated)
        self.area._write(self.path, updated)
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


def _regular_identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise WorkError('publication file was replaced or linked')
    return info.st_dev, info.st_ino


class _PublicationFile:
    """A leased byte stream whose final move stays protected from collection."""

    def __init__(self, area, path, handle, dependencies):
        self.area, self.path, self.handle = area, path, handle
        self.dependencies = dependencies
        self.attempted = False
        info = os.fstat(handle.fileno())
        self.identity = (info.st_dev, info.st_ino)

    def write(self, payload: bytes) -> None:
        self.handle.write(payload)
        self.handle.flush()
        os.fsync(self.handle.fileno())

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


class WorkArea:
    """Allocate common-lifetime groups directly below a trusted home/work root.

    An explicit root is only for an owning producer's same-volume publication
    boundary. Collectors must obtain that root from the owner, never from a
    group record. Existing resumable operations retain their original paths.
    """

    def __init__(self, home: Path, *, root: Path | None = None):
        self.home = Path(home).resolve()
        self.root = self.home / "work" if root is None else Path(root).absolute()
        self._root_identity: tuple[int, int] | None = None

    @classmethod
    def for_publication(cls, home: Path, destination: Path) -> WorkArea:
        """Keep an atomic rename on its original volume, including custom roots."""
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
        if ancestor.stat().st_dev == destination.parent.stat().st_dev:
            return cls(home)
        return cls(home, root=destination.parent / cls._publication_name(home))

    @staticmethod
    def _publication_name(home: Path) -> str:
        identity = os.path.normcase(str(home.resolve())).encode('utf-8')
        return '.daecore-work-' + hashlib.sha256(identity).hexdigest()[:16]

    def _check_root(self) -> None:
        with control_directory(self.root, private=True):
            identity = _directory_identity(self.root)
        if self._root_identity is not None and identity != self._root_identity:
            raise WorkError("work root identity changed")
        self._root_identity = identity

    def _ensure_root(self) -> None:
        # Resolve the caller's physical boundary once, before creating children.
        # Within it, neither the work root nor any group may be a link/junction.
        with control_directory(self.root.parent, create=True):
            self.root.mkdir(mode=0o700, exist_ok=True)
            restrict_owned_directory(self.root)
            self._check_root()

    def _publication_records(self, *, read_metadata=None) -> dict[str, list[int] | None]:
        """Read the bounded directory registry, never a payload-supplied path."""
        path = self.root / _PUBLICATIONS
        try:
            info = path.lstat()
        except FileNotFoundError:
            return {}
        if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
            raise WorkError('publication registry was replaced or is oversized')
        try:
            record = json.loads(path.read_bytes() if read_metadata is None else read_metadata(path))
        except (ValueError, UnicodeError) as exc:
            raise WorkError('publication registry is unreadable') from exc
        if (
            not isinstance(record, dict) or set(record) != {'schema', 'home', 'roots'}
            or type(record['schema']) is not int or record['schema'] != _PUBLICATION_SCHEMA_VERSION
            or not isinstance(record['home'], str) or not Path(record['home']).is_absolute()
            or not isinstance(record['roots'], dict)
            or len(record['roots']) > _MAX_PUBLICATION_ROOTS
            # An empty registry carries no external authority and can move
            # with an idle home. Any recorded root remains home-bound.
            or record['roots'] and Path(record['home']) != self.home
        ):
            raise WorkError('publication registry does not belong to this home')
        for name, identity in record['roots'].items():
            root = Path(name)
            if (
                not root.is_absolute() or root.name != self._publication_name(self.home)
                or root != root.absolute() or '..' in root.parts
                or (identity is not None and (
                    not isinstance(identity, list) or len(identity) != 2
                    or any(type(value) is not int or value < 0 for value in identity)
                ))
            ):
                raise WorkError('publication registry contains an invalid boundary')
        return record['roots']

    def _write_publications(self, roots: dict[str, list[int] | None]) -> None:
        payload = json.dumps({'schema': _PUBLICATION_SCHEMA_VERSION, 'home': str(self.home), 'roots': roots}, sort_keys=True).encode('utf-8')
        if len(payload) > 65536 or not _write_bytes(self.root / _PUBLICATIONS, payload):
            raise WorkError('publication registry could not be persisted')

    def _publication_owner(self, *, create: bool = False) -> None:
        """Bind a known publication directory independently of its lookup index."""
        path = self.root / _PUBLICATION_OWNER
        expected = {'schema': _PUBLICATION_SCHEMA_VERSION, 'home': str(self.home),
                    'identity': list(_directory_identity(self.root))}
        try:
            info = path.lstat()
        except FileNotFoundError:
            if not create:
                raise WorkError('unregistered publication directory needs its owner') from None
            if not _write_bytes(path, json.dumps(expected, sort_keys=True).encode('utf-8')):
                raise WorkError('publication directory ownership could not be persisted') from None
            return
        if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_CONTROL_BYTES:
            raise WorkError('publication directory ownership was replaced')
        try:
            record = json.loads(path.read_bytes())
        except (ValueError, UnicodeError) as exc:
            raise WorkError('publication directory ownership is unreadable') from exc
        if (not isinstance(record, dict) or set(record) != set(expected)
                or type(record['schema']) is not int or record['schema'] != expected['schema']
                or not isinstance(record['home'], str) or Path(record['home']) != self.home
                or not isinstance(record['identity'], list) or len(record['identity']) != 2
                or any(type(value) is not int for value in record['identity'])
                or record['identity'] != expected['identity']):
            raise WorkError('publication directory ownership does not match its identity')

    def _register_publication(self, coordinator: WorkArea, *, deadline: float | None = None) -> None:
        """Bind the root under its own lease, with only local registry writes."""
        if self.root.name != self._publication_name(self.home):
            raise WorkError('external work requires the publication directory boundary')
        name = str(self.root)
        with coordinator._guard(deadline=deadline, publication=True):
            roots = coordinator._publication_records()
            if name not in roots:
                raise WorkError('publication registration disappeared while the root was leased')
            expected = roots[name]
        if not file_probe.path_exists(self.root, follow_symlinks=False):
            # Retirement may have removed the directory before its registry
            # update reached disk. Record that absence BEFORE recreating it.
            if expected is not None:
                with coordinator._guard(deadline=deadline, publication=True):
                    roots = coordinator._publication_records()
                    if roots.get(name) != expected:
                        raise WorkError('publication registration changed')
                    roots[name] = None
                    coordinator._write_publications(roots)
                expected = None
            self._root_identity = None
        self._ensure_root()
        identity = list(_directory_identity(self.root))
        if expected is None:
            if next(self.root.iterdir(), None) is not None:
                # A lost registry may be restored only from the independent
                # ownership record, never from a generated directory name.
                self._publication_owner()
        elif expected != identity:
            raise WorkError('registered publication directory was replaced')
        self._check_root()
        self._publication_owner(create=True)
        if expected != identity:
            with coordinator._guard(deadline=deadline, publication=True):
                roots = coordinator._publication_records()
                if name not in roots or roots[name] != expected:
                    raise WorkError('publication registration changed')
                roots[name] = identity
                coordinator._write_publications(roots)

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
        for name, identity in coordinator._publication_records(read_metadata=read_metadata).items():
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
        if self._publication_records():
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

    def _retire_publication_root(self, *, deadline: float | None = None) -> None:
        """Retire an empty external directory while its own lease is held."""
        if self.root == self.home / 'work':
            return
        with os.scandir(self.root) as children:
            for child in children:
                if child.name not in {'.cursor', _PUBLICATION_OWNER}:
                    return
        coordinator = WorkArea(self.home)
        with coordinator._guard(deadline=deadline, publication=True):
            expected = coordinator._publication_records().get(str(self.root))
        if expected != list(_directory_identity(self.root)):
            raise WorkError('publication directory changed before retirement')
        self._cursor()  # Validate the optional fairness record before unlinking.
        (self.root / '.cursor').unlink(missing_ok=True)
        if file_probe.path_exists(self.root / _PUBLICATION_OWNER):
            self._publication_owner()
            (self.root / _PUBLICATION_OWNER).unlink()
        _rmdir(self.root, self.root.lstat())
        # A crash before this write leaves a missing directory for the next
        # pass. Only the root-specific lease spans the foreign filesystem I/O.
        self._root_identity = None
        with coordinator._guard(deadline=deadline, publication=True):
            roots = coordinator._publication_records()
            if roots.get(str(self.root)) != expected:
                raise WorkError('publication directory changed during retirement')
            roots.pop(str(self.root))
            coordinator._write_publications(roots)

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
                roots = coordinator._publication_records()
            for name, identity in roots.items():
                if time.monotonic() >= deadline:
                    results.append(WorkResult(coordinator.root, 'deferred', 'publication collection budget exhausted'))
                    break
                area = WorkArea(self.home, root=Path(name))
                area._root_identity = tuple(identity) if identity is not None else None
                try:
                    with area._external_guard(deadline=deadline):
                        with coordinator._guard(deadline=deadline, publication=True):
                            current = coordinator._publication_records()
                        if current.get(name) != identity or name not in current:
                            continue
                        if not file_probe.path_exists(area.root) or identity is None:
                            if file_probe.path_exists(area.root):
                                _directory_identity(area.root)
                                if next(area.root.iterdir(), None) is not None:
                                    area._register_publication(coordinator, deadline=deadline)
                                else:
                                    area.root.rmdir()  # No ownership proof permits descent.
                            if not file_probe.path_exists(area.root):
                                with coordinator._guard(deadline=deadline, publication=True):
                                    current = coordinator._publication_records()
                                    current.pop(name, None)
                                    coordinator._write_publications(current)
                                results.append(WorkResult(area.root, 'removed', 'empty interrupted publication registration'))
                                continue
                    results.extend(area.collect(seconds=max(0.0, deadline - time.monotonic())))
                    with area._external_guard(deadline=deadline):
                        if file_probe.path_exists(area.root):
                            area._check_root()
                            area._retire_publication_root(deadline=deadline)
                except LockHeldError:
                    results.append(WorkResult(area.root, 'deferred', 'publication work is active'))
                except (OSError, WorkError) as exc:
                    results.append(WorkResult(area.root, 'failed', str(exc)))
        except (OSError, WorkError, LockHeldError) as exc:
            results.append(WorkResult(coordinator.root, 'failed', str(exc)))
        return tuple(results)

    @contextlib.contextmanager
    def _external_guard(self, *, deadline: float | None = None, create: bool = False):
        """Serialize one foreign root without lending it a home-wide lock.

        This is an ordinary leased work file: acquisition and final unlink
        share home publication coordination, and process death leaves it for
        the existing single-file collector. No operation slot is allocated.
        """
        coordinator = WorkArea(self.home)
        if create:
            if self.root.name != self._publication_name(self.home):
                raise WorkError('external work requires the publication directory boundary')
            coordinator._ensure_root()
        identity = hashlib.sha256(os.path.normcase(str(self.root)).encode('utf-8')).hexdigest()[:32]
        path = coordinator.root / f'publication-lock-{identity}.tmp'
        end = min(time.monotonic() + 10.0, deadline) if deadline is not None else time.monotonic() + 10.0
        delay = 0.01
        with contextlib.ExitStack() as dependencies:
            while True:
                try:
                    with coordinator._guard(deadline=end, publication=True):
                        handle = dependencies.enter_context(coordinator._lock(path.name))
                        info = os.fstat(handle.fileno())
                        if create:
                            roots = coordinator._publication_records()
                            if str(self.root) not in roots:
                                if len(roots) >= _MAX_PUBLICATION_ROOTS:
                                    raise WorkError('too many unfinished publication directories')
                                roots[str(self.root)] = None
                                coordinator._write_publications(roots)
                    break
                except LockHeldError:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise
                    time.sleep(min(delay, remaining))
                    delay = min(delay * 2, 0.1)
            try:
                yield
            finally:
                try:
                    with coordinator._guard(deadline=time.monotonic(), publication=True):
                        current = path.lstat()
                        dependencies.close()
                        if (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino):
                            path.unlink()
                except (OSError, WorkError, LockHeldError):
                    pass  # The single-file collector retries abandoned control files.

    @contextlib.contextmanager
    def _guard(self, *, deadline: float | None = None, create: bool = False,
               publication: bool = False) -> Iterator[None]:
        if self.root != self.home / 'work':
            with self._external_guard(deadline=deadline, create=create):
                if create:
                    self._register_publication(WorkArea(self.home), deadline=deadline)
                self._check_root()
                yield
            return
        self._check_root()
        end = time.monotonic() + 10.0
        if deadline is not None:
            end = min(end, deadline)
        delay = 0.01
        while True:
            try:
                lease = self._lock('.publication.lock' if publication else '.allocation.lock')
                lease.__enter__()
                break
            except LockHeldError:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.1)
        try:
            self._check_root()
            yield
        finally:
            lease.__exit__(None, None, None)

    @contextlib.contextmanager
    def _publication_guard(self, *, deadline: float | None = None, create: bool = False):
        # Lock order is operation allocation -> publication. Atomic writes only
        # take publication, never the operation lock or its inventory/deletion.
        if self.root != self.home / 'work':
            with self._guard(deadline=deadline, create=create):
                yield
            return
        coordinator = self
        if create:
            coordinator._ensure_root()
        with coordinator._guard(deadline=deadline, publication=True):
            self._check_root()
            yield

    def _lease(self, name: str, *, exclusive: bool = True):
        # Every caller holds the allocation guard and proves the group exists
        # BEFORE opening this file. In particular an old reader cannot recreate
        # a retired group or wait on a removed lock's old inode.
        _directory_identity(self.root / name)
        return self._lock(f"{name}/.lease.lock", shared=not exclusive)

    @contextlib.contextmanager
    def _lock(self, name: str, *, shared: bool = False):
        path = self.root / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WorkError("work lock was replaced or linked")
        with acquire_lease(path, exclusive=not shared) as handle:
            # The lease retains the physical parent chain while these checks
            # bind the opened group to this area's private root.
            self._check_root()
            if path.parent != self.root:
                with control_directory(path.parent, private=True):
                    pass
            yield handle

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
            staged.write(payload)
            with staged.publication() as path:
                try:
                    if overwrite:
                        replace_file(path, destination, replaces=replaces)
                    else:
                        try:
                            with (control_directory(path.parent, trusted=True) as source_parent,
                                  control_directory(destination.parent) as parent):
                                if os.name == 'nt':
                                    os.rename(path, destination)
                                else:
                                    os.link(path.name, destination.name, src_dir_fd=source_parent,
                                            dst_dir_fd=parent, follow_symlinks=False)
                        except FileExistsError:
                            return False
                        except OSError as exc:
                            if os.name != 'nt' and exc.errno in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS}:
                                raise OSError(
                                    exc.errno, 'filesystem supports neither hard-link publication nor an atomic no-replace rename',
                                ) from exc
                            raise
                        with contextlib.suppress(OSError):
                            path.unlink(missing_ok=True)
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

    def _cursor(self, value: str | None = None) -> str:
        """A bounded fairness hint; loss or partial writing cannot release work."""
        path = self.root / ".cursor"
        try:
            info = path.lstat()
        except FileNotFoundError:
            if value is None:
                return ""
        else:
            if (
                _linked(info)
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size > 128
            ):
                raise WorkError("collection cursor was replaced or linked")
        if value is None:
            try:
                name = path.read_text(encoding="ascii").strip()
            except (OSError, UnicodeError):
                return ""
            return name if _GROUP.fullmatch(name) or _ATOMIC.fullmatch(name) else ""
        path.write_text(value, encoding="ascii")
        return value

    def _validate_record(self, path: Path, record: dict) -> None:
        match = _GROUP.fullmatch(path.name)
        expected = {
            "schema",
            "home",
            "kind",
            "id",
            "payload",
            "state",
            "reason",
            "reference",
            "deadline",
        }
        if (
            match is None
            or not isinstance(record, dict)
            or set(record) != expected
            or type(record["schema"]) is not int
            or record["schema"] != _WORK_SCHEMA_VERSION
            or not isinstance(record["home"], str) or Path(record["home"]) != self.home
            or record["kind"] != match[1]
            or record["id"] != match[2]
            or record["payload"] != "payload"
            or not isinstance(record["state"], str)
            or record["state"] not in _STATES
            or not isinstance(record["reason"], str)
            or not record["reason"].strip()
            or (record["reference"] is not None and not isinstance(record["reference"], str))
            or (
                record["deadline"] is not None
                and (
                    not isinstance(record["deadline"], float | int)
                    or not math.isfinite(record["deadline"])
                )
            )
        ):
            raise WorkError("invalid work ownership or retention record")

    def _read(self, path: Path, *, read_metadata=None) -> dict:
        _directory_identity(path)
        control = path / _CONTROL
        info = control.lstat()
        if (
            _linked(info)
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size > _MAX_CONTROL_BYTES
        ):
            raise WorkError("work control record is linked, replaced, or oversized")
        try:
            record = json.loads(control.read_bytes() if read_metadata is None else read_metadata(control))
        except (ValueError, UnicodeError) as exc:
            raise WorkError("work control record is unreadable") from exc
        self._validate_record(path, record)
        return record

    def retention(self, path: Path) -> Retention:
        """Read the lifetime hint; domain journals still decide disposability."""
        path = Path(path).absolute()
        if path.parent != self.root:
            raise WorkError('work group is outside this area')
        self._check_root()
        return self._read(path)['state']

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
                record = self._read(path, read_metadata=lambda control: budget.read_bytes(control, max_bytes=_MAX_CONTROL_BYTES))
                busy = (exclusive_lock_held(path / '.lease.lock')
                        or exclusive_lock_held(path / '.owner.lock'))
            except (OSError, WorkError) as exc:
                failure = str(exc)[:4096]
            released = record is not None and record['state'] == 'ready'
            yield ArtifactObservation(
                path=str(path), owner='work', purpose='Temporary operation files',
                role=record['state'] if record is not None else 'unknown', identity=path.name,
                version=str(_WORK_SCHEMA_VERSION) if record is not None else None,
                compatibility='supported' if record is not None else 'unknown',
                compatibility_reason=failure or 'Current work ownership metadata; payload contents are not inspected.',
                verification=ArtifactVerification() if record is None else ArtifactVerification.metadata(
                    'Existing work record ownership, state and observed lease availability.'),
                retention_reason=record['reason'][:4096] if record is not None else 'Ownership is unreadable.',
                cleanup='protected' if failure or not released else 'deferred' if busy else 'eligible',
                blockers=(failure,) if failure else ('A process still holds the work lease.',) if busy else (),
                next_action='The work collector rechecks identity and obtains its exclusive lease before removal.'
                if released else 'Keep until the owning operation releases this dependency.',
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
    def read_payload(self, path: Path, *, timeout: float = 10.0) -> Iterator[Path]:
        """Hold an independent reader that may outlive the producing owner."""
        with self._reader(path, timeout=timeout) as payload:
            yield payload

    @contextlib.contextmanager
    def _reader(self, path: Path, *, pin: bool = False, exclusive: bool = False,
                timeout: float = 10.0) -> Iterator[Path]:
        path = Path(path).absolute()
        if path.parent != self.root or not _GROUP.fullmatch(path.name):
            raise WorkError('reader is outside this work area')
        with self._guard(deadline=time.monotonic() + max(0.0, timeout)):
            lease = self._lease(path.name, exclusive=exclusive)
            lease.__enter__()
            try:
                record = self._read(path)
                if pin:
                    if record['state'] != 'ready' or file_probe.path_exists(path / 'payload'):
                        raise WorkError('external reader bookkeeping has an unexpected dependency')
                elif record['state'] == 'ready' and not exclusive_lock_held(path / '.owner.lock'):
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
                if (self.retention(path) == 'ready'
                        and not exclusive_lock_held(path / '.lease.lock')):
                    self._collect_one(path, _Budget(4096, time.monotonic() + 2.0))
            except (OSError, WorkError, LockHeldError):
                pass  # Scheduled cleanup owns retries and their diagnostics.

    def _write(self, path: Path, record: dict) -> None:
        payload = json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")
        if len(payload) > _MAX_CONTROL_BYTES:
            raise WorkError("work control record is oversized")
        if not _write_bytes(path / _CONTROL, payload):
            raise WorkError("work control record could not be published")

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
                record = self._read(path)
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
                    record = self._read(candidate.path)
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
        self._validate_record(path, record)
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
                self._write(path, record)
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
                record = self._read(path)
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

    def _remove_contents(self, path: Path, budget: _Budget) -> WorkResult:
        """Remove eligible contents while the caller owns the exclusive lease."""
        try:
            record = self._read(path)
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
        group = WorkGroup(self, path, record)
        result = group._remove(budget)
        group._held = False
        return result

    def _collect_one(self, path: Path, budget: _Budget) -> WorkResult:
        if _ATOMIC.fullmatch(path.name):
            with self._publication_guard(deadline=budget.deadline):
                return self._remove_atomic(path, deadline=budget.deadline)
        with self._guard(deadline=budget.deadline):
            identity = _directory_identity(path)
            with self._lease(path.name):
                result = self._remove_contents(path, budget)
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

    def collect_released(self, path: Path, *, seconds: float = 2.0) -> WorkResult:
        """Retry one owner-derived group with the same rules as a scheduled pass."""
        path = Path(path).absolute()
        if path.parent != self.root or not _GROUP.fullmatch(path.name):
            return WorkResult(path, 'changed', 'group is outside this work area')
        try:
            return self._collect_one(path, _Budget(4096, time.monotonic() + max(0.0, seconds)))
        except FileNotFoundError:
            return WorkResult(path, 'absent', 'already removed')
        except LockHeldError:
            return WorkResult(path, 'deferred', 'an owner or reader holds the lease')
        except (OSError, WorkError) as exc:
            return WorkResult(path, 'failed', str(exc))
