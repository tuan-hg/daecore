"""One bounded file census for resource totals and artifact size evidence."""
from __future__ import annotations

import os
import stat
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from re import Pattern
from typing import NamedTuple

from daecore.artifact_observation import ArtifactObservation, ArtifactSize
from daecore.sqlite_space import database_family_paths
from daecore.time_utils import utc_now

DISK_BUDGET_REASON = 'measurement budget exhausted in '
_HOME_CATEGORIES = {'runtime': 'Runtimes', 'recovery': 'Recovery', 'projects': 'Memory',
                    'models': 'Models', 'work': 'Temporary work', 'backups': 'Other backups'}


@cache
def _windows_api():
    import ctypes
    from ctypes import wintypes

    class StandardInfo(ctypes.Structure):
        _fields_ = [('allocation', ctypes.c_longlong), ('end', ctypes.c_longlong),
                    ('links', wintypes.DWORD), ('delete_pending', ctypes.c_ubyte),
                    ('directory', ctypes.c_ubyte)]

    class CompressionInfo(ctypes.Structure):
        _fields_ = [('allocated', ctypes.c_longlong), ('format', wintypes.WORD),
                    ('unit_shift', ctypes.c_ubyte), ('chunk_shift', ctypes.c_ubyte),
                    ('cluster_shift', ctypes.c_ubyte), ('reserved', ctypes.c_ubyte * 3)]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p]
    create.restype = wintypes.HANDLE
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    return create, query, close, StandardInfo, CompressionInfo


def _allocated_bytes(path: Path, info: os.stat_result) -> int | None:
    if os.name != 'nt':
        blocks = getattr(info, 'st_blocks', None)
        return None if blocks is None else int(blocks) * 512
    # Ordinary allocation and compressed/sparse storage use different Windows
    # information classes. Both query the same metadata-only shared handle.
    import ctypes

    create, query, close, standard_info, compression_info = _windows_api()
    name = str(path.absolute())
    if not name.startswith('\\\\?\\'):
        name = '\\\\?\\UNC\\' + name[2:] if name.startswith('\\\\') else '\\\\?\\' + name
    handle = create(name, 0, 7, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        return None
    try:
        value = standard_info()
        if not query(handle, 1, ctypes.byref(value), ctypes.sizeof(value)) or value.directory:
            return None
        allocation = value.allocation
        if getattr(info, 'st_file_attributes', 0) & (0x200 | 0x800):
            compressed = compression_info()
            if not query(handle, 8, ctypes.byref(compressed), ctypes.sizeof(compressed)):
                return None
            allocation = compressed.allocated
        after = path.lstat()
        if ((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                or getattr(after, 'st_file_attributes', 0) & 0x400):
            return None
        return allocation if allocation >= 0 else None
    except OSError:
        return None
    finally:
        close(handle)


def _links_inside(path: Path, root: Path) -> bool:
    """Whether a link names a target within ``root``, whose own walk measures those files.

    uv gives each managed Python an alias folder for its minor version, a link to
    the exact version beside it; such a link leaves nothing unmeasured.
    """
    from daecore.file_read import lexical_path

    try:
        target = lexical_path(path.parent / os.readlink(path))
    except (OSError, ValueError):
        return False
    return target != lexical_path(root) and target.is_relative_to(lexical_path(root))


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(path))


@dataclass(slots=True)
class _Linked:
    """Evidence for a file with several links, which another path may reach again."""

    size: int
    allocated: int | None
    links: int
    paths: set[str] = field(default_factory=set)
    owners: Counter[int] = field(default_factory=Counter)


class _Counted(NamedTuple):
    """What one file added to the census, as it stood when a path reached it."""

    size: int
    allocated: int | None
    links: int


@dataclass
class _Owned:
    """One artifact's files that have a single link."""

    logical: int = 0
    allocated: int = 0
    allocation_known: bool = True
    any_file: bool = False

    def add(self, size: int, allocated: int | None) -> None:
        self.logical += size
        if allocated is None:
            self.allocation_known = False
        else:
            self.allocated += allocated
        self.any_file = True


class _Entry(NamedTuple):
    """One path as the walk read it, with the artifacts that own what lies below it."""

    path: Path
    info: os.stat_result
    owners: frozenset[int]

    @property
    def identity(self) -> tuple[int, int]:
        return self.info.st_dev, self.info.st_ino


class _Turn(NamedTuple):
    """The root being walked: its place in the order, its category and its key."""

    position: int
    category: str
    root: Path
    root_key: str


def measure(roots: tuple[tuple[str, Path], ...], *, index_family: tuple[Path, Pattern[str]] | None,
                   artifacts: tuple[ArtifactObservation, ...], seconds: float, max_entries: int):
    """Yield successive bounded portions of one census, retaining file identities across roots and slices."""
    census = _Census(roots, index_family, artifacts)
    with closing(census.walk()) as steps:
        started = time.monotonic()
        turn = next(steps, None)
        while True:
            deadline = started + seconds
            limit = census.entries + max_entries
            while turn is not None and census.entries < limit and time.monotonic() < deadline:
                turn = next(steps, None)
            census.elapsed += time.monotonic() - started
            census.allocation_known = census.single_allocation_known and all(
                row.allocated is not None for row in census.linked.values())
            if not census.allocation_known:
                census.issues.add('some file allocations could not be measured')
            if turn is not None:
                budget_issue = DISK_BUDGET_REASON + turn.category
                census.issues.add(budget_issue)
                census.unfinished = [root for _, root in census.walk_roots[turn.position:]]
            yield census.disk(), census.artifact_sizes()
            if turn is None:
                return
            census.issues.remove(budget_issue)
            census.unfinished.clear()
            census.slice_number += 1
            started = time.monotonic()


class _Census:
    """One walk over the roots and the totals it gathers."""

    def __init__(self, roots: tuple[tuple[str, Path], ...], index_family: tuple[Path, Pattern[str]] | None,
                 artifacts: tuple[ArtifactObservation, ...]):
        self.elapsed = 0.0
        self.slice_number = 0
        self.roots = roots
        self.artifacts = artifacts
        self.owners_at: dict[str, frozenset[int]] = {}
        for i, item in enumerate(artifacts):
            for path in (item.path, *item.members):
                key = _key(path)
                self.owners_at[key] = self.owners_at.get(key, frozenset()) | {i}
        self.family_keys = {_key(path) for item in artifacts if item.database is not None
                            for path in database_family_paths(Path(item.path))}
        self.index_base, self.index_pattern = (None, None) if index_family is None else index_family
        self.walk_roots = (*roots, *((('Indexes', self.index_base.parent),) if self.index_base is not None else ()))
        self.root_keys = {_key(root) for _, root in self.walk_roots}
        self.directories: set[tuple[int, int]] = set()
        self.counted: set[tuple[int, int]] = set()
        self.linked: dict[tuple[int, int], _Linked] = {}
        self.family_rows: dict[str, _Counted] = {}
        self.categories: dict[str, int] = {}
        self.issues: set[str] = set()
        self.unfinished: list[Path] = []
        self.entries = self.logical = self.file_paths = self.single_files = self.single_allocated = 0
        self.single_allocation_known = True
        self.owned = [_Owned() for _ in artifacts]

    # The walk.

    def walk(self):
        """Pause before each entry. Keep at most one directory enumeration open between slices."""
        for position, (category, root) in enumerate(self.walk_roots):
            turn = _Turn(position, category, root, _key(root))
            yield turn
            if not self._reachable(root):
                continue
            owners = frozenset().union(*(self.owners_at.get(_key(path), ()) for path in (root, *root.absolute().parents)))
            directories = []
            self._visit(turn, root, owners, directories)
            while directories:
                yield turn  # Opening an empty directory still spends filesystem time.
                directory, visited = directories.pop()
                try:
                    if visited != self.slice_number and not self._same_directory(directory):
                        continue
                    yield from self._children(turn, directory, directories)
                except FileNotFoundError:
                    self.issues.add('files changed during measurement')
                except OSError:
                    self.issues.add('some entries could not be read')

    def _same_directory(self, entry: _Entry) -> bool:
        if self._reachable(entry.path):
            info = entry.path.lstat()
            if (stat.S_ISDIR(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400
                    and (info.st_dev, info.st_ino) == entry.identity):
                return True
        self.issues.add('files changed during measurement')
        return False

    def _reachable(self, root: Path) -> bool:
        """Whether every folder above ROOT exists and is a real folder, so a walk of ROOT measures the tree that was
        asked for. ROOT itself is read by its walk."""
        try:
            for parent in root.absolute().parents:
                info = parent.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise OSError('linked measurement ancestor')
        except FileNotFoundError:
            return False
        except OSError:
            self.issues.add('measurement root has an unreadable or linked ancestor')
            return False
        return True

    def _visit(self, turn, path, owners, directories) -> None:
        self.entries += 1
        try:
            self._read(turn, path, owners, directories)
        except FileNotFoundError:
            if path != turn.root:
                self.issues.add('files changed during measurement')
        except OSError:
            self.issues.add('some entries could not be read')

    def _read(self, turn: _Turn, path: Path, owners: frozenset[int], directories: list) -> None:
        info = path.lstat()
        is_link = stat.S_ISLNK(info.st_mode)
        reparse = getattr(info, 'st_file_attributes', 0) & 0x400
        if reparse or (is_link and path == turn.root):
            # Never followed. One whose target lies inside this root leaves nothing unmeasured.
            if not (reparse and path != turn.root and _links_inside(path, turn.root)):
                self.issues.add('linked entries excluded')
            return
        if not info.st_ino:
            self.issues.add('file identity unavailable')
            return
        entry = _Entry(path, info, owners)
        if stat.S_ISDIR(info.st_mode):
            if entry.identity not in self.directories or self._index_parent(turn, path):
                self.directories.add(entry.identity)
                directories.append((entry, self.slice_number))
            return
        # POSIX environments contain interpreter and runtime-selector
        # links. Account for the link object from lstat, never its
        # target. Explicit linked roots and Windows reparse points
        # still cannot establish coverage of their requested trees.
        if not stat.S_ISREG(info.st_mode) and not is_link:
            self.issues.add('nonregular entries excluded')
            return
        self._count(turn, entry)

    def _index_parent(self, turn, path) -> bool:
        return turn.category == 'Indexes' and self.index_base is not None and path == self.index_base.parent

    def _children(self, turn, entry, directories):
        index_parent = self._index_parent(turn, entry.path)
        checked = self.slice_number
        with os.scandir(entry.path) as children:
            for child in children:
                if index_parent:
                    yield turn
                    self.entries += 1
                    if not self._in_index_family(child.name):
                        continue
                key = _key(child.path)
                if key in self.root_keys and key != turn.root_key:
                    continue
                yield turn
                if checked != self.slice_number:
                    if not self._same_directory(entry):
                        return
                    checked = self.slice_number
                self._visit(turn, Path(child.path), entry.owners | self.owners_at.get(key, frozenset()), directories)

    def _in_index_family(self, name: str) -> bool:
        if self.index_pattern.fullmatch(name) is not None:
            return True
        base = os.path.normcase(self.index_base.name)
        if os.path.normcase(name).startswith((base + '.', base + '-')):
            self.issues.add('unrecognized index artifacts excluded')
        return False

    # Counting one file.

    def _count(self, turn: _Turn, entry: _Entry) -> None:
        key = _key(entry.path)  # first, so a path that no longer resolves adds nothing
        single = entry.info.st_nlink == 1
        if entry.identity in (self.linked if single else self.counted):
            # Its link count changed during the walk; its bytes are already counted.
            self._count_path(entry.info)
            self.issues.add('files changed during measurement')
            return
        counted = self._count_single(entry) if single else self._count_linked(entry, key)
        if counted is None:
            return
        record, first_path = counted
        if first_path:
            name = self._category(turn, entry.path)
            self.categories[name] = self.categories.get(name, 0) + record.size
        if key in self.family_keys:
            self.family_rows[key] = record

    @staticmethod
    def _category(turn: _Turn, path: Path) -> str:
        """The category a file's bytes go under: its root's, or for the home the folder it sits in."""
        if turn.category != 'Installation':
            return turn.category
        first = path.relative_to(turn.root).parts[0]
        return _HOME_CATEGORIES.get(first, 'Indexes' if first.startswith('index.db') else 'Logs and state')

    def _count_path(self, info: os.stat_result) -> None:
        self.logical += info.st_size
        self.file_paths += 1

    def _count_single(self, entry: _Entry) -> tuple[_Counted, bool] | None:
        """Count a file with one link; None when an overlapping root already counted it."""
        info = entry.info
        if entry.identity in self.counted:
            return None
        self._count_path(info)
        self.counted.add(entry.identity)
        allocated = _allocated_bytes(entry.path, info)
        self.single_files += 1
        if allocated is None:
            self.single_allocation_known = False
        else:
            self.single_allocated += allocated
        for owner in entry.owners:
            self.owned[owner].add(info.st_size, allocated)
        return _Counted(info.st_size, allocated, 1), True

    def _count_linked(self, entry: _Entry, key: str) -> tuple[_Counted, bool] | None:
        """Count one path of a file with several links; None when this same path was read before.

        The file's bytes enter the totals with its first path; later paths add to its record only."""
        info = entry.info
        record = self.linked.get(entry.identity)
        if record is not None and key in record.paths:
            return None
        self._count_path(info)
        if record is None:
            record = self.linked[entry.identity] = _Linked(info.st_size, _allocated_bytes(entry.path, info), info.st_nlink)
        elif record.size != info.st_size or record.links != info.st_nlink:
            self.issues.add('files changed during measurement')
            record.allocated = None
        record.paths.add(key)
        record.owners.update(entry.owners)
        return _Counted(record.size, record.allocated, record.links), len(record.paths) == 1

    # The results.

    def artifact_sizes(self) -> tuple[ArtifactObservation, ...]:
        """Each artifact with the bytes the walk found for it, and for its database files."""
        linked_owned: list[list[tuple[_Linked, int]]] = [[] for _ in self.artifacts]
        for row in self.linked.values():
            for owner, count in row.owners.items():
                linked_owned[owner].append((row, count))
        sizes = []
        for artifact, single, rows in zip(self.artifacts, self.owned, linked_owned, strict=True):
            # An artifact with no files was still measured when a clean walk covered where it lies.
            measured = single.any_file or bool(rows) or (
                not self.issues and any(Path(artifact.path).is_relative_to(root) for _, root in self.roots))
            database = artifact.database
            if database is not None:
                database = replace(database, **self._family_sizes(artifact, measured))
            sizes.append(replace(artifact, size=self._artifact_size(artifact, single, rows, measured), database=database))
        return tuple(sizes)

    def _artifact_size(self, artifact: ArtifactObservation, single: _Owned, rows: list[tuple[_Linked, int]],
                       measured: bool) -> ArtifactSize:
        """One artifact's bytes: its single-link files, and its linked files by how many of their paths it holds."""
        if not measured:
            return ArtifactSize(complete=False)
        allocation = single.allocation_known and all(row.allocated is not None for row, _count in rows)
        return ArtifactSize(
            logical=single.logical + sum(row.size * count for row, count in rows),
            unique=single.logical + sum(row.size for row, _count in rows),
            allocated=single.allocated + sum(row.allocated for row, _count in rows) if allocation else None,
            shared=sum(row.allocated for row, count in rows if row.links > count) if allocation else None,
            # Release authority and open handles are deliberately not inferred
            # from a filesystem walk, even for an apparently unshared file.
            reclaimable=None,
            complete=self._complete(artifact.path, True),
        )

    def _family_sizes(self, artifact: ArtifactObservation, measured: bool) -> dict[str, ArtifactSize]:
        """The sizes of a database's main, WAL and shared-memory files; an absent file is zero only in a clean walk."""
        absent = 0 if measured and not self.issues else None
        family = {}
        for name, path in zip(('main', 'wal', 'shm'), database_family_paths(Path(artifact.path)), strict=True):
            row = self.family_rows.get(_key(path))
            if row is None:
                family[name] = ArtifactSize(logical=absent, unique=absent, allocated=absent, shared=absent,
                                            reclaimable=None,
                                            complete=self._complete(str(path), measured and not self.issues))
            else:
                family[name] = ArtifactSize(
                    logical=row.size, unique=row.size, allocated=row.allocated,
                    shared=None if row.allocated is None else (row.allocated if row.links > 1 else 0),
                    reclaimable=None, complete=self._complete(str(path), True))
        return family

    def _complete(self, path: str, measured: bool) -> bool:
        """Whether the bytes under PATH were all read: nothing but the budget went wrong, and not below PATH."""
        return (measured and all(issue.startswith(DISK_BUDGET_REASON) for issue in self.issues)
                and not any(Path(path).is_relative_to(root) for root in self.unfinished))

    def disk(self) -> dict:
        """The totals of the whole walk."""
        linked = self.linked.values()
        return {
            'state': 'partial' if self.issues else 'available', 'observed_at': utc_now().isoformat(),
            'logical_file_bytes': self.logical, 'unique_file_bytes': sum(self.categories.values()),
            'allocated_bytes': (self.single_allocated + sum(row.allocated for row in linked)
                                if self.allocation_known else None),
            'shared_allocated_bytes': (sum(row.allocated for row in linked if row.links > len(row.paths))
                                       if self.allocation_known else None),
            'categories': self.categories.copy(), 'files': self.single_files + len(self.linked), 'file_paths': self.file_paths,
            'entries': self.entries, 'duration_ms': round(self.elapsed * 1000, 1),
            'roots': [str(root) for _, root in self.roots]
                     + ([f'{self.index_base} (index family)'] if self.index_base is not None else []),
            'issues': sorted(self.issues)}
