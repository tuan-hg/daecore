"""One bounded file census for resource totals and artifact size evidence."""
from __future__ import annotations

import os
import stat
import time
from collections import Counter
from dataclasses import replace
from functools import cache
from pathlib import Path
from re import Pattern

from daecore.artifact_observation import ArtifactObservation, ArtifactSize
from daecore.sqlite_space import database_family_paths
from daecore.time_utils import utc_now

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


class _Linked:
    """Evidence for a file with several links, which another path may reach again."""

    __slots__ = ('size', 'allocated', 'links', 'paths', 'owners')

    def __init__(self, size: int, allocated: int | None, links: int):
        self.size, self.allocated, self.links = size, allocated, links
        self.paths: set[str] = set()
        self.owners: Counter[int] = Counter()


def measure(roots: tuple[tuple[str, Path], ...], *, index_family: tuple[Path, Pattern[str]] | None,
            artifacts: tuple[ArtifactObservation, ...], seconds: float,
            max_entries: int) -> tuple[dict, tuple[ArtifactObservation, ...]]:
    """Measure ``roots`` in order, each on its own turn.

    A directory that is itself another root waits for that root's turn, so a
    caller lists small, decisive roots first and large environment trees last:
    a budget then runs out where missing detail matters least, and the issue
    names that root. Artifact ownership is carried down each walk. Single-link
    files are counted as they are read; only files with several links keep a
    per-identity record, so working memory follows the shared files rather
    than every file."""
    started = time.monotonic()
    deadline = started + seconds
    owners_at: dict[str, frozenset[int]] = {}
    for i, item in enumerate(artifacts):
        for path in (item.path, *item.members):
            key = _key(path)
            owners_at[key] = owners_at.get(key, frozenset()) | {i}
    family_keys = {_key(path) for item in artifacts if item.database is not None
                   for path in database_family_paths(Path(item.path))}
    index_base, index_pattern = (None, None) if index_family is None else index_family
    walk_roots = (*roots, *((('Indexes', index_base.parent),) if index_base is not None else ()))
    root_keys = {_key(root) for _, root in walk_roots}
    directories = set()
    counted = set()
    linked: dict[tuple[int, int], _Linked] = {}
    family_rows: dict[str, tuple[int, int | None, int]] = {}
    categories: dict[str, int] = {}
    issues = set()
    unfinished = []
    entries = logical = file_paths = single_files = single_allocated = 0
    single_allocation_known = True
    # Single-link totals per artifact: logical/unique bytes, allocation, allocation known, any file.
    owned = [[0, 0, True, False] for _ in artifacts]
    for position, (category, root) in enumerate(walk_roots):
        if time.monotonic() >= deadline or entries >= max_entries:
            issues.add(f'measurement budget exhausted in {category}')
            unfinished.extend(root for _, root in walk_roots[position:])
            break
        try:
            for parent in root.absolute().parents:
                info = parent.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise OSError('linked measurement ancestor')
        except FileNotFoundError:
            continue
        except OSError:
            issues.add('measurement root has an unreadable or linked ancestor')
            continue
        root_key = _key(root)
        inherited = frozenset().union(*(owners_at.get(_key(path), ()) for path in (root, *root.absolute().parents)))
        stack = [(root, inherited)]
        while stack:
            path, owners = stack.pop()
            if time.monotonic() >= deadline or entries >= max_entries:
                issues.add(f'measurement budget exhausted in {category}')
                unfinished.extend(root for _, root in walk_roots[position:])
                break
            entries += 1
            try:
                info = path.lstat()
                is_link = stat.S_ISLNK(info.st_mode)
                reparse = getattr(info, 'st_file_attributes', 0) & 0x400
                if reparse and path != root and _links_inside(path, root):
                    continue
                if reparse or (is_link and path == root):
                    issues.add('linked entries excluded')
                    continue
                identity = (info.st_dev, info.st_ino)
                if not info.st_ino:
                    issues.add('file identity unavailable')
                    continue
                index_parent = category == 'Indexes' and index_base is not None and path == index_base.parent
                if stat.S_ISDIR(info.st_mode):
                    if identity in directories and not index_parent:
                        continue
                    if not index_parent:
                        directories.add(identity)
                    with os.scandir(path) as children:
                        for child in children:
                            if len(stack) + entries >= max_entries or time.monotonic() >= deadline:
                                issues.add(f'measurement budget exhausted in {category}')
                                unfinished.extend(root for _, root in walk_roots[position:])
                                break
                            if index_parent:
                                entries += 1
                                if index_pattern.fullmatch(child.name) is None:
                                    if os.path.normcase(child.name).startswith((os.path.normcase(index_base.name) + '.', os.path.normcase(index_base.name) + '-')):
                                        issues.add('unrecognized index artifacts excluded')
                                    continue
                            key = _key(child.path)
                            if key in root_keys and key != root_key:
                                continue  # measured on that root's own turn
                            stack.append((Path(child.path), owners | owners_at[key] if key in owners_at else owners))
                    continue
                # POSIX environments contain interpreter and runtime-selector
                # links. Account for the link object from lstat, never its
                # target. Explicit linked roots and Windows reparse points
                # still cannot establish coverage of their requested trees.
                if not stat.S_ISREG(info.st_mode) and not is_link:
                    issues.add('nonregular entries excluded')
                    continue
                key = _key(path)
                logical += info.st_size
                file_paths += 1
                if identity in (linked if info.st_nlink == 1 else counted):
                    # Its link count changed during the walk; its bytes are already counted.
                    issues.add('files changed during measurement')
                    continue
                if info.st_nlink == 1:
                    if identity in counted:
                        logical -= info.st_size
                        file_paths -= 1
                        continue
                    counted.add(identity)
                    allocated = _allocated_bytes(path, info)
                    single_files += 1
                    if allocated is None:
                        single_allocation_known = False
                    else:
                        single_allocated += allocated
                    for owner in owners:
                        row = owned[owner]
                        row[0] += info.st_size
                        if allocated is None:
                            row[2] = False
                        else:
                            row[1] += allocated
                        row[3] = True
                    record_size, record_allocated, record_links = info.st_size, allocated, 1
                else:
                    record = linked.get(identity)
                    if record is not None and key in record.paths:
                        logical -= info.st_size
                        file_paths -= 1
                        continue
                    if record is None:
                        record = linked[identity] = _Linked(info.st_size, _allocated_bytes(path, info), info.st_nlink)
                    elif record.size != info.st_size or record.links != info.st_nlink:
                        issues.add('files changed during measurement')
                        record.allocated = None
                    record.paths.add(key)
                    record.owners.update(owners)
                    record_size, record_allocated, record_links = record.size, record.allocated, record.links
                    if len(record.paths) > 1:
                        if key in family_keys:
                            family_rows[key] = (record_size, record_allocated, record_links)
                        continue
                if category == 'Installation':
                    first = path.relative_to(root).parts[0]
                    name = _HOME_CATEGORIES.get(first, 'Indexes' if first.startswith('index.db') else 'Logs and state')
                else:
                    name = category
                categories[name] = categories.get(name, 0) + record_size
                if key in family_keys:
                    family_rows[key] = (record_size, record_allocated, record_links)
            except FileNotFoundError:
                if path != root:
                    issues.add('files changed during measurement')
            except OSError:
                issues.add('some entries could not be read')
        else:
            continue
        break
    allocation_known = single_allocation_known and all(row.allocated is not None for row in linked.values())
    if not allocation_known:
        issues.add('some file allocations could not be measured')
    total_allocated = single_allocated + sum(row.allocated for row in linked.values()) if allocation_known else None
    shared = sum(row.allocated for row in linked.values() if row.links > len(row.paths)) if allocation_known else None
    budget_only = {issue for issue in issues if not issue.startswith('measurement budget exhausted')}

    def complete(path: str, measured: bool) -> bool:
        return measured and not budget_only and not any(Path(path).is_relative_to(root) for root in unfinished)

    sizes = []
    linked_owned = [[] for _ in artifacts]
    for row in linked.values():
        for owner, count in row.owners.items():
            linked_owned[owner].append((row, count))
    for i, artifact in enumerate(artifacts):
        single_bytes, single_allocation, single_known, any_single = owned[i]
        rows = linked_owned[i]
        measured = any_single or bool(rows) or (not issues and any(Path(artifact.path).is_relative_to(root) for _, root in roots))
        allocation = single_known and all(row.allocated is not None for row, _count in rows)
        size = ArtifactSize(
            logical=single_bytes + sum(row.size * count for row, count in rows) if measured else None,
            unique=single_bytes + sum(row.size for row, _count in rows) if measured else None,
            allocated=single_allocation + sum(row.allocated for row, _count in rows) if measured and allocation else None,
            shared=sum(row.allocated for row, count in rows if row.links > count) if measured and allocation else None,
            # Release authority and open handles are deliberately not inferred
            # from a filesystem walk, even for an apparently unshared file.
            reclaimable=None,
            complete=complete(artifact.path, measured),
        )
        database = artifact.database
        if database is not None:
            family = {}
            for name, path in zip(('main', 'wal', 'shm'), database_family_paths(Path(artifact.path)), strict=True):
                row = family_rows.get(_key(path))
                present = row is not None
                family[name] = ArtifactSize(
                    logical=row[0] if present else (0 if measured and not issues else None),
                    unique=row[0] if present else (0 if measured and not issues else None),
                    allocated=row[1] if present else (0 if measured and not issues else None),
                    shared=(row[1] if row[2] > 1 else 0) if present and row[1] is not None else (
                        0 if not present and measured and not issues else None),
                    reclaimable=None,
                    complete=complete(str(path), present or measured and not issues),
                )
            database = replace(database, **family)
        sizes.append(replace(artifact, size=size, database=database))
    disk = {'state': 'partial' if issues else 'available', 'observed_at': utc_now().isoformat(),
            'logical_file_bytes': logical, 'unique_file_bytes': sum(categories.values()),
            'allocated_bytes': total_allocated, 'shared_allocated_bytes': shared,
            'categories': categories, 'files': single_files + len(linked), 'file_paths': file_paths,
            'entries': entries, 'duration_ms': round((time.monotonic() - started) * 1000, 1),
            'roots': [str(root) for _, root in roots]
                     + ([f'{index_base} (index family)'] if index_base is not None else []),
            'issues': sorted(issues)}
    return disk, tuple(sizes)
