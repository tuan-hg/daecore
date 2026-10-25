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


def measure(roots: tuple[tuple[str, Path], ...], *, index_family: tuple[Path, Pattern[str]] | None,
            artifacts: tuple[ArtifactObservation, ...], seconds: float,
            max_entries: int) -> tuple[dict, tuple[ArtifactObservation, ...]]:
    started = time.monotonic()
    deadline = started + seconds
    directories = set()
    records = {}
    categories: dict[str, int] = {}
    issues = set()
    entries = 0
    logical = 0
    file_paths = 0
    artifact_roots: dict[str, set[int]] = {}
    for i, item in enumerate(artifacts):
        for path in (item.path, *item.members):
            artifact_roots.setdefault(os.path.normcase(os.path.abspath(path)), set()).add(i)
    index_base, index_pattern = (None, None) if index_family is None else index_family
    walk_roots = (*roots, *((('Indexes', index_base.parent),) if index_base is not None else ()))
    for category, root in walk_roots:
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
        stack = [root]
        while stack:
            path = stack.pop()
            if time.monotonic() >= deadline or entries >= max_entries:
                issues.add('measurement budget exhausted')
                break
            entries += 1
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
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
                                issues.add('measurement budget exhausted')
                                break
                            if index_parent:
                                entries += 1
                                if index_pattern.fullmatch(child.name) is None:
                                    if os.path.normcase(child.name).startswith((os.path.normcase(index_base.name) + '.', os.path.normcase(index_base.name) + '-')):
                                        issues.add('unrecognized index artifacts excluded')
                                    continue
                            stack.append(Path(child.path))
                    continue
                if not stat.S_ISREG(info.st_mode):
                    issues.add('nonregular entries excluded')
                    continue
                key = os.path.normcase(os.path.abspath(path))
                record = records.get(identity)
                if record is not None and key in record['paths']:
                    continue
                logical += info.st_size
                file_paths += 1
                if record is None:
                    name = category
                    if category == 'Installation':
                        first = path.relative_to(root).parts[0]
                        name = _HOME_CATEGORIES.get(first, 'Indexes' if first.startswith('index.db') else 'Logs and state')
                    categories[name] = categories.get(name, 0) + info.st_size
                    record = {'size': info.st_size, 'allocated': _allocated_bytes(path, info),
                              'links': info.st_nlink, 'paths': set(), 'owners': Counter()}
                    records[identity] = record
                elif record['size'] != info.st_size or record['links'] != info.st_nlink:
                    issues.add('files changed during measurement')
                    record['allocated'] = None
                record['paths'].add(key)
                owners = set()
                for parent in (path, *path.parents):
                    owners.update(artifact_roots.get(os.path.normcase(os.path.abspath(parent)), ()))
                record['owners'].update(owners)
            except FileNotFoundError:
                if path != root:
                    issues.add('files changed during measurement')
            except OSError:
                issues.add('some entries could not be read')
    allocation_known = all(row['allocated'] is not None for row in records.values())
    if not allocation_known:
        issues.add('some file allocations could not be measured')
    total_allocated = sum(row['allocated'] for row in records.values()) if allocation_known else None
    shared = sum(row['allocated'] for row in records.values()
                 if row['links'] > len(row['paths'])) if allocation_known else None
    owned_records = [[] for _ in artifacts]
    for row in records.values():
        for owner in row['owners']:
            owned_records[owner].append(row)
    def evidence(selected, *, measured):
        allocated = all(row['allocated'] is not None for row, _count in selected)
        return ArtifactSize(
            logical=sum(row['size'] * count for row, count in selected) if measured else None,
            unique=sum(row['size'] for row, _count in selected) if measured else None,
            allocated=sum(row['allocated'] for row, _count in selected) if measured and allocated else None,
            shared=sum(row['allocated'] for row, count in selected if row['links'] > count)
            if measured and allocated else None,
            # Release authority and open handles are deliberately not inferred
            # from a filesystem walk, even for an apparently unshared file.
            reclaimable=None,
            complete=measured and not issues,
        )
    by_path = {path: row for row in records.values() for path in row['paths']}
    sizes = []
    for i, artifact in enumerate(artifacts):
        owned = owned_records[i]
        measured = bool(owned) or (not issues and any(Path(artifact.path).is_relative_to(root) for _, root in roots))
        size = evidence([(row, row['owners'][i]) for row in owned], measured=measured)
        database = artifact.database
        if database is not None:
            family = {}
            for name, path in zip(('main', 'wal', 'shm'), database_family_paths(Path(artifact.path)), strict=True):
                row = by_path.get(os.path.normcase(os.path.abspath(path)))
                family[name] = evidence([(row, 1)] if row is not None else [],
                                        measured=row is not None or measured and not issues)
            database = replace(database, **family)
        sizes.append(replace(artifact, size=size, database=database))
    disk = {'state': 'partial' if issues else 'available', 'observed_at': utc_now().isoformat(),
            'logical_file_bytes': logical, 'unique_file_bytes': sum(categories.values()),
            'allocated_bytes': total_allocated, 'shared_allocated_bytes': shared,
            'categories': categories, 'files': len(records), 'file_paths': file_paths,
            'entries': entries, 'duration_ms': round((time.monotonic() - started) * 1000, 1),
            'roots': [str(root) for _, root in roots]
                     + ([f'{index_base} (index family)'] if index_base is not None else []),
            'issues': sorted(issues)}
    return disk, tuple(sizes)
