"""Observe a directory by its metadata without reading any file contents."""
from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_MAX_SIBLINGS = 256


@dataclass(frozen=True)
class RootObservation:
    state: str  # present, missing, inaccessible, replaced
    path: str
    identity: str = ''
    detail: str = ''

    def __post_init__(self) -> None:
        if self.state not in {'present', 'missing', 'inaccessible', 'replaced'}:
            raise ValueError('invalid workspace root observation')


def parse_root_identity(token: str) -> tuple[int, int, int, str]:
    if len(token) > 512:
        raise ValueError('workspace filesystem identity exceeds its bound')
    parts = json.loads(token)
    if not isinstance(parts, list) or len(parts) != 4:
        raise ValueError('invalid workspace filesystem identity')
    if not _valid_numbers(parts) or not isinstance(parts[3], str):
        raise ValueError('invalid workspace filesystem identity')
    if parts[3]:
        _check_volume(parts[3])
    return tuple(parts)


def _valid_numbers(parts):
    if any(type(value) is not int or value < 0 for value in parts[:3]):
        return False
    return parts[1] < 1 << 128


def _check_volume(volume):
    import uuid

    prefix = '\\\\?\\Volume{'
    if not volume.startswith(prefix) or not volume.endswith('}\\'):
        raise ValueError('invalid workspace volume identity')
    uuid.UUID(volume[len(prefix):-2])


def root_identity(path: Path) -> str:
    info = path.stat()
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(str(path))
    volume = ''
    if os.name == 'nt':
        volume_path = _windows_path(path=path, volume_guid=True)
        if volume_path.startswith('\\\\?\\Volume{'):
            volume = volume_path[:volume_path.index('}') + 2]
    return json.dumps([
        info.st_dev, info.st_ino, getattr(info, 'st_birthtime_ns', 0), volume,
    ], separators=(',', ':'))


def _same_identity(left: str, right: str, *, moved: bool = False) -> bool:
    a, b = parse_root_identity(left), parse_root_identity(right)
    return a == b and (not moved or bool(a[1] and a[2]))


def _retry_without_guid(volume_guid, error):
    return volume_guid and error in {1, 3, 50, 87}


def _windows_path(*, path: Path | None = None, identity: str = '', volume_guid: bool = False) -> str:
    """Resolve a directory handle, or reopen its exact file id on the known volume."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR,
                                                wintypes.DWORD, wintypes.DWORD]
    kernel.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    invalid = ctypes.c_void_p(-1).value
    # Attribute access, sharing deletion as well as reads/writes: monitoring
    # must never prevent the rename it is observing.
    handle = kernel.CreateFileW(str(path) if path else parse_root_identity(identity)[3],
                                0x80, 7, None, 3, 0x02000000, None)
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if identity:
            class FileId(ctypes.Union):
                _fields_ = [('short', ctypes.c_ulonglong), ('extended', ctypes.c_ubyte * 16)]

            class Descriptor(ctypes.Structure):
                _fields_ = [('size', wintypes.DWORD), ('kind', ctypes.c_int), ('value', FileId)]

            number = parse_root_identity(identity)[1]
            descriptor = Descriptor()
            descriptor.size = ctypes.sizeof(descriptor)
            descriptor.kind = 0 if number < 1 << 64 else 2
            descriptor.value.extended[:] = number.to_bytes(16, 'little')
            kernel.OpenFileById.argtypes = [wintypes.HANDLE, ctypes.POINTER(Descriptor),
                                           wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
            kernel.OpenFileById.restype = wintypes.HANDLE
            found = kernel.OpenFileById(handle, ctypes.byref(descriptor), 0x80, 7, None, 0x02000000)
            if found == invalid:
                raise ctypes.WinError(ctypes.get_last_error())
            kernel.CloseHandle(handle)
            handle = found
        buffer = ctypes.create_unicode_buffer(32768)
        count = kernel.GetFinalPathNameByHandleW(handle, buffer, len(buffer), int(volume_guid))
        if not count and _retry_without_guid(volume_guid, ctypes.get_last_error()):
            # Only a successful open allows a network path without a volume GUID.
            count = kernel.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0)
        if not count:
            raise ctypes.WinError(ctypes.get_last_error())
        if count >= len(buffer):
            raise OSError('workspace path exceeds the filesystem path bound')
        value = buffer.value
        if volume_guid:
            return value
        if value.startswith('\\\\?\\UNC\\'):
            return '\\\\' + value[8:]
        return value[4:] if value.startswith('\\\\?\\') else value
    finally:
        kernel.CloseHandle(handle)


def _find_move(root: Path, identity: str) -> Path | None:
    parts = parse_root_identity(identity)
    if not parts[1] or not parts[2]:
        return None
    if os.name == 'nt' and parts[3]:
        candidate = _move_by_id(identity)
        if candidate is not None:
            return candidate
    return _nearby(root, identity)


def _move_by_id(identity):
    try:
        candidate = Path(_windows_path(identity=identity))
        if _same_identity(root_identity(candidate), identity, moved=True):
            return candidate
    except OSError:
        pass
    return None


def _nearby(root, identity):
    try:
        with os.scandir(root.parent) as siblings:
            for index, sibling in enumerate(siblings):
                if index >= _MAX_SIBLINGS:
                    break
                if _matches_sibling(sibling, identity):
                    return Path(sibling.path)
    except OSError:
        pass
    return None


def _matches_sibling(sibling, identity):
    try:
        return sibling.is_dir(follow_symlinks=False) and _same_identity(
            root_identity(Path(sibling.path)), identity, moved=True,
        )
    except OSError:
        return False


def _original_storage_accessible(root: Path, identity: str) -> bool:
    if not identity:
        # A never-observed old registration has no evidence that a missing
        # mount was this volume. It remains available for explicit removal.
        return False
    device, _inode, _birth, volume = parse_root_identity(identity)
    if volume and Path(volume).stat().st_dev != device:
        return False
    parent = root.parent
    while True:
        try:
            info = parent.stat()
            return stat.S_ISDIR(info.st_mode) and info.st_dev == device
        except FileNotFoundError:
            if parent == parent.parent:
                return False
            parent = parent.parent


def _storage_still_here(root: Path) -> bool:
    """Broken links and empty mount points cannot prove the storage is online."""
    parent = root.parent
    while True:
        try:
            parent.stat()
        except FileNotFoundError:
            if os.path.lexists(parent) or parent == parent.parent:
                return False
            parent = parent.parent
            continue
        with os.scandir(parent) as entries:
            return next(entries, None) is not None


def _present_observation(path: Path, identity: str) -> RootObservation:
    # A directory can expose attributes while denying a listing.
    if not os.access(path, os.R_OK | os.X_OK):
        raise PermissionError(f'workspace root cannot be read or traversed: {path}')
    with os.scandir(path) as entries:
        next(entries, None)
    return RootObservation('present', str(path.resolve(strict=True)), identity)


def replacement(root: str, actual: str) -> RootObservation:
    from daecore.workspace.scope import command_argument

    return RootObservation('replaced', root, actual, detail=(
        'a different directory occupies the registered path; '
        f'run `daecore add {command_argument(root)}` to adopt it'
    ))


def inspect_root(root: str, identity: str = '') -> RootObservation:
    path = Path(root)
    replaced = False
    if identity:
        parse_root_identity(identity)
    try:
        actual = root_identity(path)
        if not identity or _same_identity(actual, identity):
            return _present_observation(path, actual)
        # The old spelling now names another directory; it cannot inherit
        # registration even when every document happens to be identical.
        replaced = True
    except (FileNotFoundError, NotADirectoryError):
        pass
    except OSError as exc:
        return RootObservation('inaccessible', root, detail=str(exc))
    if identity:
        moved = _find_move(path, identity)
        if moved is not None:
            try:
                return _present_observation(moved, identity)
            except OSError as exc:
                return RootObservation('inaccessible', root, detail=str(exc))
    if replaced:
        return replacement(root, actual)
    return _absence(root, lambda: _original_storage_accessible(path, identity))


def _absence(root: str, storage_accessible: Callable[[], bool]) -> RootObservation:
    try:
        if storage_accessible():
            return RootObservation('missing', root)
    except OSError as exc:
        return RootObservation('inaccessible', root, detail=str(exc))
    return RootObservation('inaccessible', root, detail='original storage is unavailable or unverified')


def inspect_folder(root: str, identity: str = '') -> RootObservation:
    """A folder belongs to its consented path, even after the app recreates it."""
    path = Path(root)
    try:
        return _present_observation(path, root_identity(path))
    except (FileNotFoundError, NotADirectoryError):
        if identity:
            return _absence(root, lambda: _original_storage_accessible(path, identity))
        return _absence(root, lambda: _storage_still_here(path))
    except OSError as exc:
        return RootObservation('inaccessible', root, detail=str(exc))
