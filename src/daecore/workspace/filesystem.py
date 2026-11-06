"""Metadata-only root probes. Run behind the monitor's process deadline.

Content, Git remotes and copied marker files are never move authority. A move
needs the same volume, file id and creation time. Filesystems without a stable
creation time can report availability but cannot prove a discovered move.
"""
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
    if (not isinstance(parts, list) or len(parts) != 4
            or any(type(value) is not int or value < 0 for value in parts[:3])
            or parts[1] >= 1 << 128
            or not isinstance(parts[3], str)):
        raise ValueError('invalid workspace filesystem identity')
    if parts[3]:
        import uuid

        prefix = '\\\\?\\Volume{'
        if not parts[3].startswith(prefix) or not parts[3].endswith('}\\'):
            raise ValueError('invalid workspace volume identity')
        uuid.UUID(parts[3][len(prefix):-2])
    return tuple(parts)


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
        if not count and volume_guid and ctypes.get_last_error() in {1, 3, 50, 87}:
            # Network directories can have stable IDs without a local volume
            # GUID. Fall back only after opening the actual directory handle;
            # a missing path or access denial during open is still an error.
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
        try:
            candidate = Path(_windows_path(identity=identity))
            if _same_identity(root_identity(candidate), identity, moved=True):
                return candidate
        except OSError:
            # Unsupported lookup or a denied destination is not proof of a
            # move. Nearby discovery still uses the same identity check.
            pass
    try:
        with os.scandir(root.parent) as siblings:
            for index, sibling in enumerate(siblings):
                if index >= _MAX_SIBLINGS:
                    break
                try:
                    if sibling.is_dir(follow_symlinks=False):
                        candidate = Path(sibling.path)
                        if _same_identity(root_identity(candidate), identity, moved=True):
                            return candidate
                except OSError:
                    continue
    except OSError:
        pass
    return None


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
    """The closest proof available for a folder with no recorded volume to compare.

    A broken link on the way up means the folder's real home is out of reach, and
    an empty directory may be a mount point with nothing mounted.
    """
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
    # Attributes may be readable even when directory listing is denied. Check
    # root access without walking children or opening their contents; failures
    # inside an otherwise readable tree still belong to the source reader.
    if not os.access(path, os.R_OK | os.X_OK):
        raise PermissionError(f'workspace root cannot be read or traversed: {path}')
    with os.scandir(path) as entries:
        next(entries, None)
    return RootObservation('present', str(path.resolve(strict=True)), identity)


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
        from daecore.workspace.scope import command_argument

        return RootObservation('replaced', root, actual, detail=(
            'a different directory occupies the registered path; '
            f'run `daecore add {command_argument(root)}` to adopt it'
        ))
    return _absence(root, lambda: _original_storage_accessible(path, identity))


def _absence(root: str, storage_accessible: Callable[[], bool]) -> RootObservation:
    try:
        if storage_accessible():
            return RootObservation('missing', root)
    except OSError as exc:
        return RootObservation('inaccessible', root, detail=str(exc))
    return RootObservation('inaccessible', root, detail='original storage is unavailable or unverified')


def inspect_folder(root: str, identity: str = '') -> RootObservation:
    """``inspect_root`` for a folder an agent app owns, known by its path alone.

    The app may recreate it, which is the same folder, and nothing follows it to
    a new path, so moving it away counts as absence. A folder that vanished before
    its identity was ever recorded still has to leave some day, so what is left
    above it stands in for the volume comparison.
    """
    path = Path(root)
    try:
        return _present_observation(path, root_identity(path))
    except (FileNotFoundError, NotADirectoryError):
        if identity:
            return _absence(root, lambda: _original_storage_accessible(path, identity))
        return _absence(root, lambda: _storage_still_here(path))
    except OSError as exc:
        return RootObservation('inaccessible', root, detail=str(exc))
