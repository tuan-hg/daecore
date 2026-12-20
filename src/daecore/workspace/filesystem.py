"""Encode physical directory identities and validate file checker observations."""
from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path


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
        volume_path = _windows_volume_path(path)
        if volume_path.startswith('\\\\?\\Volume{'):
            volume = volume_path[:volume_path.index('}') + 2]
    return json.dumps([
        info.st_dev, info.st_ino, getattr(info, 'st_birthtime_ns', 0), volume,
    ], separators=(',', ':'))


def _windows_volume_path(path: Path) -> str:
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
    handle = kernel.CreateFileW(str(path), 0x80, 7, None, 3, 0x02000000, None)
    if handle == invalid:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        count = kernel.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 1)
        if not count and ctypes.get_last_error() in {1, 3, 50, 87}:
            # Only a successful open allows a network path without a volume GUID.
            count = kernel.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0)
        if not count:
            raise ctypes.WinError(ctypes.get_last_error())
        if count >= len(buffer):
            raise OSError('workspace path exceeds the filesystem path bound')
        return buffer.value
    finally:
        kernel.CloseHandle(handle)


def replacement(root: str, actual: str) -> RootObservation:
    from daecore.workspace.scope import command_argument

    return RootObservation('replaced', root, actual, detail=(
        'a different directory occupies the registered path; '
        f'run `daecore add {command_argument(root)}` to adopt it'
    ))
