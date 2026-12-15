"""One replaceable link, only between direct children of the held private relay root."""
from __future__ import annotations

import os
import re
import struct
import uuid
from pathlib import Path

from daecore import private_files


def slot_name(value: str) -> bool:
    return bool(re.fullmatch('[0-9a-f]{64}', value))


def _junction(target: Path) -> bytes:
    """Mount-point data. Offsets count bytes from the start of the two UTF-16 names."""
    if not target.is_absolute() or not re.fullmatch('[a-zA-Z]:', target.drive):
        raise OSError('the relay needs a local drive')
    display = str(target).encode('utf-16-le')
    actual = '\\??\\'.encode('utf-16-le') + display
    names = actual + b'\0\0' + display + b'\0\0'
    if len(names) + 16 > 16384:
        raise OSError('the relay path is too long for a junction')
    return struct.pack('<IHHHHHH', 0xa0000003, 8 + len(names), 0, 0, len(actual), len(actual) + 2, len(display)) + names


def _destination(handle, root: Path) -> Path:
    import win32file

    raw = win32file.DeviceIoControl(handle, 0x900a8, None, 16384)  # FSCTL_GET_REPARSE_POINT
    try:
        name = raw[-130:-2].decode('utf-16-le')
    except UnicodeError as exc:
        raise OSError('invalid relay junction') from exc
    # Compare both names, offsets and tag. Do not follow a link to discover
    # that it resolves back into the right directory through some other link.
    if not slot_name(name) or raw != _junction(root / name):
        raise OSError('unexpected relay junction')
    return root / name


def selected(root: Path, parent: int | None) -> Path | None:
    try:
        if os.name == 'nt':
            with private_files.private_windows_link_handle(root / 'active', writable=False) as handle:
                return _destination(handle, root)
        info = os.stat('active', dir_fd=parent, follow_symlinks=False)
        name = os.readlink('active', dir_fd=parent)
        if info.st_uid != os.getuid() or not slot_name(name):
            raise OSError('unexpected relay link')
        return root / name
    except FileNotFoundError:
        return None


def _set_junction(handle, target: Path) -> None:
    import win32file

    win32file.DeviceIoControl(handle, 0x900a4, _junction(target), 0)  # FSCTL_SET_REPARSE_POINT
    if _destination(handle, target.parent) != target:
        raise OSError('the relay junction did not switch')


def switch(root: Path, parent: int | None, previous: Path | None, target: Path | None) -> None:
    """Replace a checked selection under the publication lock. Never unlink before a switch."""
    if target == previous:
        return
    if target is not None and (target.parent != root or not slot_name(target.name)):
        raise OSError('invalid relay destination')
    if selected(root, parent) != previous:
        raise OSError('the selected relay changed')
    pending = '.next-' + uuid.uuid4().hex
    if os.name != 'nt':
        if target is None:
            os.unlink('active', dir_fd=parent)
        else:
            os.symlink(target.name, pending, dir_fd=parent)
            try:
                os.replace(pending, 'active', src_dir_fd=parent, dst_dir_fd=parent)
            except OSError:
                os.unlink(pending, dir_fd=parent)
                raise
        os.fsync(parent)
    elif target is None:
        (root / 'active').rmdir()  # RemoveDirectory on the junction leaves the destination alone.
    elif previous is None:
        path = root / pending
        private_files.create_private_directory(path)
        try:
            with private_files.private_windows_link_handle(path, writable=True) as handle:
                _set_junction(handle, target)
            path.rename(root / 'active')
        except OSError:
            path.rmdir()
            raise
    else:
        with private_files.private_windows_link_handle(root / 'active', writable=True) as handle:
            if _destination(handle, root) != previous:
                raise OSError('the selected relay changed')
            _set_junction(handle, target)
    if selected(root, parent) != target:
        raise OSError('the permanent relay command did not switch')
