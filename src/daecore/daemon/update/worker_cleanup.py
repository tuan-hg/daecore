"""Remove obsolete Windows worker images from the managed interpreters in an update."""
from __future__ import annotations

import os
import stat
from contextlib import ExitStack

from daecore import file_probe, paths, runtime_use
from daecore.private_files import control_directory
from daecore.relay_support import runtime_selection, windows_images

_FOLDER = 'daecore-workspace'
_IMAGE = 'Daecore.exe'
_LIBRARIES = {'python314.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'}


def _managed_base(runtime):
    from _daecore_entry import managed_python_root
    from daecore.release_install import versioned_python_folder

    if runtime is None or runtime.parent != paths.home() / 'runtime':
        return None
    if not runtime_use.is_managed_runtime_location(runtime):
        return None
    runtime_use.runtime_directory_identity(runtime)
    if not runtime_use.runtime_use_record(runtime):
        return None
    python = runtime_selection.venv_base_python(runtime)
    if python is None or python.name.lower() != 'python.exe' or python.parent.parent != managed_python_root():
        return None
    return python.parent if versioned_python_folder(python.parent) else None


def _hold(stack, path, *, directory=False):
    import ntsecuritycon as nt
    import win32con
    import win32file

    handle = win32file.CreateFile(
        str(path), nt.DELETE | nt.FILE_READ_DATA | nt.FILE_READ_ATTRIBUTES,
        win32con.FILE_SHARE_READ, None, win32con.OPEN_EXISTING,
        win32file.FILE_FLAG_OPEN_REPARSE_POINT | win32file.FILE_FLAG_BACKUP_SEMANTICS, None,
    )
    stack.callback(handle.Close)
    attributes = win32file.GetFileInformationByHandle(handle)[0]
    if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT or bool(attributes & stat.FILE_ATTRIBUTE_DIRECTORY) != directory:
        raise OSError(f'unexpected worker file type: {path}')
    return handle


def _original(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not info.st_ino or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f'unverified interpreter file: {path}')
    return info


def _verify_member(base, path, handle):
    python = base / 'python.exe'
    original = python if path.name == _IMAGE else base / path.name
    info = _original(path)
    if os.path.samestat(info, _original(original)):
        return
    if path.name == _IMAGE and info.st_nlink == 1:
        import win32file

        expected = windows_images.labeled_interpreter(python, 'Daecore File Check')
        if expected and win32file.ReadFile(handle, len(expected) + 1)[1] == expected:
            return
    raise OSError(f'unrecognized worker file: {path}')


def _members(stack, base, folder):
    names = set(os.listdir(folder))
    if names - _LIBRARIES - {_IMAGE}:
        raise OSError(f'unexpected files in obsolete worker folder: {folder}')
    handles = {}
    # Check every remaining member before removing any. A retry can find a partial set.
    for name in sorted(names):
        path = folder / name
        handle = _hold(stack, path)
        _verify_member(base, path, handle)
        handles[name] = handle
    return handles


def _unlink_library(handle):
    import ctypes
    from ctypes import wintypes

    # The updater can have the original DLL mapped. Unlink only the verified name on close.
    disposition_ex = 21
    delete, posix_semantics = 1, 2
    flags = wintypes.DWORD(delete | posix_semantics)
    set_info = ctypes.WinDLL('kernel32', use_last_error=True).SetFileInformationByHandle
    set_info.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    set_info.restype = wintypes.BOOL
    if not set_info(int(handle), disposition_ex, ctypes.byref(flags), ctypes.sizeof(flags)):
        raise ctypes.WinError(ctypes.get_last_error())


def _remove(base):
    import win32file

    with control_directory(base, trusted=True), ExitStack() as held:
        folder = base / _FOLDER
        if not file_probe.path_exists(folder, follow_symlinks=False):
            return
        directory = _hold(held, folder, directory=True)
        with ExitStack() as files:
            members = _members(files, base, folder)
            # A running image must stop cleanup before any library link is removed.
            if _IMAGE in members:
                win32file.SetFileInformationByHandle(members.pop(_IMAGE), win32file.FileDispositionInfo, True)
            for handle in members.values():
                _unlink_library(handle)
        win32file.SetFileInformationByHandle(directory, win32file.FileDispositionInfo, True)


def remove_from_interpreters(runtimes):
    """The previous app and its replacement can share one interpreter."""
    for base in dict.fromkeys(map(_managed_base, runtimes)):
        if base is not None:
            _remove(base)
