"""Bounded daemon identity reads with OS ownership and physical path custody.

This code is included in the standalone relay, which has no third-party Python
dependencies. Read-only host sandbox grants remain supported; they never grant
permission to replace the certificate pin or attachment secret.
"""
from __future__ import annotations

import contextlib
import os
import stat
from pathlib import Path


def _identity_sid_text(sid):
    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    security.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    security.ConvertSidToStringSidW.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    value = ctypes.c_void_p()
    if not security.ConvertSidToStringSidW(sid, ctypes.byref(value)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.wstring_at(value)
    finally:
        kernel.LocalFree(value)


def _identity_windows_user():
    import _winapi
    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    security.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    security.OpenProcessToken.restype = wintypes.BOOL
    security.GetTokenInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p,
                                            wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
    security.GetTokenInformation.restype = wintypes.BOOL
    token = wintypes.HANDLE()
    if not security.OpenProcessToken(kernel.GetCurrentProcess(), 8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = wintypes.DWORD()
        security.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        if not 0 < size.value <= 65536:
            raise OSError('Windows user identity is unavailable')
        buffer = ctypes.create_string_buffer(size.value)
        if not security.GetTokenInformation(token, 1, buffer, len(buffer), ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        return _identity_sid_text(ctypes.c_void_p.from_buffer(buffer).value)
    finally:
        _winapi.CloseHandle(token.value)


def _identity_windows_profile_user():
    """Resolve the host profile through Windows' administrator-owned registry."""
    import winreg

    expected = os.path.normcase(os.path.abspath(Path.home()))
    matches = set()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r'SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList') as profiles:
        for index in range(winreg.QueryInfoKey(profiles)[0]):
            sid = winreg.EnumKey(profiles, index)
            if not sid.startswith('S-1-') or not all(part.isdecimal() for part in sid.split('-')[2:]):
                continue
            with winreg.OpenKey(profiles, sid) as record:
                try:
                    location, kind = winreg.QueryValueEx(record, 'ProfileImagePath')
                except FileNotFoundError:
                    continue
            if kind in {winreg.REG_SZ, winreg.REG_EXPAND_SZ} and isinstance(location, str):
                if os.path.normcase(os.path.abspath(os.path.expandvars(location))) == expected:
                    matches.add(sid)
    if len(matches) != 1:
        raise OSError('daemon publisher profile has no unique Windows identity')
    return matches.pop()


def _identity_windows_security(handle):
    """Read owner and discretionary grants from the opened kernel object."""
    import ctypes
    from ctypes import wintypes

    security = ctypes.WinDLL('advapi32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    pointer = ctypes.c_void_p
    security.GetSecurityInfo.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                        *([ctypes.POINTER(pointer)] * 5)]
    security.GetSecurityInfo.restype = wintypes.DWORD
    security.GetAce.argtypes = [pointer, wintypes.DWORD, ctypes.POINTER(pointer)]
    security.GetAce.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer

    owner, dacl, descriptor = pointer(), pointer(), pointer()
    result = security.GetSecurityInfo(handle, 1, 5, ctypes.byref(owner), None,
                                     ctypes.byref(dacl), None, ctypes.byref(descriptor))
    if result:
        raise ctypes.WinError(result)
    try:
        if not owner.value or not dacl.value:
            raise OSError('daemon identity has no owner or discretionary ACL')
        grants = []
        count = ctypes.c_ushort.from_address(dacl.value + 4).value
        for index in range(count):
            ace = pointer()
            if not security.GetAce(dacl, index, ctypes.byref(ace)):
                raise ctypes.WinError(ctypes.get_last_error())
            kind = ctypes.c_ubyte.from_address(ace.value).value
            ace_flags = ctypes.c_ubyte.from_address(ace.value + 1).value
            if ace_flags & 0x08:  # INHERIT_ONLY grants no access to this object.
                continue
            if kind in {1, 6, 10, 12}:  # Deny entries cannot expand access.
                continue
            if kind not in {0, 5, 9, 11}:
                raise OSError('daemon identity has an unsupported discretionary grant')
            mask = ctypes.c_uint32.from_address(ace.value + 4).value
            offset = 8
            if kind in {5, 11}:  # Object ACEs carry optional GUIDs before their SID.
                flags = ctypes.c_uint32.from_address(ace.value + 8).value
                offset = 12 + 16 * bool(flags & 1) + 16 * bool(flags & 2)
            grants.append((mask, _identity_sid_text(ace.value + offset)))
        return _identity_sid_text(owner), grants
    finally:
        kernel.LocalFree(descriptor)


def _identity_windows_fd(path: Path, held):
    import _winapi
    import msvcrt

    home_handle = None
    for directory in (*reversed(path.parent.parents), path.parent):
        # Traverse access enforces Windows share-delete exclusion without
        # requiring a read-only sandbox to list another user's profile.
        access = 0x20 | (0x20000 if directory == path.parent else 0)
        handle = _winapi.CreateFile(str(directory), access, 3, 0, 3, 0x02200000, 0)
        held.callback(_winapi.CloseHandle, handle)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_file_attributes & 0x400:
            raise OSError('daemon identity directory is an alias')
        home_handle = handle
    home_owner, _ = _identity_windows_security(home_handle)
    owners = {'S-1-5-18', 'S-1-5-32-544'}
    if home_owner == _identity_windows_user():
        owners.add(home_owner)
    else:
        # The reader's SID grants no writer authority over the host home. Its
        # publisher comes from the registered host profile, not pidfile data.
        owners.add(_identity_windows_profile_user())

    def require_custody(handle):
        owner, grants = _identity_windows_security(handle)
        writers = owners | {'S-1-3-0', 'S-1-3-4'}
        writes = 0x40000000 | 0x10000000 | 0xD0046
        if owner not in owners or any(mask & writes and sid not in writers for mask, sid in grants):
            raise OSError('daemon identity has untrusted ownership or write access')

    require_custody(home_handle)
    named = path.lstat()
    if (not stat.S_ISREG(named.st_mode) or named.st_file_attributes & 0x400
            or named.st_nlink != 1 or named.st_size > 128 * 1024):
        raise OSError('daemon identity file has unsafe custody or size')
    handle = _winapi.CreateFile(str(path), 0x80020000, 1, 0, 3, 0x00200000, 0)
    try:
        require_custody(handle)
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise
    held.callback(os.close, fd)
    return fd


def read_identity_bytes(path: Path) -> bytes:
    """Read one owned, bounded, single-link pidfile through retained handles."""
    path = Path(os.path.abspath(path))
    with contextlib.ExitStack() as held:
        if os.name == 'nt':
            fd = _identity_windows_fd(path, held)
        else:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            directory = os.open(path.anchor, flags)
            held.callback(os.close, directory)
            for name in path.parts[1:-1]:
                ancestor = os.fstat(directory)
                if (ancestor.st_uid not in {0, os.getuid()}
                        or ancestor.st_mode & 0o022 and not ancestor.st_mode & stat.S_ISVTX):
                    raise OSError('daemon identity has an untrusted ancestor')
                directory = os.open(name, flags, dir_fd=directory)
                held.callback(os.close, directory)
            parent = os.fstat(directory)
            if parent.st_uid != os.getuid() or parent.st_mode & 0o022:
                raise OSError('daemon identity directory has untrusted write access')
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            held.callback(os.close, fd)
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1
                or getattr(before, 'st_file_attributes', 0) & 0x400
                or before.st_size > 128 * 1024
                or os.name != 'nt' and (before.st_uid != os.getuid() or before.st_mode & 0o022)):
            raise OSError('daemon identity file has unsafe custody or size')
        remaining, blocks = before.st_size, []
        while remaining:
            block = os.read(fd, min(remaining, 64 * 1024))
            if not block:
                raise OSError('daemon identity changed during reading')
            remaining -= len(block)
            blocks.append(block)
        after = os.fstat(fd)
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise OSError('daemon identity changed during reading')
        return b''.join(blocks)


def held_file_replaced(fd: int, path: Path) -> bool:
    """Whether ``path`` no longer names the file held open as ``fd``.

    A completed purge removes released lock files from the control
    directories. A process that opened one just before then, and locks it
    afterwards, would hold a file that no later process can reach, so every
    acquirer of those files re-checks after locking and retries on the file
    the path names now.
    """
    try:
        current = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        return True
    return not os.path.samestat(os.fstat(fd), current)


#: Why a probe whose file was replaced again after one re-probe proves nothing about the lock.
PROBED_FILE_REPLACED = 'its file was replaced while it was probed'
