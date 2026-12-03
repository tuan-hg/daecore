"""Metadata for ordinary children of one pinned Windows directory, including their full file IDs."""
import ctypes
import os
import stat
import struct
from ctypes import wintypes
from functools import cache
from types import SimpleNamespace

# Fixed fields of FILE_ID_EXTD_DIR_INFO, followed by its variable-sized UTF-16 name.
# Skip the file index, creation/access times, change time, allocation size, EA size and reparse tag.
_ENTRY = struct.Struct('<I20xq8xq8xII8x16s')


@cache
def _kernel():
    dll = ctypes.WinDLL('kernel32', use_last_error=True)
    dll.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    dll.CreateFileW.restype = wintypes.HANDLE
    dll.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    dll.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    dll.CloseHandle.argtypes = [wintypes.HANDLE]
    return dll


def ordinary_files(physical, limit):
    """Return directory-entry observations only when a single contained directory supplies the name and stamp.

    An unavailable interface, a large folder, a different spelling or a reparse point uses individual observations.
    No content is opened. Keep delete sharing so a survey never pins a user's folder in place.
    """
    dll = _kernel()
    handle = dll.CreateFileW(physical, 1 | 0x80, 7, None, 3, 0x02000000, None)
    if handle == wintypes.HANDLE(-1).value:
        return {}
    try:
        actual = ctypes.create_unicode_buffer(32768)
        length = dll.GetFinalPathNameByHandleW(handle, actual, len(actual), 0)
        if not 0 < length < len(actual) or actual.value != physical:
            return {}
        volume = (ctypes.c_uint64 * 3)()
        if not dll.GetFileInformationByHandleEx(handle, 18, volume, ctypes.sizeof(volume)):  # FileIdInfo
            return {}
        buf = ctypes.create_string_buffer(65536)
        found = {}
        while dll.GetFileInformationByHandleEx(handle, 19, buf, len(buf)):  # FileIdExtdDirectoryInfo
            offset = 0
            while True:
                following, written, size, attributes, name_bytes, file_id = _ENTRY.unpack_from(buf, offset)
                if not attributes & (stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_DIRECTORY
                                     | stat.FILE_ATTRIBUTE_DEVICE):
                    name = ctypes.wstring_at(ctypes.addressof(buf) + offset + _ENTRY.size, name_bytes // 2)
                    inode = int.from_bytes(file_id, 'little')
                    if inode:
                        found[name] = SimpleNamespace(st_mode=stat.S_IFREG, st_size=size,
                                                      st_mtime_ns=(written - 116444736000000000) * 100,
                                                      st_dev=volume[0], st_ino=inode,
                                                      st_file_attributes=attributes)
                    if len(found) > limit:
                        return {}
                if not following:
                    break
                offset += following
        if ctypes.get_last_error() != 18 or os.path.realpath(physical) != physical:  # ERROR_NO_MORE_FILES
            return {}
        return found
    finally:
        dll.CloseHandle(handle)
