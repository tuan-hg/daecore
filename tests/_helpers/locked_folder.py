"""A folder that exists but that no program can list, as when its permissions deny it."""
from __future__ import annotations

import os
from contextlib import contextmanager


@contextmanager
def deny_listing(folder):
    if os.name == 'nt':
        import ntsecuritycon
        import win32con
        import win32file

        # A privileged runner can bypass an ACL. Exclude other directory readers.
        handle = win32file.CreateFile(str(folder), ntsecuritycon.FILE_LIST_DIRECTORY, 0, None,
                                      win32con.OPEN_EXISTING, win32con.FILE_FLAG_BACKUP_SEMANTICS, None)
        try:
            yield
        finally:
            handle.Close()
    else:
        folder.chmod(0)
        try:
            yield
        finally:
            folder.chmod(0o700)


__all__ = ['deny_listing']
