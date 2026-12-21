"""Reuse one bounded Windows folder listing during name discovery."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from daecore._walk_scratch import WINDOW
from daecore.file_read import FileChangedError
from daecore.filesystem_walk import INTRINSIC_SKIP_DIRS, physical_path
from daecore.name_presence import code_file


def _plain(info) -> bool:
    special = stat.FILE_ATTRIBUTE_REPARSE_POINT | stat.FILE_ATTRIBUTE_DEVICE
    return bool(info.st_ino) and not info.st_file_attributes & special


def _directory_id(folder: str):
    info = os.stat(folder, follow_symlinks=False)
    if stat.S_ISDIR(info.st_mode) and _plain(info):
        return info.st_dev, info.st_ino, info.st_mtime_ns
    return None


class NameDirectory:
    """Only the current folder can supply identities. Never carry them across scans."""

    def __init__(self, root: Path):
        self.root = root
        self.folder = None
        self.entries = {}
        self.count = 0
        self.used = False

    @classmethod
    def for_root(cls, root: Path, resolved: Path) -> NameDirectory | None:
        if os.name == 'nt' and str(root) == str(resolved):
            return cls(root)
        return None

    def finish(self) -> None:
        # Moving an ancestor behind a junction can preserve both parent and file IDs.
        if self.used and os.path.realpath(self.physical, strict=True) != self.physical:
            raise FileChangedError('folder redirected during name scan')
        self.entries = {}
        self.used = False

    def list_files(self, folder: str) -> dict:
        """Return file identities only for a directory that stayed put through enumeration."""
        from daecore._windows_directory import ordinary_files

        if INTRINSIC_SKIP_DIRS.intersection(folder.split('/')):
            return {}
        self.physical = str(physical_path(self.root / folder))
        self.identity = _directory_id(self.physical)
        if self.identity is None:
            return {}
        entries = ordinary_files(self.physical, WINDOW)
        if entries and _directory_id(self.physical) == self.identity:
            return entries
        return {}

    def lookup(self, relative: str) -> os.stat_result | None:
        folder, _, name = relative.rpartition('/')
        if self.folder != folder:
            self.finish()
            self.folder = folder
            self.count = 0
        self.count += 1
        try:
            # Avoid an extra directory read for the smallest folders.
            if self.count == 4:
                self.entries = self.list_files(folder)
            listed = self.entries.get(name)
            if listed is None or code_file(name):
                return None
            return self._current(name, listed)
        except InterruptedError:
            raise
        except OSError:
            self.entries = {}
            return None

    def _current(self, name: str, listed) -> os.stat_result | None:
        # A junction can still reach the same file ID after its parent moves.
        current = os.stat(os.path.join(self.physical, name), follow_symlinks=False)
        if _directory_id(self.physical) != self.identity:
            self.entries = {}
            return None
        if not stat.S_ISREG(current.st_mode) or not _plain(current):
            return None
        if (current.st_dev, current.st_ino) != (listed.st_dev, listed.st_ino):
            return None
        self.used = True
        return current
