"""Page through one Windows folder at a time during name discovery."""
from __future__ import annotations

import os
import stat
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

from daecore._walk_scratch import WINDOW, scratch_database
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


class _FolderIds:
    """Use the walk's encrypted scratch for names and 128-bit file IDs beyond one page."""

    def __init__(self, scope, check_cancelled):
        self.scope = scope
        self.check_cancelled = check_cancelled
        self.conn = None

    @property
    def started(self):
        return self.conn is not None

    def add(self, entries):
        if self.check_cancelled is not None:
            self.check_cancelled()
        if self.conn is None:
            self.conn = scratch_database(self.scope)
            self.conn.execute('CREATE TABLE ids(folded TEXT, name TEXT, id BLOB, PRIMARY KEY(folded,name)) WITHOUT ROWID')
        self.volume = next(iter(entries.values())).st_dev
        self.conn.executemany('INSERT OR REPLACE INTO ids VALUES(?,?,?)', (
            (os.path.normcase(name), name, info.st_ino.to_bytes(16, 'little')) for name, info in entries.items()
        ))

    def pages(self, limit):
        rows = self.conn.execute('SELECT name,id FROM ids ORDER BY folded,name')
        while True:
            page = {name: SimpleNamespace(st_dev=self.volume, st_ino=int.from_bytes(value, 'little'))
                    for name, value in islice(rows, limit)}
            if not page:
                return
            yield page
            del page


class NameDirectory:
    """Only the current folder can supply identities. Never carry them across scans."""

    def __init__(self, root: Path, check_cancelled=None):
        self.check_cancelled = check_cancelled
        self.root = root
        self.folder = None
        self.entries = {}
        self.pages = None
        self.count = 0
        self.used = False

    @classmethod
    def for_root(cls, root: Path, resolved: Path, check_cancelled=None) -> NameDirectory | None:
        if os.name == 'nt' and str(root) == str(resolved):
            return cls(root, check_cancelled)
        return None

    def close(self) -> None:
        self.entries = {}
        if self.pages is not None:
            self.pages.close()
            self.pages = None

    def finish(self) -> None:
        self.close()
        # Moving an ancestor behind a junction can preserve both parent and file IDs.
        if self.used and os.path.realpath(self.physical, strict=True) != self.physical:
            raise FileChangedError('folder redirected during name scan')
        self.used = False

    def list_files(self, folder: str) -> dict:
        """Return file identities only for a directory that stayed put through enumeration."""
        if INTRINSIC_SKIP_DIRS.intersection(folder.split('/')):
            return {}
        self.physical = str(physical_path(self.root / folder))
        self.identity = _directory_id(self.physical)
        if self.identity is None:
            return {}
        self.pages = self.list_pages()
        return self._next_page()

    def list_pages(self):
        from daecore._windows_directory import ordinary_pages

        with ExitStack() as scope:
            yield from ordinary_pages(self.physical, WINDOW, _FolderIds(scope, self.check_cancelled))

    def _next_page(self):
        self.entries = {}
        entries = next(self.pages, {})
        if not entries or _directory_id(self.physical) != self.identity:
            self.close()
            return {}
        self.last = max(map(os.path.normcase, entries))
        return entries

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
            # Order only guides when to advance. Always require the exact spelling.
            elif self.entries and name not in self.entries and os.path.normcase(name) > self.last:
                self.entries = self._next_page()
            listed = self.entries.get(name)
            if listed is None or code_file(name):
                return None
            return self._current(name, listed)
        except InterruptedError:
            raise
        except OSError:
            self.close()
            return None

    def _current(self, name: str, listed) -> os.stat_result | None:
        # A junction can still reach the same file ID after its parent moves.
        current = os.stat(os.path.join(self.physical, name), follow_symlinks=False)
        if _directory_id(self.physical) != self.identity:
            self.close()
            return None
        if not stat.S_ISREG(current.st_mode) or not _plain(current):
            return None
        if (current.st_dev, current.st_ino) != (listed.st_dev, listed.st_ino):
            return None
        self.used = True
        return current
