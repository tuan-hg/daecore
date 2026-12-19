"""Which notifications of the file system reach the watcher: repeats of the same file state are dropped."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from daecore.server.watch.file_memo import stat_identity

# FAT, exFAT, and some SMB shares round mtime to whole seconds, so two
# same-size saves inside one tick share an identity. A file written within
# this window is admitted regardless; the bytes check settles it.
SETTLE_SECONDS = 2.0


class _ModificationGate:
    """Admit a modified event only when the file's identity moved.

    Windows raises a "modified" notification for a last-access or attribute
    update, so with NTFS access times enabled every first read of a source
    file in an hour arrives as an edit. A modified event is admitted only when
    the file's ``(mtime_ns, size)`` moved since the last admitted event for
    that path; the first event after boot always passes, and the bytes check
    behind the gate answers a true repeat for one hash. Each observer handler
    owns one gate, so two observers watching the same file each see their own
    transition, and a handler consults it only for paths it accepts, so the
    map holds source files and nothing else.
    """

    def __init__(self) -> None:
        self._seen: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(str(path))

    def observable(self, path: Path) -> bool:
        """True when ``path`` changed size or mtime since its last admitted event."""
        identity = stat_identity(path)
        if identity is None:
            return True  # vanished between the event and the stat: the delta decides
        key = self._key(path)
        with self._lock:
            previous = self._seen.get(key)
            self._seen[key] = identity
        if previous != identity:
            return True
        return time.time() - identity[0] / 1e9 < SETTLE_SECONDS

    def forget(self, path: Path) -> None:
        with self._lock:
            self._seen.pop(self._key(path), None)

    def forget_tree(self, root: Path) -> None:
        """Drop every entry under a deleted or renamed directory."""
        prefix = self._key(root).rstrip(os.sep) + os.sep
        with self._lock:
            for key in [key for key in self._seen if key.startswith(prefix)]:
                del self._seen[key]


class _Changes:
    """What one handler does with each change: ask whether it counts, and hand on those that do."""

    def __init__(self, accept, enqueue, folder_changed):
        self._accept, self._enqueue = accept, enqueue
        self._folder_changed = folder_changed or (lambda _path: None)
        self._gate = _ModificationGate()

    def appeared(self, path) -> None:
        if self._accept(path):
            self._gate.observable(Path(path))
            self._enqueue(path)

    def modified(self, path) -> None:
        if self._accept(path) and self._gate.observable(Path(path)):
            self._enqueue(path)

    def left(self, path) -> None:
        self._gate.forget(Path(path))
        if self._accept(path):
            self._enqueue(path)

    def folder_appeared(self, path) -> None:
        self._folder_changed(path)

    def folder_left(self, path) -> None:
        self._gate.forget_tree(Path(path))
        self._folder_changed(path)


def make_handler(*, accept, enqueue, folder_changed=None):
    """Keep platform event ordering and repeated-modification filtering in one handler. A move is the old path
    leaving and the new one appearing."""
    from watchdog.events import FileSystemEventHandler

    changes = _Changes(accept, enqueue, folder_changed)

    class Handler(FileSystemEventHandler):
        def on_created(self, event):
            if event.is_directory:
                changes.folder_appeared(event.src_path)
            else:
                changes.appeared(event.src_path)

        def on_modified(self, event):
            if not event.is_directory:
                changes.modified(event.src_path)

        def on_deleted(self, event):
            if event.is_directory:
                changes.folder_left(event.src_path)
            else:
                changes.left(event.src_path)

        def on_moved(self, event):
            self.on_deleted(event)
            if not event.is_directory:
                changes.appeared(event.dest_path)
            elif getattr(event, 'dest_path', None):
                changes.folder_appeared(event.dest_path)

    return Handler()
