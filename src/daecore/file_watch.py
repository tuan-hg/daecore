"""Filesystem observers with shared Windows notification and handle ownership."""
from __future__ import annotations

import sys
import threading

# Access, ACL and attribute changes are not edits to source content. Watchdog
# reads this process-wide mask on each native directory read.
_WINDOWS_EDIT_NOTIFY_FLAGS = (
    'FILE_NOTIFY_CHANGE_FILE_NAME',
    'FILE_NOTIFY_CHANGE_DIR_NAME',
    'FILE_NOTIFY_CHANGE_SIZE',
    'FILE_NOTIFY_CHANGE_LAST_WRITE',
    'FILE_NOTIFY_CHANGE_CREATION',
)


def narrow_windows_notify_flags() -> None:
    """Subscribe Windows observers to edits, creations, and renames only."""
    if sys.platform != 'win32':
        return
    try:
        from watchdog.observers import winapi

        mask = 0
        for name in _WINDOWS_EDIT_NOTIFY_FLAGS:
            mask |= int(getattr(winapi, name))
    except Exception:  # noqa: BLE001 - an unknown backend keeps its own mask
        return
    winapi.WATCHDOG_FILE_NOTIFY_FLAGS = mask


def create_observer():
    """Construct an observer whose native cleanup tolerates repeated stops."""
    from watchdog.observers import Observer

    narrow_windows_notify_flags()
    if sys.platform != 'win32':
        return Observer()

    # Preserve polling fallback and replacement factories without importing a
    # backend that watchdog itself could not load.
    windows = sys.modules.get('watchdog.observers.read_directory_changes')
    if windows is None or Observer is not windows.WindowsApiObserver:
        return Observer()

    from watchdog.observers.api import BaseObserver

    class CloseOnceWindowsEmitter(windows.WindowsApiEmitter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._close_lock = threading.Lock()
            self._close_completed = False

        def on_thread_stop(self):
            # watchdog retains its closed HANDLE and calls this hook on every
            # stop. Do not close an OS handle that may already have been reused.
            # Leave the read-side fields alone; serialize only native cleanup.
            with self._close_lock:
                if not self._close_completed:
                    super().on_thread_stop()
                    self._close_completed = True

    return BaseObserver(CloseOnceWindowsEmitter)
