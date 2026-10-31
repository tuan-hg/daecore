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
_ERROR_NOT_FOUND = 1168  # CancelIoEx found no outstanding I/O on this handle.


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


def _cancel_windows_io(handle) -> None:
    """Only an already-completed read permits cancellation to be a no-op."""
    from watchdog.observers import winapi

    try:
        winapi.CancelIoEx(handle, None)
    except OSError as exc:
        if getattr(exc, 'winerror', None) != _ERROR_NOT_FOUND:
            raise


def _close_windows_handle(handle) -> None:
    from watchdog.observers import winapi

    if not winapi.CloseHandle(handle):
        import ctypes

        raise ctypes.WinError()


def _stop_windows_reader(reader) -> None:
    """Retain watchdog 7's reader until cancellation and thread exit succeed.

    Its ordinary stop detaches the thread before CancelIoEx and treats an
    already-requested stop as completed. A failed cancellation then cannot be
    retried. Keep both references until join proves that native cleanup ended.
    """
    with reader._lock:
        reader._should_stop = True
        thread = reader._reader_thread
    if thread is not None and thread.ident is not None:
        while True:
            with reader._lock:
                if reader._handle is not None:
                    _cancel_windows_io(reader._handle)
            thread.join(.05)
            if not thread.is_alive():
                break
            # Cancellation may race just ahead of the next native read. Retry
            # against the still-owned handle; a stop flag alone cannot wake I/O.
    with reader._lock:
        if reader._handle is not None:
            _close_windows_handle(reader._handle)
            reader._handle = None
        reader._reader_thread = None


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

    from watchdog.observers import winapi
    from watchdog.observers.api import BaseObserver

    reader_type = getattr(winapi, 'DirectoryChangeReader', None)
    if reader_type is not None:
        class OwnedWindowsReader(reader_type):
            def _run(self):
                import ctypes

                with self._lock:
                    self._handle = winapi._get_directory_handle(self._path)
                    handle = self._handle
                try:
                    buffer = ctypes.create_string_buffer(winapi.BUFFER_SIZE)
                    count = winapi.DWORD()
                    self._buf_queue.put((b'', self._extended))
                    while not self._should_stop:
                        self._run_inner(handle, buffer, count)
                finally:
                    with self._lock:
                        self._should_stop = True
                        try:
                            _close_windows_handle(handle)
                        except OSError:
                            # Retain the real handle for the emitter's next
                            # stop; thread exit alone does not prove release.
                            pass
                        else:
                            self._handle = None

    class CloseOnceWindowsEmitter(windows.WindowsApiEmitter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._close_lock = threading.Lock()
            self._close_completed = False

        def on_thread_start(self):
            # A late startup cannot create a reader after cleanup succeeded.
            # The same owner serializes allocation and cancellation/close.
            with self._close_lock:
                if not self._close_completed:
                    if reader_type is None:
                        if self._whandle:
                            raise RuntimeError('watcher startup still owns a directory handle')
                        super().on_thread_start()
                    else:
                        with self._lock:
                            if self._reader is not None:
                                raise RuntimeError('watcher startup still owns a native reader')
                            self._reader = OwnedWindowsReader(self.watch.path, recursive=self.watch.is_recursive)
                            reader = self._reader
                        reader.start()

        def on_thread_stop(self):
            # Older emitters retain their closed HANDLE; newer ones own a
            # separate native reader. Both need serialized, retryable cleanup.
            # An emitter stopping itself hands cleanup to an existing closer;
            # that closer may already be joining this very emitter thread.
            if not self._close_lock.acquire(blocking=self is not threading.current_thread()):
                return
            try:
                if not self._close_completed:
                    if hasattr(self, '_reader'):
                        with self._lock:
                            reader = self._reader
                        if reader is not None:
                            _stop_windows_reader(reader)
                            with self._lock:
                                self._reader = None
                    else:
                        if self._whandle:
                            if self is not threading.current_thread():
                                while self.is_alive():
                                    _cancel_windows_io(self._whandle)
                                    self.join(.05)
                            # The synchronous reader is now out of native code.
                            # Closing sooner can leave a late read using a reused HANDLE.
                            _close_windows_handle(self._whandle)
                    self._close_completed = True
            finally:
                self._close_lock.release()

    return BaseObserver(CloseOnceWindowsEmitter)
