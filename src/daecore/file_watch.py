"""Filesystem observers with shared Windows notification and handle ownership.

Each system tells a watcher in its own way that it dropped events: on Windows a read completes with no data or
asks for the folder to be listed again, the Linux queue overflows, and macOS flags dropped events or a folder to
rescan. An observer reports each of these to its caller with the watched root, so the caller can sweep it.
"""
from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterable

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
_ERROR_NOTIFY_ENUM_DIR = 1022  # The system kept no changes for this read: the folder must be listed again.

LostEvents = Callable[[str], None]


def events_lost(events: Iterable) -> bool:
    """Whether a batch of macOS FSEvents says events were dropped or a folder must be scanned again."""
    return any(event.must_scan_subdirs or event.is_user_dropped or event.is_kernel_dropped for event in events)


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


def _report_lost_events(observer, on_lost: LostEvents) -> None:
    """Make a Linux or macOS observer report lost events with the root they concern.

    A polling observer compares listings and loses nothing, so it is left as it is.
    """
    if sys.platform.startswith('linux'):
        from watchdog.observers.inotify import InotifyEmitter as native
    elif sys.platform == 'darwin':
        from watchdog.observers.fsevents import FSEventsEmitter as native
    else:
        return
    emitter_class = observer._emitter_class
    if not issubclass(emitter_class, native):
        return

    if sys.platform.startswith('linux'):
        class Reporting(emitter_class):
            def on_thread_start(self):
                super().on_thread_start()
                group, path = self._inotify, self.watch.path
                rebuild = group.on_queue_overflow

                def overflowed():
                    # The queue overflowed: watchdog rebuilds the watches, and the root needs a sweep.
                    rebuild()
                    on_lost(path)

                group.on_queue_overflow = overflowed
    else:
        class Reporting(emitter_class):
            def queue_events(self, timeout, events):
                if events_lost(events):
                    on_lost(self.watch.path)
                super().queue_events(timeout, events)

    observer._emitter_class = Reporting


def create_observer(on_lost: LostEvents | None = None):
    """Construct an observer whose native cleanup tolerates repeated stops.

    ``on_lost`` is called with a watched root whenever the system reports that it dropped events under it.
    """
    from watchdog.observers import Observer

    narrow_windows_notify_flags()
    if sys.platform != 'win32':
        observer = Observer()
        if on_lost is not None:
            _report_lost_events(observer, on_lost)
        return observer

    # Preserve polling fallback and replacement factories without importing a
    # backend that watchdog itself could not load.
    windows = sys.modules.get('watchdog.observers.read_directory_changes')
    if windows is None or Observer is not windows.WindowsApiObserver:
        return Observer()

    from watchdog.observers import winapi
    from watchdog.observers.api import BaseObserver

    lost = on_lost or (lambda _path: None)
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
                        count.value = 0
                        try:
                            self._run_inner(handle, buffer, count)
                        except OSError as exc:
                            if getattr(exc, 'winerror', None) != _ERROR_NOTIFY_ENUM_DIR:
                                raise
                            lost(self._path)
                            continue
                        # A read that completes with no data while the reader runs means the system discarded
                        # the changes it could not hold; the empty startup notice above is not one.
                        if count.value == 0 and not self._should_stop:
                            lost(self._path)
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
