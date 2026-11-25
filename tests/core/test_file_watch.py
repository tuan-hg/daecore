"""Native cancellation failure cannot discard a live Windows reader."""
from __future__ import annotations

import os
import sys
import threading

import pytest

from daecore import file_watch
from tests._helpers.watching import record_native_closes


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
def test_failed_native_cancellation_is_retried_until_the_reader_exits(tmp_path, monkeypatch):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    before = set(threading.enumerate())
    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    observer.start()
    emitter, = observer.emitters
    threads = set(threading.enumerate()) - before
    closed = record_native_closes(monkeypatch)
    cancel = winapi.CancelIoEx
    failures = []
    reader = getattr(emitter, '_reader', None)

    def interrupted(*args):
        if not failures:
            failures.append(True)
            raise OSError('native cancellation interrupted')
        return cancel(*args)

    monkeypatch.setattr(winapi, 'CancelIoEx', interrupted)
    try:
        with pytest.raises(OSError, match='native cancellation interrupted'):
            emitter.stop()
        assert not closed
        emitter.stop()
        observer.stop()
        observer.join(5)
        assert failures and len(closed) == 1
        assert not any(thread.is_alive() for thread in threads)
    finally:
        # A failing regression must still recover its actual native resource.
        monkeypatch.setattr(winapi, 'CancelIoEx', cancel)
        if reader is not None:
            with reader._lock:
                if reader._handle is not None:
                    cancel(reader._handle, None)
        observer.stop()
        observer.join(5)
        for thread in threads:
            thread.join(5)


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
@pytest.mark.parametrize('stop_first', [False, True])
def test_start_and_stop_share_native_reader_ownership(tmp_path, monkeypatch, stop_first):
    from concurrent.futures import ThreadPoolExecutor

    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    emitter, = observer.emitters
    entered, release, stopping = threading.Event(), threading.Event(), threading.Event()
    closed = record_native_closes(monkeypatch)
    start = winapi.CreateFileW

    def delayed(*args):
        entered.set()
        assert release.wait(5)
        return start(*args)

    def stop():
        stopping.set()
        emitter.stop()

    monkeypatch.setattr(winapi, 'CreateFileW', delayed)
    try:
        if stop_first:
            emitter.stop()
            release.set()
            emitter.start()
            assert not entered.is_set()
        else:
            with ThreadPoolExecutor(2) as callers:
                starting = callers.submit(emitter.start)
                try:
                    assert entered.wait(5)
                    stopped = callers.submit(stop)
                    assert stopping.wait(5)
                    with pytest.raises(TimeoutError):
                        stopped.result(.1)
                finally:
                    release.set()
                starting.result(5)
                stopped.result(5)
        emitter.join(5)
        assert not emitter.is_alive()
        assert len(closed) == (0 if stop_first else 1)
    finally:
        release.set()
        observer.unschedule_all()
        # Clean up the late reader when exercising an unchanged broken baseline.
        if reader := getattr(emitter, '_reader', None):
            reader.stop()


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
def test_self_stop_hands_cleanup_to_a_concurrent_closer(tmp_path, monkeypatch):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi
    from watchdog.observers.read_directory_changes import WindowsApiEmitter

    entered, closing, stopped = threading.Event(), threading.Event(), threading.Event()
    cancel = winapi.CancelIoEx

    def events(emitter, _timeout):
        entered.set()
        assert closing.wait(5)
        emitter.stop()
        stopped.set()

    def delayed_cancel(*args):
        closing.set()
        assert stopped.wait(5), 'closer deadlocked with the emitter stopping itself'
        return cancel(*args)

    monkeypatch.setattr(WindowsApiEmitter, 'queue_events', events)
    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    observer.start()
    emitter, = observer.emitters
    monkeypatch.setattr(winapi, 'CancelIoEx', delayed_cancel)
    try:
        assert entered.wait(5)
        emitter.stop()
        emitter.join(5)
        assert stopped.is_set() and not emitter.is_alive()
    finally:
        monkeypatch.setattr(winapi, 'CancelIoEx', cancel)
        closing.set()
        stopped.set()
        observer.stop()
        observer.join(5)


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
def test_cancellation_just_before_native_read_retries_until_exit(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    entered, release = threading.Event(), threading.Event()
    cancel, attempts = winapi.CancelIoEx, []

    def delayed_read(function):
        def read(*args):
            entered.set()
            assert release.wait(5)
            return function(*args)
        return read

    def cancelled(*args):
        attempts.append(True)
        try:
            return cancel(*args)
        finally:
            # The first cancel runs before the read starts. The read may then
            # block, so completion requires another cancellation attempt.
            release.set()

    for name in ('ReadDirectoryChangesW', 'ReadDirectoryChangesExW'):
        if getattr(winapi, name, None) is not None:
            monkeypatch.setattr(winapi, name, delayed_read(getattr(winapi, name)))
    monkeypatch.setattr(winapi, 'CancelIoEx', cancelled)
    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    observer.start()
    emitter, = observer.emitters
    try:
        assert entered.wait(5)
        with ThreadPoolExecutor(1) as callers:
            stopping = callers.submit(emitter.stop)
            try:
                stopping.result(3)
                assert len(attempts) >= 2
            finally:
                release.set()
                (tmp_path / 'wake-native-read').write_text('cleanup')
        emitter.join(5)
        assert not emitter.is_alive()
    finally:
        release.set()
        observer.stop()
        observer.join(5)


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
@pytest.mark.parametrize('failure', ['raises', 'false'])
def test_failed_native_close_retains_the_handle_for_retry(tmp_path, monkeypatch, failure):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    observer.start()
    emitter, = observer.emitters
    close = winapi.CloseHandle
    blocked, attempted, closed = [True], [], []

    def faulted(handle):
        attempted.append(handle)
        if blocked[0]:
            if failure == 'raises':
                raise OSError('native close interrupted')
            return False
        assert handle not in closed, 'a successful close was attempted twice'
        result = close(handle)
        if result:
            closed.append(handle)
        return result

    monkeypatch.setattr(winapi, 'CloseHandle', faulted)
    try:
        with pytest.raises(OSError):
            emitter.stop()
        assert attempted and closed == []
        failed_attempts = len(attempted)
        blocked[0] = False
        emitter.stop()
        emitter.stop()
        observer.stop()
        observer.join(5)
        assert len(attempted) == failed_attempts + 1
        assert len(closed) == 1 and not emitter.is_alive()
    finally:
        blocked[0] = False
        observer.stop()
        observer.join(5)


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
def test_duplicate_start_cannot_replace_the_owned_reader(tmp_path, monkeypatch):
    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    observer.start()
    emitter, = observer.emitters
    monkeypatch.setattr(winapi, 'CreateFileW', lambda *_a: pytest.fail('duplicate startup allocated a new handle'))
    try:
        with pytest.raises(RuntimeError, match='startup still owns'):
            emitter.start()
    finally:
        observer.stop()
        observer.join(5)


@pytest.mark.skipif(os.name != 'nt', reason='Windows native reader ownership')
def test_timed_out_reader_start_must_be_cleaned_before_retry(tmp_path, monkeypatch):
    import queue

    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    if not hasattr(winapi, 'DirectoryChangeReader'):
        pytest.skip('this database opens its handle synchronously')
    entered, release = threading.Event(), threading.Event()
    create, allocations = winapi.CreateFileW, []

    def delayed(*args):
        allocations.append(args[0])
        entered.set()
        assert release.wait(10)
        return create(*args)

    monkeypatch.setattr(winapi, 'CreateFileW', delayed)
    observer = file_watch.create_observer()
    observer.schedule(FileSystemEventHandler(), str(tmp_path))
    emitter, = observer.emitters
    try:
        with pytest.raises(queue.Empty):
            emitter.start()
        assert entered.is_set()
        with pytest.raises(RuntimeError, match='startup still owns'):
            emitter.start()
        assert len(allocations) == 1
    finally:
        release.set()
        observer.unschedule_all()


def _wait_for(condition, seconds: float = 10.0) -> None:
    import time

    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)


@pytest.mark.skipif(os.name != 'nt', reason='Windows directory change reads')
def test_a_burst_too_large_for_a_read_is_reported_as_lost_events(tmp_path, monkeypatch):
    import time

    from watchdog.events import FileSystemEventHandler
    from watchdog.observers import winapi

    # One record barely fits, so the system discards a burst and completes the read with no data.
    monkeypatch.setattr(winapi, 'BUFFER_SIZE', 64)
    lost = []
    observer = file_watch.create_observer(on_lost=lost.append)
    observer.schedule(FileSystemEventHandler(), str(tmp_path), recursive=True)
    observer.start()
    try:
        time.sleep(0.5)
        idle = list(lost)
        for number in range(200):
            (tmp_path / f'file-{number}.md').write_text('x', encoding='utf-8')
        _wait_for(lambda: lost)
    finally:
        observer.stop()
        observer.join()

    # Starting, the empty startup notice and waiting lose nothing; stopping reports nothing either.
    assert idle == [] and lost and set(lost) == {str(tmp_path)}


def test_macos_reports_dropped_events_and_folders_to_rescan():
    from types import SimpleNamespace

    def event(**flags):
        return SimpleNamespace(**{'must_scan_subdirs': False, 'is_user_dropped': False, 'is_kernel_dropped': False,
                                  **flags})

    assert not file_watch.events_lost([event(), event()])
    for flag in ('must_scan_subdirs', 'is_user_dropped', 'is_kernel_dropped'):
        assert file_watch.events_lost([event(), event(**{flag: True})])


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux inotify')
def test_an_inotify_queue_overflow_is_reported_with_its_root(tmp_path):
    from watchdog.events import FileSystemEventHandler

    lost = []
    observer = file_watch.create_observer(on_lost=lost.append)
    observer.schedule(FileSystemEventHandler(), str(tmp_path), recursive=True)
    observer.start()
    try:
        next(iter(observer.emitters))._inotify.on_queue_overflow()
    finally:
        observer.stop()
        observer.join()
    assert lost == [str(tmp_path)]


@pytest.mark.skipif(sys.platform != 'darwin', reason='macOS FSEvents')
def test_an_fsevents_batch_with_dropped_events_is_reported_with_its_root(tmp_path):
    from watchdog.events import FileSystemEventHandler

    class Dropped:
        """A native event whose only flag says events were dropped."""

        path, inode, flags, event_id = str(tmp_path), 0, 0, 0
        is_user_dropped = True

        def __getattr__(self, name):
            return False

    lost = []
    observer = file_watch.create_observer(on_lost=lost.append)
    observer.schedule(FileSystemEventHandler(), str(tmp_path), recursive=True)
    observer.start()
    try:
        next(iter(observer.emitters)).queue_events(0, [Dropped()])
    finally:
        observer.stop()
        observer.join()
    assert lost == [str(tmp_path)]
