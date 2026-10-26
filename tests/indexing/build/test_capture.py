"""Build watcher counts are bounded evidence; inventories decide publication."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.build.capture import HintCaptureSession, start_hint_capture


def test_event_storm_keeps_exact_counts_without_retaining_events():
    import tracemalloc

    session = HintCaptureSession()
    tracemalloc.start()
    try:
        for _ in range(100_000):
            session.note_event()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert session.drain_count() == 100_000
    assert session.drain_count() == 0
    assert peak < 32_000


def test_handler_counts_file_events_without_reading_paths(repo, monkeypatch):
    handlers = []
    observer = SimpleNamespace(
        schedule=lambda handler, *a, **k: handlers.append(handler), start=lambda: None,
        is_alive=lambda: True, stop=lambda: None, join=lambda **k: None,
    )
    monkeypatch.setattr('watchdog.observers.Observer', lambda: observer)
    session = start_hint_capture([_config('ws-a', repo)])
    try:
        handler = handlers[0]
        for directory in (True, False):
            event = SimpleNamespace(is_directory=directory)
            handler.on_created(event)
            handler.on_modified(event)
            handler.on_deleted(event)
            handler.on_moved(event)
        assert session.drain_count() == 5  # A rename observes removal and creation.
    finally:
        session.close()


def _config(workspace_id, repo_root):
    return SimpleNamespace(
        workspace_id=workspace_id,
        repo_root=Path(repo_root),
        sources=(
            SimpleNamespace(
                name="docs",
                path="docs",
                path_glob=None,
                glob="*.md",
                recursive=True,
                exclude_globs=(),
                parser="markdown",
            ),
        ),
        discovery_content_snapshot_store=None,
    )


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "a.md").write_text("# A\n\nBody.\n", encoding="utf-8")
    return root


def _offline_session(configs, monkeypatch):
    """A session with the observer backend forced absent."""
    monkeypatch.setitem(sys.modules, "watchdog.observers", None)
    return start_hint_capture(configs)


@pytest.mark.parametrize('events_absent', [False, True])
def test_absent_watchdog_yields_an_inert_session_not_an_error(repo, monkeypatch, events_absent):
    # Fault model: raising (or returning None) when watchdog is missing would
    # make watcher availability gate publication.
    if events_absent:
        monkeypatch.setitem(sys.modules, 'watchdog.events', None)
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        assert session.alive is False
        assert session.drain_count() == 0
    finally:
        session.close()


def test_draining_is_destructive_so_rounds_do_not_double_count(
    repo, monkeypatch,
):
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        session.note_event()
        assert session.drain_count() == 1
        assert session.drain_count() == 0
    finally:
        session.close()


def test_liveness_latches_false_once_an_observer_dies(repo, monkeypatch):
    # `hint_coverage` is evidence about whether events could have been seen at
    # all. A session that reported "alive" again after a death would overstate it.
    class _DeadObserver:
        def __init__(self):
            self._alive = True

        def schedule(self, *a, **kw):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return self._alive

    observer = _DeadObserver()
    monkeypatch.setattr("watchdog.observers.Observer", lambda: observer)
    session = start_hint_capture([_config("ws-a", repo)])
    try:
        assert session.alive is True
        observer._alive = False
        assert session.alive is False
        observer._alive = True
        assert session.alive is False, "a dead observer must latch the verdict"
    finally:
        session.close()


def test_partial_watch_registration_cannot_claim_complete_coverage(repo, monkeypatch):
    from daecore.retrieval.build import capture

    class Observer:
        def schedule(self, handler, directory, **kwargs):
            if directory.endswith('docs'):
                raise OSError('watch unavailable')

        def start(self):
            pass

        def is_alive(self):
            return True

        def stop(self):
            pass

        def join(self, timeout):
            pass

    monkeypatch.setattr('watchdog.observers.Observer', Observer)
    monkeypatch.setattr(capture, 'derive_watch_specs', lambda _: [(repo, True), (repo / 'docs', True)])
    session = start_hint_capture([_config('ws-a', repo)])
    try:
        assert session.alive is False
    finally:
        session.close()


def test_capture_writes_no_files_beside_the_candidate(repo, monkeypatch):
    # Observation counts never write to the source tree.
    before = {p for p in repo.rglob("*")}
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        session.note_event()
        session.drain_count()
    finally:
        session.close()
    assert {p for p in repo.rglob("*")} == before


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows directory handle ownership')
def test_deleted_watch_root_closes_each_native_handle_once(tmp_path, monkeypatch):
    import threading

    from watchdog.observers import read_directory_changes

    root = tmp_path / 'watched'
    root.mkdir()
    closed, released, lock = [], threading.Event(), threading.Lock()
    close = read_directory_changes.close_directory_handle

    def record_close(handle):
        with lock:
            closed.append(handle)
            # Observe a duplicate without closing an unrelated OS resource
            # that could already have received the same numeric handle.
            if closed.count(handle) == 1:
                close(handle)
            released.set()

    monkeypatch.setattr(read_directory_changes, 'close_directory_handle', record_close)
    session = start_hint_capture([_config('ws-deleted', root)])
    try:
        assert session.alive
        root.rmdir()
        assert released.wait(5), 'the native reader did not stop after its root disappeared'
    finally:
        session.close()
    assert closed and len(closed) == len(set(closed))
