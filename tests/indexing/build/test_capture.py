"""Build-side file-system hint capture.

The capture session runs for the lifetime of one candidate build and buffers
observed file-system events in memory. Hints are REPLAY/LIVENESS EVIDENCE ONLY
-- the reconcile loop's complete inventory capture is the correctness authority
-- so every degradation here (no ``watchdog``, a dead observer, an unmappable
path, a flooded buffer) must degrade to *less evidence*, never to an error and
never to a suppressed capture.

Hints live only in memory and in the candidate database: no plaintext sidecar
files are ever written.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.build import capture as capture_mod
from daecore.retrieval.build.capture import HINT_BUFFER_LIMIT, start_hint_capture
from daecore.retrieval.build.state import read_event_hints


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
def conn():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute(
        "CREATE TABLE build_event_hints ("
        "seq INTEGER PRIMARY KEY AUTOINCREMENT, observed_at REAL NOT NULL, "
        "kind TEXT NOT NULL, workspace_id TEXT, normalized_path TEXT)"
    )
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "a.md").write_text("# A\n\nBody.\n", encoding="utf-8")
    return root


def _offline_session(configs, monkeypatch):
    """A session with the observer backend forced absent."""
    monkeypatch.setattr(capture_mod, "_observer_class", lambda: None)
    return start_hint_capture(configs)


def test_absent_watchdog_yields_an_inert_session_not_an_error(repo, conn, monkeypatch):
    # Fault model: raising (or returning None) when watchdog is missing would
    # make an optional dependency gate publication.
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        assert session.alive is False
        assert session.drain_into(conn) == 0
        assert read_event_hints(conn) == ()
    finally:
        session.close()


def test_observed_events_normalize_to_the_inventory_path_convention(
    repo, conn, monkeypatch,
):
    # Hints must speak the same (workspace_id, normalized_path) language the
    # inventory does, or a consumer could never line them up.
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        session.note_event("modified", repo / "docs" / "a.md")
        session.note_event("created", repo / "docs" / "nested" / "b.md")

        assert session.drain_into(conn) == 2
        conn.commit()
        hints = read_event_hints(conn)
        assert [h.kind for h in hints] == ["modified", "created"]
        assert [h.workspace_id for h in hints] == ["ws-a", "ws-a"]
        assert [h.normalized_path for h in hints] == ["docs/a.md", "docs/nested/b.md"]
    finally:
        session.close()


def test_an_unmappable_path_is_still_recorded_without_a_workspace(
    repo, conn, monkeypatch, tmp_path,
):
    # An event outside every configured root is still liveness evidence. It must
    # not be dropped and must not be misattributed to a workspace.
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        session.note_event("modified", tmp_path / "elsewhere" / "stray.md")

        assert session.drain_into(conn) == 1
        conn.commit()
        hint = read_event_hints(conn)[0]
        assert (hint.workspace_id, hint.normalized_path) == (None, None)
    finally:
        session.close()


def test_a_flooded_buffer_degrades_to_one_overflow_hint(repo, conn, monkeypatch):
    # Bounded memory: a rename storm must not grow the buffer without limit.
    # The evidence degrades to "something was missed", never to unbounded RAM.
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        for i in range(HINT_BUFFER_LIMIT + 25):
            session.note_event("modified", repo / "docs" / f"f{i}.md")

        drained = session.drain_into(conn)
        conn.commit()
        kinds = [h.kind for h in read_event_hints(conn)]
        assert drained == len(kinds)
        assert len(kinds) <= HINT_BUFFER_LIMIT + 1
        assert "overflow" in kinds, (
            "dropping events past the cap must be reported, not silent"
        )
        overflow = [h for h in read_event_hints(conn) if h.kind == "overflow"][0]
        assert (overflow.workspace_id, overflow.normalized_path) == (None, None)
    finally:
        session.close()


def test_draining_is_destructive_so_rounds_do_not_double_count(
    repo, conn, monkeypatch,
):
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        session.note_event("modified", repo / "docs" / "a.md")
        assert session.drain_into(conn) == 1
        assert session.drain_into(conn) == 0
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
    monkeypatch.setattr(capture_mod, "_observer_class", lambda: lambda: observer)
    session = start_hint_capture([_config("ws-a", repo)])
    try:
        assert session.alive is True
        observer._alive = False
        assert session.alive is False
        observer._alive = True
        assert session.alive is False, "a dead observer must latch the verdict"
    finally:
        session.close()


def test_capture_writes_no_files_beside_the_candidate(repo, conn, monkeypatch):
    # Hints exist only in memory and in the candidate database -- never as a
    # plaintext sidecar on disk.
    before = {p for p in repo.rglob("*")}
    session = _offline_session([_config("ws-a", repo)], monkeypatch)
    try:
        session.note_event("modified", repo / "docs" / "a.md")
        session.drain_into(conn)
    finally:
        session.close()
    assert {p for p in repo.rglob("*")} == before
