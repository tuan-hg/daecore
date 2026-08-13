"""Async first-index build: serve an empty placeholder while building in the
background, surface a 'building' status, and never block queries on the cold
embed. Hermetic — no model load, the background build is mocked out."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.daemon.maintenance.quiescence import (
    get_quiescence_controller,
    reset_quiescence_controller_for_tests,
)
from daecore.server import _state, lifecycle


@pytest.fixture(autouse=True)
def _reset_state():
    reset_quiescence_controller_for_tests()
    before = (
        _state._first_build_in_progress,
        _state._background_rebuild_in_progress,
        _state._stale_check_done,
        _state._searcher,
    )
    _state._first_build_in_progress = False
    _state._background_rebuild_in_progress = False
    yield
    (
        _state._first_build_in_progress,
        _state._background_rebuild_in_progress,
        _state._stale_check_done,
        _state._searcher,
    ) = before
    reset_quiescence_controller_for_tests()


def test_index_build_in_progress_reflects_flag():
    _state._first_build_in_progress = False
    assert lifecycle.index_build_in_progress() is False
    _state._first_build_in_progress = True
    assert lifecycle.index_build_in_progress() is True


def test_start_background_first_build_creates_empty_index_and_sets_flags(monkeypatch, tmp_path):
    index_path = tmp_path / "index.db"
    cfg = SimpleNamespace(index_path=str(index_path), embedder_model="daecore/bge-base-lora")

    # Keep it model-independent + don't actually spawn the background build.
    monkeypatch.setattr(lifecycle.storage, "infer_embed_dim", lambda _m: 8)
    spawned = {}

    class _FakeThread:
        def __init__(self, target=None, name=None, daemon=None):
            spawned["target"] = target
            spawned["name"] = name

        def start(self):
            spawned["started"] = True

    monkeypatch.setattr(lifecycle.threading, "Thread", _FakeThread)

    lifecycle._start_background_first_build(cfg)

    # Empty placeholder index exists immediately and is a valid 0-chunk index.
    assert index_path.exists()
    conn = storage.open_db(str(index_path))
    try:
        storage.verify_schema(conn, embed_dim=8)  # must not raise
        assert storage.get_chunk_count(conn) == 0
    finally:
        conn.close()

    # Flags: building True, and the lazy stale-check suppressed so _get_searcher
    # opens the placeholder instead of racing a synchronous rebuild.
    assert _state._first_build_in_progress is True
    assert _state._stale_check_done is True
    # Background build was dispatched on a daemon-named thread.
    assert spawned.get("started") is True
    assert spawned["name"] == "daecore-first-build"
    assert spawned["target"] is lifecycle._background_first_build


def test_kick_off_first_build_is_idempotent(monkeypatch, tmp_path):
    # A sibling caller (warmup vs a racing query) must not start a second build.
    index_path = tmp_path / "index.db"
    cfg = SimpleNamespace(index_path=str(index_path), embedder_model="daecore/bge-base-lora")
    monkeypatch.setattr(lifecycle.storage, "infer_embed_dim", lambda _m: 8)
    starts = []

    class _FakeThread:
        def __init__(self, target=None, name=None, daemon=None):
            self._t = target

        def start(self):
            starts.append(self._t)

    monkeypatch.setattr(lifecycle.threading, "Thread", _FakeThread)
    _state._first_build_in_progress = True  # already running
    lifecycle._kick_off_first_build_locked(cfg)
    assert starts == []  # no second build spawned


def test_background_first_build_success_clears_flag_keeps_stale_done(monkeypatch):
    _state._first_build_in_progress = True
    _state._stale_check_done = True
    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap", lambda: True)
    lifecycle._background_first_build()
    assert _state._first_build_in_progress is False
    assert _state._stale_check_done is True  # success: no retry needed


def test_background_first_build_failed_swap_enables_retry(monkeypatch):
    # _background_rebuild_and_swap swallows build errors and returns False.
    _state._first_build_in_progress = True
    _state._stale_check_done = True
    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap", lambda: False)
    lifecycle._background_first_build()
    assert _state._first_build_in_progress is False
    assert _state._stale_check_done is False  # reopened so the next query retries


def test_background_first_build_clears_flag_even_on_exception(monkeypatch):
    _state._first_build_in_progress = True
    _state._stale_check_done = True

    def _boom():
        raise RuntimeError("build blew up")

    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap", _boom)
    with pytest.raises(RuntimeError, match="build blew up"):
        lifecycle._background_first_build()
    # Flag MUST clear in the finally so health() stops reporting 'building';
    # stale-check reopens so a hard failure still gets a retry.
    assert _state._first_build_in_progress is False
    assert _state._stale_check_done is False


def test_automatic_index_build_is_not_admitted_after_quiescence(monkeypatch):
    calls = []
    monkeypatch.setattr(lifecycle, "_background_rebuild_and_swap", lambda: calls.append(True))
    get_quiescence_controller().request_quiescence("offline maintenance")

    assert lifecycle._run_automatic_index_build() is False
    assert calls == []


def test_automatic_index_build_is_not_admitted_under_a_manual_priority_fence(
    monkeypatch,
):
    # The fence's convergence promise to `daecore refresh`: while it is up,
    # the generation lease can only be released, never re-taken — so the one
    # unit that takes it must be refused at admission.
    from daecore.storage import index_generations as gens

    calls = []
    monkeypatch.setattr(
        lifecycle, "_background_rebuild_and_swap", lambda: calls.append(True),
    )
    monkeypatch.setattr(
        gens, "manual_build_priority_requested_by_other", lambda: True,
    )

    assert lifecycle._run_automatic_index_build() is False
    assert calls == []


def test_background_rebuild_steps_aside_when_a_manual_refresh_preempts(
    monkeypatch, tmp_path, capsys,
):
    # BuildCancelled subclasses KeyboardInterrupt, so the leased helper's
    # `except Exception` classification lets it through on purpose — without
    # the dedicated handler it kills the daemon-rebuild thread with a raw
    # traceback while the manual run is still working.
    from daecore.inference.residency import ResidencyMode
    from daecore.operations import resource_posture
    from daecore.retrieval.build.vectors import BuildCancelled

    cfg = SimpleNamespace(index_path=str(tmp_path / "index.db"))
    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(
        resource_posture, "decide_daemon_build_residency",
        lambda _cfg: SimpleNamespace(mode=ResidencyMode.CORESIDENT, reason="test"),
    )

    def _preempted():
        raise BuildCancelled("manual refresh holds build priority")

    monkeypatch.setattr(
        lifecycle, "_background_rebuild_and_swap_leased", _preempted,
    )

    assert lifecycle._background_rebuild_and_swap() is False
    assert "yielded to a manual refresh" in capsys.readouterr().err
