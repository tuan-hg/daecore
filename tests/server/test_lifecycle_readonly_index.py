from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from daecore.server import lifecycle


@pytest.fixture(autouse=True)
def reset_lifecycle_state():
    with lifecycle._state._singleton_lock:
        lifecycle._state._config = None
        lifecycle._state._searcher = None
        lifecycle._state._model = None
        lifecycle._state._write_queue = None
        lifecycle._state._stale_check_done = False
    yield
    with lifecycle._state._singleton_lock:
        lifecycle._state._config = None
        lifecycle._state._searcher = None
        lifecycle._state._model = None
        lifecycle._state._write_queue = None
        lifecycle._state._stale_check_done = False


def _config(index_path: Path) -> MagicMock:
    cfg = MagicMock()
    cfg.index_path = str(index_path)
    cfg.embedder_model = "BAAI/bge-base-en-v1.5"
    cfg.reranker_model = "jinaai/jina-reranker-v1-turbo-en"
    return cfg


def test_get_searcher_serves_existing_index_when_stale_refresh_is_readonly(
    monkeypatch,
    tmp_path,
):
    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)
    searcher = object()

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: True)
    monkeypatch.setattr(
        lifecycle,
        "build_index",
        lambda config: (_ for _ in ()).throw(
            sqlite3.OperationalError("attempt to write a readonly database")
        ),
    )
    monkeypatch.setattr(lifecycle, "SemanticSearcher", lambda *args, **kwargs: searcher)

    assert lifecycle._get_searcher() is searcher
    assert lifecycle._state._stale_check_done is True


def test_get_searcher_propagates_non_readonly_stale_refresh_errors(
    monkeypatch,
    tmp_path,
):
    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: True)
    monkeypatch.setattr(
        lifecycle,
        "build_index",
        lambda config: (_ for _ in ()).throw(RuntimeError("broken indexer")),
    )

    with pytest.raises(RuntimeError, match="broken indexer"):
        lifecycle._get_searcher()


def test_get_searcher_rebuilds_after_embedder_mismatch(monkeypatch, tmp_path):
    from daecore import storage

    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)
    searcher = object()
    calls = []

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(lifecycle, "build_index", lambda config: calls.append("rebuild"))

    def fake_searcher(*args, **kwargs):
        if not calls:
            raise storage.EmbedderMismatchError("wrong embedder")
        return searcher

    monkeypatch.setattr(lifecycle, "SemanticSearcher", fake_searcher)

    assert lifecycle._get_searcher() is searcher
    assert calls == ["rebuild"]


def test_get_searcher_rebuilds_after_reloaded_embedder_mismatch_class(
    monkeypatch,
    tmp_path,
):
    """Full-suite reloads can leave lifecycle holding an older storage module.

    The recovery path must recognize the storage drift exception by stable
    module/name too, not only by class identity.
    """

    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)
    searcher = object()
    calls = []
    ReloadedEmbedderMismatchError = type("EmbedderMismatchError", (Exception,), {})
    ReloadedEmbedderMismatchError.__module__ = "daecore.storage"

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(lifecycle, "build_index", lambda config: calls.append("rebuild"))

    def fake_searcher(*args, **kwargs):
        if not calls:
            raise ReloadedEmbedderMismatchError("wrong embedder")
        return searcher

    monkeypatch.setattr(lifecycle, "SemanticSearcher", fake_searcher)

    assert lifecycle._get_searcher() is searcher
    assert calls == ["rebuild"]


def test_get_searcher_preserves_embedder_mismatch_when_rebuild_is_readonly(
    monkeypatch,
    tmp_path,
):
    from daecore import storage

    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(
        lifecycle,
        "build_index",
        lambda config: (_ for _ in ()).throw(
            sqlite3.OperationalError("attempt to write a readonly database")
        ),
    )
    monkeypatch.setattr(
        lifecycle,
        "SemanticSearcher",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            storage.EmbedderMismatchError("wrong embedder")
        ),
    )

    with pytest.raises(storage.EmbedderMismatchError, match="wrong embedder"):
        lifecycle._get_searcher()
