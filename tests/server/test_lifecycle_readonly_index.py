from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from daecore import storage
from daecore.server import lifecycle

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


@pytest.fixture(autouse=True)
def reset_lifecycle_state():
    with lifecycle._state._singleton_lock:
        lifecycle._state._config = None
        lifecycle._state._searcher = None
        lifecycle._state._model = None
        lifecycle._state._memory_store = None
        lifecycle._state._outbox_drainer = None
        lifecycle._state._stale_check_done = False
        lifecycle._state._background_rebuild_in_progress = False
        lifecycle._state._searcher_generation_token = None
    yield
    with lifecycle._state._singleton_lock:
        lifecycle._state._config = None
        lifecycle._state._searcher = None
        lifecycle._state._model = None
        lifecycle._state._memory_store = None
        lifecycle._state._outbox_drainer = None
        lifecycle._state._stale_check_done = False
        lifecycle._state._background_rebuild_in_progress = False
        lifecycle._state._searcher_generation_token = None


def _config(index_path: Path) -> MagicMock:
    cfg = MagicMock()
    cfg.index_path = str(index_path)
    cfg.embedder_model = "BAAI/bge-base-en-v1.5"
    cfg.reranker_model = "jinaai/jina-reranker-v1-turbo-en"
    return cfg


def _sqlite_index(path: Path, *, rows: int) -> None:
    conn = storage.open_db(path)
    try:
        conn.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY)")
        conn.executemany(
            "INSERT INTO chunks (id) VALUES (?)",
            [(f"chunk-{i}",) for i in range(rows)],
        )
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize('index_exists', [False, True])
def test_queryless_searcher_never_schedules_build_or_checks_model_drift(monkeypatch, tmp_path, index_exists):
    index_path = tmp_path / 'index.db'
    if index_exists:
        _sqlite_index(index_path, rows=1)
    cfg = _config(index_path)
    searcher = object()
    monkeypatch.setenv('DAECORE_AUTO_REFRESH_ON_STALE', '1')
    monkeypatch.setattr(lifecycle, '_get_config', lambda: cfg)
    monkeypatch.setattr(lifecycle, '_index_is_stale', lambda *_: pytest.fail('queryless read checked build debt'))
    monkeypatch.setattr(lifecycle, '_kick_off_first_build_locked', lambda *_: pytest.fail('queryless read started a build'))
    monkeypatch.setattr(lifecycle, '_start_background_rebuild', lambda *_: pytest.fail('queryless read started a rebuild'))
    monkeypatch.setattr(lifecycle, 'SemanticSearcher', lambda *args, **kwargs: searcher)
    assert lifecycle._get_searcher(allow_build=False) is (searcher if index_exists else None)
    assert index_path.exists() is index_exists
    assert lifecycle._state._stale_check_done is False


def test_queryless_memory_open_does_not_provision_keys_or_start_projection(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from daecore.memory.store import resolve_memory_store_location

    home = tmp_path / 'new-home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    cfg = SimpleNamespace(repo_root=tmp_path, memory=SimpleNamespace(near_dup_dedup=False))
    monkeypatch.setattr(lifecycle, '_get_config', lambda: cfg)
    location = resolve_memory_store_location(cfg)
    assert lifecycle._get_memory_store(prepare=False) is None
    assert not (location.store_dir / 'store.enc').exists()
    assert lifecycle._state._memory_store is None
    assert lifecycle._state._outbox_drainer is None
    assert not home.exists()


def test_get_searcher_serves_stale_index_without_rebuild_by_default(monkeypatch, tmp_path):
    index_path = tmp_path / "index.db"
    _sqlite_index(index_path, rows=1)
    cfg = _config(index_path)
    searcher = object()
    scheduled = []

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: True)
    monkeypatch.setattr(lifecycle, "_start_background_rebuild", scheduled.append)
    monkeypatch.setattr(lifecycle, "SemanticSearcher", lambda *args, **kwargs: searcher)
    monkeypatch.delenv("DAECORE_AUTO_REFRESH_ON_STALE", raising=False)

    assert lifecycle._get_searcher() is searcher
    assert scheduled == []
    assert lifecycle._state._stale_check_done is True


def test_get_searcher_does_not_restore_retired_in_place_backup(monkeypatch, tmp_path):
    index_path = tmp_path / "index.db"
    backup_path = index_path.with_suffix(index_path.suffix + ".bak")
    _sqlite_index(index_path, rows=0)
    _sqlite_index(backup_path, rows=2)
    cfg = _config(index_path)
    searcher = object()

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(lifecycle, "SemanticSearcher", lambda *args, **kwargs: searcher)

    assert lifecycle._get_searcher() is searcher

    conn = storage.open_db(index_path)
    try:
        restored_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()
    # Runtime compatibility for the retired in-place rebuild is deliberately
    # gone. The encrypted-only runtime inventories this plaintext artifact;
    # normal serving must not revive it.
    assert restored_count == 0


def test_get_searcher_preserves_embedder_mismatch_without_rebuild(monkeypatch, tmp_path):
    from daecore import storage

    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)
    scheduled = []

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(lifecycle, "_start_background_rebuild", scheduled.append)

    def fake_searcher(*args, **kwargs):
        raise storage.EmbedderMismatchError("wrong embedder")

    monkeypatch.setattr(lifecycle, "SemanticSearcher", fake_searcher)

    with pytest.raises(storage.EmbedderMismatchError, match="wrong embedder"):
        lifecycle._get_searcher()
    assert scheduled == []


def test_get_searcher_preserves_reloaded_embedder_mismatch_without_rebuild(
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
    scheduled = []
    ReloadedEmbedderMismatchError = type("EmbedderMismatchError", (Exception,), {})
    ReloadedEmbedderMismatchError.__module__ = "daecore.storage"

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(lifecycle, "_start_background_rebuild", scheduled.append)

    def fake_searcher(*args, **kwargs):
        raise ReloadedEmbedderMismatchError("wrong embedder")

    monkeypatch.setattr(lifecycle, "SemanticSearcher", fake_searcher)

    with pytest.raises(ReloadedEmbedderMismatchError, match="wrong embedder"):
        lifecycle._get_searcher()
    assert scheduled == []


def test_real_drift_exceptions_carry_the_package_module_identity():
    """The module/name fallback must match the REAL classes, not only fakes.

    `_is_index_drift_error` compares ``cls.__module__`` against the string
    ``'daecore.storage'``; the classes are defined in ``storage/profiles.py``
    and restamped by the facade. A move or rename that drops the restamp
    makes the fallback dead while the fake-class test above still passes.
    """
    from daecore import storage

    for cls in (storage.EmbedderMismatchError, storage.SchemaMismatchError):
        assert cls.__module__ == "daecore.storage"
        assert lifecycle._is_index_drift_error(cls("drift"))


def test_get_searcher_deduplicates_opt_in_stale_background_rebuild(monkeypatch, tmp_path):
    index_path = tmp_path / "index.db"
    _sqlite_index(index_path, rows=1)
    cfg = _config(index_path)
    searcher = object()
    starts = []

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: True)
    monkeypatch.setattr(lifecycle, "SemanticSearcher", lambda *args, **kwargs: searcher)
    monkeypatch.setenv("DAECORE_AUTO_REFRESH_ON_STALE", "1")

    class _FakeThread:
        def __init__(self, target=None, name=None, daemon=None):
            starts.append((target, name, daemon))

        def start(self):
            starts.append("started")

    monkeypatch.setattr(lifecycle.threading, "Thread", _FakeThread)

    assert lifecycle._get_searcher() is searcher
    assert lifecycle._get_searcher() is searcher
    assert starts == [(lifecycle._background_rebuild_worker, "daecore-rebuild", True), "started"]


def test_get_searcher_reopens_when_pointer_flips_during_construction(
    monkeypatch,
    tmp_path,
):
    from daecore.storage import index_generations as gens

    index_base = tmp_path / "index.db"
    generation_one = gens.begin_generation(index_base)
    _sqlite_index(generation_one, rows=1)
    gens.commit_generation(index_base, generation_one)
    generation_two = gens.begin_generation(index_base)
    _sqlite_index(generation_two, rows=2)

    cfg = _config(index_base)
    opened = []
    opened_generations = []

    class _Searcher:
        def __init__(self, path):
            self.path = Path(path)
            self.closed = False

        def close(self):
            self.closed = True

    def construct(path, **kwargs):
        searcher = _Searcher(path)
        opened.append(searcher)
        opened_generations.append(kwargs.get('generation'))
        if len(opened) == 1:
            gens.commit_generation(index_base, generation_two)
        return searcher

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "SemanticSearcher", construct)
    lifecycle._state._stale_check_done = True

    current = lifecycle._get_searcher()

    assert len(opened) == 2
    assert opened[0].path == generation_one
    assert opened[0].closed is True
    assert current.path == generation_two
    assert opened_generations == [1, 2]
    assert lifecycle._get_searcher() is current


def test_get_searcher_adopts_published_generation_on_the_next_request(
    monkeypatch,
    tmp_path,
):
    """A successful catch-up/refresh pointer flip is visible without restart."""
    from daecore.storage import index_generations as gens

    index_base = tmp_path / "index.db"
    generation_one = gens.begin_generation(index_base)
    _sqlite_index(generation_one, rows=1)
    gens.commit_generation(index_base, generation_one)

    cfg = _config(index_base)
    opened = []
    opened_generations = []

    class _Searcher:
        def __init__(self, path):
            self.path = Path(path)
            self.closed = False

        def close(self):
            self.closed = True

    def construct(path, **kwargs):
        searcher = _Searcher(path)
        opened.append(searcher)
        opened_generations.append(kwargs.get('generation'))
        return searcher

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "SemanticSearcher", construct)
    lifecycle._state._stale_check_done = True

    first = lifecycle._get_searcher()
    assert first.path == generation_one
    assert lifecycle._get_searcher() is first

    generation_two = gens.begin_generation(index_base)
    _sqlite_index(generation_two, rows=2)
    gens.commit_generation(index_base, generation_two)

    adopted = lifecycle._get_searcher()
    assert first.closed is True
    assert adopted is not first
    assert adopted.path == generation_two
    assert opened_generations == [1, 2]
    assert lifecycle._get_searcher() is adopted


def test_get_searcher_preserves_embedder_mismatch_even_if_rebuild_helper_exists(
    monkeypatch,
    tmp_path,
):
    from daecore import storage

    index_path = tmp_path / "index.db"
    index_path.write_bytes(b"existing")
    cfg = _config(index_path)
    scheduled = []

    monkeypatch.setattr(lifecycle, "_get_config", lambda: cfg)
    monkeypatch.setattr(lifecycle, "_index_is_stale", lambda config: False)
    monkeypatch.setattr(lifecycle, "_start_background_rebuild", scheduled.append)
    monkeypatch.setattr(
        lifecycle,
        "SemanticSearcher",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            storage.EmbedderMismatchError("wrong embedder")
        ),
    )

    with pytest.raises(storage.EmbedderMismatchError, match="wrong embedder"):
        lifecycle._get_searcher()
    assert scheduled == []
