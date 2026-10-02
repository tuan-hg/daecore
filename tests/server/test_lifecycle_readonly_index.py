"""Real index readers under the serving lifetime, including generation changes."""
from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.config import Config
from daecore.server import lifecycle
from daecore.storage.index import chunk_projection, connections, errors, model_policy
from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _config(index_path: Path) -> Config:
    return Config(index_path.parent, None, index_path, model_policy.EMBED_MODEL, model_policy.RERANKER_MODEL, ())


def _index(path: Path) -> None:
    conn = connections.open_db(path)
    try:
        chunk_projection.init_schema(conn)
        stamp_build_contract_meta(conn, character_geometry())
    finally:
        conn.close()


def _forbid_worker_start(_thread):
    pytest.fail('reading this index started a worker')


@pytest.mark.parametrize('index_exists', [False, True])
def test_queryless_searcher_does_not_schedule_or_check_build_debt(monkeypatch, tmp_path, index_exists):
    path = tmp_path / 'index.db'
    if index_exists:
        _index(path)
    monkeypatch.setenv('DAECORE_AUTO_REFRESH_ON_STALE', '1')
    monkeypatch.setattr(lifecycle, 'index_is_stale', lambda _cfg: pytest.fail('queryless read checked build debt'))
    monkeypatch.setattr(threading.Thread, 'start', _forbid_worker_start)
    with lifecycle.ServingContext(_config(path)) as serving:
        reader = serving.searcher(allow_build=False)
        assert (reader is not None) is index_exists
        if reader is not None:
            assert reader.chunk_count == 0
            assert serving.searcher(allow_build=False) is reader
        assert not serving.snapshot().embedder_resident
    assert path.exists() is index_exists


def test_stale_index_is_served_without_rebuild_by_default(monkeypatch, tmp_path):
    path = tmp_path / 'index.db'
    _index(path)
    checks = []
    monkeypatch.setattr(lifecycle, 'index_is_stale', lambda config: (checks.append(config), True)[1])
    monkeypatch.setattr(threading.Thread, 'start', _forbid_worker_start)
    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    with lifecycle.ServingContext(_config(path)) as serving:
        reader = serving.searcher()
        observed = len(checks)
        assert serving.searcher() is reader
        assert reader.chunk_count == 0
        assert len(checks) == observed, 'a warm read repeated the build-debt inspection'


def test_reading_does_not_restore_a_retired_in_place_backup(monkeypatch, tmp_path):
    path = tmp_path / 'index.db'
    _index(path)
    backup = path.with_suffix('.db.bak')
    conn = connections.open_db(backup)
    try:
        conn.execute('CREATE TABLE chunks(id TEXT PRIMARY KEY)')
        conn.executemany('INSERT INTO chunks VALUES (?)', [('old-one',), ('old-two',)])
        conn.commit()
    finally:
        conn.close()
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, backup)}
    monkeypatch.setattr(threading.Thread, 'start', _forbid_worker_start)
    with lifecycle.ServingContext(_config(path)) as serving:
        assert serving.searcher(allow_build=False).chunk_count == 0
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before} == before


@pytest.mark.parametrize('error_type', [errors.EmbedderMismatchError, errors.SchemaMismatchError])
def test_real_drift_errors_are_preserved_without_rebuilding(monkeypatch, tmp_path, error_type):
    path = tmp_path / 'index.db'
    _index(path)

    def unavailable(*_args, **_kwargs):
        raise error_type('the index does not match')

    monkeypatch.setattr(lifecycle, 'SemanticSearcher', unavailable)
    monkeypatch.setattr(lifecycle, 'index_is_stale', lambda _cfg: False)
    monkeypatch.setattr(threading.Thread, 'start', _forbid_worker_start)
    with lifecycle.ServingContext(_config(path)) as serving:
        with pytest.raises(error_type, match='does not match'):
            serving.searcher()


def test_opted_in_background_rebuild_is_dispatched_once(monkeypatch, tmp_path):
    path = tmp_path / 'index.db'
    _index(path)
    entered, release = threading.Event(), threading.Event()
    starts = []

    def rebuild():
        starts.append(threading.current_thread().name)
        entered.set()
        assert release.wait(5)
        return True

    monkeypatch.setattr(lifecycle, 'index_is_stale', lambda _cfg: True)
    monkeypatch.setenv('DAECORE_AUTO_REFRESH_ON_STALE', '1')
    with lifecycle.ServingContext(_config(path)) as serving:
        monkeypatch.setattr(serving, 'rebuild', rebuild)
        try:
            first = serving.searcher()
            assert entered.wait(5)
            assert serving.searcher() is first
            assert starts == ['daecore-rebuild']
        finally:
            release.set()


@pytest.mark.parametrize('during_open', [True, False])
def test_generation_changes_retire_the_old_reader_and_publish_the_exact_new_one(monkeypatch, tmp_path, during_open):
    from daecore.storage.index import generations as gens

    base = tmp_path / 'index.db'
    first_path = gens.begin_generation(base)
    _index(first_path)
    gens.commit_generation(base, first_path)
    second_path = gens.begin_generation(base)
    _index(second_path)
    real_searcher = lifecycle.SemanticSearcher
    opened = []

    def construct(path, **kwargs):
        reader = real_searcher(path, **kwargs)
        opened.append(reader)
        if during_open and len(opened) == 1:
            gens.commit_generation(base, second_path)
        return reader

    monkeypatch.setattr(lifecycle, 'SemanticSearcher', construct)
    with lifecycle.ServingContext(_config(base)) as serving:
        first = serving.searcher(allow_build=False)
        if not during_open:
            assert Path(first.resolved_db_path) == first_path
            assert serving.searcher(allow_build=False) is first
            gens.commit_generation(base, second_path)
        current = serving.searcher(allow_build=False)
        assert len(opened) == 2
        assert opened[0].conn is None, 'the old generation reader remained open'
        assert [reader.generation for reader in opened] == [1, 2]
        assert Path(current.resolved_db_path) == second_path
        assert serving.searcher(allow_build=False) is current


def test_generation_retirement_during_reader_acquisition_is_retryable(monkeypatch, tmp_path):
    from daecore.retrieval.searcher import RetrievalStateChanged
    from daecore.storage.database.read_pool import ReadPool
    from tests._helpers.serving_index import publish_index

    base = tmp_path / 'index.db'
    publish_index(base)
    entered, release = threading.Event(), threading.Event()
    acquire = ReadPool.acquire

    @contextmanager
    def blocked_acquire(pool):
        entered.set()
        assert release.wait(5)
        with acquire(pool) as connection:
            yield connection

    with lifecycle.ServingContext(_config(base)) as serving, ThreadPoolExecutor(1) as workers:
        reader = serving.searcher(allow_build=False)
        monkeypatch.setattr(ReadPool, 'acquire', blocked_acquire)

        def read():
            with reader.read_snapshot(workspace_ids=()):
                pytest.fail('a retired generation entered retrieval')

        future = workers.submit(read)
        try:
            assert entered.wait(5)
            publish_index(base)
            assert serving.searcher(allow_build=False).generation == 2
        finally:
            release.set()
        with pytest.raises(RetrievalStateChanged, match='retired'):
            future.result(5)


def test_reader_saturation_stays_busy_instead_of_retrying_a_generation(tmp_path):
    from daecore.storage.database.read_pool import READ_POOL_CAPACITY, ReadPoolUnavailable

    base = tmp_path / 'index.db'
    _index(base)
    entered = threading.Barrier(READ_POOL_CAPACITY + 1)
    release = threading.Event()
    with lifecycle.ServingContext(_config(base)) as serving, ThreadPoolExecutor(READ_POOL_CAPACITY) as workers:
        reader = serving.searcher(allow_build=False)

        def read():
            with reader.read_snapshot(workspace_ids=()):
                entered.wait(timeout=5)
                assert release.wait(5)

        futures = [workers.submit(read) for _ in range(READ_POOL_CAPACITY)]
        try:
            entered.wait(timeout=5)
            with pytest.raises(ReadPoolUnavailable):
                with reader.read_snapshot(workspace_ids=()):
                    pytest.fail('a saturated reader admitted more work')
        finally:
            release.set()
        for future in futures:
            future.result(5)
