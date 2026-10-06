"""Profiling through actual warm-up and retrieval, independently of stderr."""
import re
import threading
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.inference.model import registry
from daecore.retrieval import dense
from daecore.retrieval.searcher import SemanticSearcher, resolve_rerank_mode
from daecore.server import lifecycle
from daecore.storage.index import chunk_projection, connections, errors
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.serving_index import config_for_index, create_index


@pytest.fixture
def profile_path(tmp_path, monkeypatch):
    path = tmp_path / 'profile.log'
    monkeypatch.setenv('DAECORE_PROFILE_LOG_PATH', str(path))
    for name in ('DAECORE_PROFILE_WARMUP', 'DAECORE_PROFILE_RECALL', 'DAECORE_DISABLE_PROFILE_FILE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    return path


@pytest.mark.parametrize('gate', [None, '0', '1'])
def test_warmup_records_real_stages_and_only_opt_in_enables_stderr(profile_path, tmp_path, monkeypatch, capsys, gate):
    if gate is not None:
        monkeypatch.setenv('DAECORE_PROFILE_WARMUP', gate)
    monkeypatch.setenv('DAECORE_WARMUP_SKIP_REBUILD', '0')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(lifecycle, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lifecycle, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts],
    ))
    base = tmp_path / 'index.db'
    create_index(base)
    with lifecycle.ServingContext(config_for_index(base)) as serving:
        serving.warm()
        budget = dense.DENSE_CACHE.budget
        assert budget is not None and dense.DENSE_CACHE.configured == budget.dense_bytes
    output = profile_path.read_text(encoding='utf-8')
    assert re.search(r'daecore profile: config_load \d+\.\dms', output)
    assert re.search(r'daecore profile: search_budget \d+\.\dms', output)
    assert re.search(r'daecore profile: embedder_warmup \d+\.\dms', output)
    assert 'first_build=False' in output and 'skip=False' in output
    assert f'search_budget_source={budget.source}' in output
    assert ('daecore profile:' in capsys.readouterr().err) is (gate == '1')


def test_warmup_preloads_search_state_on_a_background_worker(profile_path, tmp_path, monkeypatch):
    """The shipped preload route: a daemon thread, its own pool snapshot, a clean stop handoff."""
    import time

    monkeypatch.setenv('DAECORE_WARMUP_SKIP_REBUILD', '0')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(lifecycle, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lifecycle, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts],
    ))
    base = tmp_path / 'index.db'
    create_index(base)
    from tests._helpers.execution_profile import stamp_active_embedding_execution

    chunk = project_chunks([make_chunk('a preloaded piece of evidence', source='docs', source_path='warm.md', section_path='Warm', workspace_id='ws-test')], source_name='docs')[0]
    with closing(connections.open_db(base)) as conn:
        stamp_active_embedding_execution(conn)
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
        conn.commit()
    with lifecycle.ServingContext(config_for_index(base)) as serving:
        serving.warm()
        deadline = time.monotonic() + 10.0
        while 'search_preload ' not in profile_path.read_text(encoding='utf-8') and time.monotonic() < deadline:
            time.sleep(0.05)
    output = profile_path.read_text(encoding='utf-8')
    assert re.search(r'daecore profile: search_preload \d+\.\dms', output)
    assert 'search_preload_code_blocks=1' in output and 'search_preload_row_blocks=1' in output
    assert 'search_preload_resident=True' in output and 'search_preload_stopped=False' in output


def test_a_searcher_reopened_after_warmup_is_preloaded_again(profile_path, tmp_path, monkeypatch):
    """A rebuild swap or pointer flip reopens the generation with an empty cache share."""
    import time

    monkeypatch.setenv('DAECORE_WARMUP_SKIP_REBUILD', '0')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(lifecycle, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lifecycle, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts],
    ))
    base = tmp_path / 'index.db'
    create_index(base)
    from tests._helpers.execution_profile import stamp_active_embedding_execution

    chunk = project_chunks([make_chunk('evidence that survives a reopen', source='docs', source_path='warm.md', section_path='Warm', workspace_id='ws-test')], source_name='docs')[0]
    with closing(connections.open_db(base)) as conn:
        stamp_active_embedding_execution(conn)
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
        conn.commit()

    def preloads():
        return profile_path.read_text(encoding='utf-8').count('daecore profile: search_preload ')

    def wait_for(count):
        deadline = time.monotonic() + 10.0
        while preloads() < count and time.monotonic() < deadline:
            time.sleep(0.05)
        return preloads()

    with lifecycle.ServingContext(config_for_index(base)) as serving:
        serving.warm()
        assert wait_for(1) == 1
        first = serving.searcher(allow_build=False)
        assert first._dense_cache_owner.rows_resident is True
        # The background rebuild swap closes the served searcher and lets the
        # next request reopen the generation.
        with serving._singleton_lock:
            first.close()
            serving._searcher = None
        second = serving.searcher(allow_build=False)
        assert second is not first
        assert wait_for(2) == 2, 'the reopened searcher must be preloaded as well'
        assert second._dense_cache_owner.rows_resident is True
    output = profile_path.read_text(encoding='utf-8')
    assert output.count('search_preload_resident=True') == 2


def test_preload_yields_quietly_when_the_searcher_reloads(profile_path, capsys):
    from daecore.retrieval.searcher import RetrievalStateChanged

    serving = lifecycle.ServingContext.__new__(lifecycle.ServingContext)
    serving._work = SimpleNamespace(stopping=threading.Event())

    def reloading(**_kwargs):
        raise RetrievalStateChanged('the searcher closed or is reloading')

    serving._preload_search(SimpleNamespace(preload_search_state=reloading))
    assert 'search_preload_skipped=RetrievalStateChanged' in profile_path.read_text(encoding='utf-8')
    assert 'preload failed' not in capsys.readouterr().err


def test_preload_thread_start_failure_does_not_refuse_a_request(profile_path, capsys, monkeypatch):
    serving = lifecycle.ServingContext.__new__(lifecycle.ServingContext)

    def unavailable(*_args):
        raise RuntimeError('cannot start a new thread')

    serving.run_background = unavailable
    monkeypatch.setenv('DAECORE_SEARCH_PRELOAD', '1')
    serving._schedule_search_preload(object())
    assert 'search_preload_skipped=RuntimeError' in profile_path.read_text(encoding='utf-8')
    assert 'could not start' in capsys.readouterr().err


def test_preload_damage_names_explicit_refresh_without_mutating(profile_path, capsys):
    serving = lifecycle.ServingContext.__new__(lifecycle.ServingContext)
    serving._work = SimpleNamespace(stopping=threading.Event())

    def damaged(**_kwargs):
        raise errors.SchemaMismatchError('broken vector reference')

    serving._preload_search(SimpleNamespace(preload_search_state=damaged))
    assert 'search_preload_failed=SchemaMismatchError' in profile_path.read_text(encoding='utf-8')
    assert 'daecore refresh --all' in capsys.readouterr().err


@pytest.mark.parametrize('gate', [None, 'warmup-only', '1'])
def test_recall_records_real_ranking_stages_with_an_independent_stderr_gate(profile_path, tmp_path, monkeypatch, capsys, gate):
    if gate == 'warmup-only':
        monkeypatch.setenv('DAECORE_PROFILE_WARMUP', '1')
    elif gate:
        monkeypatch.setenv('DAECORE_PROFILE_RECALL', gate)
    base = tmp_path / 'index.db'
    create_index(base)
    chunk = project_chunks([make_chunk('a useful piece of evidence', source='docs', source_path='proof.md', section_path='Proof', workspace_id='ws-test')], source_name='docs')[0]
    with closing(connections.open_db(base)) as conn:
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.0] * 768, now_epoch=1)
        conn.commit()
    with SemanticSearcher(base, announce_drift=False) as searcher:
        assert searcher.hybrid_search('evidence', None)
    output = profile_path.read_text(encoding='utf-8')
    assert re.search(r'daecore recall profile: search_dense \d+\.\dms', output)
    assert re.search(r'daecore recall profile: search_bm25 \d+\.\dms', output)
    assert ('daecore recall profile:' in capsys.readouterr().err) is (gate == '1')


@pytest.mark.parametrize('mode,expected', [(None, 'replace'), ('off', 'off'), ('replace', 'replace'), ('REPLACE', 'replace')])
def test_rerank_mode_uses_the_shared_public_rule(monkeypatch, mode, expected):
    if mode is None:
        monkeypatch.delenv('DAECORE_RERANK_MODE', raising=False)
    else:
        monkeypatch.setenv('DAECORE_RERANK_MODE', mode)
    assert resolve_rerank_mode() == expected


def test_invalid_rerank_mode_is_refused(monkeypatch):
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'merge')
    with pytest.raises(ValueError, match='must be `replace` or `off`'):
        resolve_rerank_mode()
