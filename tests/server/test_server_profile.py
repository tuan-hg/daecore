"""Profiling through actual warm-up and retrieval, independently of stderr."""
import json
import re
import sys
import threading
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.inference.model import registry
from daecore.retrieval import dense
from daecore.retrieval.searcher import SemanticSearcher
from daecore.server import lifecycle, model_residency
from daecore.server.warmup import Warmup
from daecore.storage.index import chunk_projection, connections, errors
from tests._helpers.broken_stream import BrokenStream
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


@pytest.mark.parametrize(('gate', 'stderr_failure'), [
    (None, None), ('0', None), ('1', None),
    pytest.param('1', ValueError('closed stderr'), id='closed'),
    pytest.param('1', BrokenPipeError('broken stderr'), id='broken-pipe'),
    pytest.param('1', 'missing', id='missing'),
])
def test_warmup_records_real_stages_and_only_opt_in_enables_stderr(
    profile_path, tmp_path, monkeypatch, capsys, gate, stderr_failure,
):
    if gate is not None:
        monkeypatch.setenv('DAECORE_PROFILE_WARMUP', gate)
    monkeypatch.setenv('DAECORE_WARMUP_SKIP_REBUILD', '0')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[0.0] * 768 for _ in texts],
    ))
    base = tmp_path / 'index.db'
    create_index(base)
    with monkeypatch.context() as streams:
        if stderr_failure is not None:
            streams.setattr(sys, 'stderr',
                            None if stderr_failure == 'missing' else BrokenStream(stderr_failure))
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
    captured = capsys.readouterr()
    assert captured.out == ''
    assert ('daecore profile:' in captured.err) is (gate == '1' and stderr_failure is None)
    from daecore.paths import home

    events = [json.loads(line) for line in
              (home() / 'daemon_events.jsonl').read_text().splitlines()]
    totals = [row for row in events if row['kind'] == 'lifecycle.boot_stage'
              and row['stage'] == 'total']
    assert len(totals) == 1 and totals[0]['duration_ms'] >= 0


def test_warmup_preloads_search_state_on_a_background_worker(profile_path, tmp_path, monkeypatch):
    """The shipped preload route: a daemon thread, its own pool snapshot, a clean stop handoff."""
    import time

    monkeypatch.setenv('DAECORE_WARMUP_SKIP_REBUILD', '0')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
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
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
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


def _preload_warmup(serving=None):
    return Warmup(serving, get_model=None, stopping=threading.Event(), skip_stale_check=None)


def test_preload_yields_quietly_when_the_searcher_reloads(profile_path, capsys):
    from daecore.retrieval.searcher import RetrievalStateChanged

    def reloading(**_kwargs):
        raise RetrievalStateChanged('the searcher closed or is reloading')

    _preload_warmup()._preload_search(SimpleNamespace(preload_search_state=reloading))
    assert 'search_preload_skipped=RetrievalStateChanged' in profile_path.read_text(encoding='utf-8')
    assert 'preload failed' not in capsys.readouterr().err


def test_preload_thread_start_failure_does_not_refuse_a_request(profile_path, capsys, monkeypatch):
    def unavailable(*_args):
        raise RuntimeError('cannot start a new thread')

    monkeypatch.setenv('DAECORE_SEARCH_PRELOAD', '1')
    _preload_warmup(SimpleNamespace(run_background=unavailable))._schedule_search_preload(object())
    assert 'search_preload_skipped=RuntimeError' in profile_path.read_text(encoding='utf-8')
    assert 'could not start' in capsys.readouterr().err


def test_preload_damage_names_explicit_refresh_without_mutating(profile_path, capsys):
    def damaged(**_kwargs):
        raise errors.SchemaMismatchError('broken vector reference')

    _preload_warmup()._preload_search(SimpleNamespace(preload_search_state=damaged))
    assert 'search_preload_failed=SchemaMismatchError' in profile_path.read_text(encoding='utf-8')
    assert 'daecore refresh --all' in capsys.readouterr().err


@pytest.mark.parametrize(('gate', 'stderr_failure'), [
    (None, None), ('warmup-only', None), ('1', None),
    pytest.param('1', ValueError('closed stderr'), id='closed'),
    pytest.param('1', BrokenPipeError('broken stderr'), id='broken-pipe'),
    pytest.param('1', 'missing', id='missing'),
])
def test_recall_records_real_ranking_stages_with_an_independent_stderr_gate(
    profile_path, tmp_path, monkeypatch, capsys, gate, stderr_failure,
):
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
        with monkeypatch.context() as streams:
            if stderr_failure is not None:
                streams.setattr(sys, 'stderr',
                                None if stderr_failure == 'missing' else BrokenStream(stderr_failure))
            assert searcher.hybrid_search('evidence', None)
    output = profile_path.read_text(encoding='utf-8')
    assert re.search(r'daecore recall profile: search_dense \d+\.\dms', output)
    assert re.search(r'daecore recall profile: search_bm25 \d+\.\dms', output)
    captured = capsys.readouterr()
    assert captured.out == ''
    assert ('daecore recall profile:' in captured.err) is (gate == '1' and stderr_failure is None)
