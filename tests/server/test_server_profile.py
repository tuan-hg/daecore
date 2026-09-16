"""Profiling through actual warm-up and retrieval, independently of stderr."""
import re
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore import storage
from daecore.inference.model import registry
from daecore.retrieval import dense
from daecore.retrieval.searcher import SemanticSearcher, resolve_rerank_mode
from daecore.server import lifecycle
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


@pytest.mark.parametrize('gate', [None, 'warmup-only', '1'])
def test_recall_records_real_ranking_stages_with_an_independent_stderr_gate(profile_path, tmp_path, monkeypatch, capsys, gate):
    if gate == 'warmup-only':
        monkeypatch.setenv('DAECORE_PROFILE_WARMUP', '1')
    elif gate:
        monkeypatch.setenv('DAECORE_PROFILE_RECALL', gate)
    base = tmp_path / 'index.db'
    create_index(base)
    chunk = project_chunks([make_chunk('a useful piece of evidence', source='docs', source_path='proof.md', section_path='Proof', workspace_id='ws-test')], source_name='docs')[0]
    with closing(storage.open_db(base)) as conn:
        storage.insert_chunk(conn, chunk=chunk, embedding=[0.0] * 768, now_epoch=1)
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
