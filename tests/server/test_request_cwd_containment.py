"""Request-cwd routing at the corpus/global-memory boundary."""
from __future__ import annotations

from types import SimpleNamespace


def _config(tmp_path):
    return SimpleNamespace(
        cross_workspace=SimpleNamespace(default='active'),
        memory_root=tmp_path / 'memory',
        repo_root=tmp_path,
    )


def test_memory_timeline_does_not_resolve_workspace(monkeypatch, tmp_path):
    import daecore.server as srv
    from daecore.server.search import _memory_timeline_items

    monkeypatch.setattr(srv, '_get_config', lambda: _config(tmp_path))
    monkeypatch.setattr(
        srv,
        '_get_memory_store',
        lambda: SimpleNamespace(list_records=lambda include_inactive=False: []),
    )
    monkeypatch.setattr(
        srv, '_resolve_active_workspace',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('memory was scoped')),
    )
    assert _memory_timeline_items(
        'query', since=None, until=None, max_results=5,
        request_cwd='C:/repo/alpha',
    ) == []


def test_recent_memory_does_not_resolve_workspace(monkeypatch, tmp_path):
    import daecore.server as srv
    from daecore.server.search import _recent_memory_items

    monkeypatch.setattr(srv, '_get_config', lambda: _config(tmp_path))
    monkeypatch.setattr(
        srv,
        '_get_memory_store',
        lambda: SimpleNamespace(list_records=lambda include_inactive=False: []),
    )
    monkeypatch.setattr(
        srv, '_resolve_active_workspace',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('memory was scoped')),
    )
    assert _recent_memory_items(5, request_cwd='C:/repo/alpha') == []


def test_search_timeline_threads_cwd_to_corpus_and_not_as_memory_filter(monkeypatch):
    from daecore.server import search as search_mod

    seen = {}

    def probe_corpus(*args, **kwargs):
        seen['corpus_cwd'] = kwargs.get('cwd')
        return []

    def probe_memory(
        query,
        *,
        since,
        until,
        max_results,
        include_candidates=True,
        include_dormant=False,
        request_cwd=None,
    ):
        seen['memory_cwd'] = request_cwd
        seen['include_candidates'] = include_candidates
        return []

    monkeypatch.setattr(search_mod, '_search_corpus', probe_corpus)
    monkeypatch.setattr(search_mod, '_memory_timeline_items', probe_memory)
    search_mod._search_timeline_merged(
        'query', object(), max_results=5, dense_threshold=0.2,
        request_cwd='C:/repo/alpha',
    )
    assert seen == {
        'corpus_cwd': 'C:/repo/alpha',
        'memory_cwd': 'C:/repo/alpha',
        'include_candidates': True,
    }


def test_search_history_threads_cwd_to_both_channel_builders(monkeypatch):
    from daecore.server import search as search_mod

    seen = {}

    def probe_corpus(max_results, *, request_cwd=None, strict=False):
        seen['corpus_cwd'] = request_cwd
        seen['corpus_strict'] = strict
        return []

    def probe_memory(
        max_results,
        *,
        include_candidates=True,
        include_dormant=False,
        request_cwd=None,
        strict=False,
    ):
        seen['memory_cwd'] = request_cwd
        seen['include_candidates'] = include_candidates
        seen['memory_strict'] = strict
        return []

    monkeypatch.setattr(search_mod, '_recent_corpus_items', probe_corpus)
    monkeypatch.setattr(search_mod, '_recent_memory_items', probe_memory)
    search_mod._search_history_merged(5, request_cwd='C:/repo/alpha')
    assert seen == {
        'corpus_cwd': 'C:/repo/alpha',
        'corpus_strict': True,
        'memory_cwd': 'C:/repo/alpha',
        'include_candidates': True,
        'memory_strict': True,
    }
