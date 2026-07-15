"""Request-cwd precedence on the timeline/history memory containment paths.

The daemon is a shared singleton serving concurrent sessions from different
repos. Every generated-memory read surface must resolve the install-wide
``[scope].mode`` containment from THIS request's cwd — never from the shared
active pointer, which another session may have set. These tests pin the
threading seam: the tool-facing merge functions hand the request cwd down, and
the store-reading item builders resolve the active workspace from it.
"""
from __future__ import annotations

from types import SimpleNamespace


def _strict_config(tmp_path):
    return SimpleNamespace(
        scope=SimpleNamespace(mode='strict'),
        memory_root=tmp_path / 'memory',
        repo_root=tmp_path,
    )


def test_memory_timeline_items_resolves_workspace_from_request_cwd(
    monkeypatch, tmp_path,
):
    import daecore.server as srv
    from daecore.server.search import _memory_timeline_items

    seen = {}
    monkeypatch.setattr(srv, '_get_config', lambda: _strict_config(tmp_path))
    monkeypatch.setattr(
        srv, '_resolve_active_workspace',
        lambda cwd=None: seen.setdefault('cwd', cwd),
    )
    _memory_timeline_items(
        'query', since=None, until=None, max_results=5,
        request_cwd='C:/repo/alpha',
    )
    assert seen['cwd'] == 'C:/repo/alpha'


def test_recent_memory_items_resolves_workspace_from_request_cwd(
    monkeypatch, tmp_path,
):
    import daecore.server as srv
    from daecore.server.search import _recent_memory_items

    seen = {}
    monkeypatch.setattr(srv, '_get_config', lambda: _strict_config(tmp_path))
    monkeypatch.setattr(
        srv, '_resolve_active_workspace',
        lambda cwd=None: seen.setdefault('cwd', cwd),
    )
    _recent_memory_items(5, request_cwd='C:/repo/alpha')
    assert seen['cwd'] == 'C:/repo/alpha'


def test_search_timeline_merged_threads_request_cwd(monkeypatch):
    from daecore.server import search as search_mod

    seen = {}
    monkeypatch.setattr(
        search_mod, '_search_corpus',
        lambda *a, **k: [],
    )

    def probe_memory_items(query, *, since, until, max_results, request_cwd=None):
        seen['cwd'] = request_cwd
        return []

    monkeypatch.setattr(search_mod, '_memory_timeline_items', probe_memory_items)
    search_mod._search_timeline_merged(
        'query', object(), max_results=5, dense_threshold=0.2,
        request_cwd='C:/repo/alpha',
    )
    assert seen['cwd'] == 'C:/repo/alpha'


def test_search_history_merged_threads_request_cwd(monkeypatch):
    from daecore.server import search as search_mod

    seen = {}
    monkeypatch.setattr(search_mod, '_recent_corpus_items', lambda n: [])

    def probe_recent(max_results, *, request_cwd=None):
        seen['cwd'] = request_cwd
        return []

    monkeypatch.setattr(search_mod, '_recent_memory_items', probe_recent)
    search_mod._search_history_merged(5, request_cwd='C:/repo/alpha')
    assert seen['cwd'] == 'C:/repo/alpha'
