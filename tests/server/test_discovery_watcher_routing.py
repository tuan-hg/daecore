from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore.retrieval import indexer
from daecore.retrieval.watch_specs import derive_watch_specs
from daecore.server import watcher


def _report(*, admitted=(), rejected=(), walker_excluded=()):
    return SimpleNamespace(
        admitted=admitted,
        rejected=rejected,
        walker_excluded=walker_excluded,
    )


def test_discovery_receipt_watches_entire_hybrid_workspace(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(SimpleNamespace(path="docs", path_glob=None, recursive=False),),
        admission_report=SimpleNamespace(),
    )

    assert sorted(derive_watch_specs([config])) == sorted([
        (tmp_path.resolve(), True),
        (docs.resolve(), False),
    ])


def test_new_supported_file_uses_discovery_in_hybrid_workspace(
    tmp_path, monkeypatch,
):
    document = tmp_path / "wiki" / "new-guide.rst"
    document.parent.mkdir()
    document.write_text("New guide\n=========\n\nUseful operating notes.\n", encoding="utf-8")
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(SimpleNamespace(origin="declared"),),
        admission_report=_report(),
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._matching_source",
        lambda _config, _path: None,
    )

    assert watcher._corpus_event_route(config, document) == "discovered"


def test_declared_match_precedes_ignore_policy_live_route(tmp_path, monkeypatch):
    # Source-wins: a declared source is an authoritative allowlist, so a
    # live event on a declared file routes "declared" even when the carried
    # ignore policy matches it (ignore governs discovery candidacy only).
    document = tmp_path / "docs" / "private.md"
    document.parent.mkdir()
    document.write_text("# Private", encoding="utf-8")
    config = SimpleNamespace(
        repo_root=tmp_path, sources=(), admission_report=None,
        ignore_patterns=("docs/**",),
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._matching_source",
        lambda _config, _path: (SimpleNamespace(origin="declared"), "docs/private.md"),
    )

    assert watcher._corpus_event_route(config, document) == "declared"


def test_carried_ignore_policy_suppresses_discovery_live_route(tmp_path, monkeypatch):
    # The same event with NO declared owner is filtered by the carried
    # policy before any discovery candidacy check.
    document = tmp_path / "docs" / "private.md"
    document.parent.mkdir()
    document.write_text("# Private", encoding="utf-8")
    config = SimpleNamespace(
        repo_root=tmp_path, sources=(), admission_report=None,
        ignore_patterns=("docs/**",),
    )
    monkeypatch.setattr(
        "daecore.retrieval.indexer._matching_source",
        lambda _config, _path: None,
    )

    assert watcher._corpus_event_route(config, document) is None


def test_repo_ignore_file_edit_is_inert(tmp_path, monkeypatch):
    # A repository `.daecoreignore` edit is an ordinary (non-corpus) event:
    # policy reactivity belongs to the configuration authority observer.
    policy = tmp_path / ".daecoreignore"
    policy.write_text("docs/**\n", encoding="utf-8")
    config = SimpleNamespace(repo_root=tmp_path, sources=(), admission_report=None)
    monkeypatch.setattr(watcher, "_stored_corpus_route", lambda *_args: None)
    monkeypatch.setattr(
        "daecore.retrieval.indexer._matching_source",
        lambda _config, _path: None,
    )

    assert watcher._corpus_event_route(config, policy) is None


def test_ignore_policy_change_rebuilds_workspace_atomically(tmp_path, monkeypatch):
    @dataclass(frozen=True)
    class _Config:
        repo_root: Path
        workspace_id: str
        embedder_model: str
        index_path: Path
        is_global: bool = False

    global_config = _Config(
        repo_root=tmp_path,
        workspace_id='',
        embedder_model='model',
        index_path=tmp_path / 'index.db',
        is_global=True,
    )
    fresh = _Config(
        repo_root=tmp_path,
        workspace_id='ws-a',
        embedder_model='model',
        index_path=tmp_path / '.daecore' / 'index.db',
    )
    entry = SimpleNamespace(workspace_id='ws-a', root_path=str(tmp_path))
    registry = SimpleNamespace(
        get=lambda workspace_id: entry if workspace_id == 'ws-a' else None,
    )
    events: list[dict] = []
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    monkeypatch.setattr(watcher, '_get_config', lambda: global_config)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(
        'daecore.retrieval.indexer._resolve_workspace_config',
        lambda *_args, **_kwargs: fresh,
    )
    with (
        patch(
            'daecore.retrieval.indexer.build_workspace_index',
            return_value={'chunk_count': 7, 'scoped': True},
        ) as build,
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
    ):
        assert watcher._rebuild_workspace_for_policy_change('ws-a') is True

    override = build.call_args.kwargs['workspace_config_override']
    assert override.index_path == global_config.index_path
    assert override.is_global is True
    assert events[-1]['kind'] == 'watcher_recovered'
    assert events[-1]['recovery'] == 'workspace-policy-rebuild'


def test_ignore_policy_withheld_publication_stays_paused(tmp_path, monkeypatch):
    @dataclass(frozen=True)
    class _Config:
        repo_root: Path
        workspace_id: str
        embedder_model: str
        index_path: Path
        is_global: bool = False

    global_config = _Config(
        repo_root=tmp_path,
        workspace_id='',
        embedder_model='model',
        index_path=tmp_path / 'index.db',
        is_global=True,
    )
    prior = replace(global_config, workspace_id='ws-a')
    fresh = replace(prior, is_global=False)
    entry = SimpleNamespace(workspace_id='ws-a', root_path=str(tmp_path))
    registry = SimpleNamespace(
        get=lambda workspace_id: entry if workspace_id == 'ws-a' else None,
    )
    events: list[dict] = []
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    monkeypatch.setattr(watcher, '_get_config', lambda: global_config)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(
        'daecore.retrieval.indexer._resolve_workspace_config',
        lambda *_args, **_kwargs: fresh,
    )
    with (
        patch(
            'daecore.retrieval.indexer.build_workspace_index',
            return_value={
                'chunk_count': 7,
                'publication_incomplete': 'sources changed during publication',
            },
        ),
        patch(
            'daecore.server.watcher_state.clear_corpus_pause',
        ) as clear_pause,
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
    ):
        assert watcher._rebuild_workspace_for_policy_change('ws-a') is False

    clear_pause.assert_not_called()
    assert events[-1]['kind'] == 'watcher_rebuild_withheld'
    assert events[-1]['detail'] == 'sources changed during publication'


def test_global_policy_withheld_publication_uses_watcher_receipt(
    tmp_path, monkeypatch,
):
    config = SimpleNamespace(index_path=tmp_path / 'index.db')
    registry = SimpleNamespace()
    events: list[dict] = []
    monkeypatch.setattr(watcher, '_get_config', lambda: config)
    monkeypatch.setattr(
        watcher, '_automatic_corpus_config', lambda current, _registry: current,
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )
    with (
        patch(
            'daecore.retrieval.indexer.build_global_index',
            return_value={
                'chunk_count': 7,
                'publication_incomplete': 'config-revision-advanced',
            },
        ),
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
    ):
        assert watcher._rebuild_all_for_config_change() is False

    assert events == [{
        'kind': 'watcher_rebuild_withheld',
        'scope': '*',
        'detail': 'config-revision-advanced',
        'recovery': 'global-policy-rebuild',
    }]


def test_ignore_policy_recovery_reports_a_global_fallback(tmp_path, monkeypatch):
    @dataclass(frozen=True)
    class _Config:
        repo_root: Path
        workspace_id: str
        embedder_model: str
        index_path: Path
        is_global: bool = False

    global_config = _Config(tmp_path, '', 'model', tmp_path / 'index.db', True)
    prior = replace(global_config, workspace_id='ws-a')
    fresh = replace(prior, is_global=False)
    entry = SimpleNamespace(workspace_id='ws-a', root_path=str(tmp_path))
    registry = SimpleNamespace(
        get=lambda workspace_id: entry if workspace_id == 'ws-a' else None,
    )
    events: list[dict] = []
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    monkeypatch.setattr(watcher, '_get_config', lambda: global_config)
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(
        'daecore.retrieval.indexer._resolve_workspace_config',
        lambda *_args, **_kwargs: fresh,
    )
    with (
        patch(
            'daecore.retrieval.indexer.build_workspace_index',
            return_value={'chunk_count': 7},
        ),
        patch.object(watcher, '_append_reindex_event', side_effect=events.append),
    ):
        assert watcher._rebuild_workspace_for_policy_change('ws-a') is True

    assert events[-1]['recovery'] == 'global-policy-rebuild'


def test_routing_never_reads_repository_ignore_files(tmp_path, monkeypatch):
    # The route consults only the carried config policy: even a repository
    # ignore file that would fail to read cannot influence (or abort) event
    # routing. (Invalid AUTHORITY handling is the config observer's durable
    # pause, covered with the observer's own tests.)
    document = tmp_path / "docs" / "guide.md"
    document.parent.mkdir()
    document.write_text("# Guide", encoding="utf-8")
    config = SimpleNamespace(repo_root=tmp_path, sources=(), admission_report=None)
    monkeypatch.setattr(watcher, "_stored_corpus_route", lambda *_args: None)
    monkeypatch.setattr(
        "daecore.retrieval.indexer._matching_source",
        lambda _config, _path: None,
    )

    real_read_bytes = Path.read_bytes

    def _read_bytes(path, *args, **kwargs):
        if path.name == '.daecoreignore':
            raise AssertionError('repository ignore file was read')
        return real_read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_bytes', _read_bytes)

    assert watcher._corpus_event_route(config, document) is None


def test_deleted_declared_non_admission_format_uses_sealed_report_route(
    tmp_path, monkeypatch,
):
    config = SimpleNamespace(repo_root=tmp_path, sources=(), admission_report=None)
    monkeypatch.setattr(watcher, "_stored_corpus_route", lambda *_args: "declared")

    assert watcher._corpus_event_route(config, tmp_path / "data.csv") == "declared"


def test_declared_coverage_marker_does_not_transfer_deleted_path_to_discovery(
    tmp_path,
):
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(),
        admission_report=_report(walker_excluded=(
            SimpleNamespace(
                rel_path="docs/guide.md",
                reason="covered by declared source",
            ),
        )),
    )

    assert watcher._corpus_event_route(
        config, tmp_path / "docs" / "guide.md"
    ) is None


def test_apply_event_dispatches_hybrid_discovery_without_normal_delta(tmp_path):
    document = tmp_path / "wiki" / "new-guide.md"
    document.parent.mkdir()
    document.write_text("# Guide\n\nUseful notes.\n", encoding="utf-8")
    config = SimpleNamespace(repo_root=tmp_path, workspace_id="ws", sources=())
    updated = SimpleNamespace(repo_root=tmp_path, workspace_id="ws", sources=())
    result = {
        "action": "modified",
        "source_path": "wiki/new-guide.md",
        "inserted": 0,
        "deleted": 0,
        "unchanged": 1,
        "chunk_count": 1,
        "inserted_ids": [],
        "deleted_ids": [],
        "facets_restamped": False,
    }

    with patch.object(watcher, "_config_for_event_path", return_value=config), \
         patch.object(watcher, "_corpus_event_route", return_value="discovered"), \
         patch(
             "daecore.retrieval.indexer.delta_update_discovered_file",
             return_value=(result, updated),
         ) as discovered, \
         patch("daecore.retrieval.indexer.delta_update_for_file") as ordinary, \
         patch.object(watcher, "_append_reindex_event"), \
         patch("daecore.server._cache_clear"):
        watcher._apply_delta_event(document)

    discovered.assert_called_once_with(config, document)
    ordinary.assert_not_called()


@dataclass(frozen=True)
class _DeltaConfig:
    repo_root: Path
    sources: tuple
    admission_report: object
    embedder_model: str = "embedder"


def test_discovery_delta_preserves_declared_sources(tmp_path, monkeypatch):
    document = tmp_path / "wiki" / "new-guide.md"
    document.parent.mkdir()
    document.write_text("# Guide\n", encoding="utf-8")
    declared = SimpleNamespace(origin="declared", origin_subtype=None, name="docs")
    old_discovered = SimpleNamespace(
        origin="discovered", origin_subtype="cascade", name="old"
    )
    new_discovered = SimpleNamespace(
        origin="discovered", origin_subtype="cascade", name="wiki"
    )
    config = _DeltaConfig(
        repo_root=tmp_path,
        sources=(declared, old_discovered),
        admission_report=_report(),
    )
    seen = {}
    monkeypatch.setattr(
        indexer,
        "_reconcile_discovered_admission",
        lambda candidate, *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(
        indexer,
        "_sources_from_admission_report",
        lambda *_args, **_kwargs: (new_discovered,),
    )

    def _delta(updated, _path, **_kwargs):
        seen["sources"] = updated.sources
        return {"action": "created"}

    monkeypatch.setattr(indexer, "delta_update_for_file", _delta)

    result, updated = indexer.delta_update_discovered_file(config, document)

    assert result == {"action": "created"}
    assert updated.sources == (declared, new_discovered)
    assert seen["sources"] == updated.sources


def test_watcher_prunes_unsupported_events_before_workspace_resolution(
    tmp_path, monkeypatch,
):
    unsupported = tmp_path / "module.py"
    unsupported.write_text("print('not a document')\n", encoding="utf-8")
    monkeypatch.setattr(watcher, "_get_config", lambda: SimpleNamespace())
    with patch.object(watcher, "_config_for_event_path") as config_for_path:
        handler = watcher._make_watcher_handler()

        assert handler._accept(str(unsupported)) is False

    config_for_path.assert_not_called()


def test_watcher_does_not_requeue_deleted_ignored_document(tmp_path, monkeypatch):
    ignored = tmp_path / "docs" / "private.md"
    config = SimpleNamespace(
        repo_root=tmp_path, sources=(), admission_report=None,
        ignore_patterns=("docs/**",),
    )
    monkeypatch.setattr(watcher, "_get_config", lambda: config)
    monkeypatch.setattr(watcher, "_config_for_event_path", lambda _path: config)
    monkeypatch.setattr(watcher, "_stored_corpus_route", lambda *_args: None)

    handler = watcher._make_watcher_handler()

    assert handler._accept_deleted(str(ignored)) is False


def test_apply_deleted_ignored_document_is_a_noop(tmp_path):
    ignored = tmp_path / "docs" / "private.md"
    config = SimpleNamespace(
        repo_root=tmp_path, sources=(), admission_report=None,
        ignore_patterns=("docs/**",),
    )

    with (
        patch.object(watcher, "_config_for_event_path", return_value=config),
        patch.object(watcher, "_stored_corpus_route", return_value=None),
        patch("daecore.retrieval.indexer.delta_update_discovered_file") as discovered,
        patch("daecore.retrieval.indexer.delta_update_for_file") as ordinary,
        patch.object(watcher, "_append_reindex_event") as append_event,
    ):
        watcher._apply_delta_event(ignored)

    discovered.assert_not_called()
    ordinary.assert_not_called()
    append_event.assert_not_called()


@pytest.mark.parametrize("name", ["data.csv", "records.ndjson"])
def test_watcher_keeps_supported_events(name):
    assert watcher._is_corpus_event_candidate(Path(name)) is True


def test_repo_policy_file_is_not_a_corpus_event_candidate():
    # Repository `.daecoreignore` files are inert: the daemon's config
    # observer watches the configuration authority instead.
    assert watcher._is_corpus_event_candidate(Path(".daecoreignore")) is False
