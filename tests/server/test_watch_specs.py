"""Build-capture derivation and daemon watcher resource contracts.

``derive_watch_specs`` owns the build's precise source and policy capture
targets. The daemon uses one recursive workspace root instead, then applies
the same admission policy at the event boundary; this keeps watchdog resource
use proportional to workspaces rather than sources.
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.watch_specs import derive_watch_specs


def _src(*, path=None, path_glob=None, recursive=False):
    return SimpleNamespace(path=path, path_glob=path_glob, recursive=recursive)


def _cfg(repo_root, sources):
    return SimpleNamespace(repo_root=Path(repo_root), sources=tuple(sources))


# ---------------------------------------------------------------------------
# path_glob derivation: prefix extraction + recursion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "glob, src_recursive, rel_base, recursive",
    [
        # Empty literal prefix (glob starts with a wildcard) -> repo root base.
        ("*.md", False, "", False),
        ("**/*.md", False, "", True),
        # Wildcard-set membership: '?' and '[' truncate the prefix, not only '*'.
        ("notes?.md", False, "notes", False),
        ("data[0-9].md", False, "data", False),
        # Single-star glob is non-recursive UNLESS the source declares recursive.
        ("logs/*.md", True, "logs", True),
    ],
)
def test_derive_path_glob_prefix_and_recursion(
    tmp_path, glob, src_recursive, rel_base, recursive
):
    cfg = _cfg(tmp_path, [_src(path_glob=glob, recursive=src_recursive)])
    specs = derive_watch_specs([cfg])
    expected_base = (tmp_path / rel_base).resolve() if rel_base else tmp_path.resolve()
    expected = [(tmp_path.resolve(), False)]
    if expected_base == tmp_path.resolve():
        expected = [(expected_base, recursive)]
    else:
        expected.append((expected_base, recursive))
    assert specs == expected


def test_derive_file_source_watches_parent_non_recursive(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "x.md").write_text("x", encoding="utf-8")
    cfg = _cfg(tmp_path, [_src(path="docs/x.md")])
    assert derive_watch_specs([cfg]) == [
        (tmp_path.resolve(), False),
        (docs.resolve(), False),
    ]


def test_derive_dir_source_honors_recursive_flag_and_folds_duplicates(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    # Two sources targeting the same dir: recursive wins over non-recursive,
    # and the directory is emitted exactly once.
    cfg = _cfg(
        tmp_path,
        [_src(path="docs", recursive=False), _src(path="docs", recursive=True)],
    )
    assert derive_watch_specs([cfg]) == [
        (tmp_path.resolve(), False),
        (docs.resolve(), True),
    ]


def test_derive_spans_every_config_repo_root(tmp_path):
    (tmp_path / "a" / "docs").mkdir(parents=True)
    (tmp_path / "b" / "docs").mkdir(parents=True)
    cfg_a = _cfg(tmp_path / "a", [_src(path="docs", recursive=True)])
    cfg_b = _cfg(tmp_path / "b", [_src(path="docs", recursive=True)])
    specs = derive_watch_specs([cfg_a, cfg_b])
    assert sorted(specs) == sorted(
        [
            ((tmp_path / "a").resolve(), False),
            ((tmp_path / "a" / "docs").resolve(), True),
            ((tmp_path / "b").resolve(), False),
            ((tmp_path / "b" / "docs").resolve(), True),
        ]
    )


def test_derive_does_not_filter_absent_path_glob_base(tmp_path):
    # A path_glob base that does not exist on disk is still returned -- the
    # existence filter is the watcher's job, not the pure derivation's.
    cfg = _cfg(tmp_path, [_src(path_glob="ghost/*.md")])
    assert derive_watch_specs([cfg]) == [
        (tmp_path.resolve(), False),
        ((tmp_path / "ghost").resolve(), False),
    ]


def test_derive_emits_both_path_and_path_glob_for_one_source(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (tmp_path / "logs").mkdir()
    # path and path_glob are independent arms; a source declaring both yields
    # both specs, each with its own recursion (dir non-recursive here; the glob
    # recursive via its own ``**``).
    cfg = _cfg(tmp_path, [_src(path="docs", recursive=False, path_glob="logs/**/*.md")])
    assert sorted(derive_watch_specs([cfg])) == sorted(
        [
            (tmp_path.resolve(), False),
            (docs.resolve(), False),
            ((tmp_path / "logs").resolve(), True),
        ]
    )


# ---------------------------------------------------------------------------
# Daemon watcher resource plan
# ---------------------------------------------------------------------------

def test_watcher_resolve_uses_one_recursive_workspace_root(tmp_path, monkeypatch):
    """Source count and shape cannot multiply watchdog observers."""
    import daecore.server.watcher as watcher

    # Neutralise the impure inputs: no registry, no native-memory sources, and
    # never touch the real home directory.
    monkeypatch.setattr(watcher, "_workspace_config_map", lambda: {})
    monkeypatch.setattr(watcher, "_consented_native_memory_routes", lambda _cfg: [])

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "lessons.md").write_text("# lessons", encoding="utf-8")
    (tmp_path / "notes").mkdir()

    cfg = SimpleNamespace(
        repo_root=tmp_path,
        sources=(
            _src(path="docs/lessons.md"),            # file -> parent, non-recursive
            _src(path="docs", recursive=True),       # dir  -> recursive
            _src(path_glob="notes/**/*.md"),         # glob -> notes, recursive
            _src(path_glob="ghost/*.md"),            # glob base absent -> filtered out
        ),
        live_reindex=SimpleNamespace(),
    )

    assert watcher._resolve_watch_specs(cfg) == [(tmp_path.resolve(), True)]


def test_global_watcher_does_not_fall_back_to_the_installation_home(
    tmp_path, monkeypatch,
):
    """An empty global workspace map means there is no corpus root to watch;
    the global Config's repo_root is the installation home, not a workspace."""
    import daecore.server.watcher as watcher

    monkeypatch.setattr(watcher, '_workspace_config_map', lambda: {})
    cfg = SimpleNamespace(repo_root=tmp_path, is_global=True)

    assert watcher._resolve_watch_specs(cfg) == []


def test_watcher_map_fails_closed_while_served_config_revision_is_pending(
    tmp_path, monkeypatch,
):
    """Offline authority drift must not be routed through live policy before
    the cached boot reconcile publishes its generation."""
    import daecore.server.watcher as watcher
    from daecore.config import application
    from daecore.storage import index_generations

    pinned_config = SimpleNamespace(
        is_global=True,
        index_path=tmp_path / 'index.db',
        embedder_model='embedder',
    )
    requested_config = SimpleNamespace(
        is_global=True,
        index_path=tmp_path / 'index.db',
        embedder_model='embedder',
    )
    monkeypatch.setattr(watcher._state, '_watcher_workspace_configs', None)
    monkeypatch.setattr(watcher, '_get_config', lambda: pinned_config)
    monkeypatch.setattr(
        watcher,
        '_automatic_corpus_config',
        lambda config, _registry: (
            requested_config
            if config is pinned_config
            else (_ for _ in ()).throw(AssertionError('wrong pinned config'))
        ),
    )
    monkeypatch.setattr(index_generations, 'index_exists', lambda _path: True)
    monkeypatch.setattr(
        application,
        'corpus_revision_is_applied',
        lambda config: (
            False
            if config is requested_config
            else True
            if config is pinned_config
            else (_ for _ in ()).throw(AssertionError('unexpected config'))
        ),
    )
    monkeypatch.setattr(watcher._state, '_first_build_in_progress', False)
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: object(),
    )
    monkeypatch.setattr(
        'daecore.retrieval.indexer._resolve_workspace_config',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError('pending policy must not resolve workspace configs')
        ),
    )

    assert watcher._workspace_config_map() == {}
    assert watcher._state._watcher_workspace_configs is None


def test_successful_boot_config_reconcile_restarts_the_corpus_watcher(
    tmp_path, monkeypatch,
):
    import daecore.server.watcher as watcher
    from daecore.retrieval import indexer

    config = SimpleNamespace(index_path=tmp_path / 'index.db')
    monkeypatch.setattr(watcher, '_get_config', lambda: config)
    monkeypatch.setattr(
        watcher, '_automatic_corpus_config', lambda _cfg, _registry: config,
    )
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: object())
    monkeypatch.setattr(
        indexer,
        'build_global_index',
        lambda *_args, **_kwargs: {'chunk_count': 7},
    )
    monkeypatch.setattr(watcher._state, '_watcher_started', False)
    monkeypatch.setattr(watcher._state, '_watcher_workspace_configs', {})
    monkeypatch.setattr(watcher._state, '_searcher', None)
    starts = []
    monkeypatch.setattr(watcher, '_start_file_watcher', lambda: starts.append(True))
    monkeypatch.setattr(watcher, '_append_reindex_event', lambda _event: None)

    assert watcher._rebuild_all_for_config_change() is True
    assert starts == [True]


def test_successful_returned_workspace_rebuild_restarts_the_corpus_watcher(
    tmp_path, monkeypatch,
):
    import daecore.server.watcher as watcher
    from daecore.retrieval import indexer

    entry = SimpleNamespace(workspace_id='ws-returned')
    registry = SimpleNamespace(get=lambda _scope: entry)
    global_config = SimpleNamespace(
        index_path=tmp_path / 'index.db', embedder_model='embedder',
    )
    @dataclass(frozen=True)
    class _Fresh:
        index_path: Path | None = None
        is_global: bool = False

    fresh = _Fresh()
    monkeypatch.setattr(watcher, '_cached_registry', lambda: registry)
    monkeypatch.setattr(watcher, '_get_config', lambda: global_config)
    monkeypatch.setattr(
        watcher, '_automatic_corpus_config', lambda _cfg, _registry: global_config,
    )
    monkeypatch.setattr(indexer, '_resolve_workspace_config', lambda *_a, **_k: fresh)
    monkeypatch.setattr(
        indexer,
        'build_workspace_index',
        lambda *_args, **_kwargs: {'chunk_count': 3, 'scoped': True},
    )
    monkeypatch.setattr(watcher._state, '_watcher_started', False)
    monkeypatch.setattr(watcher._state, '_watcher_workspace_configs', {})
    monkeypatch.setattr(watcher._state, '_searcher', None)
    monkeypatch.setattr(watcher, '_append_reindex_event', lambda _event: None)
    starts = []
    monkeypatch.setattr(watcher, '_start_file_watcher', lambda: starts.append(True))

    assert watcher._rebuild_workspace_for_policy_change('ws-returned') is True
    assert starts == [True]


def test_published_routing_view_extends_existing_watch_coverage(
    tmp_path, monkeypatch,
):
    import daecore.server.watcher as watcher

    root_a = tmp_path / 'a'
    root_b = tmp_path / 'b'
    root_a.mkdir()
    root_b.mkdir()
    scheduled = []
    observer = SimpleNamespace(
        schedule=lambda _handler, path, *, recursive: scheduled.append(
            (path, recursive)
        ),
    )
    monkeypatch.setattr(watcher._state, '_watcher_started', True)
    monkeypatch.setattr(watcher._state, '_watcher_observer', observer)
    monkeypatch.setattr(watcher._state, '_watcher_handler', object())
    monkeypatch.setattr(watcher._state, '_watcher_root_config', object())
    monkeypatch.setattr(
        watcher._state,
        '_watcher_scheduled_paths',
        {str(root_a).replace('\\', '/').lower()},
    )
    monkeypatch.setattr(watcher._state, '_watcher_watch_count', 1)
    monkeypatch.setattr(
        watcher,
        '_resolve_watch_specs',
        lambda _config: [(root_a, True), (root_b, True)],
    )

    watcher._ensure_corpus_watch_coverage()

    assert scheduled == [(str(root_b), True)]
    assert watcher._state._watcher_watch_count == 2


def test_native_event_matching_uses_ledger_routes_not_full_discovery(
    tmp_path,
    monkeypatch,
):
    import daecore.server.watcher as watcher

    source = SimpleNamespace(path=tmp_path / 'native', kind='codex')
    source.path.mkdir()
    monkeypatch.setattr(
        watcher,
        '_consented_native_memory_routes',
        lambda _config: [source],
    )
    monkeypatch.setattr(
        'daecore.memory.native_import.discover_native_memory_sources',
        lambda *_args, **_kwargs: pytest.fail(
            'hot event routing must not run recursive source discovery',
        ),
    )

    matched = watcher._matching_native_memory_source(
        SimpleNamespace(),
        source.path / 'raw_memories.md',
    )

    assert matched is source


def test_native_event_router_reads_routes_from_the_consent_owner(
    tmp_path,
    monkeypatch,
):
    """Package cleanup must not silently turn every native event into no route."""
    import json

    import daecore.server.watcher as watcher
    from daecore.sync.identity import native_source_id

    memory_root = tmp_path / 'native'
    memory_root.mkdir()
    consent_path = tmp_path / 'external_imports.json'
    consent_key = 'imported:codex'
    consent_path.write_text(
        json.dumps({
            'schema_version': 2,
            'sources': [{
                'consent_key': consent_key,
                'consented_at': '2026-08-30T00:00:00Z',
                'enabled': True,
                'imported_count': 0,
                'kind': 'codex',
                'last_indexed_at': '2026-08-30T00:00:00Z',
                'lifecycle': 'current',
                'source_id': native_source_id(consent_key),
                'source_paths': [str(memory_root)],
                'source_ref': 'codex',
                'source_segments': {str(memory_root): ''},
                'updated_at': '2026-08-30T00:00:00Z',
                'workspace_id': None,
            }],
        }),
        encoding='utf-8',
    )
    monkeypatch.setattr(
        'daecore.memory.native_import.consent._consent_path',
        lambda: consent_path,
    )
    monkeypatch.setattr(watcher, '_native_routes_memo', None)

    routes = watcher._consented_native_memory_routes(SimpleNamespace())

    assert [(route.kind, route.path) for route in routes] == [
        ('codex', memory_root),
    ]


def test_native_event_enqueues_only_the_matched_route(
    tmp_path,
    monkeypatch,
):
    import daecore.server.watcher as watcher
    from daecore.memory import native_import

    path = tmp_path / 'native' / 'raw_memories.md'
    path.parent.mkdir()
    path.write_text('new memory', encoding='utf-8')
    route = SimpleNamespace(
        path=path.parent,
        kind='codex',
        consent_key='imported:codex',
        files=(),
    )
    refreshed = SimpleNamespace(
        path=path.parent,
        kind='codex',
        consent_key='imported:codex',
        files=(path,),
    )
    sibling = SimpleNamespace(
        path=tmp_path / 'native-sibling',
        kind='codex',
        consent_key='imported:codex',
        files=(),
    )
    enqueued = []

    class _QueueStub:
        def enqueue(self, key, *, scope, payload):
            enqueued.append((key, scope, payload))
            return True

    monkeypatch.setattr(watcher, '_get_config', lambda: SimpleNamespace())
    monkeypatch.setattr(
        watcher,
        '_matching_native_memory_source',
        lambda _config, _path: route,
    )
    monkeypatch.setattr(
        watcher,
        '_consented_native_memory_routes',
        lambda _config: pytest.fail(
            'one file notification must not scan sibling roots',
        ),
    )
    monkeypatch.setattr(
        native_import,
        'refresh_native_memory_source',
        lambda source: refreshed if source is route else pytest.fail('wrong route'),
    )
    monkeypatch.setattr(watcher, '_native_change_queue', lambda _config: _QueueStub())
    monkeypatch.setattr(
        watcher,
        '_corpus_change_queue',
        lambda _config: pytest.fail('native event must not enter corpus routing'),
    )

    watcher._enqueue_event(str(path))

    assert enqueued == [(str(path), str(path.parent), (refreshed,))]
    assert sibling.path != route.path


def test_startup_change_sweep_covers_every_watched_workspace(
    tmp_path, monkeypatch,
):
    """The boot-race replay must span the same configs as the watcher."""
    import daecore.server.watcher as watcher
    from daecore.retrieval import indexer

    shared = tmp_path / "shared.md"
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    cfg_a = SimpleNamespace(repo_root=tmp_path / "a", workspace_id="ws-a")
    cfg_b = SimpleNamespace(repo_root=tmp_path / "b", workspace_id="ws-b")
    daemon_cfg = SimpleNamespace(repo_root=tmp_path / "daemon", workspace_id=None)
    seen = []

    monkeypatch.setattr(
        watcher,
        "_workspace_config_map",
        lambda: {"ws-a": cfg_a, "ws-b": cfg_b},
    )

    def _modified(config):
        seen.append(config)
        if config is cfg_a:
            return indexer.SweepReport(
                paths=(first, shared), enumerated=3,
                substages={"enumeration_ms": 1.0, "stat_ms": 0.5, "compare_ms": 0.25},
            )
        if config is cfg_b:
            return indexer.SweepReport(
                paths=(second, shared), enumerated=2,
                substages={"enumeration_ms": 2.0, "stat_ms": 0.5, "compare_ms": 0.25},
            )
        raise AssertionError("the daemon config is not a workspace source config")

    monkeypatch.setattr(indexer, "files_changed_since_indexed", _modified)

    sweep = watcher._startup_changed_paths(daemon_cfg)

    assert sweep.paths == (first.resolve(), second.resolve(), shared.resolve())
    assert sweep.workspace_count == 2
    assert sweep.skipped == 0 and sweep.degraded == 0
    assert sweep.enumerated == 5
    # Substages sum across workspaces so the sweep event reports one boot's cost.
    assert sweep.substages == {"enumeration_ms": 3.0, "stat_ms": 1.0, "compare_ms": 0.5}
    # Every replayed path carries the scope it is routed under; a path two
    # workspaces both report keeps the first workspace's scope.
    assert sweep.claims == {
        os.path.normcase(str(first.resolve())): "ws-a",
        os.path.normcase(str(shared.resolve())): "ws-a",
        os.path.normcase(str(second.resolve())): "ws-b",
    }
    assert seen == [cfg_a, cfg_b]


def test_corrupt_sync_policy_latches_a_visible_pause_before_dropping_event(
    tmp_path, monkeypatch,
):
    import daecore.server.watcher as watcher
    from daecore.daemon.sync_policy import sync_policy_path
    from daecore.server.watcher_state import read_corpus_pause

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    sync_policy_path().write_text('{broken', encoding='utf-8')
    monkeypatch.setattr(watcher, '_get_config', lambda: SimpleNamespace())
    monkeypatch.setattr(
        watcher,
        '_matching_native_memory_source',
        lambda *_args: pytest.fail('a corrupt policy must stop before routing'),
    )

    watcher._enqueue_event(str(tmp_path / 'docs' / 'guide.md'))

    pause = read_corpus_pause(scope='*')
    assert pause is not None
    assert pause.reason == 'sync_policy_unreadable'


def test_operator_off_policy_drops_event_before_any_route(tmp_path, monkeypatch):
    import daecore.server.watcher as watcher
    from daecore.daemon.sync_policy import replace_sync_policy

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    replace_sync_policy(automatic=False)
    monkeypatch.setattr(watcher, '_get_config', lambda: SimpleNamespace())
    monkeypatch.setattr(
        watcher,
        '_matching_native_memory_source',
        lambda *_args: pytest.fail('an off policy must stop before routing'),
    )

    watcher._enqueue_event(str(tmp_path / 'docs' / 'guide.md'))


def test_watcher_health_distinguishes_corrupt_policy_from_operator_off(
    tmp_path, monkeypatch,
):
    import daecore.server.watcher as watcher
    from daecore.daemon.sync_policy import sync_policy_path

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    sync_policy_path().write_text('{broken', encoding='utf-8')
    monkeypatch.setattr(watcher, '_get_config', lambda: SimpleNamespace())

    snapshot = watcher.watcher_health_snapshot()

    assert snapshot['corpus']['enabled'] is None
    assert snapshot['corpus']['state'] == 'policy_error'
    assert 'unreadable' in snapshot['corpus']['policy_error']


def test_daemon_startup_scans_only_already_consented_native_roots(monkeypatch):
    import daecore.memory.native_import as native_import
    import daecore.server.watcher as watcher

    config = SimpleNamespace()
    consented = [SimpleNamespace(consent_key='imported:codex')]
    observed = []
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        lambda *_args, **_kwargs: nullcontext(True),
    )
    monkeypatch.setattr(
        native_import,
        'refresh_consented_native_memory_sources',
        lambda: consented,
    )
    monkeypatch.setattr(
        native_import,
        'discover_native_memory_sources',
        lambda **_kwargs: pytest.fail('startup must not run full provider discovery'),
    )
    monkeypatch.setattr(
        watcher,
        '_sync_native_memory_owned',
        lambda cfg, sources, *, startup: (
            observed.append((cfg, sources, startup)) or True
        ),
    )

    watcher._sync_native_memory_on_startup(config)

    assert observed == [(config, consented, True)]


def test_daily_native_sync_runs_the_full_provider_catalog_discovery(monkeypatch):
    import daecore.memory.native_import as native_import
    import daecore.server.watcher as watcher
    import daecore.sync.discovery as discovery

    config = SimpleNamespace()
    detected = [SimpleNamespace(consent_key='imported:codex')]
    consented = [SimpleNamespace(consent_key='imported:codex')]
    persisted = []
    observed = []
    assert discovery.FULL_DISCOVERY_INTERVAL_SECONDS == 24 * 60 * 60
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        lambda *_args, **_kwargs: nullcontext(True),
    )
    monkeypatch.setattr(
        native_import,
        'discover_native_memory_sources',
        lambda **kwargs: detected if kwargs == {'include_empty': True} else [],
    )
    monkeypatch.setattr(
        native_import,
        'select_consented_native_memory_sources',
        lambda *_args, **_kwargs: consented,
    )
    monkeypatch.setattr(native_import, 'consent_state', lambda: {})
    monkeypatch.setattr(
        discovery,
        'persist_native_discovery',
        lambda sources, **kwargs: persisted.append((sources, kwargs)),
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=()),
    )
    monkeypatch.setattr(
        watcher,
        '_sync_native_memory_owned',
        lambda cfg, sources, *, startup: (
            observed.append((cfg, sources, startup)) or True
        ),
    )

    watcher._sync_native_memory_on_startup(config, startup=False)

    assert persisted == [(
        detected,
        {
            'complete_scan': True,
            'workspace_display': {},
            'existing_consent': {},
        },
    )]
    assert observed == [(config, consented, False)]


def test_failed_daily_sync_retries_before_rechecking_the_daily_watermark(
    monkeypatch,
):
    import daecore.server.watcher as watcher

    schedule_calls = 0
    sync_results = iter((False, True))
    sleeps = []

    def schedule():
        nonlocal schedule_calls
        schedule_calls += 1
        if schedule_calls > 1:
            raise SystemExit
        return 0.0

    monkeypatch.setattr(
        'daecore.sync.discovery.seconds_until_native_discovery', schedule,
    )
    monkeypatch.setattr(
        watcher,
        '_sync_native_memory_on_startup',
        lambda *_args, **_kwargs: next(sync_results),
    )
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(watcher.time, 'sleep', sleeps.append)

    with pytest.raises(SystemExit):
        watcher._run_periodic_native_memory_sync(SimpleNamespace())

    assert schedule_calls == 2
    assert sleeps == [watcher.NATIVE_DISCOVERY_RETRY_SECONDS]


def test_periodic_native_discovery_exits_when_automatic_sync_is_off(
    monkeypatch,
):
    import daecore.server.watcher as watcher

    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: False)
    monkeypatch.setattr(
        'daecore.sync.discovery.seconds_until_native_discovery',
        lambda: pytest.fail('an off policy must not poll the discovery watermark'),
    )
    monkeypatch.setattr(
        watcher,
        '_sync_native_memory_on_startup',
        lambda *_args, **_kwargs: pytest.fail('an off policy must not synchronize'),
    )

    watcher._run_periodic_native_memory_sync(SimpleNamespace())


def test_daily_discovery_defers_its_sidecar_write_during_maintenance(monkeypatch):
    import daecore.memory.native_import as native_import
    import daecore.server.watcher as watcher

    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(
        native_import,
        'discover_native_memory_sources',
        lambda **_kwargs: [],
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry',
        lambda: SimpleNamespace(workspaces=()),
    )
    monkeypatch.setattr(
        'daecore.daemon.maintenance.quiescence.background_mutation_unit',
        lambda *_args, **_kwargs: nullcontext(False),
    )
    monkeypatch.setattr(
        'daecore.sync.discovery.persist_native_discovery',
        lambda *_args, **_kwargs: pytest.fail('fenced discovery mutated state'),
    )
    monkeypatch.setattr(
        watcher,
        '_sync_native_memory_owned',
        lambda *_args, **_kwargs: pytest.fail('fenced discovery imported state'),
    )

    assert watcher._sync_native_memory_on_startup(
        SimpleNamespace(), startup=False,
    ) is False
