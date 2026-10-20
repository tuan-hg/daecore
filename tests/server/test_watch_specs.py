"""Build-capture derivation and daemon watcher resource contracts.

``derive_watch_specs`` owns the build's precise source and policy capture
targets. The daemon uses one recursive workspace root instead, then applies
the same admission policy at the event boundary; this keeps watchdog resource
use proportional to workspaces rather than sources.
"""
from __future__ import annotations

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


def _publish_config(config):
    from contextlib import closing

    from daecore.storage.index import connections, metadata
    from daecore.storage.index import generations as gens
    from tests._helpers.serving_index import create_index

    staged = gens.begin_generation(config.index_path)
    create_index(staged)
    with closing(connections.open_db(staged)) as conn:
        metadata.set_meta(conn, 'config_hash', config.registry_signature)
        metadata.set_meta(conn, 'authority_geometry_hash', config.authority_geometry_hash)
        conn.commit()
    gens.commit_generation(config.index_path, staged)


@pytest.mark.parametrize('source_count', [1, 512])
def test_corpus_watch_count_depends_on_workspace_roots_not_source_count(tmp_path, monkeypatch, source_count):
    from dataclasses import replace

    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import SourceConfig
    from daecore.daemon import sync_policy
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.serving_index import config_for_index

    observers = []
    def observer():
        item = PollingObserver(timeout=60)
        observers.append(item)
        return item

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    config = replace(config_for_index(tmp_path / 'index.db'), sources=tuple(
        SourceConfig(name=f'docs-{i}', path=f'docs/{i}', recursive=bool(i % 2))
        for i in range(source_count)
    ))
    with ServingContext(config) as serving:
        serving.watchers.start_corpus()
        assert len(observers) == 1
        assert {(emitter.watch.path, emitter.watch.is_recursive) for emitter in observers[0].emitters} == {(str(tmp_path), True)}
        assert serving.watchers.snapshot()['corpus']['watch_count'] == 1
    assert not observers[0].emitters and not observers[0].is_alive()


@pytest.mark.parametrize('global_mode', [True, False])
def test_missing_workspace_or_empty_global_registry_never_watches_the_installation_home(tmp_path, monkeypatch, global_mode):
    from dataclasses import replace

    import watchdog.observers

    from daecore.daemon import sync_policy
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.serving_index import config_for_index

    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    def forbidden():
        raise AssertionError('an unroutable workspace started an observer')
    monkeypatch.setattr(watchdog.observers, 'Observer', forbidden)
    root = tmp_path if global_mode else tmp_path / 'missing'
    with ServingContext(replace(config_for_index(root / 'index.db'), is_global=global_mode)) as serving:
        serving.watchers.start_corpus()
        snapshot = serving.watchers.snapshot()['corpus']
        assert snapshot['state'] == 'not_running'
        assert snapshot['watch_count'] == snapshot['requested_watch_count'] == 0


@pytest.mark.usefixtures('generation_publication_authority')
def test_pending_corpus_revision_stays_unwatched_until_publication_on_a_later_tick(watched_corpus):
    from daecore.config import authority_config_path, pin_daemon_config
    from daecore.server.lifecycle import close_serving, get_context

    harness = watched_corpus
    close_serving()
    path = authority_config_path()
    value = path.read_text(encoding='utf-8').replace('docs/drafts/*', 'docs/private/*')
    path.write_text(value, encoding='utf-8')
    # A restarted daemon resolves the edited authority afresh.
    pin_daemon_config(None)
    harness.serving = get_context()
    harness.serving.watchers.start_corpus()
    harness.serving.watchers.reconcile_corpus()
    assert len(harness.observers) == 1 and not harness.observers[0].is_alive()
    assert harness.serving.watchers.snapshot()['corpus']['watch_count'] == 0
    _publish_config(harness.serving.config())
    from tests._helpers.watching import wait_for

    def started():
        harness.serving.watchers.reconcile_corpus()
        return len(harness.observers) == 2 and harness.observers[-1].is_alive()

    wait_for(started, timeout=8)
    assert len(harness.observers) == 2 and harness.observers[-1].is_alive()
    assert harness.serving.watchers.snapshot()['corpus']['watch_count'] == 1


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('unreadable_sweep', [True, False])
def test_published_nested_workspace_extends_coverage_and_keeps_scope_and_replay_separate(watched_corpus, monkeypatch, unreadable_sweep):
    from watchdog.events import FileModifiedEvent

    from daecore.config import authority_config_path
    from daecore.retrieval import delta as delta_module
    from daecore.retrieval import freshness, rebuild
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    nested = harness.root / 'docs' / 'nested'
    (nested / 'docs').mkdir(parents=True)
    register_workspace(WorkspaceEntry(workspace_id='ws-nested', display_name='nested', root_path=str(nested)))
    authority = authority_config_path()
    with authority.open('a', encoding='utf-8') as handle:
        handle.write('\n[[workspace."ws-nested".sources]]\nname = "docs"\npath = "docs"\nrecursive = true\n[workspace."ws-nested".discovery]\ncascade = false\n')
    def build(config, _registry, **_kwargs):
        _publish_config(config)
        return {'chunk_count': 0}
    monkeypatch.setattr(rebuild, 'rebuild_index', build)
    assert harness.serving.watchers.rebuild_all()
    assert len(harness.observers) == 1
    assert {emitter.watch.path for emitter in harness.observers[0].emitters} == {str(harness.root), str(nested)}
    calls = []
    def delta(config, path, **_kwargs):
        calls.append((config.workspace_id, path))
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}
    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    outer_file = harness.root / 'docs' / 'outer.md'
    nested_file = nested / 'docs' / 'inner.md'
    for path in (outer_file, nested_file):
        path.write_text('# Guide\n', encoding='utf-8')
    harness.emit(FileModifiedEvent(str(outer_file)), FileModifiedEvent(str(nested_file)))
    wait_for(lambda: len(harness.receipts('modified')) == 2)
    assert calls == [('ws-test', outer_file), ('ws-nested', nested_file)]
    calls.clear()
    if unreadable_sweep:
        original_sweep = freshness.files_changed_since_indexed
        def partial(config):
            if config.workspace_id == 'ws-nested':
                raise OSError('nested workspace inventory unreadable')
            return original_sweep(config)
        monkeypatch.setattr(freshness, 'files_changed_since_indexed', partial)
    harness.restart()
    wait_for(lambda: len(calls) == 2)
    sweep = harness.receipts('watcher_sweep')[-1]
    assert sweep['workspace_count'] == 2
    assert sweep['skipped'] == int(unreadable_sweep)
    # The outer declared tree includes the nested file in its sweep, but live
    # routing still sends it to its longest matching workspace exactly once.
    assert {scope for scope, _path in calls} == ({'ws-test', 'ws-nested'})
    assert len(calls) == 2
    assert all(row.get('replay') is True for row in harness.receipts('modified')[2:])


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_newly_watched_workspace_replays_edits_made_before_its_watch(watched_corpus, monkeypatch):
    """An edit made while a workspace was being added, before its watch existed, syncs without a restart."""
    from daecore.config import authority_config_path
    from daecore.retrieval import delta as delta_module
    from daecore.retrieval import rebuild
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    added = harness.root.with_name('added-workspace')
    (added / 'docs').mkdir(parents=True)
    register_workspace(WorkspaceEntry(workspace_id='ws-added', display_name='added', root_path=str(added)))
    with authority_config_path().open('a', encoding='utf-8') as handle:
        handle.write('\n[[workspace."ws-added".sources]]\nname = "docs"\npath = "docs"\nrecursive = true\n'
                     '[workspace."ws-added".discovery]\ncascade = false\n')

    def build(config, _registry, **_kwargs):
        _publish_config(config)
        return {'chunk_count': 0}

    calls = []

    def delta(config, path, **_kwargs):
        calls.append((config.workspace_id, path))
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(rebuild, 'rebuild_index', build)
    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    edited = added / 'docs' / 'guide.md'
    edited.write_text('# Guide\n\nWritten after the snapshot.\n', encoding='utf-8')
    sweeps = len(harness.receipts('watcher_sweep'))
    assert harness.serving.watchers.rebuild_all()
    wait_for(lambda: calls)
    assert calls == [('ws-added', edited)]
    assert harness.receipts('modified')[-1].get('replay') is True
    assert [(row['workspace_count'], row['replay_count'])
            for row in harness.receipts('watcher_sweep')[sweeps:]] == [(1, 1)]


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_failed_sweep_of_a_newly_watched_workspace_is_retried(watched_corpus, monkeypatch):
    """A newly watched root whose catch-up sweep fails once is swept again without a restart."""
    from daecore.config import authority_config_path
    from daecore.retrieval import delta as delta_module
    from daecore.retrieval import freshness, rebuild
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    added = harness.root.with_name('added-workspace')
    (added / 'docs').mkdir(parents=True)
    register_workspace(WorkspaceEntry(workspace_id='ws-added', display_name='added', root_path=str(added)))
    with authority_config_path().open('a', encoding='utf-8') as handle:
        handle.write('\n[[workspace."ws-added".sources]]\nname = "docs"\npath = "docs"\nrecursive = true\n'
                     '[workspace."ws-added".discovery]\ncascade = false\n')

    def build(config, _registry, **_kwargs):
        _publish_config(config)
        return {'chunk_count': 0}

    calls = []

    def delta(config, path, **_kwargs):
        calls.append((config.workspace_id, path))
        return {'action': 'modified', 'source_path': path.relative_to(config.repo_root).as_posix(),
                'inserted': 1, 'deleted': 0, 'unchanged': 0, 'chunk_count': 1}

    failures = []
    original_sweep = freshness.files_changed_since_indexed

    def unreadable_once(config):
        if config.workspace_id == 'ws-added' and not failures:
            failures.append(config.workspace_id)
            raise OSError('index briefly unreadable')
        return original_sweep(config)

    monkeypatch.setattr(rebuild, 'rebuild_index', build)
    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    monkeypatch.setattr(freshness, 'files_changed_since_indexed', unreadable_once)
    edited = added / 'docs' / 'guide.md'
    edited.write_text('# Guide\n\nWritten after the snapshot.\n', encoding='utf-8')
    sweeps = len(harness.receipts('watcher_sweep'))
    assert harness.serving.watchers.rebuild_all()
    assert failures == ['ws-added'] and not calls

    def retried():
        harness.serving.watchers.reconcile_corpus()  # the maintenance tick that drives coverage
        return calls

    wait_for(retried, timeout=15)
    assert calls == [('ws-added', edited)]
    assert [(row['skipped'], row['replay_count'])
            for row in harness.receipts('watcher_sweep')[sweeps:]] == [(1, 0), (0, 1)]


def test_workspace_root_return_is_detected_without_an_existing_observer(watched_corpus):
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    close_serving()
    offline = harness.root.with_name('offline-workspace')
    harness.root.rename(offline)
    try:
        harness.serving = get_context()
        harness.serving.watchers.start_corpus()
        def unavailable():
            harness.serving.watchers.reconcile_corpus()
            return load_registry().get('ws-test').availability == 'inaccessible'

        wait_for(unavailable)
        assert not harness.observers[0].is_alive()
    finally:
        offline.rename(harness.root)
    assert harness.serving.watchers.reconcile_corpus(on_available=None) is None
    rebuilds = []
    def returned():
        harness.serving.watchers.reconcile_corpus(on_available=rebuilds.append)
        return bool(rebuilds)

    wait_for(returned, timeout=8)
    assert rebuilds == ['ws-test']


def test_failed_watch_removal_keeps_ownership_for_retry(watched_corpus, monkeypatch):
    from daecore.workspace.config_transaction import set_workspace_disabled

    service = watched_corpus.serving.watchers
    observer = watched_corpus.observers[-1]
    original = observer.unschedule
    owned = dict(service._watcher_watches)
    assert owned
    set_workspace_disabled('ws-test', True)
    service._invalidate_workspace_routing()

    def fail(_watch):
        raise OSError('emitter temporarily busy')

    monkeypatch.setattr(observer, 'unschedule', fail)
    assert service._ensure_corpus_watch_coverage() is False
    assert service._watcher_watches == owned
    monkeypatch.setattr(observer, 'unschedule', original)
    assert service._ensure_corpus_watch_coverage() is True
    assert not service._watcher_watches and not observer.emitters


def test_empty_routing_view_keeps_existing_healthy_watches(watched_corpus, monkeypatch):
    service = watched_corpus.serving.watchers
    owned = dict(service._watcher_watches)
    assert owned
    monkeypatch.setattr(service, '_resolve_watch_specs', lambda _config: [])
    assert service._ensure_corpus_watch_coverage() is False
    assert service._watcher_watches == owned
