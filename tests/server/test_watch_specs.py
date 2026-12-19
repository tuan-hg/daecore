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


def _src(path):
    return SimpleNamespace(path=path)


def _cfg(repo_root, sources):
    return SimpleNamespace(repo_root=Path(repo_root), sources=tuple(sources), discovery=SimpleNamespace(enabled=False))


def test_derive_file_source_watches_parent_non_recursive(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "x.md").write_text("x", encoding="utf-8")
    cfg = _cfg(tmp_path, [_src("docs/x.md")])
    assert derive_watch_specs([cfg]) == [
        (tmp_path.resolve(), False),
        (docs.resolve(), False),
    ]


def test_derive_folder_source_watches_recursively_once(tmp_path):
    # `files` lines can take a file at any depth, if only through a folder
    # they match, so a folder source is watched recursively, and only once.
    docs = tmp_path / "docs"
    docs.mkdir()
    cfg = _cfg(tmp_path, [_src("docs"), _src("docs")])
    assert derive_watch_specs([cfg]) == [
        (tmp_path.resolve(), False),
        (docs.resolve(), True),
    ]


def test_derive_drops_targets_inside_a_recursive_watch(tmp_path):
    (tmp_path / "docs" / "notes").mkdir(parents=True)
    (tmp_path / "docs" / "guide.md").write_text("x", encoding="utf-8")
    cfg = _cfg(tmp_path, [_src("docs/notes"), _src("docs"), _src("docs/guide.md")])
    assert derive_watch_specs([cfg]) == [
        (tmp_path.resolve(), False),
        ((tmp_path / "docs").resolve(), True),
    ]


def test_derive_spans_every_config_repo_root(tmp_path):
    (tmp_path / "a" / "docs").mkdir(parents=True)
    (tmp_path / "b" / "docs").mkdir(parents=True)
    cfg_a = _cfg(tmp_path / "a", [_src("docs")])
    cfg_b = _cfg(tmp_path / "b", [_src("docs")])
    specs = derive_watch_specs([cfg_a, cfg_b])
    assert sorted(specs) == sorted(
        [
            ((tmp_path / "a").resolve(), False),
            ((tmp_path / "a" / "docs").resolve(), True),
            ((tmp_path / "b").resolve(), False),
            ((tmp_path / "b" / "docs").resolve(), True),
        ]
    )


def test_derive_skips_an_absent_source_path(tmp_path):
    # Only an existing path is a file or a folder to watch.
    cfg = _cfg(tmp_path, [_src("ghost")])
    assert derive_watch_specs([cfg]) == [(tmp_path.resolve(), False)]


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

    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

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
    from tests._helpers.watching import register_watch_root

    register_watch_root(tmp_path, declarations=source_count)
    config = config_for_index(tmp_path / 'index.db')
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


@pytest.mark.parametrize('nested', [False, True], ids=['separate-root', 'nested-root'])
@pytest.mark.parametrize('fail_first', [False, True])
def test_new_watch_coverage_settles_files_already_present_and_retries_an_incomplete_look(
    watched_corpus, monkeypatch, nested, fail_first,
):
    from contextlib import closing
    from hashlib import sha256

    from daecore.retrieval.file_turns import FileTurnDispatcher
    from daecore.storage.index import connections, file_ledger
    from daecore.workspace.registry import WorkspaceEntry
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
    from tests._helpers.watching import wait_for
    from tests._helpers.workspace_registry import register_workspace

    harness = watched_corpus
    root = harness.root / 'docs' / 'nested' if nested else harness.root.with_name('another')
    folder = root / 'docs'
    folder.mkdir(parents=True)
    path = folder / 'offline.md'
    path.write_bytes(b'# Offline\n\nPresent before the watcher acquired this root.')
    register_workspace(WorkspaceEntry('ws-added', 'added', str(root)))
    sync_authority_with_registry({ws: docs_source_stanza(ws) for ws in ('ws-added', 'ws-test')})
    check = FileTurnDispatcher.check_workspace
    attempts = []
    def check_workspace(dispatcher, config, **options):
        if config.workspace_id == 'ws-added':
            attempts.append(config.workspace_id)
            if fail_first and len(attempts) == 1:
                raise OSError('index briefly unreadable')
        return check(dispatcher, config, **options)
    monkeypatch.setattr(FileTurnDispatcher, 'check_workspace', check_workspace)

    def settled():
        harness.serving.watchers.reconcile_corpus()
        with closing(connections.open_db_readonly(harness.serving.config().index_path, allow_wal=True)) as conn:
            row = file_ledger.read_file(conn, 'ws-added', 'docs/offline.md')
            return row and row.stored_fingerprint == sha256(path.read_bytes()).hexdigest()

    wait_for(settled)
    assert len(attempts) >= 1 + int(fail_first)
    assert harness.serving.watchers.snapshot()['corpus']['watch_count'] == 2


def test_workspace_root_return_is_detected_without_an_existing_observer(watched_corpus, monkeypatch):
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.workspace.filesystem import RootObservation, inspect_root
    from daecore.workspace.probes import RootProbePool
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    close_serving()
    def probe(_pool, entries, **kwargs):
        # A disconnected volume cannot be followed to a drive-local rename.
        return [(entry, inspect_root(entry.root_path, entry.root_identity) if harness.root.exists()
                 else RootObservation('missing', entry.root_path)) for entry in entries]

    monkeypatch.setattr(RootProbePool, 'poll', probe)
    offline = harness.root.with_name('offline-workspace')
    harness.root.rename(offline)
    try:
        harness.serving = get_context()
        harness.serving.watchers.start_corpus()
        def unavailable():
            harness.serving.watchers.reconcile_corpus()
            return load_registry().get('ws-test').availability == 'missing'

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

    corpus = watched_corpus.serving.watchers._corpus
    observer = watched_corpus.observers[-1]
    original = observer.unschedule
    owned = dict(corpus.lifetime.watch_snapshot())
    assert owned
    set_workspace_disabled('ws-test', True)
    corpus._workspaces.invalidate()

    def fail(_watch):
        raise OSError('emitter temporarily busy')

    monkeypatch.setattr(observer, 'unschedule', fail)
    assert corpus.ensure_coverage() is False
    assert corpus.lifetime.watch_snapshot() == owned
    monkeypatch.setattr(observer, 'unschedule', original)
    assert corpus.ensure_coverage() is True
    assert not corpus.lifetime.watch_snapshot() and not observer.emitters


def test_empty_routing_view_keeps_existing_healthy_watches(watched_corpus, monkeypatch):
    from daecore.server.watch.workspaces import WatchedWorkspaces

    corpus = watched_corpus.serving.watchers._corpus
    owned = dict(corpus.lifetime.watch_snapshot())
    assert owned
    monkeypatch.setattr(WatchedWorkspaces, 'watch_specs', lambda _self, _config: [])
    assert corpus.ensure_coverage() is False
    assert corpus.lifetime.watch_snapshot() == owned
