from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval import delta as delta_module
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.watch_specs import derive_watch_specs
from daecore.server import watch_routing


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
        "daecore.retrieval.delta.matching_source",
        lambda _config, _path: None,
    )

    assert watch_routing.corpus_event_route(config, document) == "discovered"


def test_a_gitignore_edit_routes_new_events_once_the_watcher_rereads_the_rules(
    tmp_path, monkeypatch,
):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    gitignore = tmp_path / ".gitignore"
    gitignore.write_text("drafts/\n", encoding="utf-8")
    document = tmp_path / "drafts" / "idea.md"
    document.parent.mkdir()
    document.write_text("# Idea\n\nA draft worth keeping.\n", encoding="utf-8")
    config = SimpleNamespace(
        repo_root=tmp_path, sources=(), admission_report=_report(), ignore_patterns=(),
    )
    monkeypatch.setattr(
        "daecore.retrieval.delta.matching_source",
        lambda _config, _path: None,
    )
    assert watch_routing.corpus_event_route(config, document) is None

    gitignore.write_text("", encoding="utf-8")
    assert watch_routing.is_ignore_file_event(gitignore)
    assert watch_routing.is_ignore_file_event(tmp_path / ".git" / "info" / "exclude")
    assert not watch_routing.is_ignore_file_event(document)
    watch_routing.forget_ignore_rules(tmp_path)

    assert watch_routing.corpus_event_route(config, document) == "discovered"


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
        "daecore.retrieval.delta.matching_source",
        lambda _config, _path: (SimpleNamespace(origin="declared"), "docs/private.md"),
    )

    assert watch_routing.corpus_event_route(config, document) == "declared"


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
        "daecore.retrieval.delta.matching_source",
        lambda _config, _path: None,
    )

    assert watch_routing.corpus_event_route(config, document) is None


def test_repo_ignore_file_edit_is_inert(tmp_path, monkeypatch):
    # A repository `.daecoreignore` edit is an ordinary (non-corpus) event:
    # policy reactivity belongs to the configuration authority observer.
    policy = tmp_path / ".daecoreignore"
    policy.write_text("docs/**\n", encoding="utf-8")
    config = SimpleNamespace(repo_root=tmp_path, sources=(), admission_report=None)
    monkeypatch.setattr(
        "daecore.retrieval.delta.matching_source",
        lambda _config, _path: None,
    )

    assert watch_routing.corpus_event_route(config, policy) is None


def test_routing_never_reads_repository_ignore_files(tmp_path, monkeypatch):
    # The route consults only the carried config policy: even a repository
    # ignore file that would fail to read cannot influence (or abort) event
    # routing. (Invalid AUTHORITY handling is the config observer's durable
    # pause, covered with the observer's own tests.)
    document = tmp_path / "docs" / "guide.md"
    document.parent.mkdir()
    document.write_text("# Guide", encoding="utf-8")
    config = SimpleNamespace(repo_root=tmp_path, sources=(), admission_report=None)
    monkeypatch.setattr(
        "daecore.retrieval.delta.matching_source",
        lambda _config, _path: None,
    )

    real_read_bytes = Path.read_bytes

    def _read_bytes(path, *args, **kwargs):
        if path.name == '.daecoreignore':
            raise AssertionError('repository ignore file was read')
        return real_read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_bytes', _read_bytes)

    assert watch_routing.corpus_event_route(config, document) is None


def test_deleted_declared_non_admission_format_uses_sealed_report_route(
    tmp_path, monkeypatch,
):
    config = SimpleNamespace(repo_root=tmp_path, sources=(), admission_report=None)
    from daecore.storage.index import connections, ingestion_reports
    from tests._helpers.serving_index import create_index

    config.index_path = tmp_path / 'index.db'
    config.workspace_id = 'route-test'
    create_index(config.index_path)
    conn = connections.open_db(config.index_path)
    try:
        ingestion_reports.begin_ingestion_report(
            conn, workspace_id=config.workspace_id, admission_snapshot_sha256=None,
            ignore_sha256=None, source_manifest_sha256='a' * 64,
            enumeration_complete=True, enumeration_error=None, directories_seen=1,
            files_seen=1, prototype_fingerprint=None, embedder_fingerprint=None,
        )
        ingestion_reports.upsert_ingestion_entries(conn, [
            ingestion_reports.IngestionReportEntry(
                workspace_id=config.workspace_id, entry_kind='admission', source_name='data',
                source_path='data.csv', reason='declared source', origin='declared',
                verdict='admit', stage='declared',
            ),
            ingestion_reports.IngestionReportEntry(
                workspace_id=config.workspace_id, entry_kind='parser', source_name='data',
                source_path='data.csv', reason='empty file', origin='declared',
                parser_disposition='empty', chunk_count=0,
            ),
        ])
        ingestion_reports.finalize_ingestion_report(conn, config.workspace_id)
        conn.commit()
    finally:
        conn.close()

    assert watch_routing.corpus_event_route(config, tmp_path / "data.csv") == "declared"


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

    assert watch_routing.corpus_event_route(
        config, tmp_path / "docs" / "guide.md"
    ) is None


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
        build_ingest,
        "reconcile_discovered_admission",
        lambda candidate, *_args, **_kwargs: candidate,
    )
    monkeypatch.setattr(
        workspace_resolution,
        "sources_from_admission_report",
        lambda *_args, **_kwargs: (new_discovered,),
    )

    def _delta(updated, _path, **_kwargs):
        seen["sources"] = updated.sources
        return {"action": "created"}

    monkeypatch.setattr(delta_module, "delta_update_for_file", _delta)

    result, updated = delta_module.delta_update_discovered_file(config, document)

    assert result == {"action": "created"}
    assert updated.sources == (declared, new_discovered)
    assert seen["sources"] == updated.sources


@pytest.mark.parametrize("name", ["data.csv", "records.ndjson", "records.jsonl", "records.JSONL"])
def test_watcher_keeps_supported_events(name):
    assert watch_routing.is_corpus_event_candidate(Path(name)) is True


def test_repo_policy_file_is_not_a_corpus_event_candidate():
    # Repository `.daecoreignore` files are inert: the daemon's config
    # observer watches the configuration authority instead.
    assert watch_routing.is_corpus_event_candidate(Path(".daecoreignore")) is False


@pytest.mark.parametrize('operation', ['workspace', 'all'])
@pytest.mark.parametrize('outcome', ['scoped', 'global', 'withheld', 'preempted', 'failed'])
def test_policy_rebuild_reports_the_actual_publication_outcome(watched_corpus, monkeypatch, operation, outcome):
    from daecore.corpus_pause import latch_corpus_pause, read_corpus_pause
    from daecore.retrieval import rebuild
    from daecore.retrieval.build.vectors import BuildCancelled

    harness = watched_corpus
    latch_corpus_pause(scope='ws-test', reason='global_config_invalid', detail='policy pending', required_action='repair policy')
    builds = []

    def build(config, registry, *args, **kwargs):
        builds.append((config, registry, args, kwargs))
        # The real builder owns its frozen input and releases it on every
        # return, including cancellation; this cost substitute does the same.
        override = kwargs.get('workspace_config_overrides', {}).get('ws-test')
        if override is not None and override.discovery_content_snapshot_store is not None:
            override.discovery_content_snapshot_store.close()
        if outcome == 'preempted':
            raise BuildCancelled('manual refresh has priority')
        if outcome == 'failed':
            raise OSError('index publication failed')
        if outcome == 'withheld':
            return {'chunk_count': 7, 'publication_incomplete': 'sources changed before publication'}
        return {'chunk_count': 7, 'scoped': outcome == 'scoped'}

    monkeypatch.setattr(rebuild, 'rebuild_index', build)
    successful = outcome in {'scoped', 'global'}
    # A manual refresh's priority is an expected fence, never a failed attempt.
    expected = None if outcome == 'preempted' else successful
    if operation == 'workspace':
        assert harness.serving.watchers.rebuild_workspace('ws-test') is expected
    else:
        assert harness.serving.watchers.rebuild_all() is expected
    assert len(builds) == 1
    config, registry, args, kwargs = builds[0]
    assert config.index_path == harness.serving.config().index_path
    assert kwargs['yield_to_manual_priority'] is True
    if operation == 'workspace':
        assert not args and kwargs['workspace_id'] == 'ws-test'
        # The build core owns source resolution after its bounded root probe.
        # The watcher must not pre-walk a possibly offline filesystem.
        assert 'workspace_config_overrides' not in kwargs
    kind = {'withheld': 'watcher_rebuild_withheld', 'preempted': 'watcher_rebuild_preempted',
            'failed': 'watcher_policy_rebuild_failed'}.get(outcome, 'watcher_recovered')
    rows = harness.receipts(kind)
    assert len(rows) == 1 and rows[0]['scope'] == ('*' if operation == 'all' else 'ws-test')
    if successful:
        expected = 'workspace-policy-rebuild' if operation == 'workspace' and outcome == 'scoped' else 'global-policy-rebuild'
        assert rows[0]['recovery'] == expected and rows[0]['path_count'] == 7
    else:
        assert not harness.receipts('watcher_recovered')
        assert read_corpus_pause(scope='ws-test') is not None


@pytest.mark.parametrize('operation', ['workspace', 'all'])
def test_a_policy_rebuild_leaves_an_unusable_index_to_the_operator(watched_corpus, monkeypatch, operation):
    """A rebuild that could widen into a full one never repairs an index fault unannounced."""
    from daecore.retrieval import rebuild
    from daecore.storage.index.generations import generation_token

    harness = watched_corpus
    monkeypatch.setattr(rebuild, 'rebuild_index', lambda *_a, **_kw: pytest.fail('a background rebuild ran'))
    harness.serving.readiness.record_index_fault(
        generation_token(harness.serving.config().index_path), 'Index vectors were embedded under another release.')
    if operation == 'workspace':
        assert harness.serving.watchers.rebuild_workspace('ws-test') is True
    else:
        assert harness.serving.watchers.rebuild_all() is True
    rows = harness.receipts('watcher_rebuild_skipped')
    assert [(row['scope'], row['reason']) for row in rows] == [('ws-test' if operation == 'workspace' else '*', 'index-fault')]


def test_deleted_non_admission_format_uses_a_read_only_report_lookup(watched_corpus, monkeypatch):
    from watchdog.events import FileDeletedEvent

    from daecore.storage.index import connections, ingestion_reports
    from tests._helpers.watching import wait_for

    harness = watched_corpus
    path = harness.root / 'docs' / 'data.csv'
    reads, writes = [], []

    def forbidden(*_args, **_kwargs):
        raise AssertionError('watch routing opened an index writer')

    def entries(conn, **kwargs):
        assert conn.execute('PRAGMA query_only').fetchone()[0] == 1
        reads.append(kwargs)
        return [SimpleNamespace(origin='declared')]

    def delta(config, changed, **_kwargs):
        writes.append((config.workspace_id, changed))
        return {'action': 'deleted', 'source_path': 'docs/data.csv', 'inserted': 0,
                'deleted': 1, 'unchanged': 0, 'chunk_count': 0}

    monkeypatch.setattr(connections, 'open_db', forbidden)
    monkeypatch.setattr(ingestion_reports, 'read_ingestion_report_entries', entries)
    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    harness.emit(FileDeletedEvent(str(path)))
    wait_for(lambda: harness.receipts('deleted'))
    assert writes == [('ws-test', path)]
    assert reads and all(item['source_path'] == 'docs/data.csv' for item in reads)
    assert all(item['workspace_id'] == 'ws-test' for item in reads)


def test_a_pending_refresh_or_restart_is_recorded_once_while_coverage_retries(monkeypatch):
    from daecore.server import watch_events

    events, pending = [], {'hard': True}
    monkeypatch.setattr(watch_events, 'append_reindex_event', events.append)
    monkeypatch.setattr('daecore.config.load_authority_document', lambda: object())
    monkeypatch.setattr('daecore.config.validate_authority_document', lambda doc, registry: None)
    monkeypatch.setattr('daecore.config.config_from_authority',
                        lambda doc, registry=None: SimpleNamespace(authority_geometry_hash='served'))
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda config: pending['hard'])
    monkeypatch.setattr('daecore.config.project_corpus_plane', lambda config, requested: config)
    monkeypatch.setattr(watch_routing, '_STAGED_ACTION', None)
    served = SimpleNamespace(authority_geometry_hash='served')

    for _ in range(3):
        assert watch_routing.automatic_corpus_config(served, None) is None
    assert [event['required_action'] for event in events] == ['daecore refresh']
    pending['hard'] = False
    assert watch_routing.automatic_corpus_config(served, None) is served
    # A refresh that becomes due again later is a new pending state.
    pending['hard'] = True
    assert watch_routing.automatic_corpus_config(served, None) is None
    assert [event['required_action'] for event in events] == ['daecore refresh', 'daecore refresh']
