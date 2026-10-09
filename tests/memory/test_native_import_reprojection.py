"""Pending source reconciliation restores projection without rewriting memory."""
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from daecore.memory import consent as memory_consent
from daecore.memory import native_import as ni
from daecore.memory.correction import annotate_record
from daecore.memory.index_projection import project_record, remove_record
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.store import MemoryStore
from daecore.retrieval.build.memory import project_memory_records
from daecore.storage.index import chunk_projection, connections
from daecore.sync import consent as sc
from daecore.sync.discovery import persist_native_discovery
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._helpers.native_import import _claude_project_dir_name, _config, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    fake = _wire_home(monkeypatch, tmp_path)
    workspace = tmp_path / 'workspace'
    (workspace / 'docs').mkdir(parents=True)
    register_workspace(WorkspaceEntry(workspace_id='ws-test', display_name='test', root_path=str(workspace)))
    for root, body in ((workspace, 'Back up before deployment.'),
                       (workspace / 'docs', 'Verify recovery before releasing.')):
        native = fake / '.claude' / 'projects' / _claude_project_dir_name(root) / 'memory'
        native.mkdir(parents=True)
        (native / 'feedback_rules.md').write_text(body, encoding='utf-8')
    sources = ni.discover_native_memory_sources(fake)
    assert len(sources) == 2 and len({source.consent_key for source in sources}) == 1
    sc.grant_install_sources(sources)
    persist_native_discovery(sources, complete_scan=True)
    cfg = _config(tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda: cfg)
    # Bound now: tests replace the owner's importer under connect, not this mirror's sync.
    importer = ni.import_native_memory_sources
    entry = next(iter(memory_consent.consent_state().values()))
    with closing(MemoryStore(cfg)) as store, closing(connections.open_db(tmp_path / 'index.db')) as index:
        chunk_projection.init_schema(index, embed_dim=8)

        def project(record):
            project_record(index, record, [0.25] * 8)
            index.commit()

        def remove(record_id):
            remove_record(index, record_id)
            index.commit()

        def sync(selected=None, **kwargs):
            return importer(cfg, sources if selected is None else selected,
                                                   store=store, classifier=kwargs.pop('classifier', None), **kwargs)

        yield SimpleNamespace(store=store, index=index, sources=sources, sync=sync,
                              source_ref=entry['source_ref'], key=entry['consent_key'],
                              marker=fake / '.daecore' / 'external_imports.json',
                              drainer=OutboxDrainer(store.backend, project=project, remove=remove))


def _canonical(mirror):
    return ([record.to_dict() for record in mirror.store.list_records(include_inactive=True)],
            [event.to_dict() for event in mirror.store.list_events()])


def _seed_current(mirror):
    assert mirror.sync().records_imported == 2
    record = mirror.store.list_records(include_inactive=True)[0]
    annotate_record(mirror.store, record.id, content='Checked by the operator.')
    assert mirror.drainer.drain_once() == 2
    assert not mirror.store.backend.pending_projection()


def _disconnect_before_cleanup(mirror, monkeypatch):
    with monkeypatch.context() as failed:
        failed.setattr(ni, 'remove_native_mirror', Mock(side_effect=OSError('mirror cleanup interrupted')))
        result = sc.apply_disconnect(sc.plan_disconnect(mirror.source_ref))
    assert not result.reconciled and result.lifecycle == 'disconnecting'
    excluded = project_memory_records(
        mirror.index, serving=None, record_batches=mirror.store.iter_record_batches(include_inactive=True),
        embedder=None, embed_batch_size=8, now_epoch=1,
    )
    assert excluded.projected == 0
    assert mirror.index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 0


def _start_pending_reconnect(mirror, monkeypatch):
    _disconnect_before_cleanup(mirror, monkeypatch)
    with monkeypatch.context() as failed:
        failed.setattr(ni, 'import_native_memory_sources', Mock(side_effect=OSError('import interrupted')))
        result = sc.apply_connect(sc.plan_connect(mirror.source_ref))
    assert not result.reconciled and result.lifecycle == 'pending'


def _observe_replay(mirror, monkeypatch):
    enqueued, reads = [], []
    enqueue = mirror.store.backend.enqueue_projection
    read_text = type(mirror.marker).read_text

    def queue(record_id, op='upsert'):
        enqueued.append((record_id, op))
        return enqueue(record_id, op)

    def read(path, *args, **kwargs):
        if path == mirror.marker:
            reads.append(True)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(mirror.store.backend, 'enqueue_projection', queue)
    monkeypatch.setattr(type(mirror.marker), 'read_text', read)
    return enqueued, reads


def test_reconnect_restores_unchanged_imports_through_outbox(mirror, monkeypatch):
    _seed_current(mirror)
    before = _canonical(mirror)
    _disconnect_before_cleanup(mirror, monkeypatch)
    classifier = SimpleNamespace(classify=Mock())
    reports = []

    def import_without_model(_config, sources):
        report = mirror.sync(sources, classifier=classifier)
        reports.append(report)
        return report

    monkeypatch.setattr(ni, 'import_native_memory_sources', import_without_model)
    result = sc.apply_connect(sc.plan_connect(mirror.source_ref))
    assert result.reconciled and result.lifecycle == 'current'
    assert reports[0].skipped_unchanged == 2 and reports[0].changed_records == 0
    classifier.classify.assert_not_called()
    assert _canonical(mirror) == before
    assert mirror.drainer.drain_once() == 2
    assert mirror.index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 2


def test_interrupted_first_import_requeues_without_rewriting(mirror, monkeypatch):
    enqueued, reads = _observe_replay(mirror, monkeypatch)
    with monkeypatch.context() as failed:
        failed.setattr(memory_consent, 'record_import_complete', Mock(side_effect=OSError('receipt interrupted')))
        with pytest.raises(OSError, match='receipt interrupted'):
            mirror.sync()
    assert enqueued == [], 'new imports already publish through their canonical write'
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'pending'
    assert mirror.drainer.drain_once() == 2
    before = _canonical(mirror)
    reads.clear()
    classifier = SimpleNamespace(classify=Mock())
    report = mirror.sync(classifier=classifier, touch_unchanged=False)
    assert report.skipped_unchanged == 2 and report.changed_records == 0
    assert len(enqueued) == 2 and {op for _, op in enqueued} == {'upsert'}
    assert len(reads) == 3, 'two source eligibility reads and one receipt read, never per chunk'
    classifier.classify.assert_not_called()
    assert _canonical(mirror) == before
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'current'


def test_partial_pending_replay_retains_sibling_work_until_full_scan(mirror, monkeypatch):
    _seed_current(mirror)
    before = _canonical(mirror)
    _start_pending_reconnect(mirror, monkeypatch)
    partial = mirror.sync([mirror.sources[0]], complete_source_set=False)
    assert partial.skipped_unchanged == 1 and not partial.errors
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'pending'
    assert not sc.plan_connect(mirror.source_ref).already_current
    assert mirror.drainer.drain_once() == 1
    assert mirror.index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 1
    # Even install's unchanged-receipt optimization must close completed work.
    full = mirror.sync(touch_unchanged=False)
    assert full.skipped_unchanged == 2 and not full.errors
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'current'
    assert mirror.drainer.drain_once() == 2
    assert mirror.index.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 2
    assert _canonical(mirror) == before


def test_current_partial_sync_neither_enqueues_nor_rewrites(mirror, monkeypatch):
    _seed_current(mirror)
    before = _canonical(mirror)
    enqueued, reads = _observe_replay(mirror, monkeypatch)
    report = mirror.sync([mirror.sources[0]], complete_source_set=False)
    assert report.skipped_unchanged == 1 and not report.errors
    assert enqueued == [] and len(reads) == 3
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'current'
    assert not mirror.store.backend.pending_projection()
    assert _canonical(mirror) == before


def test_enqueue_failure_keeps_pending_intent_for_retry(mirror, monkeypatch):
    _seed_current(mirror)
    before = _canonical(mirror)
    _start_pending_reconnect(mirror, monkeypatch)
    with monkeypatch.context() as failed:
        failed.setattr(mirror.store.backend, 'enqueue_projection', Mock(side_effect=OSError('queue unavailable')))
        report = mirror.sync()
    assert len(report.errors) == 2 and all('queue unavailable' in error for error in report.errors)
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'pending'
    assert not mirror.store.backend.pending_projection()
    assert _canonical(mirror) == before
    monkeypatch.setattr(ni, 'import_native_memory_sources', lambda _config, sources: mirror.sync(sources))
    assert sc.apply_connect(sc.plan_connect(mirror.source_ref)).reconciled
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'current'
    assert mirror.drainer.drain_once() == 2


@pytest.mark.parametrize('positive_removal', [False, True])
def test_pending_reconnect_restores_only_retained_missing_records(mirror, monkeypatch, positive_removal):
    _seed_current(mirror)
    before = _canonical(mirror)
    _start_pending_reconnect(mirror, monkeypatch)
    missing = mirror.sources[0]
    removed = missing.files[0].path
    removed.unlink()
    scanned = [replace(missing, files=()), *mirror.sources[1:]]
    observed = datetime.now(UTC)
    reconciliation = ni.NativeReconciliation(
        epoch_id='missing-after-reconnect', observed_at=observed,
        minimum_epoch_separation=timedelta(0),
        positive_removed_paths=(removed,) if positive_removal else (),
    )
    report = mirror.sync(scanned, reconciliation=reconciliation)
    assert not report.errors
    assert report.records_pending_removal == (0 if positive_removal else 1)
    assert report.records_withdrawn == (1 if positive_removal else 0)
    assert memory_consent.consent_state()[mirror.key]['lifecycle'] == 'current'
    assert mirror.drainer.drain_once() == 2
    indexed = {row[0] for row in mirror.index.execute(
        'SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL')}
    current = {record.id for record in mirror.store.list_records(include_inactive=True)
               if record.is_current}
    assert indexed == current and len(indexed) == (1 if positive_removal else 2)
    if not positive_removal:
        assert _canonical(mirror) == before
        # The second readable epoch must still withdraw the missing record.
        report = mirror.sync(scanned, reconciliation=replace(
            reconciliation, epoch_id='missing-confirmed', observed_at=observed + timedelta(seconds=1)))
        assert report.records_withdrawn == 1
        assert mirror.drainer.drain_once() == 1
        assert mirror.index.execute(
            'SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 1
