"""A discovered file's life through the watcher: added, edited, ignored, taken again and deleted.

After every step the published receipt, the stored file report, the passages, the file
ledger and `daecore sources --path` agree, the stored report verifies in full, and after a
restart sync asks for no rebuild. A document without text arriving the same way is left out
with its reason, and a file that is emptied or filled in keeps only its latest decision.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from tests._helpers import extracted_documents
from tests._helpers.file_ledger_check import assert_ledger_agrees, refusal_without_fingerprint
from tests._helpers.watching import wait_for

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')

_NOTE = '# {title}\n\nThis note records a decision and the reason for it, written for a person to read.\n'
GUIDE = 'notes/guide.md'
LATER = 'notes/later.md'
SCAN = 'notes/scan.pdf'
# While the scan is refused, its ledger row carries no fingerprint and the receipt's does.
_SCAN_REFUSED = refusal_without_fingerprint(SCAN)


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _served(root):
    """The workspace exactly as the published manifest describes it; never a fresh walk."""
    from daecore.config import load_config
    from daecore.retrieval import workspace_resolution
    from daecore.workspace.registry import load_registry

    config = load_config(repo_root=root)
    served = workspace_resolution.resolve_workspace_config(
        load_registry().get('ws-test'), embedder_model=config.embedder_model, manifest_index_path=config.index_path,
        manifest_only=True,
    )
    assert served is not None, 'no published manifest for the workspace'
    return served


def _sync_asks() -> list:
    """The workspaces `daecore sync` would rebuild now."""
    from daecore.sync.catchup import catch_up_all

    asked = []
    lanes = catch_up_all(refresh=lambda entry: asked.append(None if entry is None else entry.workspace_id) or 0)
    assert all(lane.ok for lane in lanes if lane.family == 'corpus')
    return asked


def _state(root, rel: str, intended: dict | None = None) -> dict:
    """What every reader says about one path now; `intended` lists the ledger's expected differences."""
    from daecore.retrieval import freshness
    from daecore.status.sources import build_sources_snapshot
    from daecore.storage.index import connections, ingestion_reports

    served = _served(root)
    conn = connections.open_db(served.index_path)
    try:
        # Rows, counts and hashes of the whole stored report agree after this step, and the ledger with them.
        ingestion_reports.verify_ingestion_report(conn, 'ws-test')
        assert_ledger_agrees(conn, 'ws-test', intended=intended)
        passages = conn.execute(
            'SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL AND source_path = ?', (rel,)).fetchone()[0]
        parser = [row[0] for row in conn.execute(
            "SELECT parser_disposition FROM ingestion_report_entries WHERE entry_kind = 'parser' AND source_path = ?",
            (rel,))]
        stored = [tuple(row) for row in conn.execute(
            "SELECT verdict, stage FROM ingestion_report_entries WHERE entry_kind = 'admission' AND source_path = ?",
            (rel,))]
    finally:
        conn.close()
    report = served.admission_report
    row = build_sources_snapshot(workspace='test', source_path=rel)['sources'][0]
    return {
        'receipt': rel in report.admitted_paths,
        'fingerprinted': rel in {item.rel_path for item in report.discovery_inventory.candidates},
        'stored_decision': stored, 'parser': parser, 'passages': passages,
        'sources_lane': row['eligibility']['lane'], 'sources_reason': row['eligibility']['reason'],
        'sources_decisions': sorted(
            (item['entry_kind'], item['verdict'] or item['parser_disposition'] or item['reason'])
            for item in row['decisions']['entries']),
        'behind': freshness.files_changed_since_indexed(served).paths,
        'sync_asks': _sync_asks(),
    }


_ABSENT = {
    'receipt': False, 'fingerprinted': False, 'stored_decision': [], 'parser': [], 'passages': 0,
    'sources_decisions': [], 'behind': (), 'sync_asks': [],
}
_IGNORED = {
    **_ABSENT, 'sources_lane': None, 'sources_reason': 'ignore policy excludes this file',
    'sources_decisions': [('walker', 'ignore policy excludes this file')],
}
_TAKEN = {
    'receipt': True, 'fingerprinted': True, 'stored_decision': [('admit', 'eligible')], 'parser': ['parsed'],
    'sources_lane': 'discovered', 'sources_reason': None,
    'sources_decisions': [('admission', 'admit'), ('parser', 'parsed')], 'behind': (), 'sync_asks': [],
}
_REFUSED = {
    'receipt': False, 'fingerprinted': True, 'stored_decision': [('reject', 'extraction')], 'parser': [],
    'passages': 0, 'sources_lane': 'discovered', 'sources_decisions': [('admission', 'reject')], 'behind': (),
    'sync_asks': [],
}
_EMPTY = {
    **_ABSENT, 'sources_lane': None, 'sources_reason': 'empty file', 'sources_decisions': [('walker', 'empty file')],
}


def _subset(state: dict, expected: dict) -> dict:
    return {key: state[key] for key in expected}


def test_a_discovered_file_is_followed_from_its_first_event_to_its_deletion(monkeypatch):
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig, load_config
    from daecore.daemon import sync_policy
    from daecore.retrieval import embedders
    from daecore.retrieval.build import global_build
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import CorpusHarness
    from tests._server_test_helpers import configured_server

    configured_server(
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\npath = "docs"\nfiles = ["*"]\n'
        '[workspace."ws-test".discovery]\ncascade = true\n',
        live_reindex=LiveReindexConfig(quiet_window_ms=50, max_wait_ms=50),
    )
    root = Path(load_registry().get('ws-test').root_path)
    # A repository, so its `.gitignore` applies.
    (root / '.git').mkdir()
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (root / 'docs').mkdir()
    (root / 'docs' / 'declared.md').write_text(_NOTE.format(title='declared'), encoding='utf-8')
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_kwargs: _FakeEmbedder())
    with mock.patch.dict(os.environ):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        # The discovery lane starts empty: the only file is declared.
        global_build.build_global_index(load_config(repo_root=root), load_registry())
    observers = []

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True, source='default'))
    serving = get_context()
    monkeypatch.setattr(serving, '_resident_delta_embedder', _FakeEmbedder)
    guide = root / 'notes' / 'guide.md'
    gitignore = root / '.gitignore'
    try:
        serving.watchers.start_corpus()
        harness = CorpusHarness(serving, root, observers)

        def restart_and_read(rel: str, intended: dict | None = None) -> dict:
            harness.restart()
            monkeypatch.setattr(harness.serving, '_resident_delta_embedder', _FakeEmbedder)
            return _state(root, rel, intended)

        def apply(event, rel: str = GUIDE, intended: dict | None = None) -> dict:
            """Deliver one event, wait until the queue is empty, then restart and read every reader."""
            seen = len(harness.receipts())
            harness.emit(event)

            def settled():
                queue = harness.serving.watchers.snapshot()['corpus']
                return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and (
                    len(harness.receipts()) > seen)

            wait_for(settled)
            assert not harness.receipts('error')
            return restart_and_read(rel, intended)

        def rescan() -> dict:
            """Deliver the ignore-file event, run the rescan the watcher hands over, then restart and read."""
            # Until the rescan publishes, sync finds the workspace behind on its ignore files.
            assert _sync_asks() == ['ws-test']
            harness.emit(FileModifiedEvent(str(gitignore)))
            handed = []
            harness.serving.watchers.reconcile_corpus(on_available=handed.append)
            assert handed == ['ws-test']
            assert harness.serving.watchers.rebuild_workspace('ws-test') is True
            return restart_and_read(GUIDE)

        assert _subset(_state(root, GUIDE), _ABSENT) == _ABSENT

        guide.parent.mkdir()
        guide.write_text(_NOTE.format(title='guide'), encoding='utf-8')
        added = apply(FileCreatedEvent(str(guide)))
        assert _subset(added, _TAKEN) == _TAKEN and added['passages'] >= 1

        guide.write_text(_NOTE.format(title='guide') + '\n## Review\n\nA later review changed the decision.\n',
                         encoding='utf-8')
        edited = apply(FileModifiedEvent(str(guide)))
        assert _subset(edited, _TAKEN) == _TAKEN and edited['passages'] > added['passages']

        gitignore.write_text('notes/guide.md\n', encoding='utf-8')
        ignored = rescan()
        assert _subset(ignored, _IGNORED) == _IGNORED

        gitignore.write_text('', encoding='utf-8')
        returned = rescan()
        assert _subset(returned, _TAKEN) == _TAKEN and returned['passages'] == edited['passages']

        guide.unlink()
        deleted = apply(FileDeletedEvent(str(guide)))
        assert _subset(deleted, _ABSENT) == _ABSENT

        # A PDF with no text layer: left out with its reason, fingerprinted so sync stays quiet.
        scan = extracted_documents.pdf(root / 'notes' / 'scan.pdf', ('',))
        refused = apply(FileCreatedEvent(str(scan)), SCAN, _SCAN_REFUSED)
        assert _subset(refused, _REFUSED) == _REFUSED
        assert _sync_asks() == []

        # Emptied, the PDF is left out by the walk; given a page without text again, it is refused again.
        # No ignore file changes, so no rescan rewrites the report: each update replaces the last decision.
        scan.write_bytes(b'')
        assert _subset(apply(FileModifiedEvent(str(scan)), SCAN), _EMPTY) == _EMPTY
        extracted_documents.pdf(scan, ('',))
        assert _subset(apply(FileModifiedEvent(str(scan)), SCAN, _SCAN_REFUSED), _REFUSED) == _REFUSED

        # A note emptied and written again: left out while empty, then taken with no trace of the exclusion.
        later = root / 'notes' / 'later.md'
        later.write_text(_NOTE.format(title='later'), encoding='utf-8')
        assert _subset(apply(FileCreatedEvent(str(later)), LATER, _SCAN_REFUSED), _TAKEN) == _TAKEN
        later.write_bytes(b'')
        assert _subset(apply(FileModifiedEvent(str(later)), LATER, _SCAN_REFUSED), _EMPTY) == _EMPTY
        later.write_text(_NOTE.format(title='later again'), encoding='utf-8')
        filled = apply(FileModifiedEvent(str(later)), LATER, _SCAN_REFUSED)
        assert _subset(filled, _TAKEN) == _TAKEN and filled['passages'] >= 1
    finally:
        close_serving()
