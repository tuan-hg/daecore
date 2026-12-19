"""Discovered passages and their verdict follow watcher events, survive restart, and stay current on sync."""
from __future__ import annotations

import hashlib
import os
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from tests._helpers import extracted_documents
from tests._helpers.watching import wait_for

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')

_NOTE = '# {title}\n\nThis note records a decision and the reason for it, written for a person to read.\n'
GUIDE = 'notes/guide.md'
LATER = 'notes/later.md'
SCAN = 'notes/scan.pdf'


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _sync_asks() -> list:
    """The workspaces `daecore sync` would rebuild now."""
    from daecore.sync.catchup import catch_up_all

    asked = []
    lanes = catch_up_all(refresh=lambda entry: asked.append(None if entry is None else entry.workspace_id) or 0)
    assert [lane for lane in lanes if lane.family == 'corpus' and not lane.ok] == []  # A failure names its lane.
    return asked


def _state(root, rel):
    from contextlib import closing

    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        row = file_ledger.read_file(conn, 'ws-test', rel)
        passages = conn.execute("SELECT count(*) FROM chunks WHERE workspace_id = 'ws-test' "
                                "AND source_path = ? AND memory_id IS NULL", (rel,)).fetchone()[0]
    if row is None:
        assert passages == 0
        return {'verdict': None, 'passages': 0}
    assert row.lane == 'discovered' and row.pending is None
    assert passages == (row.passage_count or 0)
    return {'verdict': row.verdict, 'fingerprint': row.verdict_fingerprint,
            'detail': row.detail, 'passages': passages}


_ABSENT = {'verdict': None, 'passages': 0}
_TAKEN = {'verdict': 'indexed'}
_REFUSED = {'verdict': 'left_out', 'passages': 0}


def _subset(state: dict, expected: dict) -> dict:
    return {key: state[key] for key in expected}


@pytest.mark.usefixtures('held_decoder')
def test_a_discovered_file_is_followed_from_its_first_event_to_its_deletion(monkeypatch):
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig, load_config
    from daecore.daemon import sync_policy
    from daecore.retrieval import embedders, rebuild
    from daecore.server.lifecycle import ServingContext, close_serving, get_context
    from daecore.storage.index import connections, file_ledger, generations
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import CorpusHarness
    from tests._server_test_helpers import configured_server
    from tests.indexing.test_file_ingest import _walks

    configured_server(
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\npath = "docs"\nfiles = ["*"]\n'
        '[workspace."ws-test".discovery]\nenabled = true\n',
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
        rebuild.build_global_index(load_config(repo_root=root), load_registry())
    observers = []

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True, source='default'))
    serving = get_context()
    monkeypatch.setattr(ServingContext, 'delta_embedder', _FakeEmbedder())
    guide = root / 'notes' / 'guide.md'
    gitignore = root / '.gitignore'
    try:
        serving.watchers.start_corpus()
        harness = CorpusHarness(serving, root, observers)

        def restart_and_read(rel: str) -> dict:
            settled = _state(root, rel)
            harness.restart()
            assert _state(root, rel) == settled
            return settled

        def apply(event, rel: str = GUIDE, *, trace=None) -> dict:
            """Deliver one event, wait until the queue is empty, then restart and read every reader."""
            seen = len(harness.receipts())
            harness.emit(event)

            def settled():
                queue = harness.serving.watchers.snapshot()['corpus']
                return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and (
                    len(harness.receipts()) > seen)

            wait_for(settled)
            assert not harness.receipts('error')
            if trace is not None:
                trace.extend(statements)
            return restart_and_read(rel)

        def rescan() -> dict:
            """Deliver the ignore-file event, give the timer the walk it owes, then restart and read."""
            harness.emit(FileModifiedEvent(str(gitignore)))
            assert harness.serving.watchers.reconcile_documents('timer') == {'ws-test': 'complete'}
            # The ledger recorded that walk, so the settings observer is handed nothing to walk again.
            handed = []
            harness.serving.watchers.reconcile_corpus(on_available=handed.append)
            assert handed == []
            return restart_and_read(GUIDE)

        assert _subset(_state(root, GUIDE), _ABSENT) == _ABSENT

        guide.parent.mkdir()
        guide.write_text(_NOTE.format(title='guide'), encoding='utf-8')
        added = apply(FileCreatedEvent(str(guide)))
        assert _subset(added, _TAKEN) == _TAKEN and added['passages'] >= 1

        guide.write_text(_NOTE.format(title='guide') + '\n## Review\n\nA later review changed the decision.\n',
                         encoding='utf-8')
        statements, event_sql = [], []
        writer = connections.open_db

        def traced(*args, **kwargs):
            conn = writer(*args, **kwargs)
            conn.set_trace_callback(statements.append)
            return conn

        with monkeypatch.context() as hooks:
            hooks.setattr(connections, 'open_db', traced)
            edited = apply(FileModifiedEvent(str(guide)), trace=event_sql)
        from contextlib import closing

        queries = [sql for sql in event_sql if re.match(r'\s*(SELECT|INSERT|UPDATE|DELETE|WITH|REPLACE)\b', sql, re.I)]
        with closing(writer(load_config(repo_root=root).index_path)) as conn:
            walks = {table for sql in queries for table in _walks(conn, sql)}
        changes = [sql for sql in queries if not sql.lstrip().lower().startswith('select')]
        file_writes = [sql for sql in changes if 'ledger_files' in sql]
        assert file_writes and all(f"'{GUIDE}'" in sql for sql in file_writes), file_writes
        assert not any('ledger_workspaces' in sql for sql in changes)
        assert walks <= {'sqlite_master', 'lexical_pending', 'ledger_workspaces'}, walks
        assert _subset(edited, _TAKEN) == _TAKEN and edited['passages'] > added['passages']

        gitignore.write_text('notes/guide.md\n', encoding='utf-8')
        ignored = rescan()
        assert _subset(ignored, _ABSENT) == _ABSENT

        gitignore.write_text('', encoding='utf-8')
        returned = rescan()
        assert _subset(returned, _TAKEN) == _TAKEN and returned['passages'] == edited['passages']

        guide.unlink()
        deleted = apply(FileDeletedEvent(str(guide)))
        assert _subset(deleted, _ABSENT) == _ABSENT

        # A PDF with no text layer: left out with its reason, fingerprinted so sync stays quiet.
        scan = extracted_documents.pdf(root / 'notes' / 'scan.pdf', ('',))
        refused = apply(FileCreatedEvent(str(scan)), SCAN)
        assert _subset(refused, _REFUSED) == _REFUSED
        assert refused['fingerprint'] and 'no_text' in str(refused['detail'])
        assert _sync_asks() == []

        # Emptied, the PDF is left out by the walk; given a page without text again, it is refused again.
        # No ignore file changes, so no rescan rewrites the report: each update replaces the last decision.
        scan.write_bytes(b'')
        assert _subset(apply(FileModifiedEvent(str(scan)), SCAN), _ABSENT) == _ABSENT
        extracted_documents.pdf(scan, ('',))
        assert _subset(apply(FileModifiedEvent(str(scan)), SCAN), _REFUSED) == _REFUSED

        # A note emptied and written again: left out while empty, then taken with no trace of the exclusion.
        later = root / 'notes' / 'later.md'
        later.write_text(_NOTE.format(title='later'), encoding='utf-8')
        assert _subset(apply(FileCreatedEvent(str(later)), LATER), _TAKEN) == _TAKEN
        later.write_bytes(b'')
        assert _subset(apply(FileModifiedEvent(str(later)), LATER), _ABSENT) == _ABSENT
        later.write_text(_NOTE.format(title='later again'), encoding='utf-8')
        filled = apply(FileModifiedEvent(str(later)), LATER)
        assert _subset(filled, _TAKEN) == _TAKEN and filled['passages'] >= 1
        cfg = load_config(repo_root=root)
        service = harness.serving
        token = generations.generation_token(cfg.index_path)
        service.readiness.record_index_fault(token, 'fault in the served generation')

        def evidence():
            with closing(writer(cfg.index_path)) as conn:
                return (file_ledger.read_workspace(conn, 'ws-test'), file_ledger.read_files(conn, 'ws-test'),
                        conn.execute('SELECT id, content_ref FROM chunks ORDER BY id').fetchall())

        before = evidence()
        later.write_text(_NOTE.format(title='withheld'), encoding='utf-8')
        skipped = len(harness.receipts('watcher_rebuild_skipped'))
        harness.emit(FileModifiedEvent(str(later)))
        wait_for(lambda: len(harness.receipts('watcher_rebuild_skipped')) > skipped)
        assert evidence() == before
        for trigger in ('startup', 'timer'):
            assert service.watchers.reconcile_documents(trigger) == {'ws-test': 'index-fault'}
            assert evidence() == before
        assert all(row['reason'] == 'index-fault' for row in harness.receipts('watcher_rebuild_skipped')[skipped:])
    finally:
        close_serving()


@pytest.mark.parametrize('operation', ['workspace', 'all'])
def test_a_policy_rebuild_leaves_an_unusable_index_to_the_operator(watched_corpus, monkeypatch, operation):
    """A fault belongs to the whole generation whichever policy event discovered it."""
    from daecore.retrieval import rebuild
    from daecore.storage.index.generations import generation_token

    harness = watched_corpus
    monkeypatch.setattr(rebuild, 'rebuild_index', lambda *_a, **_kw: pytest.fail('a background rebuild ran'))
    harness.serving.readiness.record_index_fault(
        generation_token(harness.serving.config().index_path), 'Index vectors were embedded under another release.')
    if operation == 'workspace':
        assert harness.serving.watchers.apply_workspace_policy('ws-test') is True
    else:
        assert harness.serving.watchers.apply_all_workspace_policies() is True
    rows = harness.receipts('watcher_rebuild_skipped')
    assert [(row['scope'], row['reason']) for row in rows] == [('*', 'index-fault')]


_TWO_DECLARATIONS = (
    '[[workspace."ws-test".sources]]\nname = "{first}"\npath = "docs"\nfiles = ["*"]\n'
    '[[workspace."ws-test".sources]]\nname = "{second}"\npath = "docs"\nfiles = ["*.md"]\n'
    '[workspace."ws-test".discovery]\nenabled = true\n'
)


@contextmanager
def _served_repository(monkeypatch):
    """A repository workspace built once, with its watcher running on the real dispatcher and queue."""
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig, load_config
    from daecore.daemon import sync_policy
    from daecore.retrieval import embedders, rebuild
    from daecore.server.lifecycle import ServingContext, close_serving, get_context
    from daecore.workspace.registry import load_registry
    from tests._helpers.watching import CorpusHarness
    from tests._server_test_helpers import configured_server

    configured_server('schema_version = 2\n' + _TWO_DECLARATIONS.format(first='docs', second='guides'),
                      live_reindex=LiveReindexConfig(quiet_window_ms=50, max_wait_ms=50))
    root = Path(load_registry().get('ws-test').root_path)
    (root / '.git').mkdir()
    (root / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    for rel in ('docs/declared.md', GUIDE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(_NOTE.format(title=rel), encoding='utf-8')
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_kwargs: _FakeEmbedder())
    with mock.patch.dict(os.environ):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        rebuild.build_global_index(load_config(repo_root=root), load_registry())
    observers = []

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True, source='default'))
    monkeypatch.setattr(ServingContext, 'delta_embedder', _FakeEmbedder())
    try:
        yield CorpusHarness(get_context(), root, observers), root
    finally:
        close_serving()


def _documents_opened(monkeypatch) -> list:
    from daecore import source_capture

    real, opened = source_capture.open_checked_regular, []

    def counted(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(source_capture, 'open_checked_regular', counted)
    return opened


def _hold_the_index(release):
    """Hold the index lease on another thread, as Daecore's own update does for one step."""
    import threading

    from daecore.config import load_config
    from daecore.storage.index.generations import generation_lease

    taken = threading.Event()

    def hold():
        with generation_lease(load_config().index_path):
            taken.set()
            release.wait(60)

    holder = threading.Thread(target=hold, name='test-index-update')
    holder.start()
    assert taken.wait(30)
    return holder


@contextmanager
def _contend_during_sync(monkeypatch, phase, release):
    """Give another writer the real lease at a selected boundary of the catch-up."""
    from daecore.retrieval.file_turns import FileTurnDispatcher
    from daecore.retrieval.ledger_comparison import SettleWatch

    holders = []
    drain = FileTurnDispatcher.drain_ready

    class Watch(SettleWatch):
        def turn(self, key):
            if phase == 'file' and key == LATER and not holders:
                holders.append(_hold_the_index(release))

    def drain_with_writer(dispatcher, config, **kwargs):
        if phase == 'page' and not holders:
            holders.append(_hold_the_index(release))
        return drain(dispatcher, config, watch=Watch(), **kwargs)

    monkeypatch.setattr(FileTurnDispatcher, 'drain_ready', drain_with_writer)
    if phase == 'survey':
        holders.append(_hold_the_index(release))
    try:
        yield
    finally:
        release.set()
        for holder in holders:
            holder.join()
    assert holders, f'sync never reached {phase}'


@pytest.mark.parametrize('phase', ['survey', 'page', 'file'])
def test_sync_asks_daecore_to_pause_then_checks_once_the_index_is_free(monkeypatch, phase):
    import threading

    from daecore.storage.index.generations import build_priority_path
    from daecore.sync.catchup import catch_up_all

    with _served_repository(monkeypatch) as (_, root):
        closed = []
        if phase == 'file':
            # The first file loads the model. It must be released while the
            # second waits, then the same sync must finish both files.
            monkeypatch.setattr(_FakeEmbedder, 'close', lambda self: closed.append(self))
            (root / GUIDE).write_text(_NOTE.format(title='changed guide'), encoding='utf-8')
            (root / LATER).write_text(_NOTE.format(title=LATER), encoding='utf-8')
        release = threading.Event()
        waits = []

        def waiting(limit):
            # Sync holds operator priority while it waits; the update lets go at its next save point.
            waits.append(build_priority_path().exists())
            if phase == 'file':
                assert closed
            release.set()

        with _contend_during_sync(monkeypatch, phase, release):
            lanes = catch_up_all(refresh=lambda _entry: pytest.fail('a current workspace needs no refresh'),
                                 on_wait=waiting)
        assert waits == [True]
        assert [(lane.lane_id, lane.detail) for lane in lanes if lane.family == 'corpus'] == [('ws-test', 'current')]
        if phase == 'file':
            assert _state(root, GUIDE)['passages'] > 0
            assert _state(root, LATER)['passages'] > 0


@pytest.mark.parametrize('phase', ['survey', 'page', 'file'])
def test_sync_names_an_index_that_stays_busy_past_its_wait(monkeypatch, phase):
    import threading

    from daecore.sync.catchup import catch_up_all

    monkeypatch.setenv('DAECORE_REFRESH_PRIORITY_WAIT_SEC', '0')
    with _served_repository(monkeypatch) as (_, root):
        if phase == 'file':
            (root / LATER).write_text(_NOTE.format(title=LATER), encoding='utf-8')
        release = threading.Event()
        with _contend_during_sync(monkeypatch, phase, release):
            lanes = catch_up_all(refresh=lambda _entry: pytest.fail('a current workspace needs no refresh'))
        [lane] = [lane for lane in lanes if lane.family == 'corpus']
        assert (lane.ok, lane.detail, lane.repair) == (False, 'busy', 'daecore sync')


def test_a_start_on_a_current_index_finds_nothing_to_do_and_reads_no_document(monkeypatch):
    with _served_repository(monkeypatch) as (harness, root):
        before = {rel: _state(root, rel) for rel in (GUIDE,)}
        opened = _documents_opened(monkeypatch)
        harness.serving.watchers.start_corpus()
        assert harness.serving.watchers.reconcile_documents('startup') == {'ws-test': 'complete'}
        sweeps = harness.receipts('watcher_sweep')
        assert sweeps and all((row['degraded'], row['replay_count']) == (0, 0) for row in sweeps)
        assert opened == [] and not harness.receipts('error')
        assert {rel: _state(root, rel) for rel in (GUIDE,)} == before
        assert _sync_asks() == []


def test_routine_changes_settle_in_place_without_an_automatic_build(monkeypatch):
    """An edit, an ignore-file edit, a declaration reorder and a missed event each settle with no whole build."""
    from contextlib import closing
    from dataclasses import replace

    from daecore.config import load_config
    from daecore.retrieval import rebuild
    from daecore.storage.index import connections, file_ledger
    from tests._authority_fixtures import sync_authority_with_registry

    with _served_repository(monkeypatch) as (harness, root):
        watchers = harness.serving.watchers
        watchers.start_corpus()
        assert watchers.reconcile_documents('startup') == {'ws-test': 'complete'}
        # Installed after the fixture's deliberate first build: no automatic route may start another.
        for name in ('rebuild_index', 'build_global_index', 'build_workspace_index'):
            monkeypatch.setattr(rebuild, name, lambda *_a, _name=name, **_kw: pytest.fail(f'{_name} ran'))
        cfg = replace(load_config(repo_root=root), repo_root=root, workspace_id='ws-test')

        def owner(rel):
            with closing(connections.open_db(cfg.index_path)) as conn:
                row = file_ledger.read_file(conn, 'ws-test', rel)
            return None if row is None else row.source_name

        def settled():
            queue = watchers.snapshot()['corpus']
            return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0)

        declared = root / 'docs' / 'declared.md'
        declared.write_text(_NOTE.format(title='declared, edited'), encoding='utf-8')
        seen = len(harness.receipts())
        harness.emit(FileModifiedEvent(str(declared)))
        wait_for(lambda: settled() and len(harness.receipts()) > seen)
        row = harness.file('docs/declared.md')
        assert (row.verdict, row.pending, row.stored_fingerprint) == (
            'indexed', None, hashlib.sha256(declared.read_bytes()).hexdigest())

        (root / '.gitignore').write_text('notes/guide.md\n', encoding='utf-8')
        harness.emit(FileModifiedEvent(str(root / '.gitignore')))
        # The change owes a walk, and the timer's next walk applies the new rules.
        assert watchers.reconcile_documents('timer') == {'ws-test': 'complete'}
        assert _subset(_state(root, GUIDE), _ABSENT) == _ABSENT

        assert owner('docs/declared.md') == 'docs'
        sync_authority_with_registry({'ws-test': _TWO_DECLARATIONS.format(first='guides', second='docs')})
        assert watchers.apply_workspace_policy('ws-test') is True
        assert owner('docs/declared.md') == 'guides'

        missed = root / 'notes' / 'missed.md'
        missed.write_text(_NOTE.format(title='missed'), encoding='utf-8')
        assert harness.serving.file_turns.request(cfg, 'watch coverage lost') == 'owed'

        def maintenance_tick():
            # The daemon's tick: it rechecks each root (a policy change clears the verified routing view until the
            # recheck lands) and gives each verified workspace its owed look.
            watchers.reconcile_corpus()
            row = harness.file('notes/missed.md')
            return row is not None and row.verdict == 'indexed' and row.pending is None

        wait_for(maintenance_tick)
        assert _subset(_state(root, 'notes/missed.md'), _TAKEN) == _TAKEN
        assert not harness.receipts('error') and _sync_asks() == []
