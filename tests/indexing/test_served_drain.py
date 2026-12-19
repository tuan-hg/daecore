"""Connection lifetime and per-file isolation in the served watcher and ledger drains."""
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
from threading import Event
from unittest.mock import patch

import pytest

from daecore.config import LiveReindexConfig, load_config
from daecore.inference import profile
from daecore.retrieval.rebuild import rebuild_index
from daecore.server.lifecycle import ServingContext
from daecore.server.watch import event_log
from daecore.server.watch.corpus_mutation import CorpusMutation
from daecore.server.watch.queues import WatchQueues
from daecore.server.watch.rescans import Rescans
from daecore.server.watch.workspaces import WatchedWorkspaces
from daecore.storage.index import connections, file_ledger, metadata
from daecore.storage.index.pointer import resolve_index_path
from daecore.workspace.registry import load_registry
from tests.indexing.test_file_ingest import _private_candidate, _stored
from tests.indexing.test_sweep import _NOTE, _T0, _embed, _Embedder, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')
_KEYS = ('docs/a.md', 'docs/b.md')


@contextmanager
def _watched(workspace, keys):
    # Admit every edit before the quiet window ends. drain_now runs the actual
    # corpus queue synchronously, without an observer or scheduler race.
    cfg = replace(workspace.config, live_reindex=LiveReindexConfig(quiet_window_ms=600000, max_wait_ms=600000))
    with ServingContext(cfg) as serving, patch.object(ServingContext, 'delta_embedder', _Embedder()):
        stopping, workspaces = Event(), WatchedWorkspaces(serving)
        mutation = CorpusMutation(workspaces, serving, stopping=stopping)
        with closing(WatchQueues(workspaces, serving, stopping=stopping, native_sync=None, mutation=mutation,
                                 rescans=Rescans(serving, workspaces, stopping))) as queues:
            queue = queues.corpus_queue(cfg)
            for key in keys:
                path = workspace.write(key, _NOTE + key.encode())
                mark = mutation.record_edit(cfg, path)
                assert mark.key == key
                assert queue.enqueue(str(path), scope=cfg.workspace_id, payload=mark)
            yield queue


@contextmanager
def _opened():
    opened = []
    open_db = connections.open_db

    def track(*args, **kwargs):
        conn = open_db(*args, **kwargs)
        opened.append((conn, conn.payloads))
        return conn

    with patch.object(connections, 'open_db', track):
        yield opened


def _assert_closed(opened):
    for conn, payloads in opened:
        assert payloads is not None and conn.payloads is None
        with pytest.raises(RuntimeError, match='closed'):
            payloads.read([])
        with pytest.raises(Exception, match='closed') as caught:
            conn.execute('SELECT 1')
        assert connections.is_database_error(caught.value)


@pytest.mark.parametrize('keys', [_KEYS[:1], _KEYS], ids=['single', 'burst'])
def test_watched_drain_opens_and_checks_once_and_closes_before_idle(tmp_path, keys):
    ws = _Workspace(tmp_path, dict.fromkeys(keys, _NOTE))
    with _watched(ws, keys) as queue:
        with (_opened() as opens, patch.object(profile, 'embed_compat_mismatch',
                                               wraps=profile.embed_compat_mismatch) as checks,
              patch.object(event_log, 'append_reindex_event', wraps=event_log.append_reindex_event) as log):
            assert queue.drain_now() == len(keys)
            assert len(opens) == checks.call_count == 1
            _assert_closed(opens)
            assert queue.drain_now() == 0
            assert len(opens) == 1
        receipts = [call.args[0] for call in log.call_args_list if call.args[0]['kind'] == 'file_turn']
        assert [(r['source_path'], r['action'], r['replay']) for r in receipts] == [(key, 'indexed', False) for key in keys]
        assert all(r['open_detail_ms']['database'] == r['open_detail_ms']['bind_payloads'] == 0 for r in receipts[1:])
        for key in keys:
            row = ws.row(key)
            assert (row.pending, row.stored_fingerprint) == (None, sha256(_NOTE + key.encode()).hexdigest())
        with _opened() as next_drain:
            assert queue.enqueue(str(ws.root / keys[0]), scope=ws.config.workspace_id, payload=ws.config)
            assert queue.drain_now() == 1
            assert len(next_drain) == 1
            _assert_closed(next_drain)


def test_ledger_drain_keeps_one_open_through_its_final_empty_page(tmp_path, monkeypatch):
    ws = _Workspace(tmp_path, dict.fromkeys(_KEYS, _NOTE))
    for key in _KEYS:
        ws.write(key, _NOTE + key.encode())
    ws.sweep(_T0)
    reference = _private_candidate(ws.root)
    reference_cfg = replace(ws.config, index_path=reference)
    # Both routes observe the same files at the same capture time, including the recheck window.
    read_at = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: read_at)
    with ServingContext(reference_cfg) as serving:
        for key in _KEYS:
            assert serving.file_turns.foreground(reference_cfg, key, embed=_embed, now=_T0) == 'indexed'
    with ServingContext(ws.config) as serving, _opened() as opens:
        result = serving.file_turns.drain_ready(ws.config, embed=_embed, now=_T0)
        assert (result.end, result.counts) == ('empty', {'indexed': 2})
        assert len(opens) == 1
        _assert_closed(opens)
    for key in _KEYS:
        name = key.split('/')[-1]
        assert _stored(ws.root, name) == _stored(ws.root, name, db=reference)


def test_publication_between_queued_turns_moves_the_next_read_and_write(tmp_path):
    ws = _Workspace(tmp_path, dict.fromkeys(_KEYS, _NOTE))
    first, second = _KEYS
    old = resolve_index_path(ws.config.index_path)
    latest = _NOTE + b'Only the new generation should take this edit.'
    append = event_log.append_reindex_event

    def publish_after_first(row):
        append(row)
        if row.get('kind') == 'file_turn' and row['source_path'] == first:
            rebuild_index(load_config(repo_root=ws.root), load_registry(), cold=True)
            assert resolve_index_path(ws.config.index_path) != old
            ws.write(second, latest)

    with _watched(ws, _KEYS) as queue, patch.object(event_log, 'append_reindex_event', publish_after_first):
        assert queue.drain_now() == 2
    with closing(connections.open_db_readonly(old, allow_wal=True)) as conn:
        previous = file_ledger.read_file(conn, ws.config.workspace_id, second)
    assert (previous.pending, previous.stored_fingerprint) == ('read', sha256(_NOTE).hexdigest())
    current = ws.row(second)
    assert (current.pending, current.stored_fingerprint) == (None, sha256(latest).hexdigest())


def test_a_raised_turn_cannot_commit_its_partial_write_through_the_next_turn(tmp_path):
    ws = _Workspace(tmp_path, dict.fromkeys(_KEYS, _NOTE))
    first, second = _KEYS
    read = file_ledger.read_file

    def interrupted(conn, workspace_id, source_path, *, due_at=None):
        if source_path == first and due_at is not None:
            conn.execute('BEGIN IMMEDIATE')
            metadata.set_meta(conn, 'interrupted-turn', 'partial')
            raise OSError('interrupted after a descriptor write')
        return read(conn, workspace_id, source_path, due_at=due_at)

    with _watched(ws, _KEYS) as queue, patch.object(file_ledger, 'read_file', interrupted), _opened() as opens:
        assert queue.drain_now() == 2
        assert len(opens) == 1
        assert queue.snapshot().pending_paths == 1
    with ws.connect() as conn:
        assert metadata.get_meta(conn, 'interrupted-turn') is None
    assert ws.row(first).pending == 'read'
    assert ws.row(first).stored_fingerprint == sha256(_NOTE).hexdigest()
    assert ws.row(second).stored_fingerprint == sha256(_NOTE + second.encode()).hexdigest()


@pytest.mark.parametrize('changed', ['descriptor', 'active-profile'])
def test_a_changed_contract_is_checked_inside_the_drain(tmp_path, monkeypatch, changed):
    from daecore.corpus_pause import read_corpus_pause

    ws = _Workspace(tmp_path, dict.fromkeys(_KEYS, _NOTE))
    first, second = _KEYS
    append = event_log.append_reindex_event

    def change_contract(row):
        append(row)
        if row.get('kind') == 'file_turn' and row['source_path'] == first:
            if changed == 'active-profile':
                active = replace(profile.active_profile(), profile=profile.profile_for_mode('cuda'))
                monkeypatch.setattr(profile, 'active_profile', lambda: active)
            else:
                with ws.connect() as conn:
                    metadata.set_meta(conn, 'embed_compat_contract', 'incompatible')
                    conn.commit()

    with _watched(ws, _KEYS) as queue, patch.object(event_log, 'append_reindex_event', change_contract):
        assert queue.drain_now() == 2
    assert read_corpus_pause(scope='*').reason == 'embedding_compatibility_drift'
    assert ws.row(second).stored_fingerprint == sha256(_NOTE).hexdigest()
