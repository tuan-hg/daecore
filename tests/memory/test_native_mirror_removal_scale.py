"""Native-source cleanup stays atomic beyond a single SQL statement's budget."""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from daecore.memory.consent import consent_state
from daecore.memory.native_import import native_mirror_record_ids
from daecore.memory.records.schema import MemoryRecord
from daecore.memory.store import MemoryStore
from daecore.sync.consent import apply_disconnect, plan_disconnect
from daecore.time_utils import format_time
from tests._helpers.native_import import _config, _copy_mirror_rows, _import_native_file
from tests._helpers.records import make_record
from tests._helpers.sql_faults import fail_after_write

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize(('count', 'fail_midway'), [
    pytest.param(801, False, id='multiple-batches'),
    pytest.param(801, True, id='atomic-failure'),
    pytest.param(None, False, marks=pytest.mark.perf, id='native-limit'),
])
def test_disconnect_removes_bounded_batches_in_one_transaction(tmp_path, monkeypatch, count, fail_midway):
    _, imported = _import_native_file(tmp_path, monkeypatch, 'A native mirror to disconnect.')
    config = _config(tmp_path)
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    store = MemoryStore(config)
    try:
        connection = store.backend._connection()
        if count is None:
            variable_limit = next(int(row[0].split('=')[1]) for row in connection.execute('PRAGMA compile_options')
                                  if row[0].startswith('MAX_VARIABLE_NUMBER='))
            count = variable_limit + 1
        target = imported[0]
        _copy_mirror_rows(connection, target.id, count)
        connection.commit()
        record_ids = native_mirror_record_ids(config, 'imported:codex')
        assert len(record_ids) == count + 1
        # Population construction uses actual canonical identities and payloads.
        for record_id in (record_ids[0], record_ids[-1]):
            MemoryRecord.from_dict(json.loads(connection.execute(
                'SELECT payload FROM records WHERE id=?', (record_id,),
            ).fetchone()[0]))
        survivor = store.remember('An owned survivor.', linked_memory_ids=[target.id]).record
        other = make_record('An unrelated imported source.', origin='imported',
                            origin_subtype='claude-code',
                            metadata={'_daecore_source_consent_key': 'imported:claude-code:-other',
                                      '_daecore_source_kind': 'claude-code'})
        store.backend.commit_correction([other], [], enqueue_projection=False)
        at = target.created_at + timedelta(seconds=1)
        store.record_return(
            response_id='mirror-return',
            occurrence={'schema_version': 1, 'occurrence_id': 'mirror-query',
                        'created_at': format_time(at), 'query': 'a delivered mirror'},
            links=[{'memory_id': target.id, 'revision_identity': target.correction_revision_identity,
                    'incarnation_id': target.incarnation_id, 'kind': 'source_projection',
                    'final_rank': 1, 'score_kind': 'hybrid_fused'}],
            now=at,
        )
        plan = plan_disconnect('codex')
        if fail_midway:
            backend_type = type(store.backend)
            commit = backend_type.commit_native_mirror_removal

            def fail_after_deletion(backend, *args, **kwargs):
                fail_after_write(monkeypatch, backend,
                                 matches=lambda sql, _params: sql.startswith('DELETE FROM records WHERE id IN'),
                                 error=OSError('injected mirror removal failure'))
                return commit(backend, *args, **kwargs)

            monkeypatch.setattr(backend_type, 'commit_native_mirror_removal', fail_after_deletion)
        outcome = apply_disconnect(plan)
        assert consent_state()['imported:codex']['enabled'] is False
        if fail_midway:
            assert not outcome.reconciled and outcome.lifecycle == 'disconnecting'
            assert 'injected mirror removal failure' in outcome.detail
            assert native_mirror_record_ids(config, 'imported:codex') == record_ids
            assert store.get(survivor.id).linked_memory_ids == [target.id]
            assert store.delivered_query('mirror-query') is not None
            assert connection.execute("SELECT COUNT(*) FROM projection_outbox WHERE op='delete'").fetchone()[0] == 0
        else:
            assert outcome.reconciled and outcome.lifecycle == 'disconnected', outcome.detail
            assert native_mirror_record_ids(config, 'imported:codex') == ()
            assert store.get(survivor.id).linked_memory_ids == []
            assert store.delivered_query('mirror-query') is None
            assert connection.execute('SELECT COUNT(*) FROM records').fetchone()[0] == 2
            for table in ('events', 'mirror_reconcile_state', 'record_holds', 'stamp_ledger'):
                assert connection.execute(f'SELECT COUNT(*) FROM {table} WHERE record_id=?', (target.id,)).fetchone()[0] == 0
            assert connection.execute(
                'SELECT COUNT(*) FROM durable_reference_index WHERE target_id=?', (target.id,),
            ).fetchone()[0] == 0
            assert connection.execute("SELECT COUNT(*) FROM projection_outbox WHERE op='delete'").fetchone()[0] == count + 1
            assert connection.execute('SELECT COUNT(*) FROM response_writes WHERE response_id=?',
                                      ('mirror-return',)).fetchone()[0] == 1
        assert connection.execute('SELECT COUNT(*) FROM records WHERE id=?', (other.id,)).fetchone()[0] == 1
    finally:
        store.close()
