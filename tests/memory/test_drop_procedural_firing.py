"""One-time migration: retire explicit-rule firing residue.

Drops the procedural_rule_stats table (encrypted backend) and strips any stale
trigger_condition payload key. Built + tested against FIXTURE stores only — the
operator runs it against the live store. Idempotent; a no-op on a clean store.

The encrypted path loads native sqlcipher, so this file is isolated to its own
invocation per the suite's native-crash guard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import types  # noqa: E402

from daecore.memory import MemoryStore  # noqa: E402
from daecore.memory.migrations.drop_procedural_firing import drop_procedural_firing  # noqa: E402
from daecore.memory.schema import MemoryEventType  # noqa: E402


def _restamped_count(store):
    return sum(
        1 for ev in store.list_events()
        if ev.event_type == MemoryEventType.RESTAMPED
    )


def _plaintext_store(tmp_path):
    config = types.SimpleNamespace(memory_root=tmp_path / 'memory')
    return MemoryStore(config)


def _encrypted_store(tmp_path):
    config = types.SimpleNamespace(memory_root=tmp_path / 'memory')
    return MemoryStore(config, backend='sqlcipher', encryption_key=b'k' * 32)


def _bake_trigger_condition_into_payload(store, record_id):
    """Force a stale trigger_condition into the on-disk payload of one record.

    The dataclass field is gone, so a normal write can't produce it; we patch the
    raw persisted record to reproduce a store written before the field's removal.
    """
    backend = store.backend
    records = backend._read_records()
    rec = records[record_id]
    # Re-serialize with the stale key injected, then write the raw dict back.
    payload = rec.to_dict()
    payload['trigger_condition'] = {'zone_match': ['ledger']}
    raw = store.records_path
    if raw.exists():
        lines = []
        for line in raw.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get('id') == record_id:
                obj['trigger_condition'] = {'zone_match': ['ledger']}
            lines.append(json.dumps(obj))
        raw.write_text('\n'.join(lines) + '\n', encoding='utf-8')


class DropProceduralFiringPlaintextTests:
    def test_strips_trigger_condition_from_payload(self, tmp_path):
        store = _plaintext_store(tmp_path)
        rec = store.remember('a procedural firing rule', memory_kind='procedural')
        _bake_trigger_condition_into_payload(store, rec.id)
        # Sanity: the stale key really is on disk.
        on_disk = json.loads(
            [ln for ln in store.records_path.read_text(encoding='utf-8').splitlines()
             if ln.strip() and json.loads(ln)['id'] == rec.id][0]
        )
        assert 'trigger_condition' in on_disk

        result = drop_procedural_firing(store, apply=True)
        assert result['applied'] is True
        assert result['records_stripped'] >= 1

        # The key is gone from the persisted payload after the rewrite.
        after = json.loads(
            [ln for ln in store.records_path.read_text(encoding='utf-8').splitlines()
             if ln.strip() and json.loads(ln)['id'] == rec.id][0]
        )
        assert 'trigger_condition' not in after

    def test_dry_run_does_not_mutate(self, tmp_path):
        store = _plaintext_store(tmp_path)
        rec = store.remember('a procedural rule', memory_kind='procedural')
        _bake_trigger_condition_into_payload(store, rec.id)
        before = store.records_path.read_text(encoding='utf-8')
        result = drop_procedural_firing(store, apply=False)
        assert result['applied'] is False
        assert store.records_path.read_text(encoding='utf-8') == before

    def test_noop_on_clean_store(self, tmp_path):
        store = _plaintext_store(tmp_path)
        store.remember('an ordinary semantic memory')  # no procedural kind
        result = drop_procedural_firing(store, apply=True)
        assert result['applied'] is True
        assert result['records_stripped'] == 0
        assert result['table_dropped'] is False

    def test_idempotent_second_run(self, tmp_path):
        store = _plaintext_store(tmp_path)
        rec = store.remember('a procedural rule', memory_kind='procedural')
        _bake_trigger_condition_into_payload(store, rec.id)

        first = drop_procedural_firing(store, apply=True)
        assert first['records_stripped'] >= 1
        restamped_after_first = _restamped_count(store)
        assert restamped_after_first >= 1

        # Second run: the key is already stripped, so there are zero candidates.
        # records_stripped must be 0 AND no fresh RESTAMPED event may accumulate.
        second = drop_procedural_firing(store, apply=True)
        assert second['applied'] is True
        assert second['records_stripped'] == 0
        assert _restamped_count(store) == restamped_after_first

        after = json.loads(
            [ln for ln in store.records_path.read_text(encoding='utf-8').splitlines()
             if ln.strip() and json.loads(ln)['id'] == rec.id][0]
        )
        assert 'trigger_condition' not in after


class DropProceduralFiringEncryptedTests:
    def _create_stats_table(self, store):
        conn = store.backend._connection()
        conn.execute(
            'CREATE TABLE IF NOT EXISTS procedural_rule_stats ('
            'rule_id TEXT PRIMARY KEY, project_id TEXT, '
            'fire_count_lifetime INTEGER NOT NULL DEFAULT 0)'
        )
        conn.execute(
            'INSERT INTO procedural_rule_stats(rule_id, project_id, fire_count_lifetime) '
            'VALUES (?, ?, ?)',
            ('rule-1', 'proj', 3),
        )
        conn.commit()

    def _table_exists(self, store):
        conn = store.backend._connection()
        return conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='procedural_rule_stats'"
        ).fetchone() is not None

    def _bake_trigger_into_payload(self, store, record_id):
        """Inject a stale trigger_condition into the encrypted payload column.

        Mirrors a store written before the field was removed: the dataclass can
        no longer emit the key, so patch the raw payload JSON directly.
        """
        conn = store.backend._connection()
        row = conn.execute(
            'SELECT payload FROM records WHERE id = ?', (record_id,)
        ).fetchone()
        payload = json.loads(row['payload'])
        payload['trigger_condition'] = {'zone_match': ['ledger']}
        conn.execute(
            'UPDATE records SET payload = ? WHERE id = ?',
            (json.dumps(payload, sort_keys=True), record_id),
        )
        conn.commit()

    def test_strips_trigger_condition_from_encrypted_payload(self, tmp_path):
        store = _encrypted_store(tmp_path)
        rec = store.remember('a procedural firing rule', memory_kind='procedural')
        self._bake_trigger_into_payload(store, rec.id)

        first = drop_procedural_firing(store, apply=True)
        assert first['applied'] is True
        assert first['records_stripped'] >= 1
        restamped_after_first = _restamped_count(store)
        assert restamped_after_first >= 1

        # The persisted payload no longer carries the stale key.
        conn = store.backend._connection()
        payload = json.loads(
            conn.execute(
                'SELECT payload FROM records WHERE id = ?', (rec.id,)
            ).fetchone()['payload']
        )
        assert 'trigger_condition' not in payload

        # Re-run: zero candidates, no fresh RESTAMPED events.
        second = drop_procedural_firing(store, apply=True)
        assert second['records_stripped'] == 0
        assert _restamped_count(store) == restamped_after_first

    def test_drops_stats_table_when_present(self, tmp_path):
        store = _encrypted_store(tmp_path)
        store.remember('a procedural rule', memory_kind='procedural')
        self._create_stats_table(store)
        assert self._table_exists(store)

        census = drop_procedural_firing(store, apply=False)
        assert census['table_present'] is True
        assert census['table_dropped'] is False  # dry run never drops

        result = drop_procedural_firing(store, apply=True)
        assert result['applied'] is True
        assert result['table_dropped'] is True
        assert not self._table_exists(store)

    def test_noop_when_table_absent(self, tmp_path):
        store = _encrypted_store(tmp_path)
        store.remember('an ordinary memory')
        result = drop_procedural_firing(store, apply=True)
        assert result['table_present'] is False
        assert result['table_dropped'] is False

    def test_idempotent_after_drop(self, tmp_path):
        store = _encrypted_store(tmp_path)
        self._create_stats_table(store)
        drop_procedural_firing(store, apply=True)
        second = drop_procedural_firing(store, apply=True)
        assert second['table_dropped'] is False  # already gone
        assert not self._table_exists(store)


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
