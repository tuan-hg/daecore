"""The word index exact-word reads search must agree with the records, and be repairable when it does not.

Triggers keep the index in step, so each case plants what a writer that bypassed them would leave: a
record with no entry, an entry with no record, and text changed behind the index. Doctor reads only,
so it sees the first two; the repair command holds the write lock and sees all three.
"""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime

import pytest

from daecore.memory.records.contracts import MemoryEventType, memory_id
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.security.key_material import derive_memory_key

MASTER = b'm' * 32
KEPT, PLANTED = 'The harbour ferry leaves at dawn.', 'The lighthouse keeper logs every storm.'


def _found(conn, word: str) -> list[str]:
    return [row[0] for row in conn.execute(
        'SELECT r.id FROM records_fts JOIN records r ON r.rowid = records_fts.rowid '
        'WHERE records_fts MATCH ? ORDER BY r.id', (word,))]


def _missing_entry(conn) -> None:
    rowid, content = conn.execute('SELECT rowid, content FROM records WHERE id=?', (memory_id(PLANTED),)).fetchone()
    conn.execute("INSERT INTO records_fts(records_fts, rowid, content) VALUES('delete', ?, ?)", (rowid, content))


def _leftover_entry(conn) -> None:
    conn.execute("INSERT INTO records_fts(rowid, content) VALUES (987654321, 'a memory that was removed')")


def _changed_text(conn) -> None:
    (trigger,) = conn.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='records_fts_update'").fetchone()
    conn.execute('DROP TRIGGER records_fts_update')
    conn.execute("UPDATE records SET content='The beacon keeper logs every storm.' WHERE id=?", (memory_id(PLANTED),))
    conn.execute(trigger)


@pytest.fixture
def store(tmp_path, canonical_store_authority):
    from daecore.memory.canonical.database import CanonicalDatabase

    database = CanonicalDatabase(tmp_path / 'projects' / 'default', derive_memory_key(MASTER))
    now = datetime(2026, 11, 11, tzinfo=UTC)
    for text in (KEPT, PLANTED):
        record = MemoryRecord(id=memory_id(text), content=text, origin=Origin.AUTHORED, origin_subtype='test',
                              created_at=now, updated_at=now)
        database.commit_remember(record, MemoryEvent(record_id=record.id, event_type=MemoryEventType.CREATED,
                                                     created_at=now))
    yield database
    database.close()


def _raw(tmp_path):
    from daecore.storage.database import open_encrypted_db

    return closing(open_encrypted_db(tmp_path / 'projects' / 'default' / 'store.enc', derive_memory_key(MASTER),
                                     durability='full'))


def test_a_sound_word_index_passes_both_comparisons(store, tmp_path):
    from daecore.memory.assurance_provider import (
        inspect_memory_lifecycle,
        inspect_memory_lifecycle_full,
    )

    revision = store.query_revision()
    assert store.repair_word_index(rebuild=True) == {'entry_faults': 0, 'text_error': None, 'rebuilt': False}
    # Nothing was rebuilt, so no read has to start over.
    assert store.query_revision() == revision
    assert inspect_memory_lifecycle(tmp_path, MASTER).word_index_faults == 0
    assert inspect_memory_lifecycle_full(tmp_path, MASTER).word_index_faults == 0


@pytest.mark.parametrize(('plant', 'doctor_sees', 'word', 'before', 'after'), [
    (_missing_entry, 1, 'lighthouse', [], [memory_id(PLANTED)]),
    (_leftover_entry, 1, 'removed', [], []),
    # Doctor's read-only comparison cannot see changed words; the check under the write lock does.
    (_changed_text, 0, 'beacon', [], [memory_id(PLANTED)]),
], ids=['record-without-entry', 'entry-without-record', 'text-changed-behind-the-index'])
def test_each_disagreement_is_found_and_a_rebuild_ends_it(store, tmp_path, plant, doctor_sees, word, before, after):
    from daecore.assurance.providers import ObservationVerdict
    from daecore.memory.assurance import assurance_declarations
    from daecore.memory.assurance_provider import (
        MemoryLifecycleProvider,
        inspect_memory_lifecycle,
        inspect_memory_lifecycle_full,
    )

    with _raw(tmp_path) as conn:
        plant(conn)
        conn.commit()
        if plant is not _leftover_entry:
            assert _found(conn, word) == before

    quick, full = inspect_memory_lifecycle(tmp_path, MASTER), inspect_memory_lifecycle_full(tmp_path, MASTER)
    assert (quick.word_index_faults, full.word_index_faults) == (doctor_sees, doctor_sees)
    (health,) = assurance_declarations().health_contracts
    result = MemoryLifecycleProvider(tmp_path, MASTER).observe(health)
    if doctor_sees:
        assert (result.verdict, result.reason_code) == (ObservationVerdict.FAIL, 'memory_word_index_mismatch')
        assert result.counts['word_index_faults'] == doctor_sees
    else:
        assert result.verdict is not ObservationVerdict.FAIL and result.counts['word_index_faults'] == 0

    checked = store.repair_word_index(rebuild=False)
    assert checked['entry_faults'] == doctor_sees and checked['text_error'] is not None and not checked['rebuilt']
    # A check changes nothing: the same disagreement is still there.
    assert store.repair_word_index(rebuild=False) == checked

    revision = store.query_revision()
    assert store.repair_word_index(rebuild=True)['rebuilt'] is True
    # Exact-word reads now return other records, so a cursor from before must go stale.
    assert store.query_revision() > revision
    assert store.repair_word_index(rebuild=False) == {'entry_faults': 0, 'text_error': None, 'rebuilt': False}
    assert inspect_memory_lifecycle(tmp_path, MASTER).word_index_faults == 0
    with _raw(tmp_path) as conn:
        assert _found(conn, word) == after
        assert _found(conn, 'ferry') == [memory_id(KEPT)]


def test_doctor_names_the_rebuild_command_for_a_word_index_finding():
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    assert 'daecore memory rebuild-word-index' in action_for_reason('memory_word_index_mismatch')
    assert 'word index' in message_for_reason('memory_word_index_mismatch')
