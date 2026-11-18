"""The word indexes exact-word reads search must agree with the records, and be repairable when they do not.

Triggers and the record writer keep the indexes in step, so each case plants what a writer that bypassed
them would leave: a record with no entry, an entry with no record, and text changed behind the index.
Doctor reads only, so it sees the first two; the repair command holds the write lock and sees all three.
"""
from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime

import pytest

from daecore.memory.records.contracts import MemoryEventType, memory_id
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.schema import MemoryEvent, MemoryRecord
from daecore.security.key_material import derive_memory_key
from tests._helpers.annotations import make_annotation

MASTER = b'm' * 32
KEPT, PLANTED = 'The harbour ferry leaves at dawn.', 'The lighthouse keeper logs every storm.'
KEPT_NOTE = 'The tide turns at noon.'


def _found(conn, word: str) -> list[str]:
    return [row[0] for row in conn.execute(
        'SELECT r.id FROM records_fts JOIN records r ON r.rowid = records_fts.rowid '
        'WHERE records_fts MATCH ? ORDER BY r.id', (word,))]


def _found_in_notes(conn, word: str) -> list[str]:
    return [row[0] for row in conn.execute(
        'SELECT r.id FROM notes_fts JOIN records r ON r.rowid = notes_fts.rowid '
        'WHERE notes_fts MATCH ? ORDER BY r.id', (word,))]


def _kept_rowid(conn) -> int:
    return conn.execute('SELECT rowid FROM records WHERE id=?', (memory_id(KEPT),)).fetchone()[0]


def _missing_note_entry(conn) -> None:
    conn.execute('DELETE FROM notes_fts WHERE rowid=?', (_kept_rowid(conn),))


def _leftover_note_entry(conn) -> None:
    conn.execute("INSERT INTO notes_fts(rowid, content) VALUES (987654321, 'a note that was withdrawn')")


def _changed_note_words(conn) -> None:
    conn.execute("UPDATE notes_fts SET content='The tide never turns.' WHERE rowid=?", (_kept_rowid(conn),))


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
                              created_at=now, updated_at=now,
                              metadata={'annotations': [make_annotation(KEPT_NOTE)]} if text == KEPT else {})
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
        MemoryReading,
        MemoryWordIndexProvider,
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
    health = {item.health_id: item for item in assurance_declarations().health_contracts}["memory.word-index.health"]
    result = MemoryWordIndexProvider(MemoryReading(tmp_path, MASTER)).observe(health)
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


@pytest.mark.parametrize(('plant', 'doctor_sees'), [
    (_missing_note_entry, 1),
    (_leftover_note_entry, 1),
    # Changed words leave every entry in place: only the comparisons that decode the notes see them.
    (_changed_note_words, 0),
], ids=['noted-record-without-entry', 'entry-without-notes', 'note-words-changed-behind-the-index'])
def test_each_note_index_disagreement_is_found_and_a_rebuild_ends_it(store, tmp_path, plant, doctor_sees):
    from daecore.memory.assurance_provider import (
        inspect_memory_lifecycle,
        inspect_memory_lifecycle_full,
    )

    with _raw(tmp_path) as conn:
        assert _found_in_notes(conn, 'tide') == [memory_id(KEPT)]
        plant(conn)
        conn.commit()

    assert inspect_memory_lifecycle(tmp_path, MASTER).word_index_faults == doctor_sees
    assert inspect_memory_lifecycle_full(tmp_path, MASTER).word_index_faults == 1
    checked = store.repair_word_index(rebuild=False)
    assert checked['entry_faults'] == doctor_sees
    assert (checked['text_error'] is not None) == (plant is _changed_note_words)

    assert store.repair_word_index(rebuild=True)['rebuilt'] is True
    assert store.repair_word_index(rebuild=False) == {'entry_faults': 0, 'text_error': None, 'rebuilt': False}
    assert inspect_memory_lifecycle_full(tmp_path, MASTER).word_index_faults == 0
    with _raw(tmp_path) as conn:
        assert _found_in_notes(conn, 'tide') == [memory_id(KEPT)]
        assert _found_in_notes(conn, 'withdrawn') == [] and _found_in_notes(conn, 'never') == []


def test_a_note_that_cannot_be_read_leaves_the_rebuild_whole(store, tmp_path):
    import json

    with _raw(tmp_path) as conn:
        (payload,) = conn.execute('SELECT payload FROM records WHERE id=?', (memory_id(PLANTED),)).fetchone()
        damaged = {**json.loads(payload), 'metadata': {'annotations': [{}]}}
        conn.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(damaged), memory_id(PLANTED)))
        _missing_entry(conn)
        conn.commit()

    # The damaged note has no words to index; the body index is still rebuilt.
    assert store.repair_word_index(rebuild=True)['rebuilt'] is True
    with _raw(tmp_path) as conn:
        assert _found(conn, 'lighthouse') == [memory_id(PLANTED)]


@pytest.mark.parametrize('damage', ['note', 'note-list', 'unstorable-note', 'payload'])
@pytest.mark.parametrize('held', [True, False], ids=['held', 'not-yet-held'])
def test_a_noted_memory_whose_notes_cannot_be_read_leaves_the_rebuild_whole(store, tmp_path, damage, held):
    import json

    from daecore.memory.canonical.record_holds import create_hold, decode_record

    with _raw(tmp_path) as conn:
        (payload,) = conn.execute('SELECT payload FROM records WHERE id=?', (memory_id(KEPT),)).fetchone()
        notes = {'note': [{}], 'note-list': 42, 'unstorable-note': [{'content': '\ud800'}]}.get(damage)
        damaged = (json.dumps({**json.loads(payload), 'metadata': {'annotations': notes}}) if notes is not None
                   else payload[:-1])
        conn.execute('UPDATE records SET payload=? WHERE id=?', (damaged, memory_id(KEPT)))
        if held:
            _record, failure = decode_record(memory_id(KEPT), damaged)
            assert create_hold(conn, record_id=memory_id(KEPT), raw_payload=damaged, failure=failure,
                               current_runtime_identity='test')
        conn.commit()

    # The damaged notes give no words to index, held or not: the rebuild leaves the memory no note
    # entry, and no word-index check counts that as a fault; the payload checks report the damage.
    assert store.repair_word_index(rebuild=True)['rebuilt'] is True
    assert store.repair_word_index(rebuild=False) == {'entry_faults': 0, 'text_error': None, 'rebuilt': False}
    with _raw(tmp_path) as conn:
        assert _found_in_notes(conn, 'tide') == []
        assert _found(conn, 'ferry') == [memory_id(KEPT)]


def test_a_note_read_through_a_repeated_key_still_owes_its_entry(store, tmp_path):
    import json

    # A repeated key decodes to its last value, as the record reader and the rebuild read it.
    with _raw(tmp_path) as conn:
        (payload,) = conn.execute('SELECT payload FROM records WHERE id=?', (memory_id(KEPT),)).fetchone()
        text = json.dumps(json.loads(payload))
        note = '"content": ' + json.dumps(KEPT_NOTE)
        assert text.count(note) == 1
        conn.execute('UPDATE records SET payload=? WHERE id=?',
                     (text.replace(note, '"content": 42, ' + note), memory_id(KEPT)))
        _missing_note_entry(conn)
        conn.commit()

    assert store.repair_word_index(rebuild=False)['entry_faults'] == 1
    assert store.repair_word_index(rebuild=True)['rebuilt'] is True
    assert store.repair_word_index(rebuild=False) == {'entry_faults': 0, 'text_error': None, 'rebuilt': False}
    with _raw(tmp_path) as conn:
        assert _found_in_notes(conn, 'tide') == [memory_id(KEPT)]


def test_a_noted_memory_that_lost_its_note_time_still_owes_its_entry(store, tmp_path):
    # A query row without its note time is that row's own fault; the note index follows the payload.
    with _raw(tmp_path) as conn:
        conn.execute('UPDATE record_queries SET noted_at=NULL WHERE rowid=?', (_kept_rowid(conn),))
        _missing_note_entry(conn)
        conn.commit()

    assert store.repair_word_index(rebuild=False)['entry_faults'] == 1
    assert store.repair_word_index(rebuild=True)['rebuilt'] is True
    assert store.repair_word_index(rebuild=False) == {'entry_faults': 0, 'text_error': None, 'rebuilt': False}
    with _raw(tmp_path) as conn:
        assert _found_in_notes(conn, 'tide') == [memory_id(KEPT)]


def test_the_note_index_follows_every_note_write(tmp_path, canonical_store_authority):
    from daecore.memory.annotation_writes import (
        annotate_record,
        edit_annotation,
        withdraw_annotation,
    )
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.memory_store import store_config

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'o' * 32)) as store:
        noted = store.remember('A memory that gathers notes.').record
        other = store.remember('A memory without notes.').record
        conn = store.database._connection()

        def write(action, **arguments):
            return action(store, noted.id, expected_revisions=reviewed_revisions(store, noted.id), **arguments)

        first = write(annotate_record, content='The pier closes in winter.')['note_id']
        write(annotate_record, content='Ask the harbour master first.')
        assert _found_in_notes(conn, 'pier') == _found_in_notes(conn, 'harbour') == [noted.id]
        # A phrase spanning two notes is only a candidate: readers confirm the words within one note.
        assert _found_in_notes(conn, '"winter ask"') == [noted.id]

        write(edit_annotation, note_id=first, content='The pier opens in spring.')
        assert _found_in_notes(conn, 'winter') == [] and _found_in_notes(conn, 'spring') == [noted.id]
        for note in store.get(noted.id).metadata['annotations']:
            write(withdraw_annotation, note_id=note['note_id'])
        assert _found_in_notes(conn, 'pier') == [] and _found_in_notes(conn, 'harbour') == []
        assert conn.execute('SELECT COUNT(*) FROM notes_fts').fetchone()[0] == 0

        annotate_record(store, other.id, content='A note on a memory that then leaves.',
                        expected_revisions=reviewed_revisions(store, other.id))
        with store._locked():
            conn.execute('DELETE FROM records WHERE id=?', (other.id,))
            conn.commit()
        assert _found_in_notes(conn, 'leaves') == []


def test_doctor_names_the_rebuild_command_for_a_word_index_finding():
    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.render import message_for_reason

    assert 'daecore memory rebuild-word-index' in action_for_reason('memory_word_index_mismatch')
    assert 'word index' in message_for_reason('memory_word_index_mismatch')
