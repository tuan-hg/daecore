"""A memory body is exact user evidence, never a durable link.

The canonical ``content`` was always exempt from reference collection and
erasure scrubbing. Alternate phrasings and additive note text are the same
kind of exact user evidence. Treating one as structural would let a
``mem_`` token the user typed become a link the store believes in -- which
closure validation then refuses, or the reference index then records.
"""
from __future__ import annotations

import pytest

from daecore.memory.canonical.reference_cleanup import (
    ERASED_REFERENCE_TEXT,
    owned_record_references,
    scrub_event_fields,
    scrub_owned_references,
    scrub_record_fields,
    scrub_record_references,
)
from daecore.memory.canonical.reference_index import rebuild_reference_index
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.contracts import ALTERNATE_PHRASINGS_KEY
from tests._helpers.annotations import make_annotation
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

QUOTED = 'mem_' + 'a1' * 32
LINKED = 'mem_' + 'b2' * 32
CITED = 'mem_' + 'e5' * 32


def _note() -> dict:
    return make_annotation(f'An additive note quoting {QUOTED} verbatim.', at='2026-09-01T00:00:00Z')


def _citation() -> dict:
    """A body citation: the one structural reference a memory's citations make."""
    return {
        'edge_id': 'edge_' + 'c' * 64, 'target_id': CITED,
        'target_binding': {'incarnation_id': 'a' * 64, 'content_revision': 'b' * 64},
        'source_quote': f'quotes {QUOTED}', 'source_span': [9, 9 + len(f'quotes {QUOTED}')],
        'target_quote': None, 'target_span': None, 'at': '2026-09-01T00:00:00Z',
    }


def _payload() -> dict:
    return {
        'id': 'mem_' + 'c3' * 32,
        'incarnation_id': 'd4' * 32,
        'content': f'The body quotes {QUOTED} as plain text.',
        'citations': [_citation()],
        'evidence': {'related': [LINKED]},
        'metadata': {
            ALTERNATE_PHRASINGS_KEY: [f'A reworded body quoting {QUOTED} too.'],
            'annotations': [_note()],
            'note': f'structural metadata naming {LINKED}',
        },
    }


def test_a_quoted_identity_in_any_body_is_not_a_durable_reference() -> None:
    assert owned_record_references(_payload()) == {LINKED, CITED}


@pytest.mark.parametrize('prefix', ['mem_', 'imp_'])
@pytest.mark.parametrize('container', [list, lambda values: {'damaged': values}], ids=['list', 'object'])
def test_malformed_targets_remain_cleanup_dependencies(prefix, container):
    from daecore.memory.canonical.reference_cleanup import durable_record_references

    target = prefix + 'a' * 64
    unaffected = {'target_id': LINKED, 'target_quote': target, 'target_binding': {'saved_text': target}}
    payload = {'citations': [{'target_id': container([target])}, unaffected]}
    assert durable_record_references(payload) == {target, LINKED}

    scrubbed, changed = scrub_record_references(payload, {target})

    assert changed and scrubbed['citations'] == [unaffected]


def test_reference_owners_survive_rebuild_and_independent_citation_edits(tmp_path, canonical_store_authority):
    from contextlib import closing

    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'o' * 32)) as store:
        target = store.remember('Reference evidence.').record
        source = store.remember('Reference owner.', evidence={'related': [target.id]},
                                citations=(CitationInput(target.id),)).record
        # A note naming the target is text: it keeps a written row, never a body or structural reference.
        annotate_record(store, source.id, content=f'A separate note naming {target.id}.',
            expected_revisions=reviewed_revisions(store, source.id),
        )
        retired = store.remember('Earlier claim.').record
        # A reason naming the target is prose: its id is structure, never a citation.
        supersede_record(store, retired.id, CorrectionRequest(
            reason=f'Evidence {target.id} corrects this.', expected_revisions=reviewed_revisions(store, retired.id),
        ),
        )
        conn = store.database._connection()
        sql = 'SELECT owner_kind, owner_id, owner, target_id FROM durable_reference_index'
        written = {tuple(row) for row in conn.execute(sql)}
        assert {row[2] for row in written if row[1] == source.id and row[3] == target.id} == {
            'body', 'structure', 'written'}
        events = {event.event_id: event.event_type.value
                  for record_id in (source.id, retired.id) for event in store.subject_events_for_record(record_id)}
        assert {(events[row[1]], row[2]) for row in written if row[0] == 'event' and row[3] == target.id} == {
            ('citations_changed', 'body'),
        }
        assert {row[2] for row in written if row[0] == 'operation' and row[3] == target.id} == {'structure', 'written'}
        with store._locked():
            conn.execute('DELETE FROM durable_reference_index')
            conn.execute("DELETE FROM runtime_state WHERE key='durable_reference_index_revision'")
            rebuild_reference_index(conn)
            conn.commit()
        assert {tuple(row) for row in conn.execute(sql)} == written

        source = store.get(source.id)
        store.update_citations(source.id,
                               remove=(source.citations[0]['edge_id'],),
            memory_revision=store.observe(source.id).memory_revision,
        )
        assert {row[2] for row in conn.execute(sql) if row[1] == source.id and row[3] == target.id} == {
            'structure', 'written'}


def test_written_rows_need_no_parse_and_survive_a_damaged_payload(monkeypatch) -> None:
    from daecore.documents import links
    from daecore.memory.canonical.reference_cleanup import indexed_reference_rows

    def refuse(*_args, **_kwargs):
        raise AssertionError('a write parsed links to index its spelled ids')

    monkeypatch.setattr(links, 'written_links', refuse)
    # A held record can lack the fields an identity needs: its links and spelled ids are kept all the same.
    payload = {'id': 'mem_' + 'c3' * 32, 'evidence': {'related': [LINKED]},
               'content': f'Follows `{QUOTED[:20]}`, [x](mem%5F{QUOTED[4:30]}) and mem_a1a1a1a.'}
    assert indexed_reference_rows(payload) == {
        ('structure', LINKED, ''), ('written', QUOTED[:20], ''), ('written', 'mem_' + QUOTED[4:30], '')}


def test_text_naming_a_memory_keeps_a_written_row_with_its_spelling(tmp_path, canonical_store_authority):
    from contextlib import closing

    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'o' * 32)) as store:
        target = store.remember('Reference evidence.').record
        short = target.id[:20]
        # A mention, a link and a link through an escape all name it; a spelling too short to look up does not.
        source = store.remember(f'See {short}, [the record]({target.id}) and {target.id[:11]}.').record
        escaped = store.remember(f'Also [this](mem%5F{target.id[4:24]}) and plain words.').record
        plain = store.remember('Nothing here names a memory.').record
        annotate_record(store, plain.id, content=f'A later note naming {short}.',
                        expected_revisions=reviewed_revisions(store, plain.id))
        conn = store.database._connection()

        def written(owner_id):
            return {row[0] for row in conn.execute(
                "SELECT target_id FROM durable_reference_index WHERE owner_kind='record' AND owner_id=? "
                "AND owner='written'", (owner_id,))}

        assert written(source.id) == {short, target.id}
        assert written(escaped.id) == {'mem_' + target.id[4:24]}
        assert written(plain.id) == {short}
        assert written(target.id) == set()


def _document_citation() -> dict:
    """A citation whose locator keeps words copied from the cited document."""
    return {
        'edge_id': 'edge_' + 'd' * 64, 'target_id': 'corp_' + 'e' * 64,
        'target_binding': {
            'scope': 'ws-a', 'path': 'docs/ids.md',
            'heading': {'path': [f'Heading naming {QUOTED}'], 'duplicate': 0,
                        'own_fingerprint': '1' * 64, 'body_fingerprint': '2' * 64,
                        'ordinal': 1, 'heading_count': 1},
            'prefix': f'before {QUOTED} ', 'suffix': ' after', 'cited': 'section',
            'file_fingerprint': '3' * 64, 'scope_fingerprint': '4' * 64,
        },
        'source_quote': None, 'source_span': None,
        'target_quote': 'the cited words', 'target_span': [40, 55], 'at': '2026-09-01T00:00:00Z',
    }


def test_words_a_citation_copied_from_its_document_are_not_references() -> None:
    payload = _payload() | {'citations': [_document_citation()]}

    assert QUOTED not in owned_record_references(payload)
    scrubbed, _changed = scrub_record_references(payload, {QUOTED})
    assert scrubbed['citations'] == payload['citations']


def test_erasure_scrubbing_preserves_every_body_verbatim() -> None:
    payload = _payload()
    scrubbed, changed = scrub_record_references(
        payload,
        {LINKED, QUOTED, CITED},
    )

    assert changed is True
    assert scrubbed['content'] == payload['content']
    assert scrubbed['metadata'][ALTERNATE_PHRASINGS_KEY] == (
        payload['metadata'][ALTERNATE_PHRASINGS_KEY]
    )
    assert scrubbed['metadata']['annotations'][0]['content'] == (
        payload['metadata']['annotations'][0]['content']
    )
    # Structural references are still redacted and dropped.
    assert scrubbed['evidence']['related'] == []
    assert scrubbed['citations'] == []
    assert ERASED_REFERENCE_TEXT in scrubbed['metadata']['note']


def test_erasing_a_successor_preserves_the_retirement_boundary() -> None:
    payload = _payload()
    payload['superseded_by'] = LINKED
    payload['invalid_at'] = '2026-09-01T00:00:00Z'
    payload['invalid_at'] = '2026-09-01T00:00:00Z'

    scrubbed, changed = scrub_record_references(payload, {LINKED})

    assert changed is True
    assert scrubbed['superseded_by'] is None
    assert scrubbed['invalid_at'] == '2026-09-01T00:00:00Z'

    assert scrubbed['invalid_at'] == payload['invalid_at']


def test_structural_scrubbing_outside_a_record_is_unchanged() -> None:
    """The generic scrub still rewrites arbitrary structures."""
    value, changed = scrub_owned_references({'reason': f'about {LINKED}'}, {LINKED})

    assert changed is True
    assert value == {'reason': f'about {ERASED_REFERENCE_TEXT}'}


def test_a_live_record_is_scrubbed_by_the_same_rule_as_its_payload() -> None:
    """Erasure convergence and transfer admission scrub decoded records.

    Both go through ``scrub_record_fields``, so the phrasing exemption cannot
    hold on the payload path and silently lapse on the object path.
    """
    from tests._helpers.records import make_record

    record = make_record(
        f'The body quotes {QUOTED} as plain text.',
        citations=[_citation()],
        evidence={'cites': LINKED},
        metadata={
            ALTERNATE_PHRASINGS_KEY: [f'A reworded body quoting {QUOTED} too.'],
            'annotations': [_note()],
            'note': f'structural metadata naming {LINKED}',
        },
    )
    phrasings = list(record.metadata[ALTERNATE_PHRASINGS_KEY])

    assert scrub_record_fields(record, {LINKED, QUOTED, CITED}) is True

    assert record.content == f'The body quotes {QUOTED} as plain text.'
    assert record.metadata[ALTERNATE_PHRASINGS_KEY] == phrasings
    assert record.metadata['annotations'][0]['content'] == (
        f'An additive note quoting {QUOTED} verbatim.'
    )
    assert record.citations == []
    assert record.evidence == {}
    assert ERASED_REFERENCE_TEXT in record.metadata['note']
    assert scrub_record_fields(record, {LINKED, QUOTED, CITED}) is False


def test_an_event_is_scrubbed_in_reason_and_metadata_only() -> None:
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent

    event = MemoryEvent(
        record_id='mem_' + 'c3' * 32,
        event_type=MemoryEventType.REAFFIRMED,
        reason=f'operator cited {LINKED}',
        metadata={'merge_targets': [LINKED], 'kept': 'text'},
    )

    assert scrub_event_fields(event, {LINKED}) is True
    assert event.reason == f'operator cited {ERASED_REFERENCE_TEXT}'
    assert event.metadata == {'merge_targets': [], 'kept': 'text'}

    dropped = MemoryEvent(
        record_id='mem_' + 'c3' * 32,
        event_type=MemoryEventType.REAFFIRMED,
        reason=LINKED,
    )
    assert scrub_event_fields(dropped, {LINKED}) is True
    assert dropped.reason is None


def test_an_older_reference_projection_converges_to_the_body_policy(
    tmp_path,
    canonical_store_authority,
) -> None:
    """A quoted ID indexed by an older runtime is removed once, not forever."""
    from datetime import UTC, datetime

    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.reference_index import DURABLE_REFERENCE_INDEX_REVISION
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.records import make_record

    memory_dir = tmp_path / 'memory'
    memory_dir.mkdir()
    key = b'r' * 32
    target = make_record('the record a link names')
    record = make_record('reference projection convergence', evidence={'related': [target.id]})
    record.metadata = {'annotations': [_note()]}
    created = datetime(2026, 9, 1, tzinfo=UTC)
    event = MemoryEvent(record_id=record.id, event_type='created', created_at=created, metadata={})
    database = CanonicalDatabase(memory_dir, key)
    database.commit_record_events([target, record], [
        MemoryEvent(record_id=target.id, event_type='created', created_at=created, metadata={}), event,
    ])
    conn = database._connection()
    # Simulate an unstamped projection that indexed note text as a link.
    conn.executemany(
        'INSERT OR IGNORE INTO durable_reference_index('
        'owner_kind, owner_id, owner, target_id) VALUES (?, ?, ?, ?)',
        (
            ('record', record.id, 'structure', QUOTED),
            ('event', event.event_id, 'structure', QUOTED),
        ),
    )
    conn.execute(
        'DELETE FROM runtime_state WHERE key = ?',
        ('durable_reference_index_revision',),
    )
    conn.commit()
    database.close()

    reopened = CanonicalDatabase(memory_dir, key)
    current = reopened._connection()
    rows = {
        (str(row['owner_kind']), str(row['owner_id']), str(row['owner']), str(row['target_id']))
        for row in current.execute(
            'SELECT owner_kind, owner_id, owner, target_id FROM durable_reference_index'
        )
    }
    assert ('record', record.id, 'structure', QUOTED) not in rows
    assert ('event', event.event_id, 'structure', QUOTED) not in rows
    # The note quoting it keeps only the row that says its text names it.
    assert {row for row in rows if row[3] == QUOTED} == {('record', record.id, 'written', QUOTED)}
    assert ('record', record.id, 'structure', target.id) in rows
    assert current.execute(
        'SELECT value FROM runtime_state WHERE key = ?',
        ('durable_reference_index_revision',),
    ).fetchone()[0] == str(DURABLE_REFERENCE_INDEX_REVISION)
    reopened.close()


def test_a_newer_reference_projection_is_refused_without_rewriting(
    tmp_path,
    canonical_store_authority,
) -> None:
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.canonical.reference_index import DURABLE_REFERENCE_INDEX_REVISION

    memory_dir = tmp_path / 'memory'
    memory_dir.mkdir()
    key = b'n' * 32
    database = CanonicalDatabase(memory_dir, key)
    conn = database._connection()
    future = DURABLE_REFERENCE_INDEX_REVISION + 1
    conn.execute(
        'UPDATE runtime_state SET value = ? WHERE key = ?',
        (str(future), 'durable_reference_index_revision'),
    )
    conn.commit()
    database.close()

    with pytest.raises(MemoryStoreIntegrityError, match='newer runtime'):
        CanonicalDatabase(memory_dir, key)._connection()

    recovery = CanonicalDatabase(memory_dir, key, mode='recovery-ro')
    assert recovery._connection().execute(
        'SELECT value FROM runtime_state WHERE key = ?',
        ('durable_reference_index_revision',),
    ).fetchone()[0] == str(future)
    recovery.close()


def test_reference_projection_upgrade_never_opens_with_a_stale_index(
    tmp_path,
    monkeypatch,
    canonical_store_authority,
) -> None:
    from daecore.memory.canonical import reference_index
    from daecore.memory.canonical.errors import MemoryStoreWriteError
    from daecore.memory.canonical.reference_index import DURABLE_REFERENCE_INDEX_REVISION

    monkeypatch.setattr(
        reference_index,
        'reference_index_revision',
        lambda _conn: DURABLE_REFERENCE_INDEX_REVISION - 1,
    )

    class _LockedConnection:
        @staticmethod
        def execute(statement, *_args):
            assert statement == 'BEGIN IMMEDIATE'
            raise RuntimeError('database is locked')

    with pytest.raises(MemoryStoreWriteError, match='reference index.*retry'):
        reference_index.converge_reference_index(_LockedConnection())


def test_malformed_unhashable_supersession_is_left_for_typed_validation() -> None:
    payload = _payload()
    payload['superseded_by'] = ['not', 'a', 'reference']
    payload['invalid_at'] = '2026-09-01T00:00:00Z'

    scrubbed, changed = scrub_record_references(payload, {LINKED})

    assert scrubbed['superseded_by'] == ['not', 'a', 'reference']
    assert changed is True  # the valid linked-memory field was still scrubbed
