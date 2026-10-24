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
from daecore.memory.records.contracts import ALTERNATE_PHRASINGS_KEY
from tests._helpers.annotations import make_annotated_event
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

QUOTED = 'mem_' + 'a1' * 32
LINKED = 'mem_' + 'b2' * 32
ANNOTATION_LINK = 'mem_' + 'e5' * 32


def _note() -> dict:
    from tests._helpers.annotations import make_annotation

    return make_annotation(
        f'An additive note quoting {QUOTED} verbatim.', event_id='evt_' + 'f6' * 32,
        at='2026-09-01T00:00:00Z',
        citations=[{
            'edge_id': 'edge_' + 'c' * 64, 'target_id': ANNOTATION_LINK,
            'target_binding': {'incarnation_id': 'a' * 64, 'content_revision': 'b' * 64},
            'source_quote': f'quoting {QUOTED}', 'source_span': [17, 17 + len(f'quoting {QUOTED}')],
            'target_quote': None, 'target_span': None, 'at': '2026-09-01T00:00:00Z',
        }],
    )


def _payload() -> dict:
    return {
        'id': 'mem_' + 'c3' * 32,
        'incarnation_id': 'd4' * 32,
        'content': f'The body quotes {QUOTED} as plain text.',
        'linked_memory_ids': [LINKED],
        'metadata': {
            ALTERNATE_PHRASINGS_KEY: [f'A reworded body quoting {QUOTED} too.'],
            'annotations': [_note()],
            'note': f'structural metadata naming {LINKED}',
        },
    }


def test_a_quoted_identity_in_any_body_is_not_a_durable_reference() -> None:
    assert owned_record_references(_payload()) == {LINKED, ANNOTATION_LINK}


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

    from daecore.memory.correction import annotate_record, edit_annotation, supersede_record
    from daecore.memory.records.citations import CitationInput, citations_revision_for
    from daecore.memory.store import MemoryStore

    with closing(MemoryStore(store_config(tmp_path), encryption_key=b'o' * 32)) as store:
        target = store.remember('Reference evidence.').record
        source = store.remember('Reference owner.', linked_memory_ids=[target.id],
                                citations=(CitationInput(target.id),)).record
        annotate_record(store, source.id, content='A separate note.', citations=(CitationInput(target.id),),
            expected_revisions=reviewed_revisions(store, source.id),
        )
        note = store.get(source.id).metadata['annotations'][0]
        edit_annotation(store, source.id, annotation_event_id=note['event_id'],
                        annotation_revision=note['revision'], content='An edited separate note.',
            expected_revisions=reviewed_revisions(store, source.id),
        )
        retired = store.remember('Earlier claim.').record
        supersede_record(store, retired.id, reason='Evidence corrects this.',
                         reason_citations=(CitationInput(target.id),),
            expected_revisions=reviewed_revisions(store, retired.id),
        )
        conn = store.backend._connection()
        sql = 'SELECT owner_kind, owner_id, owner, target_id FROM durable_reference_index'
        written = {tuple(row) for row in conn.execute(sql)}
        assert {row[2] for row in written if row[1] == source.id and row[3] == target.id} == {
            'body', 'note', 'structure',
        }
        events = {event.event_id: event.event_type.value
                  for record_id in (source.id, retired.id) for event in store.subject_events_for_record(record_id)}
        assert {(events[row[1]], row[2]) for row in written if row[0] == 'event' and row[3] == target.id} == {
            ('citations_changed', 'body'), ('annotated', 'note'),
            ('annotation_edited', 'note'), ('superseded', 'correction'),
        }
        with store._locked():
            conn.execute('DELETE FROM durable_reference_index')
            conn.execute("DELETE FROM runtime_state WHERE key='durable_reference_index_revision'")
            store.backend._rebuild_reference_index_core(conn)
            conn.commit()
        assert {tuple(row) for row in conn.execute(sql)} == written

        source = store.get(source.id)
        store.update_citations(source.id, citations_revision=citations_revision_for(source),
                               remove=(source.citations[0]['edge_id'],),
            memory_revision=store.observe(source.id).memory_revision,
        )
        assert {row[2] for row in conn.execute(sql) if row[1] == source.id and row[3] == target.id} == {
            'note', 'structure',
        }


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
        {LINKED, QUOTED, ANNOTATION_LINK},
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
    assert scrubbed['linked_memory_ids'] == []
    assert scrubbed['metadata']['annotations'][0]['citations'] == []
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
        linked_memory_ids=[LINKED],
        evidence={'cites': LINKED},
        metadata={
            ALTERNATE_PHRASINGS_KEY: [f'A reworded body quoting {QUOTED} too.'],
            'annotations': [_note()],
            'note': f'structural metadata naming {LINKED}',
        },
    )
    phrasings = list(record.metadata[ALTERNATE_PHRASINGS_KEY])

    assert scrub_record_fields(record, {LINKED, QUOTED, ANNOTATION_LINK}) is True

    assert record.content == f'The body quotes {QUOTED} as plain text.'
    assert record.metadata[ALTERNATE_PHRASINGS_KEY] == phrasings
    assert record.metadata['annotations'][0]['content'] == (
        f'An additive note quoting {QUOTED} verbatim.'
    )
    assert record.metadata['annotations'][0]['citations'] == []
    assert record.linked_memory_ids == []
    assert record.evidence == {}
    assert ERASED_REFERENCE_TEXT in record.metadata['note']
    assert scrub_record_fields(record, {LINKED, QUOTED, ANNOTATION_LINK}) is False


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

    annotated = make_annotated_event('mem_' + 'c3' * 32, _note())
    assert scrub_event_fields(annotated, {QUOTED, ANNOTATION_LINK}) is True
    assert annotated.metadata['content'] == (
        f'An additive note quoting {QUOTED} verbatim.'
    )
    assert annotated.metadata['citations'] == []


def test_an_older_reference_projection_converges_to_the_body_policy(
    tmp_path,
    canonical_store_authority,
) -> None:
    """A quoted ID indexed by an older runtime is removed once, not forever."""


    from daecore.memory.canonical.backend import (
        DURABLE_REFERENCE_INDEX_REVISION,
        SqlcipherBackend,
    )
    from tests._helpers.records import make_record

    memory_dir = tmp_path / 'memory'
    memory_dir.mkdir()
    key = b'r' * 32
    record = make_record('reference projection convergence')
    note = _note()
    event = make_annotated_event(record.id, note)
    record.metadata = {'annotations': [note]}
    backend = SqlcipherBackend(memory_dir, key)
    backend.commit_record_events([record], [event])
    conn = backend._connection()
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
    backend.close()

    reopened = SqlcipherBackend(memory_dir, key)
    current = reopened._connection()
    rows = {
        (str(row['owner_kind']), str(row['owner_id']), str(row['target_id']))
        for row in current.execute(
            'SELECT owner_kind, owner_id, target_id FROM durable_reference_index'
        )
    }
    assert ('record', record.id, QUOTED) not in rows
    assert ('event', event.event_id, QUOTED) not in rows
    assert ('record', record.id, ANNOTATION_LINK) in rows
    assert ('event', event.event_id, ANNOTATION_LINK) in rows
    assert current.execute(
        'SELECT value FROM runtime_state WHERE key = ?',
        ('durable_reference_index_revision',),
    ).fetchone()[0] == str(DURABLE_REFERENCE_INDEX_REVISION)
    reopened.close()


def test_a_newer_reference_projection_is_refused_without_rewriting(
    tmp_path,
    canonical_store_authority,
) -> None:
    from daecore.memory.canonical.backend import (
        DURABLE_REFERENCE_INDEX_REVISION,
        SqlcipherBackend,
    )
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    memory_dir = tmp_path / 'memory'
    memory_dir.mkdir()
    key = b'n' * 32
    backend = SqlcipherBackend(memory_dir, key)
    conn = backend._connection()
    future = DURABLE_REFERENCE_INDEX_REVISION + 1
    conn.execute(
        'UPDATE runtime_state SET value = ? WHERE key = ?',
        (str(future), 'durable_reference_index_revision'),
    )
    conn.commit()
    backend.close()

    with pytest.raises(MemoryStoreIntegrityError, match='newer runtime'):
        SqlcipherBackend(memory_dir, key)._connection()

    recovery = SqlcipherBackend(memory_dir, key, mode='recovery-ro')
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
    from daecore.memory.canonical.backend import (
        DURABLE_REFERENCE_INDEX_REVISION,
        SqlcipherBackend,
    )
    from daecore.memory.canonical.errors import MemoryStoreWriteError

    backend = SqlcipherBackend(tmp_path / 'memory', b'l' * 32)
    monkeypatch.setattr(
        backend,
        '_reference_index_revision',
        lambda _conn: DURABLE_REFERENCE_INDEX_REVISION - 1,
    )

    class _LockedConnection:
        @staticmethod
        def execute(statement, *_args):
            assert statement == 'BEGIN IMMEDIATE'
            raise RuntimeError('database is locked')

    with pytest.raises(MemoryStoreWriteError, match='reference index.*retry'):
        backend._converge_reference_index(_LockedConnection())


def test_malformed_unhashable_supersession_is_left_for_typed_validation() -> None:
    payload = _payload()
    payload['superseded_by'] = ['not', 'a', 'reference']
    payload['invalid_at'] = '2026-09-01T00:00:00Z'

    scrubbed, changed = scrub_record_references(payload, {LINKED})

    assert scrubbed['superseded_by'] == ['not', 'a', 'reference']
    assert changed is True  # the valid linked-memory field was still scrubbed
