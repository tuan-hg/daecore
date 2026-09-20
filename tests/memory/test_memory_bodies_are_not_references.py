"""A memory body is exact user evidence, never a durable link.

The canonical ``content`` was always exempt from reference collection and
erasure scrubbing. Alternate phrasings and additive note text are the same
kind of exact user evidence. Treating one as structural would let a
``mem_`` token the user typed become a link the store believes in -- which
closure validation then refuses, or the reference index then records.
"""
from __future__ import annotations

import pytest

from daecore.memory.reference_cleanup import (
    ERASED_REFERENCE_TEXT,
    owned_record_references,
    scrub_event_fields,
    scrub_owned_references,
    scrub_record_fields,
    scrub_record_references,
)
from daecore.memory.schema import ALTERNATE_PHRASINGS_KEY

QUOTED = 'mem_' + 'a1' * 32
LINKED = 'mem_' + 'b2' * 32
ANNOTATION_LINK = 'mem_' + 'e5' * 32


def _payload() -> dict:
    return {
        'id': 'mem_' + 'c3' * 32,
        'incarnation_id': 'd4' * 32,
        'content': f'The body quotes {QUOTED} as plain text.',
        'linked_memory_ids': [LINKED],
        'metadata': {
            ALTERNATE_PHRASINGS_KEY: [f'A reworded body quoting {QUOTED} too.'],
            'annotations': [{
                'event_id': 'evt_' + 'f6' * 32,
                'content': f'An additive note quoting {QUOTED} verbatim.',
                'evidence_refs': [ANNOTATION_LINK],
                'client': 'test',
                'model': None,
                'at': '2026-09-01T00:00:00Z',
            }],
            'note': f'structural metadata naming {LINKED}',
        },
    }


def test_a_quoted_identity_in_any_body_is_not_a_durable_reference() -> None:
    assert owned_record_references(_payload()) == {LINKED, ANNOTATION_LINK}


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
    assert scrubbed['metadata']['annotations'][0]['evidence_refs'] == []
    assert ERASED_REFERENCE_TEXT in scrubbed['metadata']['note']


def test_payload_scrubbing_clears_the_whole_supersession_pair() -> None:
    payload = _payload()
    payload['superseded_by'] = LINKED
    payload['superseded_at'] = '2026-09-01T00:00:00Z'

    scrubbed, changed = scrub_record_references(payload, {LINKED})

    assert changed is True
    assert scrubbed['superseded_by'] is None
    assert scrubbed['superseded_at'] is None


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
    from daecore.memory.schema import TierMode
    from tests._helpers.records import make_record

    record = make_record(
        f'The body quotes {QUOTED} as plain text.',
        tier_mode=TierMode.PINNED_LONG,
        linked_memory_ids=[LINKED],
        tags=[LINKED, 'kept'],
        evidence={'cites': LINKED},
        metadata={
            ALTERNATE_PHRASINGS_KEY: [f'A reworded body quoting {QUOTED} too.'],
            'annotations': [{
                'event_id': 'evt_' + 'f6' * 32,
                'content': f'An additive note quoting {QUOTED} verbatim.',
                'evidence_refs': [ANNOTATION_LINK],
                'client': 'test',
                'model': None,
                'at': '2026-09-01T00:00:00Z',
            }],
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
    assert record.metadata['annotations'][0]['evidence_refs'] == []
    assert record.linked_memory_ids == []
    assert record.tags == ['kept']
    assert record.evidence == {}
    assert ERASED_REFERENCE_TEXT in record.metadata['note']
    assert scrub_record_fields(record, {LINKED, QUOTED, ANNOTATION_LINK}) is False


def test_an_event_is_scrubbed_in_reason_and_metadata_only() -> None:
    from daecore.memory.schema import MemoryEvent, MemoryEventType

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

    annotated = MemoryEvent(
        record_id='mem_' + 'c3' * 32,
        event_type=MemoryEventType.ANNOTATED,
        reason='annotation added',
        metadata={
            'content': f'An additive note quoting {QUOTED} verbatim.',
            'evidence_refs': [ANNOTATION_LINK],
            'client': 'test',
            'model': None,
            'session': None,
        },
    )
    assert scrub_event_fields(annotated, {QUOTED, ANNOTATION_LINK}) is True
    assert annotated.metadata['content'] == (
        f'An additive note quoting {QUOTED} verbatim.'
    )
    assert annotated.metadata['evidence_refs'] == []


def test_an_older_reference_projection_converges_to_the_body_policy(
    tmp_path,
    canonical_store_authority,
) -> None:
    """A quoted ID indexed by an older runtime is removed once, not forever."""

    from datetime import UTC, datetime

    from daecore.memory.schema import MemoryEvent, MemoryEventType, format_time
    from daecore.memory.sqlcipher_backend import (
        DURABLE_REFERENCE_INDEX_REVISION,
        SqlcipherBackend,
    )
    from tests._helpers.records import make_record

    memory_dir = tmp_path / 'memory'
    memory_dir.mkdir()
    key = b'r' * 32
    record = make_record('reference projection convergence')
    at = datetime(2026, 9, 1, tzinfo=UTC)
    event = MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.ANNOTATED,
        created_at=at,
        reason='annotation added',
        metadata={
            'content': f'An additive note quoting {QUOTED} verbatim.',
            'evidence_refs': [ANNOTATION_LINK],
            'client': 'test',
            'model': None,
            'session': None,
        },
    )
    record.metadata = {
        'annotations': [{
            'event_id': event.event_id,
            'content': event.metadata['content'],
            'evidence_refs': [ANNOTATION_LINK],
            'client': 'test',
            'model': None,
            'at': format_time(at),
        }],
    }
    backend = SqlcipherBackend(memory_dir, key)
    backend.commit_record_events([record], [event])
    conn = backend._connection()
    # Simulate an unstamped projection that indexed note text as a link.
    conn.executemany(
        'INSERT OR IGNORE INTO durable_reference_index('
        'owner_kind, owner_id, target_id) VALUES (?, ?, ?)',
        (
            ('record', record.id, QUOTED),
            ('event', event.event_id, QUOTED),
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
    from daecore.memory.backend_errors import MemoryStoreIntegrityError
    from daecore.memory.sqlcipher_backend import (
        DURABLE_REFERENCE_INDEX_REVISION,
        SqlcipherBackend,
    )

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
    from daecore.memory.backend_errors import MemoryStoreWriteError
    from daecore.memory.sqlcipher_backend import (
        DURABLE_REFERENCE_INDEX_REVISION,
        SqlcipherBackend,
    )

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
    payload['superseded_at'] = '2026-09-01T00:00:00Z'

    scrubbed, changed = scrub_record_references(payload, {LINKED})

    assert scrubbed['superseded_by'] == ['not', 'a', 'reference']
    assert changed is True  # the valid linked-memory field was still scrubbed
