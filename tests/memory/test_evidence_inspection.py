"""Evidence-inspection core: owned lineage, corpus occurrence, stale refusal."""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from daecore.memory.evidence_inspection import (
    StaleEvidenceReference,
    inspect_evidence,
)
from daecore.memory.store import MemoryStore

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')


def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _index_conn(rows):
    """Minimal current-projection chunks table for the corpus lane."""
    conn = sqlite3.connect(':memory:')
    conn.row_factory = sqlite3.Row
    conn.execute(
        'CREATE TABLE chunks ('
        ' id TEXT PRIMARY KEY, content TEXT, source TEXT, source_path TEXT,'
        ' section_path TEXT, title TEXT, origin TEXT, origin_subtype TEXT,'
        ' workspace_id TEXT, corpus_state TEXT, zone TEXT, corpus_date TEXT,'
        ' valid_at TEXT, invalid_at TEXT, content_type TEXT,'
        ' content_types TEXT, facet_posteriors TEXT, facet_confidence REAL,'
        ' classifier_version TEXT, tau_version TEXT, qrel_target_id TEXT,'
        ' source_uid TEXT, revision_occurrence_id TEXT,'
        ' content_revision_id TEXT, content_blob_id TEXT, atom_identity TEXT,'
        ' passage_content_hash TEXT, geometry_version TEXT, parent_id TEXT,'
        ' passage_ordinal INTEGER, passage_count INTEGER, memory_id TEXT)'
    )
    conn.execute('CREATE TABLE chunk_parents (id TEXT PRIMARY KEY, content TEXT)')
    for row in rows:
        columns = ', '.join(row)
        placeholders = ', '.join('?' * len(row))
        conn.execute(
            f'INSERT INTO chunks ({columns}) VALUES ({placeholders})',
            tuple(row.values()),
        )
    return conn


def test_owned_memory_inspection_exposes_lineage_posteriors_and_events(tmp_path):
    store = MemoryStore(_config(tmp_path))
    linked = _remember_typed(store, 'linked memory', ['mechanism'])
    record = _remember_typed(
        store, 'inspectable memory', ['decision'],
        tags=['ops'],
        linked_memory_ids=[linked.id],
        tier='long',
    )
    store.reinforce_edges([record.id, linked.id])

    payload = inspect_evidence(record.id, store=store)

    assert payload['lane'] == 'owned_memory'
    assert payload['record']['memory_id'] == record.id
    assert payload['record']['content'] == 'inspectable memory'
    assert payload['record']['facet_posteriors']['decision'] == pytest.approx(0.95)
    assert payload['record']['classifier_version'] == 'test-clf'
    assert payload['record']['tau_version'] == 'test-tau'
    assert payload['record']['tier'] == 'long'
    assert payload['record']['tier_pinned'] is True
    assert payload['record']['tier_derivation'] == 'pin'
    assert payload['lineage']['chain_head'] == record.id
    assert payload['events']['total'] >= 1
    assert any(
        event['event_type'] == 'created' for event in payload['events']['rows']
    )
    edge = payload['edges'][0]
    assert {edge['source_id'], edge['target_id']} == {record.id, linked.id}


@pytest.mark.usefixtures('canonical_store_authority')
def test_owned_inspection_walks_supersession_chain_both_ways(tmp_path):
    from daecore.memory.correction import supersede_record

    store = MemoryStore(_config(tmp_path))
    original = _remember_typed(store, 'stale durable claim', ['decision'])
    winner = _remember_typed(store, 'current durable claim', ['decision'])
    result = supersede_record(
        store,
        original.id,
        reason='corrected by test',
        winner=winner,
        runtime='operator',
    )
    assert result['mode'] == 'replace'

    winner_view = inspect_evidence(winner.id, store=store, include_bodies=True)
    assert winner_view['lineage']['chain_head'] == winner.id
    predecessor_ids = [
        prior['memory_id'] for prior in winner_view['lineage']['predecessors']
    ]
    assert predecessor_ids == [original.id]
    assert winner_view['expanded_bodies'][original.id] == 'stale durable claim'

    original_view = inspect_evidence(original.id, store=store)
    assert original_view['record']['current'] is False
    assert original_view['lineage']['superseded_by'] == winner.id
    assert original_view['lineage']['chain_head'] == winner.id


def test_inspection_is_read_only(tmp_path):
    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'read only proof', ['constraint'])
    before = store.get(record.id).to_dict()
    events_before = len(store.list_events())

    inspect_evidence(record.id, store=store)

    assert store.get(record.id).to_dict() == before
    assert len(store.list_events()) == events_before


def test_events_paginate_with_total(tmp_path):
    from daecore.memory.schema import MemoryEventType

    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'paginated events', ['decision'])
    for index in range(5):
        store.append_event_type(
            record.id, MemoryEventType.RECALLED, reason=f'r{index}',
        )

    page = inspect_evidence(
        record.id, store=store, events_limit=2, events_offset=1,
    )['events']
    assert page['total'] >= 6
    assert page['limit'] == 2
    assert page['offset'] == 1
    assert len(page['rows']) == 2


def test_mirrored_record_exposes_no_daecore_lineage(tmp_path):
    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(
        store, 'imported mirror body', ['observation'],
        producer_kind='native_import', producer_id='claude',
    )

    payload = inspect_evidence(record.id, store=store)

    assert payload['lane'] == 'mirrored_memory'
    assert payload['lineage'] is None
    assert 'source owns' in payload['lineage_note']


def test_corpus_inspection_returns_exact_occurrence_and_context():
    conn = _index_conn([
        {
            'id': 'chunk-a', 'content': 'exact occurrence text',
            'source': 'docs', 'source_path': 'docs/a.md',
            'section_path': '## A', 'origin': 'declared',
            'content_types': '["decision"]',
            'facet_posteriors': '{"decision": 0.9}',
            'classifier_version': 'clf-x', 'tau_version': 'tau-x',
            'passage_content_hash': 'hash-a', 'parent_id': None,
        },
        {
            'id': 'chunk-b', 'content': 'sibling section text',
            'source': 'docs', 'source_path': 'docs/a.md',
            'section_path': '## B', 'origin': 'declared', 'parent_id': None,
        },
    ])

    payload = inspect_evidence('chunk-a', index_conn=conn)

    assert payload['lane'] == 'corpus'
    occurrence = payload['occurrence']
    assert occurrence['content'] == 'exact occurrence text'
    assert occurrence['identities']['passage_content_hash'] == 'hash-a'
    assert occurrence['facet_posteriors'] == {'decision': 0.9}
    assert occurrence['standing'] == 'canonical'
    assert payload['lineage'] is None
    sibling_ids = [s['chunk_id'] for s in payload['context']['siblings']]
    assert sibling_ids == ['chunk-b']
    assert payload['retained_events'] is None


def test_corpus_inspection_hydrates_parent_and_passage_siblings():
    conn = _index_conn([
        {
            'id': 'child-1', 'content': 'passage one', 'source': 'docs',
            'source_path': 'docs/long.md', 'origin': 'declared',
            'parent_id': 'parent-x', 'passage_ordinal': 1,
        },
        {
            'id': 'child-2', 'content': 'passage two', 'source': 'docs',
            'source_path': 'docs/long.md', 'origin': 'declared',
            'parent_id': 'parent-x', 'passage_ordinal': 2,
        },
    ])
    conn.execute(
        'INSERT INTO chunk_parents (id, content) VALUES (?, ?)',
        ('parent-x', 'the retained canonical parent body'),
    )

    payload = inspect_evidence('child-1', index_conn=conn)

    assert payload['context']['parent_excerpt'].startswith('the retained')
    assert [s['chunk_id'] for s in payload['context']['siblings']] == ['child-2']


@pytest.mark.parametrize('parented', [True, False])
def test_corpus_context_is_the_neighbourhood_not_the_document_opening(parented):
    """`context` means SURROUNDING context.

    Ordering by ordinal/rowid alone returns the document's first N chunks for
    every occurrence, so anything past position N gets unrelated front matter
    presented as its neighbours. A two-chunk fixture cannot catch that; this
    inspects the middle of a 40-passage document.
    """
    rows = [
        {
            'id': f'p{i:02d}', 'content': f'passage number {i}',
            'source': 'docs', 'source_path': 'docs/long.md',
            'origin': 'declared', 'section_path': f'## s{i}',
            'passage_ordinal': i,
            **({'parent_id': 'parent-y'} if parented else {}),
        }
        for i in range(40)
    ]
    conn = _index_conn(rows)
    conn.execute(
        'INSERT INTO chunk_parents (id, content) VALUES (?, ?)',
        ('parent-y', 'the retained canonical parent body'),
    )

    payload = inspect_evidence('p30', index_conn=conn)
    siblings = [s['chunk_id'] for s in payload['context']['siblings']]

    assert siblings, 'the occurrence must carry surrounding context'
    # Centred on p30, never the document opening, and never the target itself.
    assert 'p29' in siblings and 'p31' in siblings
    assert 'p00' not in siblings
    assert 'p30' not in siblings
    # Bounded, and returned in reading order rather than distance order.
    assert len(siblings) <= 8
    assert siblings == sorted(siblings)


def test_stale_reference_fails_explicitly_without_substitution(tmp_path):
    store = MemoryStore(_config(tmp_path))
    _remember_typed(store, 'a very similar body', ['decision'])
    conn = _index_conn([
        {
            'id': 'chunk-live', 'content': 'a very similar body',
            'source': 'docs', 'source_path': 'docs/a.md', 'origin': 'declared',
        },
    ])

    with pytest.raises(StaleEvidenceReference, match='run recall again'):
        inspect_evidence('chunk-replaced', store=store, index_conn=conn)


def test_memory_projection_reference_resolves_to_the_store_record(tmp_path):
    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'projected memory body', ['decision'])
    conn = _index_conn([
        {
            'id': f'mem:{record.id}', 'content': 'projected memory body',
            'source': 'memory', 'source_path': f'memory://{record.id}',
            'origin': 'authored', 'memory_id': record.id,
        },
    ])

    payload = inspect_evidence(f'mem:{record.id}', store=store, index_conn=conn)

    assert payload['lane'] == 'owned_memory'
    assert payload['record']['memory_id'] == record.id
