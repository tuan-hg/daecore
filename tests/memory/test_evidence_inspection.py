"""Evidence-inspection core: owned lineage, corpus occurrence, stale refusal."""
from __future__ import annotations

import re
import sqlite3
from types import SimpleNamespace

import pytest

from daecore.classifier.inputs import input_digest
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.evidence_inspection import (
    InspectionOptions,
    StaleEvidenceReference,
    inspect_evidence,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.coordinates import Origin
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import corp_ref, doc_ref
from tests._helpers.labels import CONTRACT, label, remember_labeled
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import append_historical_events, set_exact_record_state
from tests._helpers.records import make_record

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')


@pytest.fixture(autouse=True)
def staged_classifier(monkeypatch, configuration_authority):
    from daecore.classifier.installation import publish_installation

    publish_installation(True)
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)


def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return remember_labeled(store,
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    ).record


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


@pytest.fixture
def _index_conn(tmp_path):
    from daecore.storage.index import connections as _connections
    from daecore.storage.index import schema
    from daecore.storage.index.schema import digest_column

    connections = []

    def open_rows(rows):
        conn = _connections.open_db(tmp_path / f'index-{len(connections)}.db', encryption_key=b'x' * 32)
        connections.append(conn)
        # Inspection must report partially recorded metadata faithfully. These
        # tests isolate that read contract, including absent optional values;
        # the writer's complete projection constraints have separate coverage.
        # Text still crosses the real encrypted shared-payload boundary.
        conn.initialize_payloads()
        integer_columns = {'passage_ordinal', 'passage_count', 'created_at', 'updated_at', 'provisional'}
        digest_columns = {digest_column(name): name for name in schema.CHUNK_DIGEST_COLUMNS}
        columns = ','.join(
            f'{name} BLOB, {digest_columns[name]} TEXT GENERATED ALWAYS AS (lower(hex({name}))) VIRTUAL'
            if name in digest_columns else f'{name} {"INTEGER" if name in integer_columns else "TEXT"}'
            for name in schema.CHUNK_COLUMNS
        )
        conn.execute(f'CREATE TABLE chunks ({columns})')
        conn.execute(f'CREATE TABLE chunk_parents ({columns})')
        for original in rows:
            row = dict(original)
            content = row.pop('content')
            row['classifier_input_digest'] = input_digest(content)
            row['content_ref'] = conn.payloads.stage(content.encode('utf-8')).hex()
            row['content_length'] = len(content)
            for name in schema.CHUNK_DIGEST_COLUMNS:
                if name in row:
                    row[digest_column(name)] = bytes.fromhex(row.pop(name))
            columns = ', '.join(row)
            placeholders = ', '.join('?' * len(row))
            conn.execute(f'INSERT INTO chunks ({columns}) VALUES ({placeholders})', tuple(row.values()))
        conn.commit()
        return conn

    yield open_rows
    for conn in connections:
        conn.close()


def _append_audit_events(store, record_id, count):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    append_historical_events(store, [
        MemoryEvent(record_id, MemoryEventType.REINFORCED, reason=f'r{index}')
        for index in range(count)
    ])


def test_owned_memory_inspection_exposes_lineage_posteriors_and_events(tmp_path):
    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'inspectable memory', ['decision'])
    payload = inspect_evidence(record.id, store=store)

    assert payload['lane'] == 'owned_memory'
    assert payload['id'] == record.id
    assert payload['record']['id'] == record.id
    assert not {'tags', 'zone', 'code_anchors'} & payload['record'].keys()
    assert not {'memory_id', 'reference', 'kind', 'evidence_refs'} & payload['record'].keys()
    assert payload['record']['provenance'] == {}
    assert payload['record']['content'] == 'inspectable memory'
    assert payload['record']['facet_posteriors']['decision'] == pytest.approx(0.95)
    assert payload['record']['classifier_version'] == 'test-clf'
    assert payload['record']['tau_version'] == 'test-tau'
    # Lifecycle is its own typed block: a derived state plus the exact event
    # the deadline runs from, so the derivation is inspectable, not asserted.
    lifecycle = payload['lifecycle']
    assert 'tier_mode' not in lifecycle
    assert lifecycle['effective_tier'] == 'short'
    assert lifecycle['attention'] == 'active'
    assert lifecycle['basis_event_type'] == 'created'
    assert lifecycle['policy_id'] == 'owned-lifecycle'
    assert 'stored dormancy boundary' in lifecycle['attention_reason']
    assert 'short-term automatically' in lifecycle['tier_reason']
    # Promotion counts UTC days, whatever calendar shows the times.
    assert 'distinct UTC day(s)' in lifecycle['tier_reason']
    # The sentences name the fields holding their times, so every reader shows each time once, in its field.
    assert lifecycle['attention_reason'].endswith('(dormant_at)')
    assert lifecycle['basis_reason'] == 'latest qualifying lifecycle anchor is created (basis_event_at)'
    assert not any(re.search(r'\d{4}-\d{2}-\d{2}', lifecycle[key])
                   for key in ('attention_reason', 'tier_reason', 'basis_reason'))
    assert payload['delivered_queries'] == {
        'total': 0,
        'returned': 0,
        'truncated': False,
        'rows': [],
    }
    assert payload['read_facts']['current'] is True and 'correction' not in payload['read_facts']
    assert payload['events']['total'] >= 1
    assert any(
        event['event_type'] == 'created' for event in payload['events']['rows']
    )
    assert 'edges' not in payload


def test_dormant_inspection_reports_no_open_promotion_period(tmp_path):
    """A dormant record has no active period to count days in; the reason
    says what the next qualifying event does instead of quoting a count the
    revival would reset."""
    from datetime import UTC, datetime, timedelta

    store = MemoryStore(_config(tmp_path))
    record = store.remember(
        'a memory nobody recalled for forty days',
        now=datetime.now(UTC) - timedelta(days=40),
    ).record
    lifecycle = inspect_evidence(record.id, store=store)['lifecycle']
    assert lifecycle['attention'] == 'dormant'
    assert lifecycle['effective_tier'] == 'short'
    assert 'opens a new active period' in lifecycle['tier_reason']


@pytest.mark.usefixtures('canonical_store_authority')
def test_delivered_query_history_discloses_its_bounded_tail(store):
    from datetime import timedelta

    from daecore.memory.evidence_inspection import (
        _QUERY_OCCURRENCE_LIMIT,
    )
    from daecore.time_utils import format_time, utc_now

    base = utc_now() - timedelta(minutes=2)
    record = store.remember('retained query history', now=base).record
    total = _QUERY_OCCURRENCE_LIMIT + 7
    for index in range(total):
        at = base + timedelta(seconds=index)
        store.record_return(
            response_id=f'response-{index}',
            occurrence={'schema_version': 1, 'occurrence_id': f'occ_{index}',
                        'created_at': format_time(at)},
            links=[{'memory_id': record.id, 'revision_identity': record.correction_revision_identity,
                    'incarnation_id': record.incarnation_id, 'kind': 'owned_memory', 'final_rank': 1,
                    'score_kind': 'hybrid_fused', 'lifecycle_credit': True}], now=at,
        )

    payload = inspect_evidence(record.id, store=store)['delivered_queries']

    assert payload['total'] == _QUERY_OCCURRENCE_LIMIT + 7
    assert payload['returned'] == _QUERY_OCCURRENCE_LIMIT
    assert payload['truncated'] is True
    assert [row['occurrence_id'] for row in payload['rows']] == [f'occ_{index}' for index in range(total - 1, 6, -1)]
    assert all(row['final_rank'] == 1 for row in payload['rows'])


@pytest.mark.usefixtures('canonical_store_authority')
def test_owned_inspection_walks_supersession_chain_both_ways(tmp_path):
    from daecore.memory.correction import supersede_record

    store = MemoryStore(_config(tmp_path))
    original = _remember_typed(store, 'stale durable claim', ['decision'])
    winner = _remember_typed(store, 'current durable claim', ['decision'])
    result = supersede_record(
        store,
        original.id,
        CorrectionRequest(
            reason='corrected by test', author=MemoryAuthor(client='operator'),
            expected_revisions=reviewed_revisions(store, original.id, winner=winner),
        ), replacement=Replacement(winner),
    )
    assert result['mode'] == 'replace'

    winner_view = inspect_evidence(winner.id, store=store, options=InspectionOptions(include_bodies=True, lineage_after=0))
    assert winner_view['read_facts']['correction']['resolution'] == 'current'
    assert winner_view['lineage']['events'][0]['replaces'] == [original.id]
    assert winner_view['lineage']['complete'] is True
    assert winner_view['expanded_bodies'][original.id] == 'stale durable claim'
    participating = [entry for entry in winner_view['events']['rows'] if 'participant' in entry]
    assert [(entry['event_type'], entry['participant']) for entry in participating] == [
        ('correction_participant', {'operation_id': result['correction_id'], 'role': 'winner',
                                    'incarnation_id': winner.incarnation_id})]

    original_view = inspect_evidence(original.id, store=store)
    assert original_view['record']['current'] is False
    assert [entry['participant'] for entry in original_view['events']['rows'] if 'participant' in entry] == [
        {'operation_id': result['correction_id'], 'role': 'target', 'incarnation_id': original.incarnation_id}]
    assert original_view['read_facts']['correction']['replaced_by'] == winner.id
    assert original_view['read_facts']['correction']['current_id'] == winner.id


def test_inspection_is_read_only(tmp_path, canonical_store_authority):
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.records.contracts import ANNOTATIONS_KEY

    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'read only proof', ['constraint'])
    annotate_record(store, record.id, content='A separate note.', author=MemoryAuthor(client='test'),
        expected_revisions=reviewed_revisions(store, record.id),
    )
    before = store.get(record.id).to_dict()
    events_before = len(store.list_events())

    detail = inspect_evidence(record.id, store=store)
    assert [note['content'] for note in detail['annotations']['active']] == ['A separate note.']
    assert ANNOTATIONS_KEY not in detail['record']['metadata']

    assert store.get(record.id).to_dict() == before
    assert len(store.list_events()) == events_before


def test_events_paginate_through_an_opaque_continuation(tmp_path):
    """Pagination is an issued token, not caller-tunable offsets.

    A caller that could set its own limit/offset could ask for a page the
    surface never issued; the continuation is the only control, and an
    unrecognized one is refused rather than silently reset to the start.
    """
    from daecore.memory.evidence_inspection import (
        _EVENTS_PAGE_DEFAULT,
        InvalidContinuation,
    )
    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'paginated events', ['decision'])
    _append_audit_events(store, record.id, _EVENTS_PAGE_DEFAULT + 5)

    first = inspect_evidence(record.id, store=store)['events']
    assert first['total'] == _EVENTS_PAGE_DEFAULT + 6
    assert first['returned'] == _EVENTS_PAGE_DEFAULT
    assert first['continuation']

    second = inspect_evidence(record.id, store=store, options=InspectionOptions(cursor=first['continuation']))['events']
    assert second['returned'] == 6
    assert second['continuation'] is None
    first_ids = {row['event_id'] for row in first['rows']}
    assert first_ids.isdisjoint({row['event_id'] for row in second['rows']})

    with pytest.raises(InvalidContinuation):
        inspect_evidence(record.id, store=store, options=InspectionOptions(cursor='not-a-token'))


def test_a_continuation_is_bound_to_the_record_that_issued_it(tmp_path, _index_conn):
    """A token carries an offset into ONE record's event list.

    Replayed against a different record it would not fail — it would return
    that record's events from an unrelated position, reading as a complete
    page while silently omitting everything before the offset. The layout
    version is checked for the same reason: an unchecked version is not one.
    """
    import base64
    import json

    from daecore.memory.evidence_inspection import (
        _EVENTS_PAGE_DEFAULT,
        InvalidContinuation,
    )
    store = MemoryStore(_config(tmp_path))
    paged = _remember_typed(store, 'record with many events', ['decision'])
    other = _remember_typed(store, 'an unrelated record', ['decision'])
    _append_audit_events(store, paged.id, _EVENTS_PAGE_DEFAULT + 5)

    token = inspect_evidence(paged.id, store=store)['events']['continuation']
    assert token

    with pytest.raises(InvalidContinuation) as excinfo:
        inspect_evidence(other.id, store=store, options=InspectionOptions(cursor=token))
    assert paged.id in str(excinfo.value)

    # The issuing record still accepts it.
    assert inspect_evidence(paged.id, store=store, options=InspectionOptions(cursor=token))['events']['returned'] == 6

    def _encode(payload):
        raw = json.dumps(payload, sort_keys=True, separators=(',', ':'))
        return base64.urlsafe_b64encode(
            raw.encode('utf-8'),
        ).decode('ascii').rstrip('=')

    with pytest.raises(InvalidContinuation, match='different pagination layout'):
        inspect_evidence(paged.id, store=store, options=InspectionOptions(cursor=_encode(
            {'v': 99, 'reference': paged.id, 'events_offset': 10, 'classifier_installed': True},
        )))
    with pytest.raises(InvalidContinuation, match='different pagination layout'):
        inspect_evidence(paged.id, store=store, options=InspectionOptions(cursor=_encode(
            {'reference': paged.id, 'events_offset': 10, 'classifier_installed': True},
        )))

    # A source passage or document has no pages, so a token for one would be ignored without a word.
    passage = corp_ref('never-paged')
    conn = _index_conn([{'id': passage, 'content': 'A source occurrence.', 'source': 'docs', 'source_path': 'a.md'}])
    with pytest.raises(InvalidContinuation, match='not paginated'):
        inspect_evidence(passage, index_conn=conn, options=InspectionOptions(cursor=token))
    with pytest.raises(InvalidContinuation, match='document text'):
        inspect_evidence(doc_ref('never-paged'), index_conn=conn, options=InspectionOptions(cursor=token))


def test_mirrored_record_exposes_no_daecore_lineage(tmp_path, monkeypatch):
    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    store = MemoryStore(_config(tmp_path))
    source_path = tmp_path / 'codex' / 'memories'
    source_path.mkdir(parents=True)
    grant_install_sources([SimpleNamespace(
        kind='codex',
        consent_key='imported:codex',
        workspace_id=None,
        path=source_path,
        files=(),
        segment_key='',
    )])
    record = make_record(
        'imported mirror body',
        origin=Origin.IMPORTED,
        origin_subtype='codex',
        metadata={
            '_daecore_source_consent_key': 'imported:codex',
            '_daecore_source_id': consent_state()['imported:codex']['source_id'],
        },
    )
    set_exact_record_state(store, [record])

    payload = inspect_evidence(record.id, store=store)

    assert payload['lane'] == 'mirrored_memory'
    # Its source owns its history: no lineage, other wording or lifecycle is made up for it,
    # while the deliveries Daecore made of it are its own record.
    assert not {'lineage', 'lineage_note', 'lifecycle', 'expanded_bodies', 'other_wording'} & payload.keys()
    assert payload['delivered_queries'] == {'total': 0, 'returned': 0, 'truncated': False, 'rows': []}


def test_corpus_inspection_returns_exact_occurrence_and_context(_index_conn):
    target_id = corp_ref('chunk-a')
    sibling_id = corp_ref('chunk-b')
    conn = _index_conn([
        {
            'id': target_id, 'content': 'exact occurrence text',
            'source': 'docs', 'source_path': 'docs/a.md',
            'section_path': '## A', 'origin': 'declared',
            'passage_content_hash': 'a1' * 32, 'parent_id': None,
        },
        {
            'id': sibling_id, 'content': 'sibling section text',
            'source': 'docs', 'source_path': 'docs/a.md',
            'section_path': '## B', 'origin': 'declared', 'parent_id': None,
        },
    ])

    stored = label('decision', posteriors={'decision': .9}, classifier_version='clf-x', tau_version='tau-x')
    digest = input_digest('exact occurrence text')
    store = SimpleNamespace(get=lambda _: None, facet_labels=lambda digests, *, contract:
                            {digest: stored} if digest in digests and contract == CONTRACT else {})
    payload = inspect_evidence(target_id, index_conn=conn, store=store)

    assert payload['lane'] == 'source_projection'
    assert payload['id'] == target_id
    occurrence = payload['occurrence']
    assert occurrence['id'] == target_id
    assert not {'chunk_id', 'reference', 'kind'} & occurrence.keys()
    assert occurrence['content'] == 'exact occurrence text'
    assert occurrence['identities']['passage_content_hash'] == 'a1' * 32
    assert occurrence['facet_posteriors'] == {'decision': 0.9}
    assert payload['lineage'] is None
    sibling_ids = [s['id'] for s in payload['context']['siblings']]
    assert sibling_ids == [sibling_id]
    # A source projection has no Daecore lifecycle, chain, or delivery
    # history: absence is stated explicitly rather than fabricated.
    assert payload['lifecycle'] is None
    assert payload['delivered_queries'] is None
    assert 'the source owns any history' in payload['lineage_note']


@pytest.mark.parametrize(('epoch', 'first_seen', 'expected'), [
    (0, '1970-01-01T00:00:00.000000Z', '1970-01-01T00:00:00Z'),
    (1735689600, '2025-01-01T00:00:00.000000Z', '2025-01-01T00:00:00Z'),
    (None, None, None),
])
def test_corpus_inspection_exposes_its_times_as_iso_instants(_index_conn, epoch, first_seen, expected):
    # created_at is the row's epoch insert time; updated_at is when the
    # source's current revision was first seen, stored at fixed precision.
    record_id = corp_ref('epoch-metadata')
    conn = _index_conn([{'id': record_id, 'content': 'A source occurrence.', 'source': 'docs',
                        'source_path': 'dated.md', 'section_path': 'Dated', 'origin': 'declared',
                        'created_at': epoch, 'updated_at': first_seen}])
    occurrence = inspect_evidence(record_id, index_conn=conn)['occurrence']
    assert occurrence['created_at'] == occurrence['updated_at'] == expected


def test_corpus_inspection_discloses_snapshot_after_the_source_changes(tmp_path, _index_conn):
    path = tmp_path / 'source  document.md'
    indexed = 'The retry limit is three.'
    path.write_text(indexed, encoding='utf-8')
    record_id = corp_ref('source-handoff')
    conn = _index_conn([{'id': record_id, 'content': indexed, 'source': 'docs',
                        'source_path': str(path), 'section_path': 'Limits', 'origin': 'declared'}])
    path.write_text('The retry limit is five.', encoding='utf-8')

    payload = inspect_evidence(record_id, index_conn=conn)

    assert payload['occurrence']['content'] == indexed
    assert payload['occurrence']['source_path'] == str(path)
    assert path.read_text(encoding='utf-8') == 'The retry limit is five.'
    assert 'indexed snapshot, not a read of the current source' in payload['source_note']
    assert 'existing authority' in payload['source_note']
    assert 'unresolved conflict' in payload['source_note']


def test_corpus_inspection_hydrates_parent_and_passage_siblings(_index_conn):
    first_id = corp_ref('child-1')
    second_id = corp_ref('child-2')
    parent_id = corp_ref('parent-x')
    conn = _index_conn([
        {
            'id': first_id, 'content': 'passage one', 'source': 'docs',
            'source_path': 'docs/long.md', 'origin': 'declared',
            'parent_id': parent_id, 'passage_ordinal': 1,
        },
        {
            'id': second_id, 'content': 'passage two', 'source': 'docs',
            'source_path': 'docs/long.md', 'origin': 'declared',
            'parent_id': parent_id, 'passage_ordinal': 2,
        },
    ])
    conn.execute(
        'INSERT INTO chunk_parents (id, content_ref_bytes, content_length) VALUES (?, ?, ?)',
        (parent_id, conn.payloads.stage(b'the retained canonical parent body'), len('the retained canonical parent body')),
    )

    payload = inspect_evidence(first_id, index_conn=conn)

    assert payload['context']['parent'] == {'content': 'the retained canonical parent body',
                                            'recorded_at': None, 'time_basis': 'unknown'}
    assert [s['id'] for s in payload['context']['siblings']] == [second_id]
    # A retained section is context: no read opens it, so no reply names it.
    assert 'parent_id' not in payload['occurrence']


def test_cut_context_says_so_with_its_original_length(_index_conn):
    first_id, second_id, parent_id = corp_ref('cut-1'), corp_ref('cut-2'), corp_ref('cut-parent')
    sibling_text = 'sibling words ' * 40
    parent_text = 'parent words ' * 120
    conn = _index_conn([
        {'id': first_id, 'content': 'passage one', 'source': 'docs', 'source_path': 'docs/long.md',
         'origin': 'declared', 'parent_id': parent_id, 'passage_ordinal': 1},
        {'id': second_id, 'content': sibling_text, 'source': 'docs', 'source_path': 'docs/long.md',
         'origin': 'declared', 'parent_id': parent_id, 'passage_ordinal': 2},
    ])
    conn.execute(
        'INSERT INTO chunk_parents (id, content_ref_bytes, content_length) VALUES (?, ?, ?)',
        (parent_id, conn.payloads.stage(parent_text.encode()), len(parent_text)),
    )

    context = inspect_evidence(first_id, index_conn=conn)['context']

    assert context['parent'] == {'content': ('parent words ' * 92).rstrip(),
                                 'shortened': True, 'original_chars': len(parent_text),
                                 'recorded_at': None, 'time_basis': 'unknown'}
    (sibling,) = context['siblings']
    assert sibling['content'] == 'sibling words ' * 28 + 'sibling'
    assert (sibling['shortened'], sibling['original_chars']) == (True, len(sibling_text))
    assert sibling['recorded_at'] is None and sibling['time_basis'] == 'unknown'


@pytest.mark.parametrize('parented', [True, False])
def test_corpus_context_is_the_neighbourhood_not_the_document_opening(parented, _index_conn):
    """`context` means SURROUNDING context.

    Ordering by ordinal/rowid alone returns the document's first N chunks for
    every occurrence, so anything past position N gets unrelated front matter
    presented as its neighbours. A two-chunk fixture cannot catch that; this
    inspects the middle of a 40-passage document.
    """
    parent_id = corp_ref('parent-y')
    passage_ids = [corp_ref(f'p{i:02d}') for i in range(40)]
    rows = [
        {
            'id': passage_ids[i], 'content': f'passage number {i}',
            'source': 'docs', 'source_path': 'docs/long.md',
            'origin': 'declared', 'section_path': f'## s{i}',
            'passage_ordinal': i,
            **({'parent_id': parent_id} if parented else {}),
        }
        for i in range(40)
    ]
    conn = _index_conn(rows)
    conn.execute(
        'INSERT INTO chunk_parents (id, content_ref_bytes, content_length) VALUES (?, ?, ?)',
        (parent_id, conn.payloads.stage(b'the retained canonical parent body'), len('the retained canonical parent body')),
    )

    payload = inspect_evidence(passage_ids[30], index_conn=conn)
    siblings = [s['id'] for s in payload['context']['siblings']]

    assert siblings, 'the occurrence must carry surrounding context'
    # Centred on passage 30, never the document opening or the target itself.
    assert passage_ids[29] in siblings and passage_ids[31] in siblings
    assert passage_ids[0] not in siblings
    assert passage_ids[30] not in siblings
    # Bounded, and returned in reading order rather than distance order.
    assert len(siblings) <= 8
    positions = [passage_ids.index(reference) for reference in siblings]
    assert positions == sorted(positions)


@pytest.mark.parametrize('parented', [False, True])
def test_source_context_never_mixes_equal_paths_from_other_workspaces(parented, _index_conn):
    target, sibling, foreign = [corp_ref(name) for name in ('context-target', 'context-sibling', 'context-foreign')]
    rows = []
    for index, (reference, workspace) in enumerate(((target, 'a'), (foreign, 'b'), (sibling, 'a'))):
        rows.append({'id': reference, 'content': f'{workspace} passage {index}',
                     'source': 'docs', 'source_path': 'docs/same.md', 'workspace_id': workspace,
                     'source_uid': workspace.encode().hex() * 32, 'origin': 'declared', 'passage_ordinal': index,
                     **({'parent_id': corp_ref('same-parent')} if parented else {})})
    conn = _index_conn(rows)
    try:
        context = inspect_evidence(target, index_conn=conn)['context']
        assert [row['id'] for row in context['siblings']] == [sibling]
    finally:
        conn.close()


def test_stale_reference_fails_explicitly_without_substitution(tmp_path, _index_conn):
    store = MemoryStore(_config(tmp_path))
    _remember_typed(store, 'a very similar body', ['decision'])
    conn = _index_conn([
        {
            'id': corp_ref('chunk-live'), 'content': 'a very similar body',
            'source': 'docs', 'source_path': 'docs/a.md', 'origin': 'declared',
        },
    ])

    with pytest.raises(StaleEvidenceReference, match='run recall again'):
        inspect_evidence(corp_ref('chunk-replaced'), store=store, index_conn=conn)


def test_memory_projection_reference_resolves_to_the_store_record(tmp_path, _index_conn):
    from daecore.storage.index.chunk_projection import memory_chunk_id

    store = MemoryStore(_config(tmp_path))
    record = _remember_typed(store, 'projected memory body', ['decision'])
    # The projection row id comes from the production minter, so this pins the
    # shape memory_chunk_id actually writes rather than one it used to.
    projected_id = memory_chunk_id(record.id)
    conn = _index_conn([
        {
            'id': projected_id, 'content': 'projected memory body',
            'source': 'memory', 'source_path': f'memory://{record.id}',
            'origin': 'authored', 'memory_id': record.id,
        },
    ])

    payload = inspect_evidence(projected_id, store=store, index_conn=conn)

    assert payload['lane'] == 'owned_memory'
    assert payload['record']['id'] == record.id



def test_absent_inspection_hides_historical_classifier_events_without_erasing_them(tmp_path, monkeypatch):
    from contextlib import closing

    from daecore.memory import evidence_inspection
    from daecore.memory.evidence_inspection import InvalidContinuation
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent

    with closing(MemoryStore(_config(tmp_path))) as store:
        record = _remember_typed(store, 'The same text in both capability states.', ['decision'])
        append_historical_events(store, [
            MemoryEvent(record.id, MemoryEventType.CLASSIFIED, reason='historical classifier'),
            MemoryEvent(record.id, MemoryEventType.RESTAMPED, reason='historical restamp'),
            MemoryEvent(record.id, MemoryEventType.REINFORCED, reason='real retained history'),
        ])
        before = [event.to_dict() for event in store.subject_events_for_record(record.id)]
        monkeypatch.setattr(evidence_inspection, '_EVENTS_PAGE_DEFAULT', 2)
        full = inspect_evidence(record.id, store=store, options=InspectionOptions(classifier_installed=True))
        absent = inspect_evidence(record.id, store=store, options=InspectionOptions(classifier_installed=False))
        assert full['record']['content'] == absent['record']['content'] == record.content
        assert 'facet_posteriors' in full['record']
        assert not {'classification', 'content_types', 'facet_posteriors', 'classifier_version', 'tau_version'} & absent['record'].keys()
        assert {event['event_type'] for event in absent['events']['rows']} == {'created', 'reinforced'}
        assert absent['events']['total'] == 2
        assert [event.to_dict() for event in store.subject_events_for_record(record.id)] == before
        with pytest.raises(InvalidContinuation, match='available sections changed'):
            inspect_evidence(record.id, store=store, options=InspectionOptions(classifier_installed=False, cursor=full['events']['continuation']))


@pytest.mark.parametrize('hide', ['still_pending', 'another_saved_instance', 'not_consented'])
def test_a_successor_this_read_may_not_show_is_neither_named_nor_read(tmp_path, monkeypatch, hide):
    from dataclasses import replace

    from daecore.memory.correction import supersede_record
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    store = MemoryStore(_config(tmp_path))
    original = _remember_typed(store, 'stale durable claim', ['decision'])
    winner = _remember_typed(store, 'current durable claim', ['decision'])
    with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
        supersede_record(store, original.id, CorrectionRequest(
            reason='corrected by test',
            expected_revisions=reviewed_revisions(store, original.id, winner=winner),
        ), replacement=Replacement(winner))
    options = InspectionOptions(include_bodies=True)
    visible = inspect_evidence(original.id, store=store, options=options)
    assert visible['retirement']['replaced_by'] == winner.id
    assert winner.id in visible['expanded_bodies']

    if hide == 'still_pending':
        set_exact_record_state(store, [replace(store.get(winner.id), pending_winner_for=original.id)])
    elif hide == 'another_saved_instance':
        # The same words saved again: one id, but not the copy the correction named.
        # Stage the mismatched snapshot directly to exercise the reader's instance check.
        conn = store.database._connection()
        with conn:
            conn.execute("UPDATE records SET incarnation_id=?, payload=json_set(payload,'$.incarnation_id',?) WHERE id=?",
                         ('f' * 64, 'f' * 64, winner.id))
    else:
        monkeypatch.setattr('daecore.memory.policy.record_is_consented', lambda record, _consent: record.id != winner.id)

    hidden = inspect_evidence(original.id, store=store, options=options)
    assert 'replaced_by' not in hidden['retirement']
    assert winner.id not in hidden['expanded_bodies']


class _FailingNeighbours:
    """An index connection that cannot read the passages around one."""

    def __init__(self, conn, error):
        self._conn = conn
        self._error = error

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, sql, *args):
        if 'ORDER BY' in sql:
            raise self._error
        return self._conn.execute(sql, *args)


@pytest.mark.parametrize('code', [sqlite3.SQLITE_INTERRUPT, sqlite3.SQLITE_ERROR], ids=['interrupted', 'unreadable'])
def test_only_an_interrupted_context_read_stops_the_inspection(_index_conn, code):
    """Unknown context still shows the passage; an interruption is the request's deadline, not missing context."""
    record_id = corp_ref('surrounded')
    conn = _index_conn([{'id': record_id, 'content': 'A source occurrence.', 'source': 'docs', 'source_path': 'a.md'}])
    error = sqlite3.OperationalError('stopped')
    error.sqlite_errorcode = code
    failing = _FailingNeighbours(conn, error)
    if code == sqlite3.SQLITE_INTERRUPT:
        with pytest.raises(sqlite3.OperationalError):
            inspect_evidence(record_id, index_conn=failing)
    else:
        assert inspect_evidence(record_id, index_conn=failing)['context'] == {'unavailable': True}


def test_a_passage_shows_no_labels_without_a_classifier(_index_conn):
    record_id = corp_ref('unlabeled')
    conn = _index_conn([{'id': record_id, 'content': 'A source occurrence.', 'source': 'docs', 'source_path': 'a.md'}])
    options = InspectionOptions(classifier_installed=False)
    occurrence = inspect_evidence(record_id, index_conn=conn, options=options)['occurrence']
    assert not {'classification', 'content_types', 'facet_posteriors', 'classifier_version', 'tau_version'} & set(occurrence)
