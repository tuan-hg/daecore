"""Historical substitution keeps selected slots and reads retained canonical versions."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.as_of import HistoricalContextTooLarge, parse_as_of, resolve_selected_as_of
from daecore.memory.canonical.backend import SqlcipherBackend
from daecore.memory.canonical.errors import MemoryQueryChanged
from daecore.retrieval.context_composer import compose_context_bundle
from daecore.storage.index.search_atoms import exact_text_sha256
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.recall_packet import packaged
from tests._helpers.records import commit_test_records, make_record, source_id_fixture

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = datetime(2026, 3, 1, tzinfo=UTC)
T2 = datetime(2026, 6, 1, tzinfo=UTC)


@pytest.fixture
def backend(tmp_path):
    backend = SqlcipherBackend(tmp_path / 'memory', b'h' * 32)
    yield backend
    backend.close()


def _selected(record):
    return {'memory_id': record.id, 'kind': 'owned_memory', 'origin': 'authored',
            'channel': 'generated_memory', 'text': record.content,
            'search_text_id': exact_text_sha256(record.content),
            'provenance': [{'id': record.id, 'memory_id': record.id}], 'provenance_count': 1,
            'score': .9, 'rerank_score': .9, 'usefulness_probability': .9, 'selection_confident': True}


def _resolve(items, at, backend):
    return resolve_selected_as_of(tuple(items), at, lambda: SimpleNamespace(backend=backend))


@pytest.fixture
def thread(backend):
    head = make_record('stable release', created_at=T2)
    middle = make_record('beta release', created_at=T1, superseded_by=head.id, invalid_at=T2)
    first = make_record('alpha release', created_at=T0, superseded_by=middle.id, invalid_at=T1)
    commit_test_records(backend, [first, middle, head])
    return first, middle, head


@pytest.mark.parametrize('at,index', [(T0 - timedelta(seconds=1), None), (T0, 0),
                                     (T1 - timedelta(microseconds=1), 0), (T1, 1),
                                     (T2 - timedelta(microseconds=1), 1), (T2, 2)])
def test_history_uses_inclusive_creation_and_exclusive_supersession(backend, thread, at, index):
    selected = _selected(thread[-1])
    items, outside = _resolve([selected], at, backend)
    if index is None:
        assert items == ()
        assert outside == [{'reference': thread[-1].id, 'ranked_text_id': selected['search_text_id'], 'reason': 'out_of_period'}]
        return
    assert outside == []
    assert [item['memory_id'] for item in items] == [thread[index].id]
    assert items[0]['rank'] == 1 and items[0]['rank_inherited']
    assert items[0]['ranked_text_id'] == selected['search_text_id']
    assert items[0]['search_text_id'] == exact_text_sha256(thread[index].content)
    assert items[0]['usefulness_probability'] is None and items[0]['selection_confident'] is False
    assert 'score' not in items[0] and 'rerank_score' not in items[0]
    assert selected['score'] == .9


def test_long_chain_does_not_cut_off_old_history_or_decode_every_payload(backend, monkeypatch):
    count = 301
    from daecore.memory.records.contracts import memory_id

    records = [make_record(f'revision {i}', created_at=T0 + timedelta(seconds=i),
                           superseded_by=memory_id(f'revision {i+1}') if i < count-1 else None,
                           invalid_at=T0 + timedelta(seconds=i+1) if i < count-1 else None)
               for i in range(count)]
    commit_test_records(backend, records)
    decoded = []
    from daecore.memory.canonical import record_holds

    original = record_holds.decode_record

    def decode(record_id, payload):
        decoded.append(record_id)
        return original(record_id, payload)

    monkeypatch.setattr(record_holds, 'decode_record', decode)
    items, outside = _resolve([_selected(records[-1])], T0, backend)
    assert outside == []
    assert items[0]['memory_id'] == records[0].id
    assert decoded == [records[-1].id, records[0].id]


def test_merge_versions_share_one_inherited_slot_and_never_publish_hidden_full_bodies(backend, monkeypatch):
    head = make_record('merged current conclusion', created_at=T2)
    left = make_record('first branch ' * 900, created_at=T0, superseded_by=head.id, invalid_at=T2)
    right = make_record('second branch ' * 900, created_at=T0, superseded_by=head.id, invalid_at=T2)
    commit_test_records(backend, [head, left, right])
    items, outside = _resolve([_selected(head)], T1, backend)
    assert outside == [] and len(items) == 1
    assert {v['memory_id'] for v in items[0]['historical_versions']} == {left.id, right.id}
    monkeypatch.setattr('daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES', 12_000)
    bundle = compose_context_bundle('query', items, selection={'status': 'historical', 'depth': 1})
    assert bundle['budget']['evidence_bytes_used'] <= bundle['budget']['response_bytes'] == 12_000
    assert 'text' not in bundle['items'][0] and 'content' not in bundle['items'][0]
    for version in bundle['items'][0]['historical_versions']:
        assert 'text' not in version and 'content' not in version
        assert not version['excerpt_exact']


def test_a_merged_slot_shows_each_version_s_save_time_not_the_head_s(backend):
    head = make_record('merged current conclusion', created_at=T2)
    left = make_record('first branch', created_at=T0, superseded_by=head.id, invalid_at=T2)
    right = make_record('second branch', created_at=T0 + timedelta(hours=5), superseded_by=head.id, invalid_at=T2)
    commit_test_records(backend, [head, left, right])
    selected = {**_selected(head), 'created_at': head.created_at.isoformat(),
                'first_recorded_at': T0.isoformat()}
    items, _outside = _resolve([selected], T1, backend)
    slot = compose_context_bundle('query', items, selection={'status': 'historical', 'depth': 1})['items'][0]
    # The slot is a container: the head it came from was saved after the requested time.
    assert not {'recorded_at', 'first_recorded_at'} & slot['presentation'].keys()
    assert sorted(version['presentation']['recorded_at'] for version in slot['historical_versions']) == [
        '2026-01-01T00:00:00Z', '2026-01-01T05:00:00Z']


def test_large_merge_refuses_instead_of_silently_omitting_historical_versions(backend):
    head = make_record('current merged result', created_at=T2)
    priors = [make_record(f'branch {i}', created_at=T0, superseded_by=head.id, invalid_at=T2) for i in range(257)]
    commit_test_records(backend, [head, *priors])
    with pytest.raises(HistoricalContextTooLarge, match='timeline'):
        _resolve([_selected(head)], T1, backend)
    # Interrupted iteration closes its cursor/function and returns reader capacity.
    with backend.query_snapshot() as reader:
        assert reader.get_record(head.id).content == head.content


def test_current_head_retirement_refuses_stale_selected_evidence(backend, thread):
    head = thread[-1]
    selected = _selected(head)
    head.invalid_at = T2 + timedelta(days=1)
    commit_test_records(backend, [head])
    with pytest.raises(MemoryQueryChanged):
        _resolve([selected], T1, backend)


@pytest.mark.parametrize('corrupt_head', [False, True])
def test_corrupt_history_keeps_other_selected_evidence_and_reports_the_gap(backend, thread, corrupt_head):
    corrupt = thread[-1] if corrupt_head else thread[0]
    writer = backend._connection()
    writer.execute('UPDATE records SET payload=? WHERE id=?', ('{"content": false}', corrupt.id))
    writer.commit()
    healthy = make_record('healthy owned history', created_at=T0)
    commit_test_records(backend, [healthy])
    items, gaps = _resolve([_selected(thread[-1]), _selected(healthy)], T0, backend)
    assert [item['text'] for item in items] == ['healthy owned history']
    assert items[0]['rank'] == 2
    assert gaps == [{'reference': thread[-1].id, 'ranked_text_id': _selected(thread[-1])['search_text_id'],
                     'reason': 'memory_record_unreadable'}]
    assert writer.execute('SELECT count(*) FROM record_holds').fetchone()[0] == 0


@pytest.mark.parametrize('at', [T0, T1, T2])
def test_corpus_only_history_discloses_the_gap_without_opening_memory(at):
    item = {'memory_id': corp_ref('source'), 'chunk_id': corp_ref('source'),
            'channel': 'corpus', 'kind': 'source_projection', 'text': 'exact source'}
    def factory():
        pytest.fail('corpus-only history must not open a canonical store')
    items, outside = resolve_selected_as_of((item,), at, factory)
    assert items == () and outside[0]['reason'] == 'mirror_not_historical'
    assert outside[0]['reference'] == item['chunk_id']


def test_out_of_period_sidecar_does_not_renumber_surviving_slots(backend, thread):
    outside = {'memory_id': corp_ref('later'), 'chunk_id': corp_ref('later'),
               'channel': 'corpus', 'kind': 'source_projection', 'text': 'not yet written'}
    items, omitted = _resolve([outside, _selected(thread[-1])], T1, backend)
    assert len(omitted) == 1 and items[0]['rank'] == 2
    bundle = compose_context_bundle('query', items, selection={'status': 'historical', 'depth': 1})
    assert packaged(bundle)['items'][0]['rank'] == 2


@pytest.mark.parametrize('value', [None, '', 'garbage', '2026-02-30'])
def test_invalid_historical_timestamps_are_rejected(value):
    with pytest.raises(ValueError):
        parse_as_of(value)


def test_date_and_offset_parse_to_the_same_instant():
    assert parse_as_of('2026-03-01') == parse_as_of('2026-03-01T02:00:00+02:00')


def test_a_mirror_is_a_disclosed_gap_not_its_current_body_stamped_as_past(backend, monkeypatch):
    """An imported record reflects its source now, so it resolves no past.

    Re-sync rewrites a mirror's body under the same identity and retains no
    predecessor. Substituting it would hand back today's text carrying the
    date the path was first imported, which asserts a past this store never
    kept. The evidence is omitted and the omission is named.
    """
    from daecore.memory import consent as memory_consent

    monkeypatch.setattr(memory_consent, 'consent_state',
                        lambda: {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}})
    mirror = make_record('mirrored guidance as it reads today', created_at=T0,
                         origin='imported', origin_subtype='codex',
                         metadata={'_daecore_source_consent_key': 'imported:codex'})
    commit_test_records(backend, [mirror])
    item = {**_selected(mirror), 'kind': 'source_projection', 'origin': 'imported'}

    resolved, outside = _resolve([item], T1, backend)

    assert resolved == ()
    assert [gap['reason'] for gap in outside] == ['mirror_not_historical']
    assert outside[0]['reference'] == mirror.id


def test_a_coalesced_unreadable_memory_and_mirror_has_one_gap(backend, monkeypatch):
    monkeypatch.setattr('daecore.memory.consent.consent_state',
                        lambda: {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}})
    owned = make_record('unreadable owned passage', created_at=T0)
    mirror = make_record('mirrored passage', created_at=T0, origin='imported',
                         origin_subtype='codex',
                         metadata={'_daecore_source_consent_key': 'imported:codex'})
    commit_test_records(backend, [owned, mirror])
    connection = backend._connection()
    connection.execute('UPDATE records SET payload=? WHERE id=?', ('{}', owned.id))
    connection.commit()
    selected = _selected(owned)
    selected['provenance'].append({'memory_id': mirror.id})
    items, gaps = _resolve([selected], T0, backend)
    assert items == ()
    assert [gap['reason'] for gap in gaps] == ['memory_record_unreadable']


def test_a_coalesced_slot_keeps_healthy_history_and_discloses_an_unreadable_contributor(backend):
    healthy = make_record('retained owned passage', created_at=T0)
    damaged = make_record('unreadable owned passage', created_at=T0)
    commit_test_records(backend, [healthy, damaged])
    connection = backend._connection()
    connection.execute('UPDATE records SET payload=? WHERE id=?', ('{}', damaged.id))
    connection.commit()
    selected = _selected(healthy)
    selected['provenance'].append({'memory_id': damaged.id})

    items, gaps = _resolve([selected], T0, backend)

    assert len(items) == 1 and items[0]['memory_id'] == healthy.id
    assert items[0]['text'] == healthy.content
    assert [gap['reason'] for gap in gaps] == ['memory_record_unreadable']
