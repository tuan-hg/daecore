"""Actual memory writes, caller provenance, and their recall visibility."""
from __future__ import annotations

import asyncio
import json
from contextlib import closing
from datetime import timedelta

import pytest

from daecore import paths
from daecore.memory.canonical.access_lock import StoreAccessBusyError
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.memory.records.coordinates import Attention
from daecore.memory.records.lifecycle import TierMode
from daecore.server.lifecycle import get_context
from daecore.server.tools import memory, recall
from daecore.storage.index import chunk_projection, connections
from daecore.time_utils import format_seconds, utc_now
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.mcp_context import request_context
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.replies import shown_packet
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server, text_of


@pytest.fixture(autouse=True)
def server():
    application, _ = configured_server(_BASIC_TOML)
    return application


def write(content, name='claude-code'):
    ctx, _ = request_context(name)
    return shown_packet(memory.remember(content, model='claude-test', ctx=ctx))


def test_remember_is_registered_and_describes_the_current_contract(server):
    (served,) = [tool for tool in asyncio.run(server.mcp.list_tools()) if tool.name == 'remember']
    description = ' '.join(served.description.split())
    assert 'Recall preserves selected passages' in description
    assert 'One decision or finding per call' in description
    assert '1,200' not in description


def test_one_store_belongs_to_the_active_serving_home():
    serving = get_context()
    store = serving.memory_store()
    assert store is serving.memory_store()
    assert store.backend.memory_dir == paths.home() / 'projects' / 'default'


@pytest.mark.parametrize('name,subtype', [('Claude Code', 'claude-code'), ('Codex CLI', 'codex-cli')])
def test_remember_creates_an_active_auto_record_with_request_provenance(name, subtype):
    packet = write('A durable observation with known authorship.', name)
    assert packet['ok'] and packet['outcome'] == 'created'
    assert packet['id'].startswith('mem_')
    assert 'lifecycle' not in packet and 'classification' not in packet
    records = get_context().memory_store().list_records()
    assert len(records) == 1
    record = records[0]
    assert record.tier_mode is TierMode.AUTO and record.attention_state() is Attention.ACTIVE
    assert record.dormant_at is not None
    assert (record.origin.value, record.origin_subtype) == ('authored', subtype)


def test_content_above_the_real_ceiling_is_refused_without_a_write():
    from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES

    packet = write('x' * (MAX_MEMORY_CONTENT_BYTES + 1))
    assert not packet['ok'] and packet['code'] == 'action_preflight.invalid_content'
    assert 'memory content limit' in packet['error']
    assert get_context().memory_store().list_records(include_inactive=True) == []


def test_success_is_compact_and_leaves_pending_classification_unmentioned():
    packet = write('A coherent decision ' * 80, 'Codex CLI')
    assert packet['outcome'] == 'created'
    body = json.dumps(packet)
    assert 'classification_pending' not in body and 'reclassify' not in body
    store = get_context().memory_store()
    assert store.backend.has_pending_classification(stored(store, packet['id']))
    for absent in ('lifecycle', 'classification', 'async', 'WAL', 'recall shows the first', 'length:'):
        assert absent not in packet
    assert 'recall shows the first' not in body and 'length:' not in body


def test_projection_wakeup_failure_keeps_the_successful_write(monkeypatch):
    def fail(_drainer):
        raise RuntimeError('wake failed')
    monkeypatch.setattr(OutboxDrainer, 'notify', fail)
    packet = write('A durable write survives a missed worker wakeup.', 'codex-cli')
    assert packet['ok'] and packet['outcome'] == 'created'
    assert 'projection_wakeup_deferred' in json.dumps(packet)
    assert len(get_context().memory_store().list_records()) == 1


def test_similarity_notice_names_the_match_while_saving_the_new_text():
    store = get_context().memory_store()
    kept = store.remember('the existing memory text', content_types=['observation']).record
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda _content: [(kept.id, 0.99)])
    packet = write('An alternate phrasing of the existing memory.')
    assert packet['outcome'] == 'created'
    body = json.dumps(packet)
    assert body.count(shown(kept.id)) == 2, 'the notice and the neighbor list each name the match once'
    assert packet['neighbors'] == [{'id': shown(kept.id), 'closeness': 0.99,
                                    'recorded_at': format_seconds(kept.created_at),
                                    'excerpt': 'the existing memory text'}]
    assert 'Saved separately' in body and 'Inspect' in body
    assert 'merge' in body and 'supersede' in body and 'length:' not in body
    assert len(store.list_records()) == 2
    assert packet['id'] != shown(kept.id)
    events_before = store.list_events()
    replay = write('An alternate phrasing of the existing memory.')
    assert replay['id'] == packet['id'] and replay['outcome'] == 'created'
    # Retry history keeps committed facts, not the suggestion; neighbors are read
    # again, without the closeness only the original comparison measured.
    assert 'notices' not in replay
    assert replay['neighbors'] == [{key: value for key, value in item.items() if key != 'closeness'}
                                   for item in packet['neighbors']]
    assert replay['retry']['replayed'] is True
    assert store.list_events() == events_before


def test_a_retried_save_returns_its_neighbors_as_they_stand_now():
    from daecore.server.tools import correction

    store = get_context().memory_store()
    kept = store.remember('the neighbor that stays current', content_types=['observation']).record
    gone = store.remember('the neighbor that is withdrawn later', content_types=['observation']).record
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda _content: [(kept.id, 0.6), (gone.id, 0.5)])
    packet = write('A new memory beside two older ones.')
    assert [item['id'] for item in packet['neighbors']] == [shown(kept.id), shown(gone.id)]
    assert 'similar_memory' not in json.dumps(packet.get('notices', [])), 'candidates, not a duplicate notice'

    ctx, _ = request_context('claude-code')
    retired = shown_packet(correction.supersede_memory(
        target_memory_id=gone.id, correction_reason='Withdrawn.', model='claude-test', ctx=ctx))
    assert retired['outcome'] == 'retired'
    replay = write('A new memory beside two older ones.')
    # The save itself is unchanged; only the candidates are read as they are now.
    assert replay['retry'] == {'replayed': True, 'result_availability': 'unchanged'}
    assert [item['id'] for item in replay['neighbors']] == [shown(kept.id)]


@pytest.mark.parametrize('failure', [
    OSError('timed out waiting for memory store lock'),
    OSError('disk write failed'),
    StoreAccessBusyError('store replacement owns the lease'),
])
def test_unpersisted_write_errors_cannot_claim_success(monkeypatch, failure):
    store = get_context().memory_store()
    def fail(*_args, **_kwargs):
        raise failure
    monkeypatch.setattr(store, 'remember', fail)
    packet = write('An unpersisted write must be reported.')
    assert not packet['ok']
    body = json.dumps(packet)
    assert str(failure) in body and 'memory write was not persisted' in body
    assert store.list_records() == []


@pytest.mark.parametrize('dormant', [False, True])
def test_explicit_recall_finds_current_memory_without_granting_credit(monkeypatch, dormant):
    from daecore.memory.index_projection import record_to_chunk

    serving = get_context()
    store = serving.memory_store()
    record = store.remember('circuit breaker timeout retry policy zebra', content_types=['observation']).record
    if dormant:
        record.dormant_at = utc_now() - timedelta(days=1)
        set_exact_record_state(store, [record])
        assert store.get(record.id).attention_state() is Attention.DORMANT
    before = store.get(record.id)
    base = serving.config().index_path
    create_index(base)
    with closing(connections.open_db(base)) as conn:
        chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(before), embedding=[0.0] * 768, now_epoch=1)
        conn.commit()
    def unavailable(_query):
        raise RuntimeError('embedding unavailable')
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving, 'embed', unavailable)
    for query in ('circuit breaker timeout', 'retry policy zebra'):
        body = text_of(recall.recall(query, workspaces='all'))
        assert shown(record.id) in body and before.content in body
    after = store.get(record.id)
    assert (after.dormant_at, after.dormancy_basis_event_id, after.auto_long_until) == (
        before.dormant_at, before.dormancy_basis_event_id, before.auto_long_until,
    )


def test_recall_serves_a_memory_whose_classification_is_pending_without_running_it(monkeypatch):
    """A fresh write is recalled at once, labelled as unknown rather than as
    lacking the role; recall neither loads a classifier nor waits for one."""
    from daecore.inference.roles import classifier as classifier_module
    from daecore.memory import write_classifier
    from daecore.memory.index_projection import record_to_chunk

    classifier_calls = []
    get_classifier = write_classifier.get_write_classifier

    def observed_get_classifier():
        classifier_calls.append('classifier getter')
        return get_classifier()

    def no_model(*_args, **_kwargs):
        # The write-classifier loader catches ordinary exceptions. Record the
        # attempt and assert afterward so fail-soft behavior cannot hide it.
        classifier_calls.append('classifier loader')
        raise AssertionError('recall must not load or run the classifier')

    monkeypatch.setattr(classifier_module, 'load_default', no_model)
    monkeypatch.setattr(write_classifier, 'get_write_classifier', observed_get_classifier)
    # Suppressing notify leaves the periodic poll active. This test owns the
    # pending stage, so prevent the worker from starting before opening memory.
    monkeypatch.setattr(OutboxDrainer, 'start', lambda _drainer: None)
    serving = get_context()
    store = serving.memory_store()
    packet = write('We chose nightly cache rebuilds to bound restore time.', 'codex-cli')
    record = store.get(stored(store, packet['id']))
    assert store.backend.has_pending_classification(record.id) and record.classifier_version is None
    base = serving.config().index_path
    create_index(base)
    with closing(connections.open_db(base)) as conn:
        chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=[0.0] * 768, now_epoch=1)
        conn.commit()
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving, 'embed', lambda _query: (_ for _ in ()).throw(RuntimeError('no embedder')))
    body = shown_packet(recall.recall('nightly cache rebuilds', focus='decision', workspaces='all'))
    (item,) = [entry for entry in body['items'] if entry['id'] == packet['id']]
    assert item['roles'] is None and 'focus_strength' not in item
    assert classifier_calls == []
    assert store.backend.has_pending_classification(record.id)


@pytest.mark.parametrize('operation', ['remember', 'annotate', 'citations', 'supersede', 'merge', 'revert'])
@pytest.mark.usefixtures('canonical_store_authority')
def test_local_write_clock_refusal_is_explicit_and_leaves_no_partial_records(operation):
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.citations import citations_revision_for
    from daecore.server.tools import correction

    store = get_context().memory_store()
    future = utc_now() + timedelta(hours=1)
    target = store.remember('A claim written under a future clock.', now=future).record
    peer = store.remember('An independent retained claim.', now=future).record
    kwargs = {'model': 'test-model'}
    if operation == 'remember':
        tool, kwargs = memory.remember, {**kwargs, 'content': target.content}
    elif operation == 'annotate':
        tool, kwargs = correction.annotate_memory, {**kwargs, 'target_memory_id': target.id, 'content': 'A note.'}
    elif operation == 'citations':
        tool, kwargs = memory.update_citations, {**kwargs, 'id': target.id,
            'citations_revision': citations_revision_for(target), 'add': [{'target_id': peer.id}]}
    elif operation == 'supersede':
        tool, kwargs = correction.supersede_memory, {**kwargs, 'target_memory_id': target.id,
            'correction_reason': 'Replace.', 'new_content': 'The corrected claim.'}
    elif operation == 'merge':
        tool, kwargs = correction.merge_memories, {**kwargs, 'target_memory_ids': [target.id, peer.id],
            'correction_reason': 'Consolidate.', 'new_content': 'A combined claim.'}
    else:
        result = supersede_record(store, target.id, reason='Retire.', now=future)
        tool, kwargs = correction.revert_correction, {**kwargs, 'correction_id': result['correction_id']}
    before = [record.to_dict() for record in store.list_records()], len(store.list_events())
    result = shown_packet(tool(**kwargs))
    assert not result['ok'] and result['outcome'] == 'refused' and result['code'] == 'write_time_before_state'
    assert result['retryable'] is False
    assert ([record.to_dict() for record in store.list_records()], len(store.list_events())) == before


@pytest.mark.parametrize('operation', ['supersede', 'merge'])
@pytest.mark.usefixtures('canonical_store_authority')
def test_replacement_classification_cannot_start_before_the_final_commit(monkeypatch, operation):
    from daecore.server.tools import correction
    from tests._helpers.classification import FakeClassifier

    store = get_context().memory_store()
    target = store.remember('The original observation.').record
    peer = store.remember('Another observation.').record
    remember = store.remember

    def remember_then_check_worker(*args, **kwargs):
        result = remember(*args, **kwargs)
        # The former gap between mint and correction is now one uncommitted
        # transaction. The actual worker has its own connection and cannot
        # observe or classify that replacement until the outcome commits.
        with closing(store.backend.projection_worker_backend()) as worker:
            assert worker.get_record(result.record.id) is None
            assert result.record.id not in {item.record_id for item in worker.pending_projection()}
        return result

    monkeypatch.setattr(store, 'remember', remember_then_check_worker)
    kwargs = {'model': 'test-model', 'correction_reason': 'Correct the observations.',
              'new_content': 'A corrected observation.'}
    if operation == 'supersede':
        result = correction.supersede_memory(target_memory_id=target.id, **kwargs)
    else:
        result = correction.merge_memories(target_memory_ids=[target.id, peer.id], **kwargs)
    packet = shown_packet(result)
    assert packet['ok'], packet
    winner = stored(store, packet['id'])
    assert store.get(winner).is_current
    assert not store.get(target.id).is_current
    stage = next(item for item in store.backend.pending_projection()
                 if item.record_id == winner and item.op == 'classify')
    record = store.get(winner)
    assert store.complete_classification(stage, FakeClassifier().classify(record.content)) == 'stamped'


def test_neighbors_are_compact_with_closeness_and_openings_cut_at_a_word():
    store = get_context().memory_store()
    long_text = ('The retry budget for the payment gateway was set to three attempts after the '
                 'October incident review showed duplicate charges at five.')
    near = store.remember(long_text, content_types=['observation']).record
    far = store.remember('Payments retry with jitter.', content_types=['observation']).record
    store.configure_similar_memory_probe(threshold=0.94, probe=lambda _content: [(near.id, 0.8312), (far.id, 0.4)])
    packet = write('The payment gateway retries three times.')
    near_item, far_item = packet['neighbors']
    assert (near_item['closeness'], far_item['closeness']) == (0.83, 0.4)
    assert near_item['excerpt'].endswith('…') and len(near_item['excerpt']) <= 80
    assert long_text.startswith(near_item['excerpt'][:-1]) and long_text[len(near_item['excerpt']) - 1] == ' '
    assert far_item['excerpt'] == 'Payments retry with jitter.'
    assert len(json.dumps(packet['neighbors'], ensure_ascii=False, separators=(',', ':')).encode()) < 400
