"""Actual memory writes, caller provenance, and their recall visibility."""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import closing
from datetime import timedelta

import pytest

from daecore import paths
from daecore.memory.canonical.access_lock import StoreAccessBusyError
from daecore.memory.canonical.errors import MemoryStoreLockTimeout
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.projection_outbox import OutboxDrainer
from daecore.server.lifecycle import get_context
from daecore.server.packets import NEIGHBOR_EXCERPT_BYTES
from daecore.server.tools import memory, recall
from daecore.storage.index import chunk_projection, connections
from daecore.time_utils import utc_now
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.mcp_context import request_context
from tests._helpers.memory_revisions import (
    correction_arguments,
    reviewed_revisions,
    tool_revision_arguments,
)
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
    content = ' '.join(served.input_schema['properties']['content']['description'].split())
    assert 'Recall preserves selected passages' in description
    # The argument that takes the text says how much one call saves.
    assert 'One fact or decision per call' in content
    assert '1,200' not in description


def test_one_store_belongs_to_the_active_serving_home():
    serving = get_context()
    store = serving.memory_store()
    assert store is serving.memory_store()
    assert store.database.memory_dir == paths.home() / 'projects' / 'default'


@pytest.mark.parametrize('name,subtype', [('Claude Code', 'claude-code'), ('Codex CLI', 'codex-cli')])
def test_remember_creates_a_record_with_request_provenance(name, subtype):
    packet = write('A durable observation with known authorship.', name)
    assert packet['ok'] and packet['outcome'] == 'created'
    assert packet['id'].startswith('mem_')
    assert 'lifecycle' not in packet and 'classification' not in packet
    records = get_context().memory_store().list_records()
    assert len(records) == 1
    record = records[0]
    assert (record.origin.value, record.origin_subtype) == ('authored', subtype)


def test_new_text_over_one_passage_is_refused_with_its_tokens_and_without_a_write():
    # The offline test counter takes one token per short word; the embedding prefix takes six.
    packet = write('word ' * 1019)
    assert not packet['ok'] and packet['code'] == 'invalid_request'
    assert 'memory content is 1025 tokens and exceeds the 1024-token limit' in packet['error']
    assert get_context().memory_store().list_records(include_inactive=True) == []
    assert write('word ' * 1018)['ok']


def test_saving_the_text_of_a_larger_memory_again_is_no_new_text():
    # Saved before the limit, through the store's own ceiling.
    larger = 'The archive layout is described here. ' + 'word ' * 1100
    record = get_context().memory_store().remember(larger).record

    packet = write(larger)

    assert packet['ok'] and packet['outcome'] == 'reaffirmed' and packet['id'] == shown(record.id)


def test_text_an_unfinished_correction_holds_is_refused_with_its_own_code():
    """The wording of a replacement another correction has not finished yet is not the caller's error."""
    store = get_context().memory_store()
    target = store.remember('The proxy listens on port 8080.').record
    store.remember('The proxy listens on port 9090.', _pending_winner_for=target.id)

    packet = write('The proxy listens on port 9090.')

    assert (packet['outcome'], packet['code']) == ('refused', 'pending_correction_collision'), packet
    assert 'finish that correction or use different content' in packet['error']


def test_success_is_compact_and_says_nothing_about_classification():
    packet = write('A coherent decision ' * 80, 'Codex CLI')
    assert packet['outcome'] == 'created'
    body = json.dumps(packet)
    assert 'classification' not in body and 'reclassify' not in body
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


def related_to(monkeypatch, *found):
    """Make the serving lifetime's similarity probe find ``found``, as ``(memory_id, cosine)`` pairs, in an
    index that flags none of their citations."""
    monkeypatch.setattr(get_context(), 'probe_similar_memory', lambda _content, *, limit, on_ready: list(found))
    monkeypatch.setattr('daecore.server.reads.links.read_support', lambda _references, _revisions, **_options: ({}, {}))


def test_a_near_duplicate_is_marked_in_the_list_while_the_new_text_is_saved(monkeypatch):
    from daecore.time_utils import calendar

    store = get_context().memory_store()
    kept = store.remember('the existing memory text').record
    related_to(monkeypatch, (kept.id, 0.99))
    packet = write('An alternate phrasing of the existing memory.')
    assert packet['outcome'] == 'created'
    assert json.dumps(packet).count(shown(kept.id)) == 1, 'the list names the match once; no notice repeats it'
    assert packet['neighbors'] == [{'id': shown(kept.id), 'closeness': 0.99, 'near_duplicate': True,
                                    'memory_revision': store.observe(kept.id).memory_revision,
                                    'recorded_at': calendar().show(kept.created_at),
                                    'content': 'the existing memory text'}]
    # This test's home is no registered workspace; no notice repeats the match.
    assert [notice['code'] for notice in packet['notices']] == ['workspace_unattributed']
    assert len(store.list_records()) == 2
    assert packet['id'] != shown(kept.id)
    events_before = store.list_events()
    replay = write('An alternate phrasing of the existing memory.')
    assert replay['id'] == packet['id'] and replay['outcome'] == 'created'
    # Retry history keeps the committed facts; the list is looked up again as memory reads now.
    assert 'notices' not in replay and replay['neighbors'] == packet['neighbors']
    assert replay['retry']['replayed'] is True
    assert store.list_events() == events_before


def test_a_retried_save_returns_its_neighbors_as_they_stand_now(monkeypatch):
    from daecore.server.tools import correction

    store = get_context().memory_store()
    kept = store.remember('the neighbor that stays current').record
    gone = store.remember('the neighbor that is withdrawn later').record
    related_to(monkeypatch, (kept.id, 0.6), (gone.id, 0.5))
    packet = write('A new memory beside two older ones.')
    assert [item['id'] for item in packet['neighbors']] == [shown(kept.id), shown(gone.id)]

    ctx, _ = request_context('claude-code')
    retired = shown_packet(correction.correct_memory(
        operation='retire', correction_reason='Withdrawn.', model='claude-test', ctx=ctx,
        **correction_arguments(gone.id),
    ))
    assert retired['outcome'] == 'retired'
    replay = write('A new memory beside two older ones.')
    # The save itself is unchanged; only the candidates are read as they are now.
    assert replay['retry'] == {'replayed': True, 'result_availability': 'unchanged'}
    assert [item['id'] for item in replay['neighbors']] == [shown(kept.id)]


@pytest.mark.parametrize('replacement', [None, 'The corrected fact.'])
def test_changed_save_replay_explains_current_state_and_does_not_write(replacement):
    from daecore.server.tools import correction

    original = write('A fact to correct after the response was lost.')
    store = get_context().memory_store()
    changed = shown_packet(correction.correct_memory(
        operation='retire' if replacement is None else 'replace', new_content=replacement,
        correction_reason='The source corrected this fact.', model='claude-test',
        **correction_arguments(original['id'], replacement),
    ))
    assert changed['ok'], changed
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()
    replay = write('A fact to correct after the response was lost.')
    assert replay['outcome'] == original['outcome'] and replay['id'] == original['id']
    retry = replay['retry']
    assert retry['replayed'] and retry['result_availability'] == 'changed'
    assert 'succeeded earlier' in retry['message'] and 'wrote nothing' in retry['message']
    (current,) = retry['current']
    assert current['id'] == original['id'] and current['state'] == 'retired'
    assert current['correction_id'] == changed['correction_id']
    assert current['reason'] == 'The source corrected this fact.'
    if replacement:
        assert current['replaced_by'] == changed['id']
    assert 'revert' in retry['message'].lower() and 'inspect' in retry['message'].lower()
    assert 'materially different statement' in retry['message'] and 'reword' not in json.dumps(replay).lower()
    assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


def test_changed_replay_does_not_blame_a_correction_for_an_annotation():
    from daecore.server.tools import annotation

    original = write('A fact with later context.')
    annotated = shown_packet(annotation.annotate_memory(
        id=original['id'], content='Additional context.', model='claude-test',
        **tool_revision_arguments(original['id']),
    ))
    assert annotated['ok'], annotated
    replay = write('A fact with later context.')
    assert replay['retry']['result_availability'] == 'changed'
    (current,) = replay['retry']['current']
    assert current == {'id': original['id'], 'state': 'current', 'memory_revision': annotated['memory_revision']}
    assert 'correction' not in replay['retry']['message'].lower()


def test_changed_replay_does_not_blame_a_retirement_already_in_the_original_result():
    from daecore.server.tools import annotation, correction

    original = write('A retirement whose later change is only metadata.')
    noted = shown_packet(annotation.annotate_memory(
        id=original['id'], content='Context added before retirement.', model='claude-test',
        **tool_revision_arguments(original['id']),
    ))
    assert noted['ok'], noted
    arguments = dict(operation='retire', correction_reason='Withdraw this claim.', model='claude-test',
                     targets=[{'id': original['id'], 'memory_revision': noted['memory_revision']}])
    retired = shown_packet(correction.correct_memory(**arguments))
    assert retired['ok'], retired
    # The one change a retired memory still takes: withdrawing a note it keeps.
    withdrawn = shown_packet(annotation.annotate_memory(
        id=original['id'], operation='withdraw', note_id=noted['note_id'], model='claude-test',
        **tool_revision_arguments(original['id']),
    ))
    assert withdrawn['ok'], withdrawn
    replay = shown_packet(correction.correct_memory(**arguments))
    assert replay['retry']['result_availability'] == 'changed'
    assert replay['retry']['current'] == [{'id': original['id'], 'state': 'retired',
                                         'memory_revision': withdrawn['memory_revision']}]
    assert 'correction' not in replay['retry']['message'].lower()


@pytest.mark.parametrize('merge', [False, True])
def test_changed_replay_names_a_correction_that_reused_its_still_current_winner(merge):
    from daecore.server.tools import correction

    body = 'An existing winner reused by a later correction.'
    original = write(body)
    first = write('A first earlier version of the winner.')
    arguments = dict(correction_reason='Use the already saved winner.', model='claude-test',
                     replacement={'id': original['id'], 'memory_revision': original['memory_revision']})
    if merge:
        second = write('A second earlier version of the winner.')
        changed = shown_packet(correction.correct_memory(operation='merge', **arguments,
            **correction_arguments([first['id'], second['id']]),
        ))
    else:
        changed = shown_packet(correction.correct_memory(operation='replace', **arguments,
                                                         **correction_arguments(first['id'])))
    assert changed['ok'] and changed['id'] == original['id'], changed
    (current,) = write(body)['retry']['current']
    assert current['state'] == 'current'
    assert current['correction_id'] == changed['correction_id']
    assert current['reason'] == arguments['correction_reason']
    undone = shown_packet(correction.revert_correction(correction_id=changed['correction_id'], model='claude-test'))
    assert undone['ok'], undone
    (current,) = write(body)['retry']['current']
    assert current['state'] == 'current' and current['correction_action'] == 'reverted'
    assert current['correction_id'] == changed['correction_id']
    assert current['reason'] is None  # An undo records no reason of its own.


@pytest.mark.usefixtures('canonical_store_authority')
def test_unavailable_changed_replay_keeps_identifiers_and_correction_details_redacted():
    from daecore.server.tools import correction

    original = write('Erase the result, including its correction disclosure.')
    retired = shown_packet(correction.correct_memory(
        operation='retire', correction_reason='A private reason.', model='claude-test',
        **correction_arguments(original['id']),
    ))
    store = get_context().memory_store()
    record = store.get(stored(store, original['id']))
    with store._locked():
        store.database.commit_erasure({record.id: record.incarnation_id})
    replay = write('Erase the result, including its correction disclosure.')
    assert replay['retry'] == {'replayed': True, 'result_availability': 'unavailable'}
    assert 'id' not in replay
    assert original['id'] not in json.dumps(replay) and retired['correction_id'] not in json.dumps(replay)
    assert 'A private reason.' not in json.dumps(replay)


@pytest.mark.usefixtures('canonical_store_authority')
def test_pending_replacement_is_distinct_from_a_retired_resave():
    store = get_context().memory_store()
    target = store.remember('The target of an unfinished correction.').record
    store.remember('An unfinished replacement.', _pending_winner_for=target.id)
    refused = write('An unfinished replacement.')
    assert not refused['ok'] and refused['code'] != 'memory_retired'
    assert 'pending for another correction' in refused['error']


@pytest.mark.parametrize('replacement', [None, 'A corrected statement after expiry.'])
def test_expired_retry_refuses_exact_retired_content_with_its_correction(monkeypatch, replacement):
    from daecore.server.tools import correction

    original = write('Do not resurrect this retired statement.')
    changed = shown_packet(correction.correct_memory(
        operation='retire' if replacement is None else 'replace', new_content=replacement,
        correction_reason='This statement was wrong.', model='claude-test',
        **correction_arguments(original['id'], replacement),
    ))
    clock = time.time_ns()
    monkeypatch.setattr(time, 'time_ns', lambda: clock + 3_600_000_000_001)
    store = get_context().memory_store()
    before = store.list_events()
    refused = write('Do not resurrect this retired statement.')
    assert (refused['outcome'], refused['code']) == ('refused', 'memory_retired')
    assert original['id'] in refused['error'] and changed['correction_id'] in refused['error']
    assert 'This statement was wrong.' in refused['error']
    if replacement:
        assert changed['id'] in refused['error']
    assert store.list_events() == before


def _replaced_then_retired():
    """A replacement retired by a later correction, so undoing the first one depends on the second."""
    from daecore.server.tools import correction

    original = write('An original claim for an unsafe undo.')
    first = shown_packet(correction.correct_memory(
        operation='replace', new_content='The corrected unsafe-undo claim.',
        correction_reason='Correct the original.', model='claude-test',
        **correction_arguments(original['id'], 'The corrected unsafe-undo claim.'),
    ))
    later = shown_packet(correction.correct_memory(
        operation='retire', correction_reason='Withdraw the replacement.', model='claude-test',
        **correction_arguments(first['id']),
    ))
    return first, later


def _revert(first):
    from daecore.server.tools import correction

    return shown_packet(correction.revert_correction(correction_id=first['correction_id'], model='claude-test'))


def _hold_index_lease(seconds):
    """Hold the index lease on another thread, as the search updater or a build does."""
    import threading

    from daecore.storage.index.generations import generation_lease

    taken = threading.Event()

    def hold():
        # The test's own saves can leave the search updater holding the lease: take it when it is free.
        with generation_lease(get_context().memory_store().correction_index_path, wait_seconds=30):
            taken.set()
            time.sleep(seconds)

    holder = threading.Thread(target=hold, name='test-index-holder')
    holder.start()
    assert taken.wait(35)
    return holder


def test_dependency_undo_is_a_refusal_naming_the_safe_order():
    first, later = _replaced_then_retired()
    refused = _revert(first)
    assert (refused['outcome'], refused['code']) == ('refused', 'correction_has_dependents')
    assert later['correction_id'] in refused['error'] and 'first' in refused['error']


def test_an_undo_waits_out_a_short_index_holder():
    # The search updater holds the index lease for a moment after each save.
    first, later = _replaced_then_retired()
    holder = _hold_index_lease(0.3)
    refused = _revert(first)
    holder.join()
    assert (refused['outcome'], refused['code']) == ('refused', 'correction_has_dependents')
    assert later['correction_id'] in refused['error']


def test_an_undo_reports_busy_without_waiting_out_an_index_build(monkeypatch):
    from daecore.memory import correction_dependencies

    monkeypatch.setattr(correction_dependencies, 'SOURCE_LEASE_WAIT_SECONDS', 0.2)
    first, _ = _replaced_then_retired()
    holder = _hold_index_lease(3)
    started = time.monotonic()
    busy = _revert(first)
    elapsed = time.monotonic() - started
    holder.join()
    assert (busy['outcome'], busy['code']) == ('error', 'correction_isolation_unavailable')
    assert 'busy' in busy['error'] and elapsed < 2


@pytest.mark.parametrize('failure', [
    OSError('memory store file unavailable'),
    OSError('disk write failed'),
    StoreAccessBusyError('store replacement owns the lease'),
    MemoryStoreLockTimeout('the writer lock is occupied'),
])
def test_unpersisted_write_errors_cannot_claim_success(monkeypatch, failure):
    store = get_context().memory_store()
    def fail(*_args, **_kwargs):
        raise failure
    monkeypatch.setattr(store, 'remember', fail)
    packet = write('An unpersisted write must be reported.')
    assert not packet['ok']
    body = json.dumps(packet)
    if isinstance(failure, StoreAccessBusyError | MemoryStoreLockTimeout):
        assert packet['code'] == 'memory_store_busy' and packet['retryable'] is True
        assert 'This attempt did not apply the requested change' in body
        # A busy store is ordinary contention: waiting cures it, a diagnosis does not.
        assert packet['action'].startswith('Wait a few seconds, then retry the identical call')
    else:
        assert str(failure) in body and 'memory write was not persisted' in body
    assert store.list_records() == []


def test_explicit_recall_finds_current_memory_and_changes_nothing(monkeypatch):
    from daecore.memory.index_projection import record_to_chunk

    serving = get_context()
    store = serving.memory_store()
    record = store.remember('circuit breaker timeout retry policy zebra').record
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
    assert store.get(record.id).to_dict() == before.to_dict()


def test_recall_serves_a_fresh_memory_without_running_the_classifier(monkeypatch):
    """A fresh write is recalled at once with its roles unknown, not absent;
    recall neither loads a classifier nor waits for a label."""
    from daecore.inference.roles import classifier as classifier_module
    from daecore.memory.index_projection import record_to_chunk

    classifier_calls = []

    def no_model(*_args, **_kwargs):
        # Record the attempt and assert afterward, so a caller that catches
        # the failure cannot hide it.
        classifier_calls.append('classifier loader')
        raise AssertionError('recall must not load or run the classifier')

    monkeypatch.setattr(classifier_module, 'load_default', no_model)
    # The test publishes the record itself; keep the worker from publishing it too.
    monkeypatch.setattr(OutboxDrainer, 'start', lambda _drainer: None)
    serving = get_context()
    store = serving.memory_store()
    packet = write('We chose nightly cache rebuilds to bound restore time.', 'codex-cli')
    record = store.get(stored(store, packet['id']))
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


@pytest.mark.parametrize('operation', ['remember', 'annotate', 'citations', 'replace', 'merge', 'revert'])
@pytest.mark.usefixtures('canonical_store_authority')
def test_a_clock_behind_retained_state_is_an_operator_error_that_writes_nothing(operation):
    from daecore.memory.correction import supersede_record
    from daecore.server.tools import annotation, correction

    store = get_context().memory_store()
    future = utc_now() + timedelta(hours=1)
    target = store.remember('A claim written under a future clock.', now=future).record
    peer = store.remember('An independent retained claim.', now=future).record
    kwargs = {'model': 'test-model'}
    if operation == 'remember':
        tool, kwargs = memory.remember, {**kwargs, 'content': target.content}
    elif operation == 'annotate':
        tool, kwargs = annotation.annotate_memory, {**kwargs, 'id': target.id, 'content': 'A note.'}
    elif operation == 'citations':
        tool, kwargs = memory.update_citations, {**kwargs, 'id': target.id,
            'add': [{'target_id': peer.id}]}
    elif operation in {'replace', 'merge'}:
        tool, kwargs = correction.correct_memory, {**kwargs, 'operation': operation,
            **correction_arguments([target.id, peer.id] if operation == 'merge' else target.id),
            'correction_reason': 'Consolidate.' if operation == 'merge' else 'Replace.',
            'new_content': 'A combined claim.' if operation == 'merge' else 'The corrected claim.'}
    else:
        result = supersede_record(store, target.id, CorrectionRequest(
            reason='Retire.', now=future, expected_revisions=reviewed_revisions(store, target.id),
        ),
        )
        tool, kwargs = correction.revert_correction, {**kwargs, 'correction_id': result['correction_id']}
    if 'id' in kwargs:
        kwargs.update(tool_revision_arguments(kwargs['id']))
    before = [record.to_dict() for record in store.list_records()], len(store.list_events())
    result = shown_packet(tool(**kwargs))
    # The agent sent no time to correct: the machine's clock is the operator's to fix.
    assert not result['ok'] and result['outcome'] == 'error' and result['code'] == 'write_time_before_state'
    assert (result['retryable'], result['by']) == (False, 'operator')
    assert ([record.to_dict() for record in store.list_records()], len(store.list_events())) == before


@pytest.mark.parametrize('operation', ['replace', 'merge'])
@pytest.mark.usefixtures('canonical_store_authority')
def test_a_replacement_reaches_the_worker_only_after_the_final_commit(monkeypatch, operation):
    from daecore.server.tools import correction

    store = get_context().memory_store()
    target = store.remember('The original observation.').record
    peer = store.remember('Another observation.').record
    remember = store.remember

    def remember_then_check_worker(*args, **kwargs):
        result = remember(*args, **kwargs)
        # The former gap between mint and correction is now one uncommitted
        # transaction. The actual worker has its own connection and cannot
        # observe or publish that replacement until the outcome commits.
        with closing(store.database.projection_worker_database()) as worker:
            assert worker.get_record(result.record.id) is None
            assert result.record.id not in {item.record_id for item in worker.pending_projection()}
        return result

    monkeypatch.setattr(store, 'remember', remember_then_check_worker)
    kwargs = {'model': 'test-model', 'correction_reason': 'Correct the observations.',
              'new_content': 'A corrected observation.'}
    result = correction.correct_memory(operation=operation, **kwargs, **correction_arguments(
        [target.id, peer.id] if operation == 'merge' else target.id))
    packet = shown_packet(result)
    assert packet['ok'], packet
    winner = stored(store, packet['id'])
    assert store.get(winner).is_current
    assert not store.get(target.id).is_current
    assert winner in {item.record_id for item in store.database.pending_projection() if item.op == 'upsert'}


def test_neighbors_show_closeness_and_openings_cut_at_a_word(monkeypatch):
    store = get_context().memory_store()
    long_text = ' '.join(['The retry budget for the payment gateway was set to three attempts after the '
                          'October incident review showed duplicate charges at five.'] * 4)
    near = store.remember(long_text).record
    far = store.remember('Payments retry with jitter.').record
    related_to(monkeypatch, (near.id, 0.8312), (far.id, 0.4))
    packet = write('The payment gateway retries three times.')
    near_item, far_item = packet['neighbors']
    assert (near_item['closeness'], far_item['closeness']) == (0.83, 0.4)
    assert near_item['shortened'] is True and near_item['original_chars'] == len(long_text)
    assert len(json.dumps(near_item['content'], ensure_ascii=False).encode('utf-8')) - 2 <= NEIGHBOR_EXCERPT_BYTES
    # The opening is the text's own words, ending where a word ends.
    assert long_text.startswith(near_item['content']) and long_text[len(near_item['content'])] == ' '
    assert far_item['content'] == 'Payments retry with jitter.' and 'shortened' not in far_item


@pytest.mark.parametrize('long_text', [
    # Three bytes a character: a 120-character opening would be 360 bytes.
    '決済ゲートウェイの再試行回数は十月の障害レビューで重複請求が確認された後に三回へ減らされた' * 3,
    '🚀' * 100,
    # Escapes render larger than the characters they stand for.
    'C:' + chr(92) * 200 + ' payments',
    'Control characters ' + chr(1) * 120 + ' then words',
])
def test_a_neighbor_opening_is_bounded_in_rendered_bytes_in_any_script(long_text, monkeypatch):
    store = get_context().memory_store()
    near = store.remember(long_text).record
    related_to(monkeypatch, (near.id, 0.8))
    (item,) = write('The payment gateway retries three times.')['neighbors']
    rendered = json.dumps(item['content'], ensure_ascii=False).encode('utf-8')
    assert item['shortened'] is True and len(rendered) - 2 <= NEIGHBOR_EXCERPT_BYTES
    assert long_text.startswith(item['content']) and len(item['content']) > 10


@pytest.mark.parametrize('ready', [True, False, 'first signal failed'])
def test_only_the_search_worker_wakes_early_after_a_committed_save(monkeypatch, manual_memory_projection, ready):
    from daecore.memory.records.contracts import memory_id

    serving = get_context()
    store = serving.memory_store()
    order = []

    def probe(content, *, limit, on_ready=None):
        order.append(('lookup', store.get(memory_id(content)) is not None))
        if ready and on_ready is not None:
            on_ready()
            if ready is True:
                on_ready()  # The model can retry a failed probe.
        order.append(('finished', True))
        return []

    notify = serving.notify_projection

    def deliver(*, index, labels):
        if labels:
            order.append(('labels', True))
        elif ready == 'first signal failed':
            raise OSError('wake failed')
        return notify(index=index, labels=labels)

    monkeypatch.setattr(serving, 'probe_similar_memory', probe)
    monkeypatch.setattr(OutboxDrainer, 'notify', lambda self: order.append(('index', True)))
    monkeypatch.setattr(serving, 'notify_projection', deliver)

    reply = write('Saved before its related memories are looked up.')
    assert reply['outcome'] == 'created'
    assert not any(n['code'] == 'projection_wakeup_deferred' for n in reply.get('notices', []))

    assert order[0] == ('lookup', True)
    assert [name for name, _ in order[1:]] == (
        ['index', 'finished', 'labels'] if ready is True else ['finished', 'labels', 'index'])
    assert write('Saved before its related memories are looked up.')['retry']['replayed']
    assert order.count(('index', True)) == order.count(('labels', True)) == 1
