"""Verify similarity and support in replies after a memory commits."""
from __future__ import annotations

import json
import time
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.memory.correction import supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.contracts import memory_id
from daecore.memory.store import MemoryStore
from daecore.server.packets import NEIGHBOR_EXCERPT_BYTES, memory_neighbors
from daecore.server.reads import write_reply
from daecore.server.reads.write_reply import complete_write_reply
from daecore.time_utils import UTC_CALENDAR
from tests._helpers.memory_revisions import observation_fixture, reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class Serving:
    """The parts of the serving lifetime the reply reads, with a scripted similarity probe."""

    def __init__(self, found=(), *, hints=True, threshold=0.94, warming=False):
        self.found, self.probed, self.warming = found, [], warming
        self.memory = SimpleNamespace(similar_memory_hints=hints, similar_memory_threshold=threshold)
        self.readiness = SimpleNamespace(wait=lambda seconds: time.sleep(min(seconds, .01)))

    def config(self):
        return SimpleNamespace(memory=self.memory)

    def similarity_warmup_pending(self):
        return self.warming

    def probe_similar_memory(self, content, *, limit, on_ready):
        self.probed.append((content, limit))
        return list(self.found(content) if callable(self.found) else self.found)

    def searcher(self, *, allow_build=False):
        return None


@pytest.fixture(autouse=True)
def unflagged(monkeypatch):
    """The scripted probe stands in for the index, which flags none of the listed memories' citations."""
    monkeypatch.setattr('daecore.server.reads.links.read_support', lambda _references, _revisions, **_options: ({}, {}))


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(store_config(tmp_path))) as value:
        yield value


def saved(store, serving, text='A new memory to compare.'):
    """Save ``text``, then add what its remember reply adds once the save has committed."""
    result = store.remember(text)
    return result, completed(store, serving, result)


def completed(store, serving, result):
    """The reply of the committed save ``result``, with what it adds afterwards."""
    packet = {'tool': 'remember', 'ok': True, 'outcome': result.disposition.value, 'id': result.record.id,
              'memory_revision': result.memory_revision}
    complete_write_reply(packet, store=store, context=serving, cwd=None, calendar=UTC_CALENDAR)
    return packet


def codes(packet):
    return [notice['code'] for notice in packet.get('notices', ())]


def test_a_new_memory_lists_the_closest_current_memories_once_it_is_saved(store):
    near = store.remember('The payment retry budget is three attempts.').record
    related = store.remember('Payments retry with jitter.').record
    far = store.remember('The office opens at nine.').record
    text = 'The payment gateway retries three times.'
    # Projected by now, the saved memory finds itself first.
    serving = Serving([(memory_id(text), 1.0), (near.id, 0.95), (related.id, 0.6), (far.id, 0.3)])

    _result, packet = saved(store, serving, text)

    first, second = packet['neighbors']
    assert (first['id'], second['id']) == (near.id, related.id)
    assert (first['closeness'], second['closeness']) == (0.95, 0.6)
    assert first['near_duplicate'] is True and 'near_duplicate' not in second
    assert first['memory_revision'] == store.observe(near.id).memory_revision
    assert serving.probed == [(text, write_reply.RELATED_CANDIDATES)]
    assert 'notices' not in packet


def test_each_listed_memory_shows_its_citation_status_read_once_for_all(store, monkeypatch):
    flagged = store.remember('The payment retry budget is three attempts.').record
    settled = store.remember('Payments retry with jitter.').record
    reads = []

    def support(references, revisions, **_options):
        reads.append((list(references), dict(revisions)))
        return {flagged.id: {'status': 'gone'}, settled.id: {'code_references': {'missing': 1}}}, {}

    monkeypatch.setattr('daecore.server.reads.links.read_support', support)
    _result, packet = saved(store, Serving([(flagged.id, 0.9), (settled.id, 0.8)]))

    # Only a citation's status is shown; code references are left to recall and inspect.
    assert [item.get('citation_status') for item in packet['neighbors']] == ['gone', None]
    assert reads == [([flagged.id, settled.id], {item['id']: item['memory_revision'] for item in packet['neighbors']})]


def test_an_unread_citation_status_keeps_the_list_and_says_so(store, monkeypatch):
    near = store.remember('The payment retry budget is three attempts.').record
    monkeypatch.setattr('daecore.server.reads.links.read_support', lambda *_args, **_options: None)

    _result, packet = saved(store, Serving([(near.id, 0.9)]))

    assert [item['id'] for item in packet['neighbors']] == [near.id] and 'citation_status' not in packet['neighbors'][0]
    assert codes(packet) == ['link_support_unavailable']


def test_listing_a_neighbor_records_no_return(store):
    first = store.remember('A current assertion.').record
    before = store.get(first.id).to_dict()

    _result, packet = saved(store, Serving([(first.id, 0.99)]), 'A different current assertion.')

    assert [item['id'] for item in packet['neighbors']] == [first.id]
    # A remember reply is not a recall reply: the listed memory is unchanged and has no delivery.
    assert store.get(first.id).to_dict() == before
    assert store.database.query_occurrence_count_for_record(first.id) == 0


def test_a_memory_retired_while_the_probe_ran_is_left_out(store):
    first = store.remember('A candidate which will retire.').record

    def found(_text):
        supersede_record(store, first.id, CorrectionRequest(
            reason='The assertion was withdrawn.', expected_revisions=reviewed_revisions(store, first.id)))
        return [(first.id, 1.0)]

    _result, packet = saved(store, Serving(found), 'New evidence after retirement.')

    assert 'neighbors' not in packet and not store.get(first.id).is_current


def test_similarity_reads_the_save_even_while_an_earlier_query_is_open(store, tmp_path):
    store.remember('An earlier observation.')
    serving = Serving()
    # An unfinished statement keeps the shared connection on its old snapshot.
    with closing(store.database._connection().execute('SELECT id FROM records')) as earlier:
        with closing(MemoryStore(store_config(tmp_path))) as writer:
            result = writer.remember('New evidence during the read.')
        completed(store, serving, result)
        assert serving.probed == [(result.record.content, write_reply.RELATED_CANDIDATES)]
        assert result.record.id not in {row[0] for row in earlier}


def test_a_held_memory_is_neither_listed_nor_changed(store):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, runtime_identity

    first = store.remember('Evidence withheld for a validation issue.').record
    connection = store.database._connection()
    raw = connection.execute('SELECT payload FROM records WHERE id=?', (first.id,)).fetchone()[0]
    assert create_hold(connection, record_id=first.id, raw_payload=raw,
                       failure=PayloadFailure('test_validation_failure', first.schema_version),
                       current_runtime_identity=runtime_identity())
    connection.commit()

    _result, packet = saved(store, Serving([(first.id, 1.0)]), 'Independent evidence can still be saved.')

    assert 'neighbors' not in packet and store.get(first.id) is None
    assert connection.execute('SELECT payload FROM records WHERE id=?', (first.id,)).fetchone()[0] == raw


def test_saving_the_same_text_again_looks_nothing_up(store):
    store.remember('Saved once already.')
    serving = Serving([])

    result, packet = saved(store, serving, 'Saved once already.')

    assert result.disposition.value == 'reaffirmed'
    assert serving.probed == [] and 'neighbors' not in packet


def test_with_hints_turned_off_nothing_is_looked_up_or_waited_for(store):
    serving = Serving([], hints=False, warming=True)

    _result, packet = saved(store, serving)

    assert serving.probed == [] and 'notices' not in packet


def test_a_failed_lookup_leaves_the_memory_saved_and_says_so(store):
    def found(_text):
        raise RuntimeError('index busy')

    result, packet = saved(store, Serving(found))

    assert store.get(result.record.id).is_current
    assert codes(packet) == ['related_memories_unavailable'] and 'neighbors' not in packet


def test_the_lookup_waits_for_a_warming_query_encoder(store):
    near = store.remember('An earlier memory.').record
    serving = Serving([(near.id, 0.8)], warming=True)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        serving.warming = False

    serving.readiness = SimpleNamespace(wait=wait)

    _result, packet = saved(store, serving)

    assert waits and [item['id'] for item in packet['neighbors']] == [near.id]


def test_an_encoder_still_warming_past_the_allowance_ends_the_lookup(store, monkeypatch):
    monkeypatch.setattr(write_reply, 'RELATED_SECONDS', 0.05)
    serving = Serving([], warming=True)
    started = time.perf_counter()

    result, packet = saved(store, serving)

    assert time.perf_counter() - started < 2
    assert serving.probed == [] and codes(packet) == ['related_memories_unavailable']
    assert store.get(result.record.id).is_current


def test_the_lookup_never_outlasts_its_call():
    from daecore.inference.execution import (
        RESPONSE_RESERVE_SECONDS,
        bounded_step,
        inference_request,
        request_budget,
    )

    with inference_request(deadline=time.perf_counter() + 2):
        outer = request_budget()
        with bounded_step(8.0) as end:
            # A call with less time left than the step's allowance ends the step with the call.
            assert end == pytest.approx(outer.deadline - RESPONSE_RESERVE_SECONDS)
            assert request_budget().deadline == pytest.approx(outer.deadline)
        assert request_budget() is outer
    with inference_request(deadline=time.perf_counter() + 60):
        started = time.perf_counter()
        with bounded_step(8.0) as end:
            assert end - started == pytest.approx(8.0, abs=.5)


@pytest.mark.parametrize('spent_by', ['call', 'lookup'])
def test_the_lookup_shares_its_call_s_one_model_recovery(spent_by):
    from daecore.inference.execution import bounded_step, inference_request, request_budget

    # One tool call may replace a failed model owner once, whichever step needs it.
    with inference_request(deadline=time.perf_counter() + 60) as call:
        if spent_by == 'call':
            assert call.recovery.claim()
        with bounded_step(8.0):
            assert request_budget() is not call
            assert request_budget().recovery.claim() is (spent_by == 'lookup')
        assert call.recovery.used and not call.recovery.claim()


def test_a_read_waiting_inside_the_lookup_ends_with_its_allowance(store, tmp_path, monkeypatch):
    from daecore.request_deadline import RequestDeadline, bind_deadline, current_read_budget
    from daecore.storage.database import ReadPool, open_encrypted_db

    monkeypatch.setattr(write_reply, 'RELATED_SECONDS', 0.2)
    with closing(ReadPool(lambda: open_encrypted_db(tmp_path / 'pool.enc', b'b' * 32), capacity=1)) as pool, \
            pool.acquire():

        def found(_text):
            # Every reader is lent out, so this read waits for one.
            with pool.acquire():
                return []

        started = time.perf_counter()
        with bind_deadline(RequestDeadline(started, 30.0)):
            result, packet = saved(store, Serving(found))

    # Without the step's own stop the read would wait for most of the call's thirty seconds.
    assert time.perf_counter() - started < 10
    assert codes(packet) == ['related_memories_unavailable'] and current_read_budget() is None
    assert store.get(result.record.id).is_current


def test_each_listed_memory_shows_its_dates_opening_length_and_notes():
    long_text = 'The retry budget was set to three after the incident review. ' * 10
    replacement = make_record(long_text, created_at=datetime(2026, 11, 1, tzinfo=UTC))
    replacement.correction_dates = {'corr_1': '2026-07-01T00:00:00+00:00'}

    (item,) = memory_neighbors([(observation_fixture(replacement), 0.95)], near_duplicate_at=0.94,
                               calendar=UTC_CALENDAR)

    assert item['recorded_at'] == UTC_CALENDAR.show(replacement.created_at)
    assert item['first_recorded_at'] == UTC_CALENDAR.show(datetime(2026, 7, 1, tzinfo=UTC))
    assert item['shortened'] is True and item['original_chars'] == len(long_text)
    assert len(json.dumps(item['content'], ensure_ascii=False).encode('utf-8')) - 2 <= NEIGHBOR_EXCERPT_BYTES
    assert long_text.startswith(item['content']) and long_text[len(item['content'])] == ' '
    assert item['near_duplicate'] is True


@pytest.mark.parametrize('stop', ['read budget', 'model wait'])
def test_a_lookup_out_of_time_leaves_the_memory_saved_and_says_so(store, stop):
    from daecore.request_deadline import (
        ReadBudgetExceeded,
        RequestDeadline,
        bind_deadline,
        current_deadline,
    )

    def found(_text):
        # A model wait past the step's allowance reports the call's deadline, as the model queue does.
        raise ReadBudgetExceeded('the read reached its deadline') if stop == 'read budget' else \
            current_deadline().deadline_error()

    with bind_deadline(RequestDeadline(time.perf_counter(), 30.0)):
        result, packet = saved(store, Serving(found))

    assert store.get(result.record.id).is_current
    assert codes(packet) == ['related_memories_unavailable']


@pytest.mark.parametrize('outcome', ['created', 'reaffirmed'])
def test_the_calls_own_expiry_after_the_save_reaches_the_tool_boundary(store, monkeypatch, outcome):
    from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline
    from daecore.server.reads import links

    result = store.remember('A new memory to compare.')
    if outcome == 'reaffirmed':
        result = store.remember('A new memory to compare.')
    expired = RequestDeadline(time.perf_counter() - 31.0, 30.0)

    def late(*_args, **_kwargs):
        raise expired.deadline_error()

    monkeypatch.setattr(links, 'read_support', late)
    # The boundary's reply says the write may have committed and an identical retry is safe.
    with bind_deadline(expired), pytest.raises(RequestDeadlineExceeded):
        completed(store, Serving(late), result)
    assert store.get(result.record.id).is_current


@pytest.mark.parametrize('outcome', ['created', 'reaffirmed'])
def test_a_failed_read_after_the_save_leaves_the_reply_saved_and_says_so(store, monkeypatch, outcome):
    result = store.remember('A new memory to compare.')
    if outcome == 'reaffirmed':
        result = store.remember('A new memory to compare.')

    def unreadable(_record_id):
        raise RuntimeError('the store could not be read')

    monkeypatch.setattr(store, 'observe', unreadable)
    packet = completed(store, Serving([]), result)

    assert result.disposition.value == outcome
    # Every step that reads the saved memory says it could not; the link summary is the last of them.
    assert codes(packet) == ['related_memories_unavailable' if outcome == 'created' else 'link_support_unavailable',
                             'link_upkeep_unavailable']
