"""Recall replies are recorded once, with their distinct returns, and change no memory."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.store import MemoryStore
from daecore.server.recall_returns import record_against_current_corpus, returned_links
from daecore.time_utils import format_time
from tests._helpers.evidence_ids import corp_ref
from tests.server.test_recall_embedder_degradation import recall_boundary as recall_boundary

NOW = datetime(2026, 9, 8, tzinfo=UTC)


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    value = MemoryStore(SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / "memory"))
    yield value
    value.close()


def _links(record, rank=1):
    return list(
        returned_links(
            {
                "items": [
                    *[
                        {"memory_id": corp_ref(str(i)), "kind": "source_projection", "rank": i + 1}
                        for i in range(rank - 1)
                    ],
                    {
                        "memory_id": record.id,
                        "kind": "owned_memory",
                        "rank": rank,
                        "selection_confident": True,
                        "incarnation_id": record.incarnation_id,
                        "revision_identity": record.correction_revision_identity,
                    },
                ]
            }
        )
    )


def _occurrence(name="one", at=NOW):
    return {
        "schema_version": 1,
        "occurrence_id": "occ_" + name,
        "created_at": format_time(at),
    }


def _stored(store, name="one"):
    """The result rows the store kept for one reply: (memory, rank, counted), or None without a reply."""
    occurrence = store.delivered_query("occ_" + name)
    if occurrence is None:
        return None
    return [(link["memory_id"], link["final_rank"], link["counted"]) for link in occurrence["links"]]


def test_a_result_the_selector_did_not_mark_confident_is_recorded_without_counting(store):
    record = store.remember('supporting evidence below the cutoff', now=NOW - timedelta(days=1)).record
    bundle = {'items': [{'memory_id': record.id, 'kind': 'owned_memory', 'rank': 1,
                         'incarnation_id': record.incarnation_id,
                         'revision_identity': record.correction_revision_identity,
                         'selection_confident': False}]}
    links = returned_links(bundle)
    assert links[0]['selection_confident'] is False
    result = store.record_return(response_id='resp_fill', occurrence=_occurrence(), links=list(links), now=NOW)
    assert result == {'outcome': 'committed', 'counted': []}
    assert _stored(store) == [(record.id, 1, False)]


def test_recall_hands_a_reply_it_did_not_mark_confident_to_the_recorder(recall_boundary, monkeypatch):  # noqa: F811 - imported fixture
    import asyncio

    from daecore.server import recall_returns
    from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite
    from daecore.server.tools.recall import recall

    recorded = []
    monkeypatch.setattr(recall_returns, 'record_written', lambda recalled, _serving: recorded.append(recalled))
    write = ResponseWrite()
    ctx = SimpleNamespace(request_context=SimpleNamespace(
        request=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}), request_id=7))
    reply = recall('deployment rollback', id_prefix=['corp_'], ctx=ctx)
    text = reply.content[0].text
    assert json.loads(text)['relevance'] == 'unconfirmed'  # A confident reply leaves the field out.
    write.append(json.dumps({'jsonrpc': '2.0', 'id': 7, 'result': {'content': [{'type': 'text', 'text': text}]}}).encode())
    asyncio.run(write.finish())
    assert len(recorded) == 1
    assert [(link['memory_id'], link['final_rank']) for link in recorded[0].links] == [
        (corp_ref('embedder-degradation'), 1)]


def test_a_reply_is_recorded_once_and_changes_no_memory(store):
    record = store.remember("one response is one record", now=NOW - timedelta(days=1)).record
    saved = store.get(record.id).to_dict()
    events = [event.to_dict() for event in store.subject_events_for_record(record.id)]
    revision = store.observe(record.id).memory_revision
    args = dict(response_id="resp_one", occurrence=_occurrence(), links=_links(record), now=NOW + timedelta(seconds=5))
    first = store.record_return(**args)
    before = store.database.read_identity_snapshot()
    second = store.record_return(**args)
    assert first == {"outcome": "committed", "counted": [record.id]}
    assert second == {"outcome": "duplicate", "counted": []}
    assert store.database.read_identity_snapshot() == before
    # A recall writes no memory event and leaves the record, its time and its edit token alone.
    assert store.get(record.id).to_dict() == saved
    assert [event.to_dict() for event in store.subject_events_for_record(record.id)] == events
    assert store.observe(record.id).memory_revision == revision
    assert _stored(store) == [(record.id, 1, True)]
    conn = store.database._connection()
    assert conn.execute("SELECT count(*) FROM response_writes").fetchone()[0] == 1


@pytest.mark.parametrize('response_id', ['', '  ', True])
def test_a_reply_without_a_response_id_is_refused_before_any_write(store, response_id):
    record = store.remember("a reply is named by its response", now=NOW - timedelta(days=1)).record
    before = store.database.read_identity_snapshot()
    with pytest.raises(ValueError, match='response id'):
        store.record_return(response_id=response_id, occurrence=_occurrence(), links=_links(record), now=NOW)
    assert store.database.read_identity_snapshot() == before
    assert _stored(store) is None


@pytest.mark.parametrize('confident', ['missing', None, 1, 'yes'])
def test_a_memory_result_without_its_confidence_is_refused_before_any_write(store, confident):
    record = store.remember("a result says whether it was confident", now=NOW - timedelta(days=1)).record
    links = _links(record)
    if confident == 'missing':
        del links[0]['selection_confident']
    else:
        links[0]['selection_confident'] = confident
    before = store.database.read_identity_snapshot()
    with pytest.raises(ValueError, match='selection_confident'):
        store.record_return(response_id='resp_unflagged', occurrence=_occurrence(), links=links, now=NOW)
    assert store.database.read_identity_snapshot() == before
    assert _stored(store) is None


@pytest.mark.parametrize('created_at', [None, '', 'garbage', '2026-09-08T00:00:00'])
def test_a_reply_without_a_readable_zoned_time_is_refused_before_any_write(store, created_at):
    record = store.remember("a reply is dated by its delivery", now=NOW - timedelta(days=1)).record
    before = store.database.read_identity_snapshot()
    with pytest.raises(ValueError, match='delivery time'):
        store.record_return(response_id='resp_undated', occurrence={**_occurrence(), 'created_at': created_at},
                            links=_links(record), now=NOW)
    assert store.database.read_identity_snapshot() == before
    assert _stored(store) is None


def test_the_gap_reads_each_reply_time_in_utc_whatever_zone_it_was_written_in(store):
    record = store.remember("a memory returned across time zones", now=NOW - timedelta(days=2)).record
    # In UTC: 09-07 11:00, then 25 hours later 09-08 12:00, then one hour after that.
    times = ['2026-09-08T01:00:00+14:00', '2026-09-08T00:00:00-12:00', '2026-09-08T13:00:00Z']
    counted = [
        store.record_return(response_id=f'resp_{index}', occurrence={**_occurrence(str(index)), 'created_at': at},
                            links=_links(record), now=NOW + timedelta(days=1))['counted']
        for index, at in enumerate(times)
    ]
    assert counted == [[record.id], [record.id], []]
    # Every reply is stored in the one UTC spelling the time order compares.
    assert [store.delivered_query(f'occ_{index}')['created_at'] for index in range(3)] == [
        '2026-09-07T11:00:00Z', '2026-09-08T12:00:00Z', '2026-09-08T13:00:00Z']


def test_a_stale_first_rank_does_not_hide_a_current_later_one(store):
    record = store.remember("a memory shown twice in one reply", now=NOW - timedelta(days=1)).record
    stale = {**_links(record)[0], 'revision_identity': 'f' * 64}
    current = {**_links(record)[0], 'final_rank': 2}
    result = store.record_return(response_id='resp_twice', occurrence=_occurrence(), links=[stale, current], now=NOW)
    assert result['counted'] == [record.id]
    assert _stored(store) == [(record.id, 1, False), (record.id, 2, True)]


def test_recording_a_reply_never_holds_a_memory_it_cannot_read(store):
    readable = store.remember('a readable delivered memory', now=NOW - timedelta(days=1)).record
    damaged = store.remember('a delivered memory whose stored copy breaks', now=NOW - timedelta(days=1)).record
    conn = store.database._connection()
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (damaged.id,)).fetchone()[0]
    with store._locked(), conn:
        conn.execute('UPDATE records SET payload=? WHERE id=?',
                     (json.dumps({**json.loads(raw), 'created_at': 'not a time'}), damaged.id))
    revision = store.database.record_revision()

    result = store.record_return(response_id='resp_damaged', occurrence=_occurrence(),
                                 links=[*_links(readable), {**_links(damaged)[0], 'final_rank': 2}], now=NOW)

    # The unreadable memory is left out, and recording the reply held nothing and changed no record.
    assert result == {'outcome': 'committed', 'counted': [readable.id]}
    assert _stored(store) == [(readable.id, 1, True)]
    assert conn.execute('SELECT count(*) FROM record_holds').fetchone()[0] == 0
    assert store.database.record_revision() == revision


@pytest.mark.parametrize('damage', ['connected retirement', 'counted history'])
def test_recording_a_return_does_not_check_or_repair_connected_retirements(store, canonical_store_authority, damage):
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from tests._helpers.memory_revisions import reviewed_revisions

    before = NOW - timedelta(days=1)
    old = store.remember('Old conclusion', now=before).record
    winner = store.remember('Current conclusion', now=before).record
    correction = supersede_record(store, old.id, CorrectionRequest(
        reason='Evidence changed', now=before, expected_revisions=reviewed_revisions(store, old.id, winner=winner),
    ), replacement=Replacement(winner))['correction_id']
    conn = store.database._connection()
    with conn:
        if damage == 'connected retirement':
            conn.execute('UPDATE records SET closing_operation_key=NULL WHERE id=?', (old.id,))
        else:
            # The decision naming the winner claims its target was already retired.
            conn.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.invalid_at',?) "
                         "WHERE memory_id=? AND role='target'", (format_time(before), old.id))
    if damage == 'counted history':
        assert store.database.retirement_conflicts({winner.id}) == {correction}

    result = store.record_return(response_id='resp_evidence', occurrence=_occurrence(),
                                 links=_links(store.get(winner.id)), now=NOW)
    assert result['counted'] == [winner.id]
    assert _stored(store) == [(winner.id, 1, True)]
    if damage == 'connected retirement':
        assert conn.execute('SELECT closing_operation_key FROM records WHERE id=?', (old.id,)).fetchone()[0] is None


def test_delivery_history_refuses_query_text_and_stores_none(store):
    record = store.remember("history says when, not what was asked", now=NOW - timedelta(days=1)).record
    with pytest.raises(ValueError, match="query"):
        store.record_return(response_id="resp_asked", occurrence={**_occurrence(), "query": "a private question"},
                            links=_links(record), now=NOW)
    conn = store.database._connection()
    assert conn.execute("SELECT count(*) FROM response_writes").fetchone()[0] == 0

    assert store.record_return(response_id="resp_kept", occurrence=_occurrence(), links=_links(record),
                               now=NOW)["counted"] == [record.id]
    assert "query" not in {row[1] for row in conn.execute("PRAGMA table_info(query_occurrences)")}
    (payload,) = conn.execute("SELECT payload FROM query_occurrences").fetchone()
    assert "query" not in json.loads(payload)
    rows, after = store.database.delivery_page(record.id, limit=50)
    assert after is None
    assert [sorted(row) for row in rows] == [[
        "counted", "created_at", "final_rank", "focus", "occurrence_id", "requester",
        "retrieval_identity", "score_kind",
    ]]


@pytest.mark.parametrize("elapsed, counted", [
    (timedelta(hours=23, minutes=59), False),
    (timedelta(hours=24) - timedelta(microseconds=1), False),
    (timedelta(hours=24), True),
])
def test_a_distinct_return_needs_24_elapsed_hours_not_a_new_calendar_day(store, elapsed, counted):
    at = NOW.replace(hour=23, minute=59)
    record = store.remember("not two distinct returns around midnight", now=NOW).record
    store.record_return(
        response_id="resp_first", occurrence=_occurrence("first", at), links=_links(record), now=at
    )
    result = store.record_return(
        response_id="resp_next",
        occurrence=_occurrence("next", at + elapsed),
        links=_links(record),
        now=at + elapsed,
    )
    assert bool(result["counted"]) is counted
    assert store.database.query_occurrence_count_for_record(record.id) == 2
    assert _stored(store, "next") == [(record.id, 1, counted)]


def test_a_delayed_earlier_reply_after_a_later_distinct_return_does_not_count(store):
    record = store.remember("the gap is measured from the latest distinct return", now=NOW).record
    later = NOW + timedelta(days=2)
    assert store.record_return(response_id="resp_later", occurrence=_occurrence("later", later),
                               links=_links(record), now=later)["counted"] == [record.id]
    earlier = NOW + timedelta(hours=1)
    result = store.record_return(response_id="resp_earlier", occurrence=_occurrence("earlier", earlier),
                                 links=_links(record), now=later + timedelta(seconds=1))
    assert result["counted"] == []
    assert _stored(store, "earlier") == [(record.id, 1, False)]


@pytest.mark.parametrize(
    "rank, revision, expected",
    [
        (1, "current", True),
        (10, "current", True),
        (11, "current", False),
        (1, None, False),
        (1, "old", False),
    ],
)
def test_only_the_current_wording_at_rank_one_to_ten_counts(store, rank, revision, expected):
    record = store.remember(
        "revision and rank are independently enforced", now=NOW - timedelta(days=1)
    ).record
    links = _links(record, rank)
    if revision != "current":
        links[-1]["revision_identity"] = revision
    result = store.record_return(
        response_id="resp_check", occurrence=_occurrence(), links=links, now=NOW
    )
    assert bool(result["counted"]) is expected
    assert _stored(store)[-1] == (record.id, rank, expected)


def test_a_retired_memory_is_recorded_but_never_counts(store, canonical_store_authority):
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest
    from tests._helpers.memory_revisions import reviewed_revisions

    record = store.remember("retired guidance still shows in old replies", now=NOW - timedelta(days=2)).record
    links = _links(record)
    supersede_record(store, record.id, CorrectionRequest(
        reason='No longer true', now=NOW - timedelta(days=1), expected_revisions=reviewed_revisions(store, record.id),
    ))
    result = store.record_return(response_id="resp_retired", occurrence=_occurrence(), links=links, now=NOW)
    assert result["counted"] == []
    assert _stored(store) == [(record.id, 1, False)]


def test_a_memory_shown_twice_in_one_reply_counts_once(store):
    record = store.remember("one reply is one return", now=NOW - timedelta(days=1)).record
    links = _links(record)
    links.append({**links[0], "final_rank": 2})
    result = store.record_return(response_id="resp_twice", occurrence=_occurrence(), links=links, now=NOW)
    assert result["counted"] == [record.id]
    assert _stored(store) == [(record.id, 1, True), (record.id, 2, False)]


def test_a_cursor_page_keeps_the_ranks_it_showed_and_counts_nothing(store):
    first, second = (store.remember(f'evidence a cursor page showed, number {n}', now=NOW - timedelta(days=1)).record
                     for n in (1, 2))
    page = {'items': [{'memory_id': record.id, 'kind': 'owned_memory', 'rank': rank, 'selection_confident': True,
                       'incarnation_id': record.incarnation_id,
                       'revision_identity': record.correction_revision_identity}
                      for rank, record in ((21, first), (22, second))]}
    links = list(returned_links(page))
    assert [(link['final_rank'], link['selection_confident']) for link in links] == [(21, True), (22, True)]

    # Only ranks 1 to 10 count, and the history keeps the ranks shown.
    result = store.record_return(response_id='resp_page', occurrence=_occurrence(), links=links, now=NOW)
    assert result['counted'] == []
    assert _stored(store) == [(first.id, 21, False), (second.id, 22, False)]


def test_a_page_whose_ranks_do_not_run_on_is_refused_before_any_write(store):
    record = store.remember('ranks run on from the first', now=NOW).record
    before = store.database.read_identity_snapshot()
    links = _links(record, 2)
    links[-1]['final_rank'] = 3
    with pytest.raises(ValueError, match='integer ranks'):
        store.record_return(response_id='resp_gap', occurrence=_occurrence(), links=links, now=NOW)
    assert store.database.read_identity_snapshot() == before


def test_only_a_delivered_source_projection_may_be_withdrawn(store):
    record = store.remember("a delivered memory stays in history", now=NOW - timedelta(days=1)).record
    before = store.database.read_identity_snapshot()
    with pytest.raises(ValueError, match="only withdrawn source projections"):
        store.record_return(response_id="resp_bad", occurrence=_occurrence(), links=_links(record),
                            withdrawn_source_ids={record.id}, now=NOW)
    with pytest.raises(ValueError, match="must name links in this response"):
        store.record_return(response_id="resp_bad", occurrence=_occurrence(), links=_links(record),
                            withdrawn_source_ids={corp_ref("never delivered")}, now=NOW)
    assert store.database.read_identity_snapshot() == before


def test_boolean_rank_refuses_before_any_canonical_write(store):
    record = store.remember("true is not rank one", now=NOW).record
    before = store.database.read_identity_snapshot()
    links = _links(record)
    links[0]["final_rank"] = True
    with pytest.raises(ValueError, match="integer ranks"):
        store.record_return(response_id="resp_bad", occurrence=_occurrence(), links=links, now=NOW)
    assert store.database.read_identity_snapshot() == before


def test_erased_incarnation_cannot_recreate_a_query_link(store):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    record = store.remember("erasure before the response is recorded", now=NOW).record
    links = _links(record)
    with operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"], initiator=Initiator.INTERNAL
    ):
        store.database.commit_erasure({record.id: record.incarnation_id})
    result = store.record_return(
        response_id="resp_erased", occurrence=_occurrence(), links=links, now=NOW
    )
    assert result["counted"] == []
    assert store.get(record.id) is None
    assert store.database.query_occurrence_count_for_record(record.id) == 0


def test_source_withdrawal_keeps_surviving_memory_at_its_original_rank(store, tmp_path):
    from daecore.storage.index import chunk_projection, connections

    record = store.remember(
        "surviving memory beside a removed source", now=NOW - timedelta(days=1)
    ).record
    path = tmp_path / "index.db"
    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=3)
    conn.close()
    result = record_against_current_corpus(
        store=store,
        index_path=path,
        response_id="resp_source",
        occurrence=_occurrence(),
        links=_links(record, 2),
        now=NOW,
    )
    assert result["counted"] == [record.id]
    assert _stored(store) == [(record.id, 2, True)]


def test_recreated_text_cannot_inherit_a_response_for_the_erased_incarnation(store):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    original = store.remember("identical content, different incarnation", now=NOW).record
    links = _links(original)
    with operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"], initiator=Initiator.INTERNAL
    ):
        store.database.commit_erasure({original.id: original.incarnation_id})
    recreated = store.remember(original.content, now=NOW + timedelta(minutes=1)).record
    assert recreated.id == original.id and recreated.incarnation_id != original.incarnation_id
    result = store.record_return(
        response_id="resp_original",
        occurrence=_occurrence(),
        links=links,
        now=NOW + timedelta(minutes=2),
    )
    assert result["counted"] == []
    assert _stored(store) is None
    assert store.database.query_occurrence_count_for_record(recreated.id) == 0


def test_recording_refuses_a_busy_thread_lock_without_waiting_for_its_owner(store):
    import threading

    from daecore.memory.canonical.errors import MemoryStoreLockTimeout

    record = store.remember("a busy store must not stall response output", now=NOW).record
    held, release = threading.Event(), threading.Event()

    def owner():
        with store._thread_lock:
            held.set()
            release.wait(5)

    thread = threading.Thread(target=owner)
    thread.start()
    assert held.wait(2)
    try:
        with pytest.raises(MemoryStoreLockTimeout, match="in-process"):
            store.record_return(
                response_id="resp_busy", occurrence=_occurrence(), links=_links(record), now=NOW
            )
    finally:
        release.set()
        thread.join(2)
    assert store.database.query_occurrence_count_for_record(record.id) == 0


def test_a_failed_result_write_rolls_back_the_whole_reply(store, monkeypatch):
    from tests._helpers.sql_faults import fail_after_write

    record = store.remember('all of a reply commits together', now=NOW - timedelta(days=1)).record
    before = store.database.read_identity_snapshot()
    connection = store.database._connection
    fault = fail_after_write(monkeypatch, store.database,
        matches=lambda sql, _args: sql.startswith('INSERT INTO query_result_links'), error=OSError('link write failed'))
    with pytest.raises(OSError, match='link write failed'):
        store.record_return(response_id='resp_fail', occurrence=_occurrence(), links=_links(record), now=NOW)
    assert fault.matches == 1
    assert store.database.read_identity_snapshot() == before
    monkeypatch.setattr(store.database, '_connection', connection)
    conn = store.database._connection()
    assert conn.execute("SELECT count(*) FROM response_writes").fetchone()[0] == 0
    # The receipt rolled back too, so the same reply can still be recorded.
    assert store.record_return(response_id='resp_fail', occurrence=_occurrence(), links=_links(record),
                               now=NOW)['counted'] == [record.id]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.usefixtures("canonical_store_authority")
def test_imported_return_uses_consent_without_requiring_a_corpus_index(
    store, tmp_path, monkeypatch, enabled
):
    from daecore.memory import consent as memory_consent
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.records import make_created_event, make_record

    record = make_record("imported evidence is not a corpus occurrence", origin=Origin.IMPORTED)
    store.database.commit_record_events([record], [make_created_event(record.id)])
    monkeypatch.setattr(
        memory_consent,
        "consent_state",
        lambda: {
            "imported:codex": {
                "enabled": enabled,
                "lifecycle": "current" if enabled else "disconnected",
                "source_id": record.metadata['_daecore_source_id'],
            },
        },
    )
    links = _links(record)
    links[0]["kind"] = "source_projection"
    result = record_against_current_corpus(
        store=store,
        index_path=tmp_path / "absent.db",
        response_id="resp_imported",
        occurrence=_occurrence(),
        links=links,
        now=NOW,
    )
    assert result["counted"] == []
    assert _stored(store) == ([(record.id, 1, False)] if enabled else None)


def test_two_concurrent_replies_count_one_distinct_return(store):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    record = store.remember("two completed responses cannot both count", now=NOW).record
    barrier = Barrier(2)

    def record_response(name):
        barrier.wait(timeout=5)
        return store.record_return(
            response_id="resp_" + name, occurrence=_occurrence(name), links=_links(record), now=NOW
        )

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(record_response, ["one", "two"]))
    assert sum(len(result["counted"]) for result in results) == 1
    assert store.database.query_occurrence_count_for_record(record.id) == 2
