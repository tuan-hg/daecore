"""Written responses preserve current ownership, erasure, and atomic history."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.store import MemoryStore
from daecore.server.return_credit import record_against_current_corpus, returned_links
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


def test_below_threshold_fill_is_recorded_without_lifecycle_credit(store):
    record = store.remember('supporting evidence below the cutoff', now=NOW - timedelta(days=1)).record
    bundle = {'items': [{'memory_id': record.id, 'kind': 'owned_memory', 'rank': 1,
                         'incarnation_id': record.incarnation_id,
                         'revision_identity': record.correction_revision_identity,
                         'selection_confident': False}]}
    links = returned_links(bundle)
    assert links[0]['lifecycle_credit'] is False
    result = store.record_return(response_id='resp_fill', occurrence=_occurrence(), links=list(links), now=NOW)
    assert result['credited'] == []
    assert store.database.query_occurrence_count_for_record(record.id) == 1


def test_recall_hands_a_reply_it_did_not_mark_confident_to_the_recorder(recall_boundary, monkeypatch):  # noqa: F811 - imported fixture
    import asyncio

    from daecore.server import return_credit
    from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite
    from daecore.server.tools.recall import recall

    recorded = []
    monkeypatch.setattr(return_credit, 'record_written', lambda recalled, _serving: recorded.append(recalled))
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


def test_written_top_ten_return_moves_lifecycle_once_and_records_atomic_history(store):
    record = store.remember("one response is one event", now=NOW - timedelta(days=1)).record
    args = dict(response_id="resp_one", occurrence=_occurrence(), links=_links(record), now=NOW + timedelta(seconds=5))
    first = store.record_return(**args)
    before = store.database.read_identity_snapshot()
    second = store.record_return(**args)
    assert first["credited"] == [record.id]
    assert second["outcome"] == "duplicate" and second["credited"] == []
    assert store.database.read_identity_snapshot() == before
    after = store.get(record.id)
    assert after.updated_at == NOW, 'the action time is its event time, not delayed bookkeeping'
    assert after.dormancy_basis_event_type == "returned"
    assert after.dormancy_basis_event_at == NOW
    assert store.database.query_occurrence_count_for_record(record.id) == 1
    conn = store.database._connection()
    assert conn.execute("SELECT count(*) FROM response_writes").fetchone()[0] == 1
    assert (
        conn.execute("SELECT count(*) FROM events WHERE event_type='returned'").fetchone()[0] == 1
    )


@pytest.mark.parametrize('damage', ['connected retirement', 'credited history'])
def test_return_credit_does_not_check_or_repair_connected_retirements(store, canonical_store_authority, damage):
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
            # The decision naming the credited winner claims its target was already retired.
            conn.execute("UPDATE correction_participants SET preimage=json_set(preimage,'$.invalid_at',?) "
                         "WHERE memory_id=? AND role='target'", (format_time(before), old.id))
    if damage == 'credited history':
        assert store.database.retirement_conflicts({winner.id}) == {correction}

    result = store.record_return(response_id='resp_evidence', occurrence=_occurrence(),
                                 links=_links(store.get(winner.id)), now=NOW)
    assert result['credited'] == [winner.id]
    assert store.database.query_occurrence_count_for_record(winner.id) == 1
    assert store.get(winner.id).dormancy_basis_event_type == 'returned'
    if damage == 'connected retirement':
        assert conn.execute('SELECT closing_operation_key FROM records WHERE id=?', (old.id,)).fetchone()[0] is None


def test_delivery_history_refuses_query_text_and_stores_none(store):
    record = store.remember("history says when, not what was asked", now=NOW - timedelta(days=1)).record
    with pytest.raises(ValueError, match="query"):
        store.record_return(response_id="resp_asked", occurrence={**_occurrence(), "query": "a private question"},
                            links=_links(record), now=NOW)
    conn = store.database._connection()
    assert conn.execute("SELECT count(*) FROM response_writes").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM events WHERE event_type='returned'").fetchone()[0] == 0

    assert store.record_return(response_id="resp_kept", occurrence=_occurrence(), links=_links(record),
                               now=NOW)["credited"] == [record.id]
    assert "query" not in {row[1] for row in conn.execute("PRAGMA table_info(query_occurrences)")}
    (payload,) = conn.execute("SELECT payload FROM query_occurrences").fetchone()
    assert "query" not in json.loads(payload)
    assert [sorted(row) for row in store.database.query_occurrences_for_record(record.id)] == [[
        "created_at", "final_rank", "focus", "lifecycle_credit", "occurrence_id", "requester",
        "retrieval_identity", "score_kind",
    ]]


@pytest.mark.parametrize(
    "elapsed, credited", [(timedelta(hours=23, minutes=59), False), (timedelta(hours=24), True)]
)
def test_recurrence_uses_elapsed_24_hours_not_a_calendar_boundary(store, elapsed, credited):
    at = NOW.replace(hour=23, minute=59)
    record = store.remember("not three promotions around midnight", now=NOW).record
    store.record_return(
        response_id="resp_first", occurrence=_occurrence("first", at), links=_links(record), now=at
    )
    result = store.record_return(
        response_id="resp_next",
        occurrence=_occurrence("next", at + elapsed),
        links=_links(record),
        now=at + elapsed,
    )
    assert bool(result["credited"]) is credited
    assert store.database.query_occurrence_count_for_record(record.id) == 2
    assert store.get(record.id).dormancy_basis_event_at == (at + elapsed if credited else at)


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
def test_only_exact_top_ten_revisions_earn_credit(store, rank, revision, expected):
    record = store.remember(
        "revision and rank are independently enforced", now=NOW - timedelta(days=1)
    ).record
    links = _links(record, rank)
    if revision != "current":
        links[-1]["revision_identity"] = revision
    result = store.record_return(
        response_id="resp_check", occurrence=_occurrence(), links=links, now=NOW
    )
    assert bool(result["credited"]) is expected
    assert result["links"][-1]["lifecycle_credit"] is expected
    assert store.database.query_occurrence_count_for_record(record.id) == 1


def test_the_writer_applies_the_rank_cut_even_to_a_link_marked_for_credit(store):
    record = store.remember("the cut holds at the write", now=NOW - timedelta(days=1)).record
    links = _links(record, 11)
    links[-1]["lifecycle_credit"] = True
    result = store.record_return(response_id="resp_far", occurrence=_occurrence(), links=links, now=NOW)
    assert result["credited"] == []
    assert result["links"][-1]["lifecycle_credit"] is False


def test_a_cursor_page_keeps_the_ranks_it_showed_and_earns_no_credit(store):
    first, second = (store.remember(f'evidence a cursor page showed, number {n}', now=NOW - timedelta(days=1)).record
                     for n in (1, 2))
    page = {'items': [{'memory_id': record.id, 'kind': 'owned_memory', 'rank': rank, 'selection_confident': True,
                       'incarnation_id': record.incarnation_id,
                       'revision_identity': record.correction_revision_identity}
                      for rank, record in ((21, first), (22, second))]}
    links = list(returned_links(page))
    assert [(link['final_rank'], link['lifecycle_credit']) for link in links] == [(21, False), (22, False)]

    # Even a link marked for credit: only ranks 1 to 10 earn it, and the history keeps the ranks shown.
    links[0]['lifecycle_credit'] = True
    result = store.record_return(response_id='resp_page', occurrence=_occurrence(), links=links, now=NOW)
    assert result['credited'] == []
    assert [link['final_rank'] for link in result['links']] == [21, 22]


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
    assert result["credited"] == []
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
    assert result["credited"] == [record.id]
    assert [link["memory_id"] for link in result["links"]] == [record.id]
    assert result["links"][0]["final_rank"] == 2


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
    assert result["credited"] == [] and result["links"] == []
    assert store.get(recreated.id).dormancy_basis_event_type == "created"


def test_canonical_credit_refuses_a_busy_thread_lock_without_waiting_for_its_owner(store):
    import threading

    from daecore.memory.canonical.errors import MemoryStoreLockTimeout

    record = store.remember("busy credit must not stall response output", now=NOW).record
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


def test_failure_rolls_back_history_and_lifecycle_together(store, monkeypatch):
    from tests._helpers.sql_faults import fail_after_write

    record = store.remember('all canonical response state commits together', now=NOW - timedelta(days=1)).record
    before = store.database.read_identity_snapshot()
    fault = fail_after_write(monkeypatch, store.database,
        matches=lambda sql, _args: sql.startswith('INSERT INTO events '), error=OSError('event write failed'))
    with pytest.raises(OSError, match='event write failed'):
        store.record_return(response_id='resp_fail', occurrence=_occurrence(), links=_links(record), now=NOW)
    assert fault.matches == 1
    assert store.database.read_identity_snapshot() == before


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
    assert result["credited"] == []
    assert [row["memory_id"] for row in result["links"]] == ([record.id] if enabled else [])
    assert store.database.query_occurrence_count_for_record(record.id) == int(enabled)


def test_concurrent_returns_share_one_credit_interval(store):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    record = store.remember("two completed responses cannot double credit", now=NOW).record
    barrier = Barrier(2)

    def record_response(name):
        barrier.wait(timeout=5)
        return store.record_return(
            response_id="resp_" + name, occurrence=_occurrence(name), links=_links(record), now=NOW
        )

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(record_response, ["one", "two"]))
    assert sum(len(result["credited"]) for result in results) == 1
    assert store.database.query_occurrence_count_for_record(record.id) == 2
