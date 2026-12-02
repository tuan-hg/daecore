"""The first inspection page describes recall returns; delivery pages preserve every link."""
import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from daecore.cli.commands.retrieval.search import cmd_search
from daecore.memory.evidence_inspection import (
    InspectionOptions,
    InvalidContinuation,
    inspect_evidence,
)
from daecore.retrieval.contracts import RetrievalResponse
from daecore.time_utils import UTC_CALENDAR, format_time, parse_time, utc_now
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_inspect_pages_all_deliveries_and_binds_their_state(served, monkeypatch, capsys):  # noqa: F811
    tools, _, store = served
    at = utc_now().replace(microsecond=0)
    record = store.remember('Inspection keeps delivery ranks and facts separate.', now=at).record
    other = store.remember('A different memory.').record
    monkeypatch.setattr('daecore.memory.evidence_inspection._QUERY_OCCURRENCE_LIMIT', 2)
    inspect = tools['inspect']
    first = rendered(inspect(id=record.id, body=False))
    assert first['last_returned_by_recall'] is None
    assert first['times_returned_by_recall'] == first['distinct_returns'] == 0

    def deliver(reply, ranks, when, confident):
        store.record_return(response_id=reply, now=when, occurrence={
            'schema_version': 1, 'occurrence_id': reply, 'requester': 'example', 'created_at': format_time(when),
            'focus': 'general', 'retrieval_identity': 'example-index',
        }, links=[{'memory_id': record.id, 'incarnation_id': record.incarnation_id,
                   'revision_identity': record.correction_revision_identity, 'kind': 'owned_memory',
                   'final_rank': rank, 'score_kind': 'hybrid_fused', 'selection_confident': confident} for rank in ranks])

    latest = at + timedelta(microseconds=1)
    deliver('first', [1, 2], at, True)
    deliver('second', [20], latest, False)
    deliver('cursor', [21], latest + timedelta(seconds=2), True)
    assert store.database.recall_return_facts([record.id])[record.id]['last_returned_by_recall'] == format_time(latest)
    args = {'id': record.id, 'include': ['events', 'delivered_queries'], 'body': False}
    first = rendered(inspect(**args))
    assert parse_time(first['last_returned_by_recall']) == latest.replace(microsecond=0)
    assert (first['times_returned_by_recall'], first['distinct_returns']) == (2, 1)
    assert [r['final_rank'] for r in first['delivered_queries']['rows']] == [21, 20]
    second = rendered(inspect(**args, cursor=first['cursor']))
    assert 'cursor' not in second and 'events' not in second
    assert not {'times_returned_by_recall', 'distinct_returns', 'last_returned_by_recall'} & second.keys()
    assert [(r['requester'], r['final_rank'], r['counted']) for r in second['delivered_queries']['rows']] == [
        ('example', 2, False), ('example', 1, True)]

    def execute(request, **_waits):
        raw = inspect_evidence(request.reference, store=store, options=InspectionOptions(cursor=request.cursor))
        return RetrievalResponse.success_inspection(request, raw)

    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval', execute)
    monkeypatch.setattr('daecore.time_utils.calendar', lambda: UTC_CALENDAR)
    assert cmd_search(SimpleNamespace(inspect=record.id)) == 0
    markdown = capsys.readouterr().out
    assert f"Last returned by recall: {UTC_CALENDAR.show(latest)}" in markdown
    assert 'Times returned by recall: 2' in markdown and 'Distinct returns: 1' in markdown
    assert cmd_search(SimpleNamespace(inspect=record.id, json=True)) == 0
    cli = json.loads(capsys.readouterr().out)['inspection']
    token = cli['delivered_queries']['continuation']
    assert f'--cursor {token}' in markdown
    for detail in ('asking app=`example`', 'focus=`general`', 'occurrence_id=`cursor`',
                   'retrieval_identity=`example-index`', 'score_kind=`hybrid_fused`'):
        assert detail in markdown
    assert cmd_search(SimpleNamespace(inspect=record.id, cursor=token, json=True)) == 0
    resumed = json.loads(capsys.readouterr().out)['inspection']
    assert [r['final_rank'] for r in resumed['delivered_queries']['rows']] == [2, 1]
    with pytest.raises(InvalidContinuation):
        inspect_evidence(other.id, store=store, options=InspectionOptions(cursor=token))
    # A reply about another memory leaves this history, and its open cursor, as they were.
    store.record_return(response_id='elsewhere', now=latest, occurrence={
        'schema_version': 1, 'occurrence_id': 'elsewhere', 'requester': 'example', 'created_at': format_time(latest),
    }, links=[{'memory_id': other.id, 'incarnation_id': other.incarnation_id,
               'revision_identity': other.correction_revision_identity, 'kind': 'owned_memory', 'final_rank': 1,
               'score_kind': 'hybrid_fused', 'selection_confident': True}])
    continued = rendered(inspect(**args, cursor=first['cursor']))
    assert [r['final_rank'] for r in continued['delivered_queries']['rows']] == [2, 1]
    deliver('backdated', [15], at - timedelta(days=1), False)
    assert rendered(inspect(**args, cursor=first['cursor']))['error']['code'] == 'cursor_stale'
    with pytest.raises(InvalidContinuation, match='history changed'):
        inspect_evidence(record.id, store=store, options=InspectionOptions(cursor=token))
