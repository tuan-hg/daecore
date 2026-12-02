"""Count written recall replies at their two transports. Other reads and a continuation change no facts."""
import asyncio
import json
from types import SimpleNamespace

from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
from daecore.server.lifecycle import get_context
from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server.test_recall_channel_fusion import _memory_ref, _qualify_test_reranker
from tests.server.test_recall_channel_fusion import fused_recall as fused_recall
from tests.server.test_recall_return_selection import deliver
from tests.server.test_recall_support import served as served
from tests.server.test_retrieval_route import _build_app, _drive
from tests.server.test_retrieval_route import registry as registry


def _written(tool, **arguments):
    write = ResponseWrite()
    ctx = SimpleNamespace(request_context=SimpleNamespace(
        request=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}), request_id=7))
    reply = tool(ctx=ctx, **arguments)
    text = reply.content[0].text
    body = json.loads(text)
    assert 'error' not in body, body
    write.append(json.dumps({'jsonrpc': '2.0', 'id': 7, 'result': {'content': [{'type': 'text', 'text': text}]}}).encode())
    asyncio.run(write.finish())
    return body


def _facts(ids):
    with get_context().memory_store().database.query_snapshot() as reader:
        return {shown(k): v for k, v in reader.recall_return_facts(ids).items()}


def test_written_recall_and_its_cursor_have_different_effects_on_the_same_store(fused_recall, monkeypatch):
    server, reranker = fused_recall(memory=24)
    _qualify_test_reranker(server, reranker, monkeypatch)
    tools = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}
    ids = [_memory_ref(i) for i in range(24)]
    args = {'id_prefix': ['mem_'], 'workspaces': 'all'}
    with monkeypatch.context() as weak:
        weak.setattr(reranker, 'rerank', lambda query, passages: [0.0 for _ in passages])
        low = _written(tools['recall'], query='memory note weak', **args)
    assert low['relevance'] == 'low_confidence' and low['items']
    before = _facts(ids)
    for row in low['items']:
        facts = before[row['id']]
        assert (facts['times_returned_by_recall'], facts['distinct_returns']) == (1, 0)
        assert facts['last_returned_by_recall']

    first = _written(tools['recall'], query='passage memory', **args)
    assert [row['rank'] for row in first['items']] == list(range(1, 21))
    after = _facts(ids)
    for row in first['items']:
        old, new = before[row['id']], after[row['id']]
        assert new['times_returned_by_recall'] == old['times_returned_by_recall'] + 1
        assert new['distinct_returns'] == int(row['rank'] <= 10)
        assert new['last_returned_by_recall']
    last = _written(tools['recall'], query='passage memory', cursor=first['cursor'], **args)
    assert last['items'] and last['items'][0]['rank'] == 21
    assert _facts(ids) == after


def test_exact_and_activity_reads_leave_persisted_returns_alone(served):
    tools, _, store = served
    record = store.remember('The review verifies the saved memory.').record
    deliver(SimpleNamespace(store=store), [record.id], at='2026-11-01T12:45:00Z', name='earlier')
    target = shown(record.id)
    before = store.database.recall_return_facts([record.id])
    assert before[record.id] == {'last_returned_by_recall': '2026-11-01T12:45:00Z',
                                 'times_returned_by_recall': 1, 'distinct_returns': 1}
    for tool, inputs in (
        ('browse', {'query': {'where': {'id_prefix': ['mem_']}}, 'workspaces': 'all'}),
        ('inspect', {'id': target}), ('recent_context', {'id_prefix': ['mem_']}),
        ('explore_link', {'root': target, 'workspaces': 'all'}),
    ):
        page = rendered(tools[tool](**inputs))
        ids = [item['id'] for item in page.get('items', ())] if tool != 'inspect' else [page.get('id')]
        assert target in ids, (tool, page)
        assert store.database.recall_return_facts([record.id]) == before, tool


def test_http_search_records_a_low_confidence_reply_without_a_distinct_return(fused_recall, registry, monkeypatch):
    server, reranker = fused_recall(memory=12)
    _qualify_test_reranker(server, reranker, monkeypatch)
    monkeypatch.setattr(reranker, 'rerank', lambda query, passages: [0.0 for _ in passages])
    request = RetrievalRequest.search('memory note', id_prefix=['mem_'], workspaces='all')
    status, payload = _drive(_build_app(monkeypatch), request.to_payload())
    assert status == 200, payload
    reply = RetrievalResponse.from_payload(payload)
    assert reply.selection['status'] == 'low_confidence_best_available' and reply.items
    facts = _facts([_memory_ref(i) for i in range(12)])
    delivered = {shown(item['reference']) for item in reply.items}
    for identity, row in facts.items():
        assert row['times_returned_by_recall'] == int(identity in delivered)
        assert bool(row['last_returned_by_recall']) == (identity in delivered)
        assert row['distinct_returns'] == 0
