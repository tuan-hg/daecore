"""The actual stdout/ASGI boundary withholds responses prepared before cancellation."""
import asyncio
import json
import subprocess
import sys
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.publication import preparation_scope
from daecore.memory.records.contracts import memory_id
from daecore.memory.store import MemoryStore
from daecore.server.http.middleware import RequestSpanASGI
from daecore.server.publication import PUBLICATION_META_KEY, issue_ticket
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record
from tests.server._stdio import exchange
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
_AT = datetime(2026, 10, 26, 12, tzinfo=UTC)


@pytest.fixture
def prepared(tmp_path):
    config = store_config(tmp_path)
    with closing(MemoryStore(config)) as store:
        a = store.remember('Use port 3001.', now=_AT).record
        b = store.remember('The accidental replacement must not escape.', _pending_winner_for=a.id, now=_AT).record
        correction = supersede_record(store, a.id, CorrectionRequest(
            reason='An accidental replacement.', now=_AT,
            expected_revisions=reviewed_revisions(store, a.id, winner=b, winner_created=True),
        ), replacement=Replacement(b, created=True, activate=True))
        body = json.dumps({'tool': 'inspect', 'content': b.content, 'padding': 'x' * (1024 * 1024 + 1)})
        replacement = json.dumps({'tool': 'inspect', 'ok': False, 'code': 'content_publication_changed'})
        with preparation_scope(config, store):
            token = issue_ticket(body, replacement)
        frame = {'jsonrpc': '2.0', 'id': 7, 'result': {'content': [{'type': 'text', 'text': body}],
                                                     '_meta': {PUBLICATION_META_KEY: token}}}
        yield store, correction['correction_id'], frame, replacement, b.content


def test_oversized_prepared_stdio_response_is_replaced_before_stream_write(prepared, monkeypatch):
    store, correction, frame, replacement, secret = prepared
    revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    sent = []

    class Stream:
        async def write(self, line):
            sent.append(line)
            return len(line)

        async def flush(self):
            pass

    async def exercise(_requests, output, _credit):
        await output.write(json.dumps(frame) + '\n')
        await output.flush()

    asyncio.run(exchange(monkeypatch, Stream(), exercise))
    assert len(sent) == 1
    assert secret not in sent[0]
    assert json.loads(sent[0])['result']['content'][0]['text'] == replacement
    assert json.loads(sent[0])['result']['isError'] is True


def test_a_prepared_response_cannot_reuse_proof_after_the_store_disappears(prepared):
    from daecore.server.publication import prepare_handoff

    store, _correction, frame, replacement, secret = prepared
    path = store.database.store_path
    store.close()
    path.unlink()
    body, lease = prepare_handoff(json.dumps(frame).encode('utf-8'))
    try:
        assert secret.encode('utf-8') not in body
        assert json.loads(body)['result']['content'][0]['text'] == replacement
        assert not path.exists()
    finally:
        lease.release()


@pytest.mark.parametrize('committed', [False, True])
def test_a_known_mutation_outcome_survives_revoked_details(prepared, committed):
    import time

    from daecore.server.packets import PendingToolResult, envelope
    from daecore.server.publication import prepare_handoff

    store, correction, _frame, _replacement, secret = prepared
    with preparation_scope(store.authority_config, store):
        packet = (envelope('correct_memory', outcome='superseded', duration_ms=0) if committed else
                  envelope('correct_memory', outcome='refused', ok=False,
                           code='correction_has_dependents', error=secret, duration_ms=0))
        if committed:
            packet.update(content=secret, retry={
                'replayed': True, 'result_availability': 'changed', 'message': secret,
                'current': [{'id': memory_id(secret), 'memory_revision': 'reviewed-token',
                             'state': 'retired', 'reason': secret}],
            })
        result = PendingToolResult(packet)
        serialized = result.serialize(time.perf_counter())
    frame = {'jsonrpc': '2.0', 'id': 8, 'result': serialized.model_dump(by_alias=True, exclude_none=True)}
    revert_correction(store, correction, now=_AT + timedelta(seconds=1))
    body, lease = prepare_handoff(json.dumps(frame).encode('utf-8'))
    try:
        assert secret.encode('utf-8') not in body
        packet = json.loads(json.loads(body)['result']['content'][0]['text'])
        assert packet['outcome'] == ('superseded' if committed else 'refused')
        assert json.loads(body)['result']['isError'] is not committed
        if committed:
            assert packet['retry']['result_availability'] == 'unavailable'
        else:
            assert packet['error']['code'] == 'correction_has_dependents'
        assert 'may have committed' not in body.decode('utf-8')
    finally:
        lease.release()


def test_actual_stdout_handoff_holds_off_another_process_until_flush(prepared, monkeypatch):
    store, correction, frame, _replacement, secret = prepared
    children, sent = [], []

    class Stream:
        async def write(self, line):
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).parents[1] / 'memory' / '_cancel_process.py'),
                 str(store.authority_config.repo_root), correction],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            children.append(child)
            assert child.stdout.readline().strip() == 'ready'
            with pytest.raises(subprocess.TimeoutExpired):
                child.wait(timeout=0.25)
            assert store.get(memory_id(secret)) is not None
            sent.append(line)
            return len(line)

        async def flush(self):
            assert children[0].poll() is None

    async def exercise(_requests, output, _credit):
        await output.write(json.dumps(frame) + '\n')
        await output.flush()

    try:
        asyncio.run(exchange(monkeypatch, Stream(), exercise))
        output, error = children[0].communicate(timeout=20)
        assert children[0].returncode == 0, output + error
        assert 'canceled' in output
        assert len(sent) == 1 and secret in sent[0]
        assert not any(record.content == secret for record in store.list_records(include_inactive=True))
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=20)


@pytest.mark.parametrize('sse,method', [(False, 'POST'), (True, 'POST'), (True, 'GET')])
def test_fragmented_http_and_get_sse_check_the_result_ticket_before_any_content(prepared, sse, method):
    store, correction, frame, replacement, secret = prepared
    wire = json.dumps(frame).encode()
    if sse:
        wire = b'event: message\r\ndata: ' + wire + b'\r\n\r\n'
    sent = []

    async def app(scope, receive, send):
        await send({'type': 'http.response.start', 'status': 200,
                    'headers': [(b'content-type', b'text/event-stream' if sse else b'application/json'),
                                (b'content-length', str(len(wire)).encode())]})
        # Cancellation after headers must not wait on its own response.
        revert_correction(store, correction, now=_AT + timedelta(seconds=1))
        middle = len(wire) // 2
        await send({'type': 'http.response.body', 'body': wire[:middle], 'more_body': True})
        assert not any(message.get('body') for message in sent)
        await send({'type': 'http.response.body', 'body': wire[middle:], 'more_body': False})

    async def receive():
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message):
        sent.append(message)

    asyncio.run(RequestSpanASGI(app)({'type': 'http', 'path': '/mcp', 'method': method}, receive, send))
    body = b''.join(message.get('body', b'') for message in sent)
    assert secret.encode() not in body
    assert b'content-length' not in dict(sent[0]['headers'])
    payload = body.decode().split('data: ', 1)[1].strip() if sse else body
    assert json.loads(payload)['result']['content'][0]['text'] == replacement


def test_a_served_read_carries_the_ticket_the_boundary_checks(served):
    """The guard stamps a read with the publication it was prepared under. Without that ticket, the boundary
    could not withhold a reply whose content changed before it was written."""
    tools, _base, store = served
    record = make_record('The relay copy is published before each runtime switch.')
    set_exact_record_state(store, [record])
    result = tools['inspect'](id=record.id, workspaces='all')
    assert result.meta and result.meta.get(PUBLICATION_META_KEY)
