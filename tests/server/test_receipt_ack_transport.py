"""One delivery receipt through the real sessionless transport, end to end.

`tests/conftest.py` installs a fake MCP server module for the whole pytest
process, so the only place the real SDK's inbound envelope ladder runs is a
fresh subprocess. This probe builds the acknowledgement exactly as the relay
does, drives the real ``daecore.server`` application on the 2026 era, and
then reads the encrypted store: the claim under test is not the outcome
string but that one rank-1 owned delivery leaves exactly one settlement
row, one query occurrence, its result link, one qualifying ``DELIVERED``
event, and a moved lifecycle anchor. The same probe pins the regression
class by sending the bare frame the relay used to send and asserting the
daemon refuses it before dispatch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'

_PROBE = r'''
import asyncio, importlib.util, json, os, sys
from pathlib import Path
from types import SimpleNamespace

home = Path(sys.argv[1])
os.environ['DAECORE_HOME'] = str(home / 'home')
(home / 'home').mkdir(parents=True, exist_ok=True)
os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'

from daecore.security import key_material
key_material.provisioning_order = tuple

from daecore.memory.schema import MemoryEventType
from daecore.memory.store import MemoryStore
from daecore.server import delivery

delivery.configure_receipt_key(b'r' * 32)
delivery.reset_outstanding()
delivery.reset_epoch_cache()

store = MemoryStore(SimpleNamespace(repo_root=home, memory_root=home / 'memory'))
record = store.remember('a durable observation about the gate').record
before = store.get(record.id)
epoch = delivery.current_epoch(store)
body = 'the rendered packet body'
issued = delivery.issue_receipt(
    bundle={
        'query': 'why is the gate closed',
        'items': [{
            'memory_id': record.id,
            'kind': 'owned_memory',
            'revision_identity': record.correction_revision_identity,
            'score_kind': 'hybrid_fused',
        }],
    },
    body=body, episode='episode-1', requester='probe', epoch=epoch,
)
assert issued is not None

spec = importlib.util.spec_from_file_location('relay_under_probe', sys.argv[2])
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)

response_frame = {
    'jsonrpc': '2.0', 'id': 7,
    'result': {
        'content': [{'type': 'text', 'text': body}],
        '_meta': {relay.RECEIPT_META_KEY: issued['token']},
    },
}
stripped = relay._strip_receipt(response_frame)
assert stripped is not None
token, digest = stripped
assert issued['token'] not in json.dumps(response_frame), 'token must not reach the host'

import daecore.server as srv
srv._get_memory_store = lambda: store
srv._get_config = lambda: SimpleNamespace(index_path=home / 'index.db')
app = srv.mcp.streamable_http_app()


async def drive(frame):
    """One POST on the sessionless era, exactly as the relay sends it."""
    headers = relay._era_headers(frame, session_id=None, era=relay._ERA_MODERN)
    payload = json.dumps(frame).encode('utf-8')
    messages, sent, never = [], False, asyncio.Event()

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {'type': 'http.request', 'body': payload, 'more_body': False}
        await never.wait()
        return {'type': 'http.disconnect'}

    async def send(message):
        messages.append(dict(message))

    scope = {
        'type': 'http', 'http_version': '1.1', 'method': 'POST', 'path': '/mcp',
        'raw_path': b'/mcp', 'query_string': b'',
        'headers': [
            (k.lower().encode(), v.encode('latin-1'))
            for k, v in {**headers, 'Host': '127.0.0.1:7424',
                         'Content-Length': str(len(payload))}.items()
        ],
        'scheme': 'http', 'server': ('127.0.0.1', 7424),
        'client': ('127.0.0.1', 1234), 'root_path': '',
    }
    await app(scope, receive, send)
    assert any(m['type'] == 'http.response.start' for m in messages), messages
    start = next(m for m in messages if m['type'] == 'http.response.start')
    raw = b''.join(m.get('body', b'') for m in messages if m['type'] == 'http.response.body')
    content_type = next(
        (v.decode() for k, v in start.get('headers', []) if k.lower() == b'content-type'), '',
    )
    return start['status'], relay._parse_response_body(raw.decode('utf-8'), content_type)


async def session():
    """The session manager runs once per application, as under uvicorn."""
    lifespan_in, lifespan_out = asyncio.Queue(), asyncio.Queue()
    task = asyncio.create_task(app({'type': 'lifespan'}, lifespan_in.get, lifespan_out.put))
    await lifespan_in.put({'type': 'lifespan.startup'})
    started = await lifespan_out.get()
    assert started['type'] == 'lifespan.startup.complete', started
    try:
        # The regression class: the bare frame is refused before dispatch.
        bare = relay._ack_frame(token, digest)
        status, frames = await drive(bare)
        assert status == 400, status
        assert frames and frames[0]['error']['code'] == -32602, frames
        assert delivery.outstanding_count() == 1

        # The relay's real request settles.
        ack = relay._ack_request(token, digest, relay._RelayState(), relay._ERA_MODERN)
        status, frames = await drive(ack)
        assert status == 200, (status, frames)
        answer = next(f for f in frames if f.get('id') == ack['id'])
        assert relay._classify_ack_frames(frames, ack['id']) == relay.ACK_OUTCOME_COMMITTED, answer
        assert answer['result']['credited'] == [record.id]

        # A replay is a duplicate and writes nothing twice.
        again = relay._ack_request(token, digest, relay._RelayState(), relay._ERA_MODERN)
        status, frames = await drive(again)
        assert relay._classify_ack_frames(frames, again['id']) == relay.ACK_OUTCOME_DUPLICATE
    finally:
        await lifespan_in.put({'type': 'lifespan.shutdown'})
        await task


asyncio.run(session())

conn = store.backend._connection()
counts = {
    table: conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
    for table in ('delivery_receipts', 'query_occurrences', 'query_result_links')
}
counts['delivered_events'] = conn.execute(
    "SELECT COUNT(*) FROM events WHERE event_type = ?", (MemoryEventType.DELIVERED.value,),
).fetchone()[0]
counts['credited_links'] = conn.execute(
    'SELECT COUNT(*) FROM query_result_links WHERE lifecycle_credit = 1'
).fetchone()[0]
after = store.get(record.id)
events = [
    json.loads(line)
    for line in (home / 'home' / 'mcp_events.jsonl').read_text(encoding='utf-8').splitlines()
    if line.strip()
]
store.close()
print(json.dumps({
    'counts': counts,
    'basis_before': before.dormancy_basis_event_type,
    'basis_after': after.dormancy_basis_event_type,
    'dormant_moved': after.dormant_at > before.dormant_at,
    'outstanding': delivery.outstanding_count(),
    'settlement_events': [
        (e['kind'], e['outcome'], e['credited']) for e in events
        if e['kind'] == 'delivery_receipt_settlement'
    ],
}))
'''


@pytest.mark.smoke
def test_one_rank_one_delivery_settles_through_the_real_modern_transport(tmp_path):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(SRC)
    result = subprocess.run(
        [sys.executable, '-c', _PROBE, str(tmp_path), str(SRC / 'daecore' / 'relay.py')],
        capture_output=True, text=True, env=env, timeout=180,
    )
    assert result.returncode == 0, (
        f'probe failed: rc={result.returncode}\nstdout={result.stdout!r}\n'
        f'stderr={result.stderr[-4000:]!r}'
    )
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report['counts'] == {
        'delivery_receipts': 1,
        'query_occurrences': 1,
        'query_result_links': 1,
        'delivered_events': 1,
        'credited_links': 1,
    }
    assert (report['basis_before'], report['basis_after']) == ('created', 'delivered')
    assert report['dormant_moved'] is True
    assert report['outstanding'] == 0
    assert report['settlement_events'] == [
        ['delivery_receipt_settlement', 'committed', 1],
        ['delivery_receipt_settlement', 'duplicate', 0],
    ]
