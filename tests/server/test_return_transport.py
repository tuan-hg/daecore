"""The real SDK writes recorded responses without an acknowledgement method."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests._helpers.processes import PROCESS_START

ROOT = Path(__file__).resolve().parents[2]

_STDIO = r"""
import asyncio, json, threading, time
import anyio
from mcp.server.mcpserver import MCPServer, Context
from daecore.relay_support import protocol
from daecore.server import recall_returns, response_write
from daecore.server.packets import ToolPacket, envelope, PendingToolResult
from daecore.server.response_write import serve_stdio, RESPONSE_WRITE_SCOPE_KEY

server = MCPServer('return-probe')
recording_started, release_recording = threading.Event(), threading.Event()
tool_started = asyncio.Event()
recordings = []
def record_reply(value, serving):
    recording_started.set()
    assert release_recording.wait(8), 'test never released the recall recorder'
    recordings.append(value)
recall_returns.record_written = record_reply

@server.tool(structured_output=False)
async def recall(ctx: Context, pause: bool = False) -> ToolPacket:
    if pause:
        tool_started.set()
        await asyncio.Event().wait()
    write = ctx.request_context.request.scope[RESPONSE_WRITE_SCOPE_KEY]
    result = PendingToolResult(envelope('recall', outcome='served', duration_ms=0.0)).serialize(time.perf_counter())
    write.prepare(ctx.request_context.request_id, result.content[0].text, 'one return')
    return result


@server.tool()
def health() -> str:
    return 'healthy'

async def main():
    incoming, read = anyio.create_memory_object_stream(16)
    outgoing, written = anyio.create_memory_object_stream(16)
    class Input:
        def __aiter__(self): return self
        async def __anext__(self):
            try: return await read.receive()
            except anyio.EndOfStream: raise StopAsyncIteration
    class Output:
        async def write(self, line):
            self.frame = json.loads(line)
            return len(line)
        async def flush(self):
            await outgoing.send(self.frame)
    task = asyncio.create_task(serve_stdio(server, stdin=Input(), stdout=Output()))
    async def send(frame):
        if PROTOCOL == '2026-07-28':
            frame.setdefault('params', {}).setdefault('_meta', {}).update({
                'io.modelcontextprotocol/protocolVersion': protocol._DAEMON_MCP_PROTOCOL_VERSION,
                'io.modelcontextprotocol/clientInfo': {'name': 'probe', 'version': '1'},
                'io.modelcontextprotocol/clientCapabilities': {},
            })
        await incoming.send(json.dumps(frame)+'\n')
    async def result(request_id):
        while True:
            frame = await asyncio.wait_for(written.receive(), 5)
            if frame.get('id') == request_id:
                assert 'error' not in frame, frame
                return frame
    try:
        if PROTOCOL != '2026-07-28':
            await send({'jsonrpc':'2.0','id':0,'method':'initialize','params':{
                'protocolVersion':PROTOCOL,'capabilities':{},'clientInfo':{'name':'probe','version':'1'}}})
            await result(0)
            await send({'jsonrpc':'2.0','method':'notifications/initialized'})
        await send({'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':'recall','arguments':{'pause':True}}})
        await asyncio.wait_for(tool_started.wait(), 5)
        await send({'jsonrpc':'2.0','method':'notifications/cancelled','params':{'requestId':1}})
        await send({'jsonrpc':'2.0','id':2,'method':'tools/call','params':{'name':'health','arguments':{}}})
        assert (await result(2))['result']['content'][0]['text'] == 'healthy'
        assert recordings == [] and not recording_started.is_set()
        await send({'jsonrpc':'2.0','id':3,'method':'tools/call','params':{'name':'recall','arguments':{}}})
        answer = await result(3)
        assert len(answer['result']['content']) == 1 and not answer['result'].get('structuredContent'), answer
        assert not answer['result'].get('isError'), answer
        assert json.loads(answer['result']['content'][0]['text'])['outcome'] == 'served', answer
        assert await anyio.to_thread.run_sync(recording_started.wait, 5)
        await send({'jsonrpc':'2.0','id':4,'method':'tools/call','params':{'name':'health','arguments':{}}})
        assert (await result(4))['result']['content'][0]['text'] == 'healthy'
        assert recordings == [], 'health must arrive while recall recording is still blocked'
    finally:
        release_recording.set()
        await incoming.aclose()
        await asyncio.wait_for(task, 10)
    assert recordings == ['one return'], recordings

anyio.run(main)
print('stdio-return-ok')
"""


def _run(script, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "DAECORE_HOME": str(tmp_path / "home")}
    result = subprocess.run(
        [sys.executable, "-c", PROCESS_START + script, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, (result.stdout, result.stderr[-6000:])
    return result.stdout


@pytest.mark.smoke
@pytest.mark.parametrize("protocol", ["2025-06-18", "2026-07-28"])
def test_real_stdio_cancellation_and_recording_do_not_block_later_responses(tmp_path, protocol):
    assert "stdio-return-ok" in _run("PROTOCOL = " + repr(protocol) + "\n" + _STDIO, tmp_path)


_HTTP_APP = r"""
import asyncio, json, os, sys, threading
from pathlib import Path
from types import SimpleNamespace
from mcp.server.mcpserver import Context
from daecore.daemon.attachments import AttachmentRegistry, install_registry
from daecore.memory.store import MemoryStore
from daecore.security import key_material
from daecore.server import transport, recall_returns, response_write
from daecore.server.packets import ToolPacket, envelope, PendingToolResult
from daecore.relay_support import protocol
from daecore.relay_support.http_transport import daemon_headers, parse_response_body
from tests.server._auth_support import ticket_header_bytes
from daecore.server.reads import execution as read_execution
from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
import daecore.server.application as server
app_server = server.create_application(server.AgentFeatures(classifier_installed=True))
from daecore.server.lifecycle import get_context, close_serving

home = Path(sys.argv[1])
os.environ['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
key_material.provisioning_order = tuple
store = MemoryStore(SimpleNamespace(repo_root=home, memory_root=home/'memory'))
record = store.remember('a response through the authenticated daemon').record
weak_record = store.remember('best available evidence below the cutoff').record
serving = get_context()
serving.memory_store = lambda *, prepare=True: store
serving.config = lambda: SimpleNamespace(index_path=home/'index.db')
registry = install_registry(AttachmentRegistry())
registry.install_attach_token('test-token')
body = 'the exact visible evidence: café\u2028next line'
bundle = {'query':'which gate?', 'items':[{'memory_id':record.id, 'kind':'owned_memory',
    'memory_revision':store.observe(record.id).memory_revision,
    'revision_identity':record.correction_revision_identity, 'incarnation_id':record.incarnation_id}]}
bundle['items'][0].update(channel='generated_memory', excerpt=body, excerpt_exact=True,
    original_length=len(body), selection_confident=True, usefulness_probability=0.9, rank=1)
bundle['items'].append(dict(bundle['items'][0], memory_id=weak_record.id, rank=2,
    memory_revision=store.observe(weak_record.id).memory_revision,
    revision_identity=weak_record.correction_revision_identity, incarnation_id=weak_record.incarnation_id,
    selection_confident=False, usefulness_probability=0.2))
bundle['selection'] = {'policy':'relevance-threshold', 'status':'confident', 'depth':2,
    'calibration_id':'a'*64, 'estimated_precision':0.55}
def controlled_execution(request):
    response = RetrievalResponse.success_search(request, items=read_execution._public_items(bundle),
        selection=bundle['selection'], ranking={
            'pipeline':'hybrid_rerank', 'fusion':'rrf', 'embedder':'embedder', 'reranker':'reranker',
            'reranker_state':'served', 'generation':1, 'index_signature':'b'*16,
            'memory_pipeline':'hybrid_rerank', 'identity':'c'*64}, channels={
            'corpus':{'attempted':True,'delivered':0,'degraded':False,'reason':None},
            'memory':{'attempted':True,'delivered':2,'degraded':False,'reason':None}})
    return read_execution.RetrievalExecution(request=request, response=response, bundle=bundle)
read_execution.execute_retrieval = controlled_execution
app_server.remove_tool('recall')
tool_entered, client_left = threading.Event(), threading.Event()
@app_server.tool(name='recall', structured_output=False)
def controlled_recall(ctx: Context) -> ToolPacket:
    tool_entered.set()
    assert client_left.wait(10)
    result = PendingToolResult({**envelope('recall', outcome='served', duration_ms=0.0),
                          'items': [{'id': record.id, 'content': body,
                                     'memory_revision': bundle['items'][0]['memory_revision']}]})
    response_write.prepare_return(result, bundle=bundle, request=ctx.request_context.request,
        request_id=ctx.request_context.request_id, requester='probe', retrieval_identity='test-ranking', eligible=True)
    return result.serialize(__import__('time').perf_counter())
# Screen arguments against the replacement, as startup screens the registered tools.
from daecore.server.tool_requests import harden_registered_tool_arguments
harden_registered_tool_arguments(app_server)
app = app_server.streamable_http_app()
"""

_HTTP = _HTTP_APP + r"""
async def drive(*, fail=False, disconnect=False):
    tool_entered.clear()
    client_left.clear()
    if not disconnect:
        client_left.set()
    frame = {'jsonrpc':'2.0','id':7,'method':'tools/call','params':{'name':'recall','arguments':{}}}
    frame.setdefault('params', {}).setdefault('_meta', {}).update({
                'io.modelcontextprotocol/protocolVersion': protocol._DAEMON_MCP_PROTOCOL_VERSION,
                'io.modelcontextprotocol/clientInfo': {'name': 'probe', 'version': '1'},
                'io.modelcontextprotocol/clientCapabilities': {},
            })
    payload = frame if ROUTE == '/mcp' else RetrievalRequest.search('which gate?', cwd=str(home)).to_payload()
    raw = json.dumps(payload).encode()
    sent, messages = False, []
    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {'type':'http.request','body':raw,'more_body':False}
        if disconnect:
            await asyncio.to_thread(tool_entered.wait, 10)
            client_left.set()
            return {'type':'http.disconnect'}
        await asyncio.Event().wait()
    async def send(message):
        if fail and message['type']=='http.response.body' and message.get('body'):
            raise BrokenPipeError('client pipe failed')
        if message['type']=='http.response.body':
            assert store.database._connection().execute('SELECT count(*) FROM response_writes').fetchone()[0] == 0
        messages.append(message)
    scope={'type':'http','http_version':'1.1','method':'POST','path':ROUTE,'raw_path':ROUTE.encode(),
        'query_string':b'','scheme':'http','server':('127.0.0.1',7424),'client':('127.0.0.1',1234),'root_path':'',
        'headers':[ticket_header_bytes(registry,'test-token'), *[(k.lower().encode(),v.encode())
            for k,v in {**daemon_headers(frame),'Host':'127.0.0.1:7424','Content-Length':str(len(raw))}.items()]]}
    try:
        await app(scope,receive,send)
    except Exception:
        if not fail: raise
    if disconnect:
        assert tool_entered.is_set(), 'the call must have started before the client left'
        assert not any(message['type']=='http.response.body' and message.get('body') for message in messages), messages
    elif not fail:
        start=next(message for message in messages if message['type']=='http.response.start')
        assert start['status']==200, messages
        wire=b''.join(message.get('body',b'') for message in messages if message['type']=='http.response.body')
        content_type=dict(start['headers']).get(b'content-type',b'').decode()
        if ROUTE == '/mcp':
            answer=next(row for row in parse_response_body(wire.decode(),content_type) if row.get('id')==7)
            assert len(answer['result']['content']) == 1 and not answer['result'].get('structuredContent'), answer
            assert json.loads(answer['result']['content'][0]['text'])['items'][0]['content'] == body, answer
            assert not answer['result'].get('isError'), answer
            assert json.loads(answer['result']['content'][0]['text'])['outcome']=='served', answer
        else:
            answer=RetrievalResponse.from_payload(json.loads(wire))
            assert answer.ok and answer.items[0]['excerpt']==body
            assert answer.items[0]['memory_revision']==bundle['items'][0]['memory_revision']

async def main():
    requests, results=asyncio.Queue(),asyncio.Queue()
    task=asyncio.create_task(app({'type':'lifespan'},requests.get,results.put))
    await requests.put({'type':'lifespan.startup'})
    assert (await results.get())['type']=='lifespan.startup.complete'
    try:
        await drive(fail=True)
        assert store.database._connection().execute('SELECT count(*) FROM response_writes').fetchone()[0] == 0
        if ROUTE == '/mcp':
            await drive(disconnect=True)
            assert store.database._connection().execute('SELECT count(*) FROM response_writes').fetchone()[0] == 0
        await drive()
    finally:
        await requests.put({'type':'lifespan.shutdown'})
        await task
asyncio.run(main())
conn=store.database._connection()
assert conn.execute('SELECT count(*) FROM response_writes').fetchone()[0]==1
assert conn.execute('SELECT count(*) FROM query_occurrences').fetchone()[0]==1
assert not any('which gate' in str(value) for row in conn.execute('SELECT * FROM query_occurrences') for value in tuple(row))
assert conn.execute('SELECT count(*) FROM query_result_links WHERE counted=1').fetchone()[0]==1
assert conn.execute('SELECT count(*) FROM query_result_links WHERE counted=0').fetchone()[0]==1
# A recall writes no memory event: the two saves wrote the only ones.
assert conn.execute('SELECT count(*) FROM events').fetchone()[0]==2
assert store.observe(record.id).memory_revision==bundle['items'][0]['memory_revision']
close_serving()
store.close()
print('http-return-ok')
"""


_SOCKET = _HTTP_APP + r"""
import logging, time, urllib.request, uvicorn
from daecore.daemon import drain
from daecore.daemon.tls import generate_identity, server_config
from daecore.relay_support import identity, pinned_http

client_gone = threading.Event()

async def observed(scope, receive, send):
    async def watched():
        message = await receive()
        if message.get('type') == 'http.disconnect':
            client_gone.set()
        return message
    await app(scope, watched, send)

errors = []
class Errors(logging.Handler):
    def emit(self, record):
        errors.append(record.getMessage())

certificate, key = generate_identity()
config = server_config(observed, host='127.0.0.1', port=0, certificate=certificate, private_key=key, log_level='error')
logging.getLogger('uvicorn.error').addHandler(Errors())
served = uvicorn.Server(config)
thread = threading.Thread(target=served.run, daemon=True)
thread.start()
deadline = time.monotonic() + 30
while not served.started:
    assert time.monotonic() < deadline and thread.is_alive(), 'the server did not start'
    time.sleep(0.01)
port = served.servers[0].sockets[0].getsockname()[1]

def post(cancellation=None):
    frame = {'jsonrpc':'2.0','id':7,'method':'tools/call','params':{'name':'recall','arguments':{}}}
    frame.setdefault('params', {}).setdefault('_meta', {}).update({
                'io.modelcontextprotocol/protocolVersion': protocol._DAEMON_MCP_PROTOCOL_VERSION,
                'io.modelcontextprotocol/clientInfo': {'name': 'probe', 'version': '1'},
                'io.modelcontextprotocol/clientCapabilities': {},
            })
    name, value = ticket_header_bytes(registry, 'test-token')
    headers = {**daemon_headers(frame), 'Host': '127.0.0.1:7424', name.decode(): value.decode()}
    request = urllib.request.Request(f'https://127.0.0.1:{port}{ROUTE}', data=json.dumps(frame).encode(),
                                     headers=headers, method='POST')
    with identity.urlopen(request, timeout=20, certificate=certificate, cancellation=cancellation) as response:
        return response.status, response.read()

def writes():
    return store.database._connection().execute('SELECT count(*) FROM response_writes').fetchone()[0]

def settled(predicate):
    deadline = time.monotonic() + 15
    while not predicate():
        assert time.monotonic() < deadline, 'the request did not settle'
        time.sleep(0.02)

cancellation = pinned_http.Cancellation()
outcome = []
def cancelled_call():
    try:
        outcome.append(post(cancellation))
    except OSError as exc:
        outcome.append(exc)
caller = threading.Thread(target=cancelled_call)
caller.start()
assert tool_entered.wait(15)
started = time.monotonic()
cancellation.request()
caller.join(5)
assert not caller.is_alive() and time.monotonic() - started < 5, 'cancelling must free the caller at once'
assert isinstance(outcome[0], OSError), outcome
assert client_gone.wait(10), 'the daemon must see the connection end'
client_left.set()
settled(lambda: drain.get_controller().active_request_count == 0)
assert writes() == 0, 'an undelivered reply records no recall return'

tool_entered.clear()
status, body = post()
assert status == 200, body
settled(lambda: writes() == 1)
served.should_exit = True
thread.join(15)
assert errors == [], errors
close_serving()
store.close()
print('socket-cancel-ok')
"""


def test_a_cancel_crosses_a_real_socket_and_records_nothing(tmp_path):
    assert "socket-cancel-ok" in _run("ROUTE = '/mcp'\n" + _SOCKET, tmp_path)


@pytest.mark.smoke
@pytest.mark.parametrize("route", ["/mcp", "/retrieval"])
def test_authenticated_http_response_writes_its_delivery_records_after_send(tmp_path, route):
    assert "http-return-ok" in _run("ROUTE = " + repr(route) + "\n" + _HTTP, tmp_path)


def test_real_stdio_descriptors_keep_accidental_prints_out_of_the_response(tmp_path):
    import json
    import threading

    script = r"""
import anyio, os, sys
from pathlib import Path
from mcp.server.mcpserver import MCPServer, Context
from daecore.server import recall_returns, response_write
from daecore.server.response_write import serve_stdio, RESPONSE_WRITE_SCOPE_KEY
server = MCPServer('pipe-probe')
def record_reply(value, serving):
    Path(sys.argv[1], 'completed').write_text(value)
recall_returns.record_written = record_reply
@server.tool()
def recall(ctx: Context) -> str:
    print('accidental Python output')
    os.write(1, b'accidental native output\n')
    write = ctx.request_context.request.scope[RESPONSE_WRITE_SCOPE_KEY]
    write.prepare(ctx.request_context.request_id, 'evidence', 'written')
    return 'evidence'
anyio.run(serve_stdio, server)
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "DAECORE_HOME": str(tmp_path / "home")}
    process = subprocess.Popen(
        [sys.executable, "-c", PROCESS_START + script, str(tmp_path)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    lines = []
    ready = threading.Event()

    def read_reply():
        lines.append(process.stdout.readline())
        ready.set()

    reader = threading.Thread(target=read_reply, daemon=True)
    reader.start()
    try:
        frame = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "recall",
                "arguments": {},
                "_meta": {
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientInfo": {"name": "probe", "version": "1"},
                    "io.modelcontextprotocol/clientCapabilities": {},
                },
            },
        }
        process.stdin.write(json.dumps(frame) + "\n")
        process.stdin.flush()
        assert ready.wait(15), "stdio produced no response"
        assert json.loads(lines[0])["result"]["content"] == [{"type": "text", "text": "evidence"}]
        process.stdin.close()
        assert process.wait(timeout=15) == 0
        assert (tmp_path / "completed").read_text() == "written"
        assert process.stdout.read() == ""
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        reader.join(timeout=2)
        process.stdout.close()
        process.stderr.close()
