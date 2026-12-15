"""Attribution stays stable across real SDK request proxies and concurrency."""
import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS, MODERN_PROTOCOL_VERSIONS

from daecore.server import attribution
from tests._helpers.mcp_context import request_context

_ROOT = Path(__file__).resolve().parents[2]

# The relay's own stamp, through the real SDK server, to the attribution reader.
_RELAYED_CLIENT = r"""
import asyncio, json
import anyio
from mcp.server.mcpserver import MCPServer, Context
import sys
from daecore.server.attribution import extract_agent_attribution, memory_producer_id
from daecore.server.response_write import serve_stdio

server = MCPServer('attribution-probe')

@server.tool()
def producer(ctx: Context) -> str:
    return memory_producer_id(extract_agent_attribution(ctx)[0])

async def main():
    incoming, read = anyio.create_memory_object_stream(8)
    outgoing, written = anyio.create_memory_object_stream(8)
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
    await incoming.send(json.dumps(json.loads(sys.argv[1])) + '\n')
    answer = await asyncio.wait_for(written.receive(), 10)
    print('producer=' + answer['result']['content'][0]['text'])
    await incoming.aclose()
    await asyncio.wait_for(task, 10)

anyio.run(main)
"""


@pytest.mark.parametrize('label,producer', [('devin', 'devin'), (None, 'rmcp')])
def test_the_name_the_relay_stamps_is_the_one_the_real_server_attributes(tmp_path, label, producer):
    env = {**os.environ, 'PYTHONPATH': str(_ROOT / 'src'), 'DAECORE_HOME': str(tmp_path / 'home')}
    env.pop('DAECORE_CLIENT_NAME', None)
    if label is not None:
        env['DAECORE_CLIENT_NAME'] = label
    import json

    from tests.relay.contract._native import source_command
    from tests.relay.contract._peer import serving
    from tests.relay.contract._process import Relay, result

    relay = Relay(source_command(), tmp_path)
    with serving(relay) as peer, relay.connect(url=peer.url, client=label) as connection:
        connection.call('initialize', 0, protocolVersion='2025-06-18', capabilities={},
                        clientInfo={'name': 'rmcp', 'version': '9'})
        assert connection.call('tools/call', 1, name='producer', arguments={}) == result(1, {'echo': 1})
        sent, = peer.matching('tools/call')
    env.pop('DAECORE_CLIENT_NAME', None)
    run = subprocess.run([sys.executable, '-c', _RELAYED_CLIENT, json.dumps(sent)], env=env, capture_output=True,
                         text=True, timeout=60, check=False)
    assert f'producer={producer}' in run.stdout, (run.stdout, run.stderr[-4000:])


@pytest.mark.parametrize('version', HANDSHAKE_PROTOCOL_VERSIONS + MODERN_PROTOCOL_VERSIONS)
def test_relay_episode_takes_precedence_on_every_supported_protocol(version):
    ctx, connection = request_context('Claude  Code', version=version, meta={attribution.EPISODE_META_KEY: 'ep-a'})
    assert attribution.extract_agent_attribution(ctx) == ('claude-code', 'ep-a')
    assert attribution.CONNECTION_STATE_KEY not in connection.state


@pytest.mark.parametrize('episode,expected', [('ep-dict', 'ep-dict'), ('x' * 500, 'x' * 128), ('  ', attribution.UNATTRIBUTED_SESSION)])
def test_episode_dict_bounds_and_absence(episode, expected):
    ctx, _ = request_context(version=MODERN_PROTOCOL_VERSIONS[0])
    ctx.request_context.meta = {attribution.EPISODE_META_KEY: episode}
    assert attribution.extract_agent_attribution(ctx)[1] == expected


@pytest.mark.parametrize('meta,expected', [
    ({attribution.CWD_META_KEY: 'C:/work/project'}, 'C:/work/project'),
    ({attribution.CWD_META_KEY: '  '}, None),
    ({attribution.CWD_META_KEY: 42}, None),
    ({}, None),
    (None, None),
    (SimpleNamespace(model_extra={attribution.CWD_META_KEY: 'C:/not-request-metadata'}), None),
])
def test_workspace_path_comes_only_from_the_sdk_request_metadata(meta, expected):
    ctx, _ = request_context()
    ctx.request_context.meta = meta
    assert attribution.request_cwd(ctx) == expected


def test_workspace_path_without_an_active_sdk_request_is_unresolved():
    from mcp.server.mcpserver import Context

    assert attribution.request_cwd(None) is None
    assert attribution.request_cwd(Context()) is None


def test_workspace_path_survives_real_request_metadata_decoding():
    from mcp.types import RequestParams

    params = RequestParams.model_validate({'_meta': {'progressToken': 7, 'cwd': 'C:/projects/workspace'}})
    ctx, _ = request_context(meta=params.meta)
    assert attribution.request_cwd(ctx) == 'C:/projects/workspace'


@pytest.mark.parametrize('version', HANDSHAKE_PROTOCOL_VERSIONS)
def test_handshake_identity_survives_new_request_proxies(version):
    first, connection = request_context(version=version)
    second, _ = request_context(version=version, connection=connection)
    other, _ = request_context(version=version)
    identity = attribution.extract_agent_attribution(first)[1]
    assert attribution.extract_agent_attribution(second)[1] == identity
    assert connection.state[attribution.CONNECTION_STATE_KEY] == identity
    assert attribution.extract_agent_attribution(other)[1] != identity


@pytest.mark.parametrize('version', MODERN_PROTOCOL_VERSIONS + ('future-version',))
def test_non_handshake_requests_never_mint_a_connection_episode(version):
    ctx, connection = request_context(version=version)
    assert attribution.extract_agent_attribution(ctx)[1] == attribution.UNATTRIBUTED_SESSION
    assert attribution.CONNECTION_STATE_KEY not in connection.state


def test_missing_connection_fails_closed_without_stamping_the_proxy():
    session = SimpleNamespace(client_params=None)
    ctx = SimpleNamespace(session=session, request_context=None)
    assert attribution.extract_agent_attribution(ctx) == ('unknown', attribution.UNATTRIBUTED_SESSION)
    assert vars(session) == {'client_params': None}


def test_ctx_less_identity_is_process_scoped():
    first = attribution.extract_agent_attribution(None)
    assert first[0] == 'unknown'
    assert first == attribution.extract_agent_attribution(None)
    assert first[1] != attribution.UNATTRIBUTED_SESSION


def test_concurrent_requests_mint_one_connection_episode(monkeypatch):
    first, connection = request_context()
    second, _ = request_context(connection=connection)
    barrier = threading.Barrier(2)
    generate = uuid.uuid4

    def competing():
        result = generate()
        barrier.wait(5)
        return result

    monkeypatch.setattr(uuid, 'uuid4', competing)
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(attribution.extract_agent_attribution, ctx) for ctx in (first, second)]
        values = [future.result(5)[1] for future in futures]
    assert values[0] == values[1] == connection.state[attribution.CONNECTION_STATE_KEY]
