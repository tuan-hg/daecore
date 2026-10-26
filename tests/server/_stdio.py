"""Drive the production stdout handoff without starting a daemon."""
from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, serve_stdio


async def exchange(monkeypatch, stream, exercise):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from mcp import types
    from mcp.server import stdio
    from mcp.shared.message import SessionMessage

    class Reader:
        async def receive(self):
            return SessionMessage(types.JSONRPCRequest(
                jsonrpc='2.0', id=7, method='tools/call', params={'name': 'recall'},
            ))

    @asynccontextmanager
    async def sdk_stdio(*, stdin, stdout):
        yield Reader(), stdout

    async def run(requests, output, _options):
        message = await requests.receive()
        write = message.metadata.request_context.scope[RESPONSE_WRITE_SCOPE_KEY]
        write.prepare(7, 'evidence', 'written')
        await exercise(requests, output, write)

    monkeypatch.setattr(stdio, 'stdio_server', sdk_stdio)
    server = SimpleNamespace(_lowlevel_server=SimpleNamespace(
        run=run, create_initialization_options=lambda: None,
    ))
    await serve_stdio(server, stdin=object(), stdout=stream)
