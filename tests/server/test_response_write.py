"""Only the exact successful MCP response can trigger canonical return credit."""

import asyncio
import json
import sys

import anyio
import pytest

from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite, serve_stdio
from tests._helpers.broken_stream import BROKEN_STREAM_ERRORS, BrokenStream


def _frame(body="evidence", request_id=7, **extra):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "result": {
            "content": [{"type": "text", "text": body}],
            **extra,
        },
    }


def test_late_write_uses_its_original_lifetime_without_opening_a_replacement(monkeypatch):
    from daecore.server import lifecycle

    lifecycle.get_context()
    write = ResponseWrite()
    write.prepare(7, 'evidence', 'bound evidence')
    write.append(json.dumps(_frame()).encode())
    lifecycle.close_serving()
    monkeypatch.setattr(lifecycle, 'get_context', lambda: pytest.fail('late credit opened another serving lifetime'))
    asyncio.run(write.finish())


@pytest.mark.parametrize('previous_lifetime', [False, True])
def test_response_construction_cannot_create_serving_resources(monkeypatch, previous_lifetime):
    from daecore.server import lifecycle

    if previous_lifetime:
        lifecycle.get_context()
    lifecycle.close_serving()
    assert lifecycle.existing_context() is None
    monkeypatch.setattr(lifecycle, 'ServingContext', lambda: pytest.fail('response construction started serving'))
    write = ResponseWrite()
    write.close()
    assert lifecycle.existing_context() is None


def test_credit_worker_keeps_resources_owned_until_the_write_finishes(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import lifecycle, return_credit

    serving = lifecycle.get_context()
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(serving, 'memory_store', lambda: object())

    def record(**_kwargs):
        entered.set()
        assert release.wait(5)
        return {'outcome': 'recorded', 'credited': []}

    monkeypatch.setattr(return_credit, 'record_against_current_corpus', record)
    write = ResponseWrite()
    recalled = return_credit.ReturnedRecall(write.response_id, 'query', None, None, None, ())
    write.prepare(7, 'evidence', recalled)
    write.append(json.dumps(_frame()).encode())
    with ThreadPoolExecutor(1) as workers:
        future = workers.submit(lambda: asyncio.run(write.finish()))
        try:
            assert entered.wait(5)
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                serving.close(timeout=0)
        finally:
            release.set()
        future.result(5)
    serving.close()


@pytest.mark.parametrize(
    "wire, status, expected",
    [
        (_frame(), 200, True),
        (_frame(request_id="7"), 200, False),
        (_frame(body="another response"), 200, False),
        (_frame(isError=True), 200, False),
        ({"jsonrpc": "2.0", "id": 7, "error": {"code": -1}}, 200, False),
        (_frame(), 503, False),
    ],
)
def test_exact_success_consumes_credit_once(monkeypatch, wire, status, expected):
    from daecore.server import return_credit

    credits = []
    monkeypatch.setattr(return_credit, "record_written", lambda recalled, _serving: credits.append(recalled))
    write = ResponseWrite()
    write.prepare(7, "evidence", "bound evidence")
    write.append(json.dumps(wire).encode())
    assert credits == []
    asyncio.run(write.finish(status=status))
    asyncio.run(write.finish(status=status))
    assert credits == (["bound evidence"] if expected else [])


@BROKEN_STREAM_ERRORS
def test_a_failed_credit_note_never_fails_the_written_response(monkeypatch, stream_error):
    from daecore.server import return_credit

    def refuse(_recalled, _serving):
        raise RuntimeError('credit store unavailable')

    monkeypatch.setattr(return_credit, "record_written", refuse)
    monkeypatch.setattr(sys, "stderr", BrokenStream(stream_error))
    write = ResponseWrite()
    write.prepare(7, "evidence", "bound evidence")
    write.append(json.dumps(_frame()).encode())

    asyncio.run(write.finish(status=200))


def test_split_sse_frame_and_notifications_preserve_the_exact_response(monkeypatch):
    from daecore.server import return_credit

    credits = []
    monkeypatch.setattr(return_credit, "record_written", lambda recalled, _serving: credits.append(recalled))
    write = ResponseWrite()
    write.prepare(7, "evidence", "bound evidence")
    wire = (
        'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\n'
        "data: " + json.dumps(_frame()) + "\n\n"
    ).encode()
    for index in range(0, len(wire), 7):
        write.append(wire[index : index + 7])
    asyncio.run(write.finish(content_type="text/event-stream"))
    assert credits == ["bound evidence"]


def test_cancelled_request_rejects_a_late_worker(monkeypatch):
    from daecore.server import return_credit

    credits = []
    monkeypatch.setattr(return_credit, "record_written", lambda recalled, _serving: credits.append(recalled))
    write = ResponseWrite()
    write.close()
    write.prepare(7, "evidence", "late")
    write.append(json.dumps(_frame()).encode())
    asyncio.run(write.finish())
    assert credits == []


async def _stdio_exchange(monkeypatch, stream, exercise):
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


@pytest.mark.parametrize("failure", ["write", "flush", None])
def test_stdio_handoff_and_failed_flush_never_credit(monkeypatch, failure):
    from daecore.server import return_credit

    credits = []
    monkeypatch.setattr(return_credit, "record_written", lambda recalled, _serving: credits.append(recalled))

    class Stream:
        async def write(self, value):
            if failure == "write":
                raise BrokenPipeError()
            return len(value)

        async def flush(self):
            assert credits == []
            if failure == "flush":
                raise BrokenPipeError()

    async def exercise(_requests, output, _write):
        async def send():
            await output.write(json.dumps(_frame()) + "\n")
            assert credits == []
            await output.flush()

        if failure:
            with pytest.raises(BrokenPipeError):
                await send()
        else:
            await send()

    asyncio.run(_stdio_exchange(monkeypatch, Stream(), exercise))
    assert credits == ([] if failure else ["written"])


def test_cancellation_after_success_cannot_skip_the_completed_response(monkeypatch):
    from daecore.server import return_credit

    credits = []
    monkeypatch.setattr(return_credit, "record_written", lambda recalled, _serving: credits.append(recalled))
    write = ResponseWrite()
    write.prepare(7, "evidence", "written")
    write.append(json.dumps(_frame()).encode())

    async def run():
        with anyio.CancelScope() as scope:
            scope.cancel()
            await write.finish()

    anyio.run(run)
    assert credits == ["written"]


@pytest.mark.parametrize("body, cap", [("evidence", 16), ("🙂" * 30, 160)])
def test_oversized_stdout_releases_pending_credit_without_retaining_the_frame(
    monkeypatch, body, cap
):
    from daecore.server import response_write, return_credit

    credits = []
    monkeypatch.setattr(return_credit, "record_written", lambda recalled, _serving: credits.append(recalled))
    monkeypatch.setattr(response_write, "_MAX_WIRE_BYTES", cap)

    class Stream:
        async def write(self, line):
            return len(line)

        async def flush(self):
            pass

    closed = []
    close = ResponseWrite.close

    def record_close(write):
        closed.append(write)
        close(write)

    monkeypatch.setattr(ResponseWrite, 'close', record_close)

    async def exercise(requests, output, write):
        await output.write(json.dumps(_frame(body), ensure_ascii=False) + "\n")
        assert write in closed, 'oversize must release credit before flushing'
        # A retained frame would be parsed on flush. Observe the library seam,
        # not the transport's private buffer.
        with monkeypatch.context() as flush:
            flush.setattr(json, 'loads', lambda *_a, **_kw: pytest.fail('oversized frame was retained'))
            await output.flush()
        await write.finish()
        replacement = await requests.receive()
        assert replacement.metadata.request_context.scope[RESPONSE_WRITE_SCOPE_KEY] is not write

    anyio.run(_stdio_exchange, monkeypatch, Stream(), exercise)
    assert credits == []
