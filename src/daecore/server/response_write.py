"""Observe completed MCP writes without a host acknowledgement protocol."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import uuid
from types import SimpleNamespace

import anyio

from daecore import exception_text
from daecore.relay_support.diagnostics import stderr_note

RESPONSE_WRITE_SCOPE_KEY = "daecore.response_write"
_MAX_WIRE_BYTES = 1024 * 1024
_MAX_STDIO_REQUESTS = 128


def _request_key(value):
    return (type(value), value) if type(value) in (str, int) else None


def _json_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).digest()


class ResponseWrite:
    """One request, bound before serialization and consumed after its final write."""

    def __init__(self):
        from daecore.server.lifecycle import existing_context

        self._serving = existing_context()
        self._epoch = self._serving.capture_read_effect() if self._serving is not None else None
        self.response_id = "resp_" + uuid.uuid4().hex
        self._lock = threading.Lock()
        self._closed = False
        self._prepared = None
        self._body = bytearray()

    def prepare(self, request_id, body, recalled):
        key = _request_key(request_id)
        if key is None:
            self.close()
            return
        self._prepare(key, hashlib.sha256(body.encode("utf-8")).digest(), recalled)

    def prepare_payload(self, payload, recalled):
        self._prepare(None, _json_digest(payload), recalled)

    def _prepare(self, key, digest, recalled):
        with self._lock:
            if self._closed:
                return
            if self._prepared is not None:
                self._close_unlocked()
                return
            self._prepared = (key, digest, recalled)

    def _close_unlocked(self):
        self._closed = True
        self._prepared = None
        self._body.clear()

    def close(self):
        with self._lock:
            self._close_unlocked()

    def append(self, body):
        with self._lock:
            if self._closed or self._prepared is None:
                return
            if len(self._body) + len(body) > _MAX_WIRE_BYTES:
                self._close_unlocked()
                return
            self._body.extend(body)

    async def finish(self, *, content_type="application/json", status=200):
        with self._lock:
            prepared, body = self._prepared, bytes(self._body)
            self._close_unlocked()
        if prepared is None or status != 200:
            return
        try:
            if content_type.startswith("text/event-stream"):
                frames = [
                    json.loads(line[5:].strip())
                    for line in body.decode("utf-8").splitlines()
                    if line.startswith("data:") and line[5:].strip()
                ]
            else:
                frames = [json.loads(body)]
            if prepared[0] is None:
                if (
                    len(frames) != 1
                    or not isinstance(frames[0], dict)
                    or frames[0].get("ok") is not True
                    or _json_digest(frames[0]) != prepared[1]
                ):
                    return
                await self._record(prepared[2])
                return
            replies = [
                frame
                for frame in frames
                if isinstance(frame, dict) and _request_key(frame.get("id")) == prepared[0]
            ]
            if len(replies) != 1 or "error" in replies[0]:
                return
            result = replies[0].get("result")
            if not isinstance(result, dict) or result.get("isError"):
                return
            content = result.get("content")
            if not isinstance(content, list) or len(content) != 1:
                return
            text = content[0].get("text") if isinstance(content[0], dict) else None
            if not isinstance(text, str) or content[0].get("type") != "text":
                return
            if hashlib.sha256(text.encode("utf-8")).digest() != prepared[1]:
                return
        except (ValueError, TypeError, UnicodeError):
            return
        await self._record(prepared[2])

    async def _record(self, recalled):
        from daecore.server.return_credit import record_written

        def record():
            if self._serving is None:
                return record_written(recalled, None)
            with self._serving.read_effect(self._epoch) as allowed:
                if allowed:
                    return record_written(recalled, self._serving)
            return None

        try:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(record)
        except Exception as exc:  # noqa: BLE001 - a failed admission cannot retract the transport write
            # The response is already written.
            stderr_note(f"daecore: recall credit was not recorded ({exception_text.reason(exc)})")


class _StdioRequests:
    """Correlate only live stdio recall calls; cancellation releases their state."""

    def __init__(self, stream):
        self.stream = stream
        self.pending = {}
        self.finishing = set()

    def __getattr__(self, name):
        return getattr(self.stream, name)

    async def receive(self):
        from mcp.shared.message import ServerMessageMetadata, SessionMessage

        message = await self.stream.receive()
        if not isinstance(message, SessionMessage):
            return message
        frame = message.message.model_dump(by_alias=True, exclude_unset=True)
        key = _request_key(frame.get("id"))
        if (
            frame.get("method") != "tools/call"
            or (frame.get("params") or {}).get("name") != "recall"
            or key is None
        ):
            return message
        if key in self.pending:
            self.pending[key].close()
            return message
        if len(self.pending) + len(self.finishing) >= _MAX_STDIO_REQUESTS:
            return message
        write = self.pending[key] = ResponseWrite()

        async def unanswered():
            if self.pending.get(key) is write:
                self.pending.pop(key)
            write.close()

        message.metadata = ServerMessageMetadata(
            request_context=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}),
            on_request_unanswered=unanswered,
        )
        return message

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    def close(self):
        for write in self.pending.values():
            write.close()
        self.pending.clear()


class _WrittenStdout:
    def __init__(self, stream, requests, completions):
        self.stream, self.requests = stream, requests
        self.completions = completions
        self.line = None
        self.publication_lease = None

    def close(self):
        if self.publication_lease is not None:
            self.publication_lease.release()
            self.publication_lease = None

    async def write(self, line):
        from daecore.server.publication import handoff_bytes

        self.line = None
        if self.publication_lease is not None:
            raise RuntimeError('a content publication must flush before the next write')
        checked, self.publication_lease = await handoff_bytes(line.encode('utf-8'))
        publication = checked.decode('utf-8')
        try:
            if await self.stream.write(publication) != len(publication):
                raise OSError("incomplete MCP stdout write")
        except BaseException:
            self.close()
            raise
        if self.requests.pending:
            encoded = checked
            if len(encoded) <= _MAX_WIRE_BYTES:
                self.line = encoded
            else:
                # No bounded correlation is possible; release state instead of
                # retaining unanswered entries until this connection exits.
                self.requests.close()
        return len(line)

    async def flush(self):
        try:
            await self.stream.flush()
        finally:
            self.close()
        line, self.line = self.line, None
        if line is None:
            return
        frame = json.loads(line)
        key = _request_key(frame.get("id"))
        if "result" not in frame and "error" not in frame:
            return
        write = self.requests.pending.pop(key, None)
        if write is not None:
            write.append(line)
            self.requests.finishing.add(write)

            async def complete():
                try:
                    await write.finish()
                finally:
                    self.requests.finishing.discard(write)

            self.completions.start_soon(complete)


async def serve_stdio(server, *, stdin=None, stdout=None):
    """Use the SDK's descriptor isolation and observe its successful stdout flush."""
    from mcp.server.stdio import (
        _claim_fd,
        _open_stdout_diversion,
        _UnownedTextWrapper,
        stdio_server,
    )

    restore = None
    written_stdout = None
    requests = _StdioRequests(None)
    try:
        if stdout is None:
            buffer, restore = _claim_fd(1, sys.stdout, "wb", _open_stdout_diversion)
            stdout = anyio.wrap_file(_UnownedTextWrapper(buffer, encoding="utf-8"))
        async with anyio.create_task_group() as completions:
            written_stdout = _WrittenStdout(stdout, requests, completions)
            async with stdio_server(
                stdin=stdin, stdout=written_stdout,
            ) as (reader, writer):
                requests.stream = reader
                lowlevel = server._lowlevel_server
                await lowlevel.run(requests, writer, lowlevel.create_initialization_options())
    finally:
        if written_stdout is not None:
            written_stdout.close()
        requests.close()
        if restore is not None:
            try:
                # Drain incidental Python output while fd 1 still points at
                # stderr; restoring first leaks buffered prints onto the wire.
                sys.stdout.flush()
            finally:
                restore()


def prepare_return(
    body, *, bundle, request, requester, retrieval_identity, eligible, request_id=None
):
    """Bind evidence to transport-owned request state; composition grants nothing."""
    from daecore import read_posture

    if not eligible or request is None or read_posture.active():
        return body

    from daecore.server.return_credit import ReturnedRecall, returned_links

    scope = getattr(request, "scope", {})
    write = scope.get(RESPONSE_WRITE_SCOPE_KEY)
    if isinstance(write, ResponseWrite):
        recalled = ReturnedRecall(
            response_id=write.response_id,
            query=str(bundle.get("query") or ""),
            focus=bundle.get("focus"),
            requester=requester,
            retrieval_identity=retrieval_identity,
            links=returned_links(bundle),
        )
        if isinstance(body, dict):
            write.prepare_payload(body, recalled)
        else:
            # The guard adds final timing after worker cleanup and audit. Bind
            # the transmitted JSON then, never an earlier serialization.
            body.on_serialized = lambda serialized: write.prepare(request_id, serialized, recalled)
    return body
