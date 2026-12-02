"""Generation-bound content tickets checked at the actual transport handoff.

Tickets contain no retained memory text. They are independent of JSON-RPC IDs,
recall-record correlation and response size. An expired or stale ticket replaces
the prepared disclosure; it never changes a committed mutation into a rollback.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

from daecore.memory.publication import PublicationStamp, current_stamp
from daecore.operations.lease import acquire_content_publication_lease

PUBLICATION_META_KEY = 'daecore/content-publication'
PUBLICATION_TOKEN_BYTES = 32
PUBLICATION_HEADER = b'x-daecore-content-publication'
_LIMIT = 4096
_LIFETIME_SECONDS = 3600.0


@dataclass(frozen=True)
class _Ticket:
    stamp: PublicationStamp
    digest: bytes
    replacement: str
    replacement_is_error: bool
    expires: float


_tickets: OrderedDict[str, _Ticket] = OrderedDict()
_lock = threading.Lock()


def issue_ticket(body: str, replacement: str, *, stamp=None, replacement_is_error=True):
    stamp = stamp or current_stamp()
    if stamp is None:
        return None
    now = time.monotonic()
    token = secrets.token_hex(PUBLICATION_TOKEN_BYTES)
    ticket = _Ticket(stamp, hashlib.sha256(body.encode('utf-8')).digest(), replacement,
                     replacement_is_error, now + _LIFETIME_SECONDS)
    with _lock:
        while _tickets and (len(_tickets) >= _LIMIT or next(iter(_tickets.values())).expires <= now):
            _tickets.popitem(last=False)
        _tickets[token] = ticket
    return token


def _ticket(token):
    with _lock:
        value = _tickets.get(token) if isinstance(token, str) else None
    return value if value is not None and value.expires > time.monotonic() else None


def _unavailable():
    # An unknown/expired ticket no longer proves whether a write committed. It
    # must not claim either success or rollback, or repeat the original content.
    # It replaces a rendered reply, so it names the actor as replies show it.
    from daecore.server.refusals import next_step

    step = next_step('publication_unavailable')
    return json.dumps({'duration_ms': 0.0, 'outcome': 'error',
                       'error': {'code': 'publication_unavailable',
                                 'message': 'The prepared response is no longer available. A write may have committed.',
                                 'retryable': True, 'action': step.action, 'action_by': step.by}},
                       separators=(',', ':'))


def _unavailable_retrieval(body):
    from daecore.retrieval.contracts import RetrievalResponse

    previous = json.loads(body)
    mode = 'inspect' if isinstance(previous, dict) and previous.get('mode') == 'inspect' else 'search'
    response = RetrievalResponse.failure(None, mode=mode, code='content_publication_changed', retryable=True,
                                          error='The prepared evidence is no longer available for publication.')
    return json.dumps(response.to_payload(), ensure_ascii=False, separators=(',', ':'))


def _checked_body(token, body, *, unavailable=_unavailable):
    ticket = _ticket(token)
    if ticket is None:
        return unavailable(), False, True
    try:
        allowed = (hashlib.sha256(body.encode('utf-8')).digest() == ticket.digest
                   and ticket.stamp.is_current())
    except Exception:  # noqa: BLE001 - unreadable authority cannot authorize disclosure
        allowed = False
    return (body, True, False) if allowed else (ticket.replacement, False, ticket.replacement_is_error)


def _frame(frame):
    result = frame.get('result') if isinstance(frame, dict) else None
    metadata = result.get('_meta') if isinstance(result, dict) else None
    if not isinstance(metadata, dict) or PUBLICATION_META_KEY not in metadata:
        return frame
    content = result.get('content')
    body = (content[0].get('text') if isinstance(content, list) and len(content) == 1
            and isinstance(content[0], dict) and content[0].get('type') == 'text' else '')
    checked, allowed, is_error = _checked_body(metadata[PUBLICATION_META_KEY], body)
    if allowed:
        return frame
    return {**frame, 'result': {'content': [{'type': 'text', 'text': checked}], 'isError': is_error,
                               '_meta': {key: value for key, value in metadata.items() if key != PUBLICATION_META_KEY}}}


def prepare_handoff(data: bytes, *, event_stream=False, http_ticket=None):
    """Return checked bytes and a lease held until transport accepts them."""
    lines = None
    frame = None
    if http_ticket is None:
        if event_stream:
            lines = data.decode('utf-8').replace('\r\n', '\n').splitlines()
            payload = '\n'.join(line[5:].lstrip(' ') for line in lines if line.startswith('data:'))
            if not payload:
                return data, None  # Headers, pings and empty events carry no tool content.
            frame = json.loads(payload)
        else:
            frame = json.loads(data)
        result = frame.get('result') if isinstance(frame, dict) else None
        meta = result.get('_meta') if isinstance(result, dict) else None
        if not isinstance(meta, dict) or PUBLICATION_META_KEY not in meta:
            return data, None  # Initialization, health and SDK protocol notifications.
    lease = acquire_content_publication_lease(exclusive=False)
    if lease is None:
        raise TimeoutError('content publication is waiting for exclusion recovery')
    try:
        if http_ticket is not None:
            decoded = data.decode('utf-8')
            body, _allowed, _is_error = _checked_body(http_ticket, decoded,
                                                     unavailable=lambda: _unavailable_retrieval(decoded))
            return body.encode('utf-8'), lease
        checked = _frame(frame)
        if checked is frame:
            return data, lease
        encoded = json.dumps(checked, ensure_ascii=False, separators=(',', ':'))
        if event_stream:
            envelope = [line for line in lines if line and not line.startswith('data:')]
            envelope.append('data: ' + encoded)
            return ('\n'.join(envelope) + '\n\n').encode('utf-8'), lease
        return encoded.encode('utf-8') + (b'\n' if data.endswith(b'\n') else b''), lease
    except BaseException:
        lease.release()
        raise


async def handoff_bytes(data, **options):
    """File-lock acquisition and encrypted authority reads stay off the event loop."""
    return await asyncio.to_thread(prepare_handoff, data, **options)


class ASGIContentHandoff:
    """Frame JSON and SSE content independently of HTTP requests and recall records."""

    def __init__(self, send, observe, *, retrieval=False):
        self.send, self.observe, self.retrieval = send, observe, retrieval
        self.content_type = ''
        self.ticket = None
        self.start = None
        self.buffer = bytearray()

    async def _deliver(self, message, lease=None):
        try:
            await self.send(message)
        finally:
            if lease is not None:
                lease.release()
        # Delivery records and request teardown are not part of content handoff.
        await self.observe(message)

    async def forward(self, message):
        if message['type'] == 'http.response.start':
            headers = dict(message.get('headers', ()))
            self.content_type = headers.get(b'content-type', b'').decode('ascii')
            self.ticket = headers.get(PUBLICATION_HEADER)
            if self.ticket is not None:
                self.ticket = self.ticket.decode('ascii')
            # A checked body may be replaced, so its prior byte count cannot
            # remain an HTTP framing promise. The server supplies chunk framing.
            start = {**message, 'headers': [(key, value) for key, value in message.get('headers', ())
                                           if key not in {PUBLICATION_HEADER, b'content-length'}]}
            if 'application/json' in self.content_type:
                self.start = start
            else:
                await self._deliver(start)
            return
        if message['type'] != 'http.response.body':
            await self._deliver(message)
            return
        self.buffer.extend(message.get('body', b''))
        final = not message.get('more_body', False)
        if 'text/event-stream' in self.content_type:
            while True:
                boundaries = [(index, width) for delimiter, width in ((b'\n\n', 2), (b'\r\n\r\n', 4))
                              if (index := self.buffer.find(delimiter)) >= 0]
                if not boundaries:
                    break
                index, width = min(boundaries)
                frame = bytes(self.buffer[:index + width])
                del self.buffer[:index + width]
                checked, lease = await handoff_bytes(frame, event_stream=True)
                await self._deliver({'type': 'http.response.body', 'body': checked, 'more_body': True}, lease)
            if final:
                if self.buffer:
                    raise ValueError('an incomplete SSE content frame cannot be published')
                await self._deliver({'type': 'http.response.body', 'body': b'', 'more_body': False})
            return
        if not final:
            return
        body, lease = bytes(self.buffer), None
        self.buffer.clear()
        checked = body
        if body and 'application/json' in self.content_type:
            checked, lease = await handoff_bytes(body, http_ticket=self.ticket)
        try:
            if self.start is not None:
                start, self.start = self.start, None
                if self.retrieval and checked != body:
                    start = {**start, 'status': 503}
                await self._deliver(start)
            await self._deliver({'type': 'http.response.body', 'body': checked, 'more_body': False}, lease)
        except BaseException:
            if lease is not None:
                lease.release()
            raise
