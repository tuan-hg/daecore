"""Content tickets: the last check that a prepared reply may still be disclosed, made as its transport takes it.

A refused ticket replaces the reply. It never presents a committed write as rolled back.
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
        _make_room(now)
        _tickets[token] = ticket
    return token


def _make_room(now):
    """Drop expired tickets, and the oldest ones while too many are kept. The caller holds the lock."""
    while _tickets:
        oldest = next(iter(_tickets.values()))
        if len(_tickets) < _LIMIT and oldest.expires > now:
            return
        _tickets.popitem(last=False)


def _ticket(token):
    with _lock:
        value = _tickets.get(token) if isinstance(token, str) else None
    return value if value is not None and value.expires > time.monotonic() else None


def _unavailable():
    # An unknown or expired ticket proves neither a commit nor a rollback, so this claims neither. It names the actor
    # as replies show it.
    from daecore.server.refusals import next_step

    step = next_step('publication_unavailable')
    return json.dumps({'duration_ms': 0.0, 'outcome': 'error',
                       'error': {'code': 'publication_unavailable',
                                 'message': 'The prepared response is no longer available. A write may have committed.',
                                 'retryable': step.retryable, 'action': step.action, 'action_by': step.by,
                                 'unconfirmed': step.unconfirmed}},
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


def _checked_retrieval(data, token):
    body = data.decode('utf-8')
    checked, _allowed, _is_error = _checked_body(token, body, unavailable=lambda: _unavailable_retrieval(body))
    return checked.encode('utf-8')


def _ticketed(frame):
    """The metadata of a tool result that carries a ticket, or None for any other message."""
    result = frame.get('result') if isinstance(frame, dict) else None
    metadata = result.get('_meta') if isinstance(result, dict) else None
    return metadata if isinstance(metadata, dict) and PUBLICATION_META_KEY in metadata else None


def _covered_text(content):
    """The text a ticket covers: that of a result with one text part."""
    part = content[0] if isinstance(content, list) and len(content) == 1 else None
    return part.get('text') if isinstance(part, dict) and part.get('type') == 'text' else ''


def _checked_frame(frame, metadata):
    """``frame`` itself when its content may go out, else the frame that replaces it."""
    body = _covered_text(frame['result'].get('content'))
    checked, allowed, is_error = _checked_body(metadata[PUBLICATION_META_KEY], body)
    if allowed:
        return frame
    return {**frame, 'result': {'content': [{'type': 'text', 'text': checked}], 'isError': is_error,
                               '_meta': {key: value for key, value in metadata.items() if key != PUBLICATION_META_KEY}}}


def _event_lines(data):
    return data.decode('utf-8').replace('\r\n', '\n').splitlines()


def _parsed(data, event_stream):
    if not event_stream:
        return json.loads(data)
    payload = '\n'.join(line[5:].lstrip(' ') for line in _event_lines(data) if line.startswith('data:'))
    return json.loads(payload) if payload else None  # Headers, pings and empty events carry no tool content.


def _reframed(data, frame, event_stream):
    """``frame`` in the framing that ``data`` arrived in."""
    encoded = json.dumps(frame, ensure_ascii=False, separators=(',', ':'))
    if not event_stream:
        return encoded.encode('utf-8') + (b'\n' if data.endswith(b'\n') else b'')
    envelope = [line for line in _event_lines(data) if line and not line.startswith('data:')]
    return '\n'.join([*envelope, 'data: ' + encoded, '', '']).encode('utf-8')


def prepare_handoff(data: bytes, *, event_stream=False, http_ticket=None):
    """Return checked bytes and a lease held until transport accepts them."""
    frame = metadata = None
    if http_ticket is None:
        frame = _parsed(data, event_stream)
        metadata = _ticketed(frame)
        if metadata is None:
            return data, None  # Initialization, health and SDK protocol notifications.
    lease = acquire_content_publication_lease(exclusive=False)
    if lease is None:
        raise TimeoutError('content publication is waiting for exclusion recovery')
    try:
        if http_ticket is not None:
            return _checked_retrieval(data, http_ticket), lease
        checked = _checked_frame(frame, metadata)
        return (data if checked is frame else _reframed(data, checked, event_stream)), lease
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
            await self._begin(message)
            return
        if message['type'] != 'http.response.body':
            await self._deliver(message)
            return
        self.buffer.extend(message.get('body', b''))
        final = not message.get('more_body', False)
        if 'text/event-stream' in self.content_type:
            await self._forward_events(final)
        elif final:
            await self._forward_whole()

    async def _begin(self, message):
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

    def _next_event(self):
        """Take the first whole event from the buffer, or None while it is incomplete."""
        ends = [(index, len(mark)) for mark in (b'\n\n', b'\r\n\r\n') if (index := self.buffer.find(mark)) >= 0]
        if not ends:
            return None
        end = sum(min(ends))
        event = bytes(self.buffer[:end])
        del self.buffer[:end]
        return event

    async def _forward_events(self, final):
        while (event := self._next_event()) is not None:
            checked, lease = await handoff_bytes(event, event_stream=True)
            await self._deliver({'type': 'http.response.body', 'body': checked, 'more_body': True}, lease)
        if not final:
            return
        if self.buffer:
            raise ValueError('an incomplete SSE content frame cannot be published')
        await self._deliver({'type': 'http.response.body', 'body': b'', 'more_body': False})

    async def _forward_whole(self):
        body, lease = bytes(self.buffer), None
        self.buffer.clear()
        checked = body
        if body and 'application/json' in self.content_type:
            checked, lease = await handoff_bytes(body, http_ticket=self.ticket)
        try:
            await self._send_start(replaced=checked != body)
            await self._deliver({'type': 'http.response.body', 'body': checked, 'more_body': False}, lease)
        except BaseException:
            if lease is not None:
                lease.release()
            raise

    async def _send_start(self, *, replaced):
        """Send the start that waited for the check. A replaced retrieval reply is a failure to its client."""
        if self.start is None:
            return
        start, self.start = self.start, None
        await self._deliver({**start, 'status': 503} if self.retrieval and replaced else start)
