"""A client that leaves is not an application error, and silence from one that stayed still is."""
from __future__ import annotations

import asyncio

from daecore.server.http.middleware import ClientLeftASGI


def _serve(app, *messages):
    """Run ``app`` over scripted ``receive`` messages and return what it sent."""
    sent, waiting = [], list(messages)

    async def receive():
        return waiting.pop(0)

    async def send(message):
        sent.append(message)

    asyncio.run(ClientLeftASGI(app)({'type': 'http'}, receive, send))
    return sent


def test_a_request_its_client_left_gets_a_closing_response():
    async def cancelled(_scope, receive, _send):
        await receive()

    sent = _serve(cancelled, {'type': 'http.disconnect'}, {'type': 'http.disconnect'})

    assert [message['type'] for message in sent] == ['http.response.start', 'http.response.body']
    assert sent[0]['status'] == 499


def test_a_response_already_begun_is_never_answered_twice():
    async def interrupted(_scope, receive, send):
        await send({'type': 'http.response.start', 'status': 200, 'headers': []})
        await receive()

    sent = _serve(interrupted, {'type': 'http.disconnect'})

    assert [message['type'] for message in sent] == ['http.response.start']


def test_silence_from_a_client_that_stayed_stays_an_error():
    """Nothing is sent here, so Starlette still reports the application's failure to respond."""
    async def silent(_scope, _receive, _send):
        return None

    assert _serve(silent) == []
