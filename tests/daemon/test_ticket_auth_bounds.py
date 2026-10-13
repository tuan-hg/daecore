"""Unproved listeners cannot make the client buffer arbitrary challenge bodies."""
from __future__ import annotations

import asyncio
import json

import httpx2
import pytest

from daecore.daemon.ticket_auth import DaemonIdentityError, DaemonTicketAuth
from daecore.relay_support import protocol


class ChallengeStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.reads = 0
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def __aiter__(self):
        for chunk in self:
            yield chunk

    def close(self):
        self.closed = True

    async def aclose(self):
        self.close()


@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('case', ['large', 'error', 'compressed', 'valid'])
def test_challenge_is_bounded_before_private_request(asynchronous, case):
    streams = []
    protected = []

    def handle(request):
        if request.url.path != protocol.ATTACH_ROUTE_CHALLENGE:
            protected.append(request)
            return httpx2.Response(200, content=b'ok')
        nonce = json.loads(request.content)['nonce']
        body = json.dumps({'nonce': protocol.challenge_answer('secret', nonce, 1)}).encode()
        chunks = [body] if case == 'valid' else [b'x' * 1024] * 1000
        stream = ChallengeStream(chunks)
        streams.append(stream)
        return httpx2.Response(503 if case == 'error' else 200, stream=stream,
                               headers={'Content-Encoding': 'gzip'} if case == 'compressed' else {})

    auth = DaemonTicketAuth('secret', '127.0.0.1', 17424)
    transport = httpx2.MockTransport(handle)
    async def run_async():
        async with httpx2.AsyncClient(transport=transport, auth=auth) as client:
            return await client.post('https://127.0.0.1:17424/mcp', content=b'private')

    def run():
        if asynchronous:
            return asyncio.run(run_async())
        with httpx2.Client(transport=transport, auth=auth) as client:
            return client.post('https://127.0.0.1:17424/mcp', content=b'private')

    if case == 'valid':
        assert run().content == b'ok'
        assert len(protected) == 1
        assert protected[0].headers['Authorization'].startswith('Bearer ')
    else:
        with pytest.raises(DaemonIdentityError):
            run()
        assert protected == []
        assert streams[0].reads <= (5 if case == 'large' else 0)
    assert streams[0].closed
