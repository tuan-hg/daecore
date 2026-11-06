"""JSON HTTP replies at the relay's public network collaborator."""
from __future__ import annotations

import io
import json
from urllib.error import HTTPError
from urllib.parse import urlsplit

from daecore.relay_support import identity


class JsonResponse:
    def __init__(self, status, payload):
        self.status = status
        self.headers = {"Content-Type": "application/json"}
        self.body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def install_json_transport(monkeypatch, respond):
    """Keep routing/parsing real; replace only credentials and HTTP I/O."""
    monkeypatch.setattr(identity, "credential_header", lambda *_a, **_k: {})
    monkeypatch.setattr(identity, "acquire_ticket_detail", lambda *_a, **_k: ("fixture-ticket", None))

    def open_request(request, *, timeout, certificate=None, before_send=None, cancellation=None):
        if before_send is not None:
            request.data = before_send()
        payload = json.loads(request.data) if request.data else {}
        status, body = respond(urlsplit(request.full_url).path, payload, timeout)
        response = JsonResponse(status, body)
        if status >= 400:
            raise HTTPError(request.full_url, status, "fixture", response.headers,
                            io.BytesIO(response.body))
        return response

    monkeypatch.setattr(identity, "urlopen", open_request)
