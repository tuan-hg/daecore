"""One request to this installation's daemon, sent only after that daemon proves its identity."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from urllib.error import HTTPError
from urllib.request import Request

from daecore.daemon import trust
from daecore.relay_support import identity, protocol

_REPLY_LIMIT = 65536
# Only these mean a daemon too busy to answer the challenge; any other reason is its answer.
_WORTH_ANOTHER_PROOF = (protocol.TICKET_TIMED_OUT, protocol.TICKET_UNREACHABLE)


@dataclass(frozen=True)
class AdminReply:
    """What came of one request.

    ``unproven`` says why the daemon could not be proven, and then nothing was sent. Without it
    and without a ``status`` no reply arrived, so the daemon may still have acted on the request.
    """

    unproven: str = ''
    status: int | None = None
    body: dict = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status is not None and 200 <= self.status < 300

    def confirms(self, name: str) -> bool:
        """Whether the daemon accepted the request and reports ``name`` as done."""
        return self.succeeded and self.body.get(name) is True


def send(
    host: str, port: int, route: str, payload: dict, *, timeout: float, expected_pid: int | None = None,
) -> AdminReply:
    """POST ``payload`` to an admin ``route`` of the daemon proven at ``host:port``.

    A busy daemon gets two proof windows to show who it is, apart from the ``timeout`` its reply
    gets. ``expected_pid`` binds the proof to one process. Leave it out only for a request that
    does no harm to a daemon that took that process's place.
    """
    credential, unproven = _prove(host, port, expected_pid, min(timeout, trust.IDENTITY_PROOF_TIMEOUT_SEC))
    if credential is None:
        return AdminReply(unproven=unproven)
    request = Request(
        protocol.http_url(host, port, route), data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', **credential}, method='POST',
    )
    try:
        with identity.urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            return AdminReply(status=int(response.status), body=_document(response.read(_REPLY_LIMIT)))
    except HTTPError as exc:
        exc.close()
        return AdminReply(status=exc.code)
    except OSError:
        return AdminReply()


def _document(raw: bytes) -> dict:
    try:
        body = json.loads(raw)
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _prove(host: str, port: int, expected_pid: int | None, window: float) -> tuple[dict[str, str] | None, str]:
    """A per-request ticket, or why there is none. Health and the challenge share the two windows.

    A newly started daemon can spend most of the wait answering health. A missed challenge is
    repeated once, but only after the same process proves the same secret again.
    """
    deadline = time.monotonic() + 2 * window
    remaining, proven = 2 * window, None
    while True:
        secret = identity.daemon_secret_for(host, port, expected_pid=expected_pid, timeout=remaining)
        if secret is None or proven not in (None, secret):
            return None, 'the daemon identity record and live health could not be verified'
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, 'the daemon health check ran out of time'
        credential, reason = identity.credential_header_detail(host, port, secret, timeout=min(window, remaining))
        if credential is not None:
            return credential, ''
        remaining = deadline - time.monotonic()
        if proven is not None or remaining <= 0 or reason not in _WORTH_ANOTHER_PROOF:
            return None, f'the daemon identity challenge failed ({reason})'
        proven = secret


__all__ = ['AdminReply', 'send']
