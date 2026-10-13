"""Daemon-aware pidfile fixtures for relay attachment tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore.daemon import pidfile as daemon_pidfile
from tests._helpers.daemon_tls import fixture_certificate
from tests.relay._support import LOOPBACK, TLS_CERTIFICATES

TOKEN = "attach-token-under-test"


def current_pidfile_document(**overrides) -> str:
    """Return one schema-current document exactly as the daemon writes it."""
    record = daemon_pidfile.running_record(tls_certificate=fixture_certificate(),
        pid=4321,
        host=LOOPBACK,
        port=7424,
        started_at=1_700_000_000.5,
        tool_timeout_sec=30.0,
        version="0.0.0-test",
        runtime_fingerprint="fingerprint-under-test",
        python_executable=sys.executable,
        config=None,
        attach_token=TOKEN,
    )
    record.update(overrides)
    if 'tls_certificate' not in overrides:
        record['tls_certificate'] = TLS_CERTIFICATES.get(record['port'], fixture_certificate())
    return json.dumps(record, indent=2, default=str)


def write_pidfile(home: Path, document: str) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "daemon.pid"
    path.write_text(document, encoding="utf-8")
    return path


class TicketVerifier:
    """A fake daemon's side of the ticket contract: answer challenges, accept
    each ticket once.

    Uses the package's relay protocol helpers, the same pure functions the
    file-loaded relay under test inlines, so a fake server speaks the exact
    wire contract without importing the module under test.
    """

    def __init__(self, secret: str) -> None:
        import time

        from daecore.relay_support import protocol

        self._protocol = protocol
        self._clock = time.monotonic
        self.secret = secret
        self.challenges = 0
        self.spent: set[str] = set()
        self.accepted = 0

    def challenge(self, body: bytes) -> tuple[int, dict]:
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except ValueError:
            payload = {}
        client_nonce = payload.get("nonce") if isinstance(payload, dict) else None
        if not self._protocol.is_nonce(client_nonce):
            return 400, {"error": "invalid challenge nonce"}
        self.challenges += 1
        bucket = self._protocol.challenge_bucket(self._clock())
        return 200, {"nonce": self._protocol.challenge_answer(self.secret, client_nonce, bucket)}

    def accept(self, authorization: str | None) -> bool:
        if not isinstance(authorization, str):
            return False
        scheme, _, ticket = authorization.partition(" ")
        if scheme.lower() != "bearer":
            return False
        parsed = self._protocol.parse_ticket(ticket.strip())
        if parsed is None:
            return False
        client_nonce, answer, mac = parsed
        if not self._protocol.challenge_answer_matches(self.secret, client_nonce, answer):
            return False
        ok = self._protocol.proof_matches(
            self._protocol.client_ticket_mac(self.secret, client_nonce, answer), mac,
        ) and mac not in self.spent
        if ok:
            self.spent.add(mac)
        self.accepted += int(ok)
        return ok


__all__ = ["TOKEN", "TicketVerifier", "current_pidfile_document", "write_pidfile"]
