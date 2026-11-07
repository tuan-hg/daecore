"""Wait on the daemon's authenticated readiness boundary, off the stdio pump."""
from __future__ import annotations

import json
import threading
import time

from daecore.relay_support import diagnostics, identity, protocol


def _readiness_endpoint(host: str, port: int, record):
    """Bind a local readiness credential to its exact published endpoint."""
    token = None
    target_host = host
    target_port = port
    if record is not None and record["kind"] == "current":
        fields = record["fields"]
        try:
            published_host = str(fields["host"])
            raw_port = fields["port"]
            if isinstance(raw_port, bool):
                raise ValueError("boolean port")
            published_port = int(raw_port)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if (
            not published_host.strip()
            or not 1 <= published_port <= 65535
            or not identity.same_daemon_endpoint(
                host, port, published_host, published_port,
            )
        ):
            # An explicit URL may name another Daecore daemon (or another
            # service entirely). The local pidfile token is not a bearer
            # credential for that endpoint and must never be disclosed.
            return None
        token = fields.get("attach_token")
        # Equivalent loopback spellings are accepted for matching, but
        # the bearer token is sent only to the exact endpoint that
        # published it. IPv4 and IPv6 loopback can host different
        # listeners on the same port.
        target_host = published_host
        target_port = published_port
    elif record is not None:
        # A newer-schema daemon: no boundary this client can wait on.
        return None
    return target_host, target_port, token


def _tokenless_readiness_wait(host, port, record, tokenless_alive_since):
    """Track the existing short grace for a live endpoint without a usable token."""
    if record is not None and record["state"] == protocol.PIDFILE_STATE_SHUTDOWN_INCOMPLETE:
        # An interrupted-shutdown marker never gains an attach token;
        # waiting cannot help.
        return True, tokenless_alive_since
    # Cold spawn: the pidfile (and its token) appear moments after
    # the port binds — keep waiting. But a daemon that is ALREADY
    # serving while no usable token exists (foreign-home explicit
    # URL, a recovery record without a token) can never
    # authenticate: give it a short grace, then proceed.
    if identity.tcp_alive(host, port, timeout=0.4):
        now = time.monotonic()
        if tokenless_alive_since is None:
            tokenless_alive_since = now
        elif now - tokenless_alive_since > 5.0:
            return True, tokenless_alive_since
    else:
        tokenless_alive_since = None
    return False, tokenless_alive_since


def _terminal_readiness_refusal(exc) -> bool:
    """Stop polling a generation whose drain or maintenance refusal is terminal."""
    try:
        refusal = json.loads(
            exc.read().decode("utf-8", errors="replace")
        )
    except (OSError, ValueError, UnicodeError):
        refusal = {}
    if (
        isinstance(refusal, dict)
        and refusal.get("error") == protocol.DRAIN_REFUSAL_ERROR
    ):
        # This daemon cannot become ready again. The caller will
        # re-resolve after the replacement/final-detach boundary;
        # do not hammer a known draining process for the rest of
        # the readiness budget.
        return True
    if (
        isinstance(refusal, dict)
        and refusal.get("kind") == protocol.LIFECYCLE_MAINTENANCE_KIND
    ):
        # Maintenance owns this daemon generation. Re-polling its
        # readiness boundary cannot help and would hammer the
        # control plane until the whole diagnostic budget elapsed.
        return True
    return False


class _ReadinessWait:
    """One wait on the boundary: its budget, its last answer and its refused credentials."""

    def __init__(self, host: str, port: int, timeout_sec: float) -> None:
        self.host = host
        self.port = port
        self.deadline = time.monotonic() + max(0.0, timeout_sec)
        self.last_payload: dict | None = None
        self.tokenless_alive_since: float | None = None
        self.auth_rejections = 0
        self.finished = False
        self.answer: dict | None = None

    def run(self) -> dict | None:
        while True:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                return self.last_payload
            pause = self._poll(remaining)
            if self.finished:
                return self.answer
            time.sleep(pause)

    def _finish(self, answer: dict | None) -> float:
        self.finished = True
        self.answer = answer
        return 0.0

    def _poll(self, remaining: float) -> float:
        """Look once; the pause before the next look, unless the wait finished."""
        record = identity._read_pidfile_record()
        endpoint = _readiness_endpoint(self.host, self.port, record)
        if endpoint is None:
            return self._finish(None)
        target_host, target_port, token = endpoint
        if not identity._usable_attach_token(token):
            return self._await_token(record)
        self.tokenless_alive_since = None
        raw_pid = record["fields"].get("pid") if record is not None else None
        if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
            return self._finish(None)
        health = identity.read_daemon_health(
            target_host,
            target_port,
            timeout=min(1.0, max(0.1, remaining)),
        )
        if not identity.health_identifies_daecore(health) or health.get("pid") != raw_pid:
            # The pidfile may have outlived its daemon and the port may now
            # belong to another service. Never disclose the bearer token on
            # endpoint occupancy alone. A transient health miss is retried
            # within the caller's existing readiness budget.
            return min(0.2, max(0.0, remaining))
        credential, reason = identity.credential_header_detail(
            target_host, target_port, token, timeout=min(2.0, max(0.1, remaining)),
        )
        if reason in (protocol.TICKET_TIMED_OUT, protocol.TICKET_UNREACHABLE):
            # No answer is the same question as a health miss: the daemon may
            # be busy, and the last look of a wait gets only moments to reply.
            return min(0.2, max(0.0, remaining))
        if credential is None:
            # Health named this pidfile's PID but the listener could not
            # prove the secret: not a daemon this relay may wait on.
            return self._finish(None)
        return self._ask(target_host, target_port, credential, remaining)

    def _await_token(self, record) -> float:
        finished, self.tokenless_alive_since = _tokenless_readiness_wait(
            self.host, self.port, record, self.tokenless_alive_since,
        )
        return self._finish(None) if finished else 0.2

    def _ask(self, host: str, port: int, credential: dict, remaining: float) -> float:
        from urllib.error import HTTPError

        request = identity._build_request(
            protocol.http_url(host, port, protocol.ATTACH_ROUTE_READY),
            data=json.dumps({"wait_sec": min(55.0, remaining)}).encode("utf-8"),
            headers={"Content-Type": "application/json", **credential},
            method="POST",
        )
        try:
            with identity.urlopen(request, timeout=min(58.0, remaining + 3.0)) as response:  # noqa: S310 - localhost daemon
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except HTTPError as exc:
            return self._refused(exc)
        except (OSError, ValueError):
            return 0.2
        self.auth_rejections = 0
        readiness = payload.get("readiness") if isinstance(payload, dict) else None
        if isinstance(readiness, dict):
            self.last_payload = readiness
            if readiness.get("phase") in ("ready", "failed"):
                return self._finish(readiness)
        return 0.1

    def _refused(self, exc) -> float:
        if exc.code == 404:
            # An older daemon without the route: nothing to wait on.
            return self._finish(None)
        if exc.code in (401, 403):
            # The gate (401) or the handler (403) refused the credential:
            # a stale secret snapshot after a daemon replacement. Re-read
            # the pidfile next loop; persistent rejection means this
            # boundary will never authenticate, so stop burning budget.
            self.auth_rejections += 1
            if self.auth_rejections >= 5:
                return self._finish(None)
        if exc.code == 503 and _terminal_readiness_refusal(exc):
            return self._finish(None)
        return 0.2


def _wait_daemon_ready(host: str, port: int, timeout_sec: float) -> dict | None:
    """Wait on the daemon's authenticated readiness boundary.

    Long-polls ``POST /attach/ready`` with the attach token published in the
    current-schema pidfile, until readiness is terminal or the budget expires.
    A TCP-open port is NOT readiness: the boundary returns only after the
    daemon's required recall services resolved. Returns the readiness payload
    (``phase``/``posture``/``failure_class``/``repair``), or ``None`` when the
    boundary cannot be waited on, in which case the caller proceeds without
    waiting. Permanently unanswerable states fail FAST instead of burning the
    whole budget in silence: a newer-schema daemon, a daemon without an
    ``/attach/ready`` route (404), a current record with no
    token, repeated token rejections (a stale snapshot of a replaced
    daemon), and a live daemon with no readable pidfile at all (an explicit
    ``DAECORE_DAEMON_URL`` aimed at a foreign home).
    """
    return _ReadinessWait(host, port, timeout_sec).run()


def start_readiness_reporter(
    host: str,
    port: int,
    timeout_sec: float,
    *,
    label: str,
) -> threading.Thread | None:
    """Observe readiness off the stdio pump and print one terminal repair.

    The host's MCP initialize deadline starts with this process, so readiness
    must never gate the pump.  Both the stable relay and the importing launcher
    use this one diagnostic implementation.
    """

    def _report() -> None:
        try:
            readiness = _wait_daemon_ready(host, port, timeout_sec)
        except Exception:  # noqa: BLE001 - diagnostics must not kill the pump
            return
        if isinstance(readiness, dict) and readiness.get("phase") == "failed":
            repair = readiness.get("repair") or "daecore doctor"
            detail = readiness.get("detail") or readiness.get("failure_class") or ""
            diagnostics.stderr_note(f"{label}: Daecore is not ready ({detail}); run `{repair}`.", bounded=True)

    thread = threading.Thread(
        target=_report,
        name=f"{label.replace(' ', '-')}-readiness",
        daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:
        # This worker is diagnostic only. Thread-resource exhaustion must not
        # prevent the stdio pump from starting; daemon-side tool admission
        # still owns the authoritative readiness decision.
        return None
    return thread
