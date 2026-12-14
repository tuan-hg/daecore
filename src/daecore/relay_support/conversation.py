"""Acquire, renew, and release a relay conversation on one daemon generation."""
from __future__ import annotations

import json
import math
import os
import threading
import time

from daecore.relay_support import diagnostics, home_location, identity, protocol, startup


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    # "nan" and "inf" parse, but no setting can use them.
    return value if math.isfinite(value) else default




def _post_attachment(
    host: str,
    port: int,
    path: str,
    token: str,
    payload: dict,
    *,
    timeout: float,
) -> tuple[int, dict]:
    """POST one authenticated lifetime request, returning status and JSON."""
    from urllib.error import HTTPError

    credential = identity.credential_header(host, port, token, timeout=max(0.1, timeout))
    if credential is None:
        # The listener did not prove it holds this run's secret; nothing
        # derived from the secret is sent. Status 0 is a transport-level
        # failure the lease machinery already treats as "not renewed".
        return 0, {"error": "daemon identity unproven"}
    request = identity._build_request(
        protocol.http_url(host, port, path),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    try:
        with identity.urlopen(request, timeout=max(0.1, timeout)) as response:  # noqa: S310 - localhost daemon
            status = int(response.status)
            raw = response.read()
    except HTTPError as exc:
        status = int(exc.code)
        raw = exc.read()
    try:
        decoded = json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeError):
        decoded = {}
    return status, decoded if isinstance(decoded, dict) else {}


_ATTACH_CONTROL_TIMEOUT_SEC = 5.0
_ATTACH_RELEASE_TIMEOUT_SEC = 2.0
_ATTACH_CLOSE_WAIT_SEC = (
    _ATTACH_CONTROL_TIMEOUT_SEC + _ATTACH_RELEASE_TIMEOUT_SEC + 1.0
)
_ATTACH_SPAWN_ATTEMPT_LIMIT = 3


class ConversationAttachment:
    """Renew one stdio-host conversation lease until the pipe closes.

    A live stdio relay is a proved host-session boundary: stdin EOF is the
    detach signal, while process death is handled by the server-side TTL.  The
    worker never blocks MCP initialize and reacquires after a daemon restart.
    ``on_available`` runs after acquisition or renewal, and when the daemon
    refuses a lease but advertises its negotiated frozen reads.
    """

    def __init__(
        self,
        host: str,
        port: int,
        spawn_timeout: float,
        *,
        allow_spawn: bool = True,
        on_available=None,
    ) -> None:
        self._host = host
        self._port = port
        self._spawn_timeout = spawn_timeout
        self._allow_spawn = bool(allow_spawn)
        self._on_available = on_available
        self._spawn_budget_sec = max(
            0.0,
            _env_float("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", 30.0),
        )
        self._spawn_budget_started_at: float | None = None
        self._spawn_attempts = 0
        self._spawn_give_up_reported = False
        self._stop = threading.Event()
        # A lost acquire reply must not leave a second lease for this pipe.
        # This value never doubles as a ticket nonce or a host-visible ID.
        self._lease_key = protocol.new_nonce()
        self._lock = threading.Lock()
        self._lease: tuple[str, int, str, str] | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="daecore-relay-attachment",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._release_current()
        # The worker can be inside one bounded 5s attach POST followed by its
        # compensating 2s release. Wait long enough for that exact sequence,
        # then make one final release pass for a lease published at the edge.
        self._thread.join(timeout=_ATTACH_CLOSE_WAIT_SEC)
        self._release_current()

    def _set_lease(
        self,
        host: str,
        port: int,
        attachment_id: str,
        token: str,
    ) -> bool:
        with self._lock:
            if self._stop.is_set():
                return False
            self._lease = (host, port, attachment_id, token)
            return True

    def _release_current(self) -> None:
        with self._lock:
            lease = self._lease
            self._lease = None
        if lease is None:
            return
        self._release_lease(lease)

    @staticmethod
    def _release_lease(lease: tuple[str, int, str, str]) -> None:
        """Release either a published lease or one acquired during close."""
        host, port, attachment_id, token = lease
        try:
            _post_attachment(
                host,
                port,
                protocol.ATTACH_ROUTE_RELEASE,
                token,
                {"attachment_id": attachment_id},
                timeout=_ATTACH_RELEASE_TIMEOUT_SEC,
            )
        except (OSError, ValueError, home_location.HomePointerError):
            # A dead or replaced daemon has already discarded the in-memory
            # lease.  A live daemon expires it by TTL if this best effort fails.
            pass

    def _report_spawn_give_up(self) -> None:
        if self._spawn_give_up_reported:
            return
        self._spawn_give_up_reported = True
        diagnostics.stderr_note(
            "daecore relay: Daecore stopped restarting itself after repeated "
            "failures; run `daecore restart`, then reconnect this MCP server.",
            bounded=True,
        )

    def _reset_spawn_budget(self) -> None:
        self._spawn_budget_started_at = None
        self._spawn_attempts = 0
        self._spawn_give_up_reported = False

    def _ensure_daemon(self) -> None:
        if not self._allow_spawn:
            # An explicit URL may be remote or proxy-owned. The relay can
            # connect through its ordinary pump, but the lifetime worker must
            # not probe or try to recreate that endpoint as a local daemon.
            return
        if (
            startup.native_lifecycle_disabled()
            or startup._update_in_progress()
            # Another start in this relay, such as the handshake's, is still
            # running: waiting behind it must not spend this worker's budget.
            or startup.spawn_in_flight()
            or identity.tcp_alive(self._host, self._port, timeout=0.4)
        ):
            return
        if self._spawn_attempts >= _ATTACH_SPAWN_ATTEMPT_LIMIT:
            self._report_spawn_give_up()
            return
        # The budget is the recovery episode's wall clock from this worker's
        # first own attempt; a peer's start running meanwhile counts as time,
        # never as one of its attempts.
        started_at = self._spawn_budget_started_at
        if started_at is None:
            started_at = time.monotonic()
        remaining = self._spawn_budget_sec - (time.monotonic() - started_at)
        if remaining <= 0:
            self._report_spawn_give_up()
            return
        started = startup.maybe_spawn_daemon(
            self._host,
            self._port,
            min(self._spawn_timeout, remaining),
            wait_for_peer=False,
        )
        if started is None:
            return  # a peer took the election after the check above
        self._spawn_budget_started_at = started_at
        self._spawn_attempts += 1
        elapsed = time.monotonic() - started_at
        if not started and (
            self._spawn_attempts >= _ATTACH_SPAWN_ATTEMPT_LIMIT
            or elapsed >= self._spawn_budget_sec
        ):
            self._report_spawn_give_up()

    def _available(self) -> None:
        if self._on_available is not None:
            self._on_available()

    def _acquire_lease(self, credentials):
        """Acquire a conversation lease, announcing an available update window."""
        attach_host, attach_port, token = credentials
        try:
            status, payload = _post_attachment(
                attach_host,
                attach_port,
                protocol.ATTACH_ROUTE_ACQUIRE,
                token,
                {"kind": "conversation", "lease_key": self._lease_key},
                timeout=_ATTACH_CONTROL_TIMEOUT_SEC,
            )
        except (OSError, ValueError):
            return None
        attachment_id = payload.get("attachment_id")
        if status == 200 and isinstance(attachment_id, str) and attachment_id:
            return (attach_host, attach_port, attachment_id, token), payload
        if status == 503 and protocol.supports_update_window(payload.get('capabilities')):
            self._available()
        return None

    @staticmethod
    def _renew_after(expires) -> float:
        """Renew at one third of the lease lifetime, within the control bounds."""
        try:
            return max(1.0, min(30.0, float(expires) / 3.0))
        except (TypeError, ValueError, OverflowError):
            return 30.0

    def _renew_lease(self, lease, expires) -> None:
        """Hold one daemon generation until close, disable, or a renewal failure."""
        attach_host, attach_port, attachment_id, token = lease
        renew_after = self._renew_after(expires)
        while not self._stop.wait(renew_after):
            if startup.native_lifecycle_disabled():
                return  # the caller releases the lease after a later disable
            current = identity.attachment_credentials(self._host, self._port)
            if current is None or current != (attach_host, attach_port, token):
                return
            try:
                status, renewed = _post_attachment(
                    attach_host,
                    attach_port,
                    protocol.ATTACH_ROUTE_RENEW,
                    token,
                    {"attachment_id": attachment_id},
                    timeout=_ATTACH_CONTROL_TIMEOUT_SEC,
                )
            except (OSError, ValueError):
                return
            if status != 200:
                return
            self._available()
            renew_after = self._renew_after(renewed.get("expires_in_sec"))

    def _run(self) -> None:
        # The location can become unreadable between the lifecycle check and
        # any authenticated call. Keep the pipe alive, but never use a stale home.
        while not self._stop.is_set():
            try:
                self._hold_conversation()
                return
            except home_location.HomePointerError:
                self._release_current()
                self._stop.wait(0.5)

    def _hold_conversation(self) -> None:
        retry_delay = 0.5
        while not self._stop.is_set():
            # A disabled installation or workspace is neither probed nor held
            # resident by this conversation.
            credentials = (
                None if startup.native_lifecycle_disabled()
                else identity.attachment_credentials(self._host, self._port)
            )
            if credentials is None:
                self._ensure_daemon()
                self._stop.wait(retry_delay)
                retry_delay = min(5.0, retry_delay * 2.0)
                continue
            acquired = self._acquire_lease(credentials)
            if acquired is None:
                self._stop.wait(retry_delay)
                retry_delay = min(5.0, retry_delay * 2.0)
                continue
            lease, payload = acquired
            retry_delay = 0.5
            if not self._set_lease(*lease):
                self._release_lease(lease)
                return
            self._reset_spawn_budget()
            self._available()
            self._renew_lease(lease, payload.get("expires_in_sec"))
            # A transient renewal failure must not leave an old lease behind
            # while the worker acquires a replacement.  Release is harmless
            # when the daemon generation already disappeared.
            self._release_current()
        self._release_current()
