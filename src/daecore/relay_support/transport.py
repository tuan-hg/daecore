"""Transport of the native-free, stdlib-only MCP relay that survives a Windows update sweep.

On Windows, ``daecore update`` cannot replace the venv cleanly while a
venv-launched MCP relay is alive, for two independent reasons:

  1. ``stop_venv_processes`` (the detached updater) force-kills every process
     whose ExecutablePath lives under the venv root. A relay launched from the
     venv ``python.exe`` / ``daecore-mcp.exe`` is therefore swept mid-update,
     and the host (Claude Code) does not auto-reconnect -- the operator must
     manually re-run ``/mcp``.
  2. Even a non-venv launch is insufficient if the relay imports managed
     runtime modules: their transitive dependencies can load native
     ``daecore_core`` / pydantic extensions from the venv. The
     OS then file-locks those files, so replacing the runtime can fail.

The relay defeats BOTH locks. Hosts launch its generated file from a STABLE
NON-VENV interpreter (rendered by ``setup/render.py``), so the ExecutablePath
sweep misses it; and that file imports ZERO ``daecore.*`` and ZERO third-party
packages, so no venv-resident native extension (``daecore_core``,
``pydantic_core`` via ``mcp``, ``rpds``, ``watchfiles``, ...) is ever loaded
into this process. The ``daecore-mcp`` launcher imports ``mcp`` (whose pydantic
core is a native ``.pyd`` under the venv), so it can NOT be reused here -- this
is a deliberate reimplementation of the MCP streamable-HTTP CLIENT transport in
the standard library.

The relay's source modules import only the standard library and each other,
and ``scripts/relay_bundle.py`` inlines all four into ``daecore/relay.py``,
which therefore imports NOTHING from ``daecore`` and NOTHING from
site-packages. DO NOT add any other ``daecore`` import or a third-party import:
either re-locks a venv ``.pyd`` and silently defeats the whole fix. The
generator refuses one, and a subprocess test asserts no native extension under
the venv is loaded after importing the relay.

TRANSPORT MODEL
---------------
The daemon's ``/mcp`` endpoint is the MCP streamable-HTTP server on the 2026
sessionless protocol: each JSON-RPC request is one HTTP POST carrying the
protocol version, method, and name headers plus the client identity in
``params._meta``; the response is a buffered ``text/event-stream`` body whose
``data:`` line(s) carry the JSON-RPC reply (verified by the relay transport
tests). There is no daemon session and no ``initialize`` to forward: the
relay answers the stdio host's handshake locally from ``server/discover``,
which doubles as the attachment probe and the capability cache. The daemon
emits NO server-initiated messages outside a POST response (daecore tools
call no ``report_progress`` / ``ctx.info`` / ``send_log_message`` --
verified), so this relay omits the SDK's standalone GET SSE stream.

After a daemon swap (``daecore update``) the pidfile proves the generation
changed BEFORE the next frame is posted, so the relay re-discovers first and
nudges the host to re-list tools. When a POST fails instead, the relay mirrors
the ``daecore-mcp`` reconnect contract: protocol-level requests are replayed;
``tools/call`` requests fail back to the host with a retry-me error unless the
transport proves they never left (daecore recalls ACTIVATE returned records,
so a blind replay would double-count lifecycle events).

HALF-DUPLEX (DELIBERATE)
------------------------
This relay is half-duplex by design: ``run_relay`` reads one stdin frame,
performs a blocking POST to the daemon, writes the reply, then reads the next
frame. The ``daecore-mcp`` launcher it replaces is full-duplex (two concurrent
anyio pumps). Half-duplex means a host-issued ``notifications/cancelled`` that
arrives WHILE a ``tools/call`` POST is in flight is buffered in the OS pipe and
only read after that POST completes -- mid-call cancellation is a no-op, and a
concurrent second request is serialized behind the in-flight call.

That is intentional and behaviorally equivalent here, because the daemon does
NOT honor cancellation: every daecore MCP tool runs synchronously on a worker
thread and a Python thread cannot be force-cancelled (see
``server.tool_runtime`` -- the daemon's only recourse for a runaway tool is its
own ``DAECORE_MCP_TOOL_TIMEOUT_SEC`` deadline + hard-exit watchdog, NOT a
``notifications/cancelled`` frame; the daemon server path has zero cancellation
handling). Forwarding a cancel promptly would therefore buy nothing: the tool
runs to completion either way. The stall is also bounded -- the daemon answers
within its own tool timeout, which is exactly why the relay's read timeout sits
a buffer above that bound (see ``_resolve_tool_timeout``). Restoring full-duplex
would inject shared-state concurrency (locking the stdout stream, the session,
and ``_RelayState.pending`` across threads) into the one module whose
load-bearing property is native-free simplicity, for no functional gain.

If a future daemon gains real per-request cancellation (an async tool the
daemon can abort on a ``notifications/cancelled``), THIS is the constraint that
must be revisited -- move the blocking POST onto a worker thread so the stdin
reader can act on an out-of-band cancel while a call is outstanding.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from daecore.relay_support import diagnostics, identity, protocol, startup

# MCP protocol version the relay echoes to a host whose initialize named none.
# The host-facing handshake is answered locally: the daemon speaks the
# sessionless protocol and has no initialize to forward.
_MCP_PROTOCOL_VERSION = "2025-06-18"

# The daemon's MCP protocol. The SDK server routes on the
# ``MCP-Protocol-Version`` HTTP header: this value selects the 2026-07-28
# sessionless path (no initialize, no ``Mcp-Session-Id``).
_DAEMON_MCP_PROTOCOL_VERSION = "2026-07-28"
_DISCOVER_ID_PREFIX = "daecore-relay-discover-"
# The initialize answer when the process at the daemon address answered no
# ``server/discover``: it is not a daemon this relay can serve.
#: JSON-RPC error code for a request the process at the daemon address can
#: never serve (it answers no ``server/discover``). Distinct from retry-me
#: (-32000): the condition clears only by an operator action, never by itself.
_UNSERVICEABLE_ERROR_CODE = -32001

# One connection episode per host<->relay attachment. Minted at import (the
# relay process IS the attachment), survives daemon swaps, dies with the
# relay. Stamped as ``params._meta['daecore/episode']`` so the daemon can
# attribute telemetry and rate limiting to one stable logical session
# instead of the SDK's per-request session proxy. Stdlib uuid only.
_EPISODE = str(uuid.uuid4())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _wait_daemon_ready(host: str, port: int, timeout_sec: float) -> dict | None:
    """Wait on the daemon's authenticated readiness boundary.

    Long-polls ``POST /attach/ready`` with the attach token published in the
    current-schema pidfile, until readiness is terminal or the budget expires.
    A TCP-open port is NOT readiness: the boundary returns only after the
    daemon's required recall services resolved. Returns the readiness payload
    (``phase``/``posture``/``failure_class``/``repair``), or ``None`` when the
    boundary cannot be waited on, in which case the caller proceeds with the
    legacy behavior. Permanently unanswerable states fail FAST instead of
    burning the whole budget in silence: a pre-schema or older daemon (no
    boundary, or no ``/attach/ready`` route → 404), a current record with no
    token, repeated token rejections (a stale snapshot of a replaced
    daemon), and a live daemon with no readable pidfile at all (an explicit
    ``DAECORE_DAEMON_URL`` aimed at a foreign home).
    """
    from urllib.error import HTTPError

    deadline = time.monotonic() + max(0.0, timeout_sec)
    last_payload: dict | None = None
    tokenless_alive_since: float | None = None
    auth_rejections = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return last_payload
        record = identity._read_pidfile_record()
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
                or not identity._same_daemon_endpoint(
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
            # Pre-schema (or newer-schema) daemon: no boundary to wait on.
            return None
        if not identity._usable_attach_token(token):
            if record is not None and record["state"] == protocol.PIDFILE_STATE_SHUTDOWN_INCOMPLETE:
                # An interrupted-shutdown marker never gains an attach token;
                # waiting cannot help.
                return None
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
                    return None
            else:
                tokenless_alive_since = None
            time.sleep(0.2)
            continue
        tokenless_alive_since = None
        raw_pid = fields.get("pid") if record is not None else None
        if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
            return None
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
            time.sleep(min(0.2, max(0.0, remaining)))
            continue
        credential = identity.credential_header(
            target_host, target_port, token, timeout=min(2.0, max(0.1, remaining)),
        )
        if credential is None:
            # Health named this pidfile's PID but the listener could not
            # prove the secret: not a daemon this relay may wait on.
            return None
        request = identity._build_request(
            protocol.http_url(target_host, target_port, protocol.ATTACH_ROUTE_READY),
            data=json.dumps({"wait_sec": min(55.0, remaining)}).encode("utf-8"),
            headers={"Content-Type": "application/json", **credential},
            method="POST",
        )
        try:
            with identity.urlopen(request, timeout=min(58.0, remaining + 3.0)) as response:  # noqa: S310 - localhost daemon
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except HTTPError as exc:
            if exc.code == 404:
                # An older daemon without the route: nothing to wait on.
                return None
            if exc.code in (401, 403):
                # The gate (401) or the handler (403) refused the credential:
                # a stale secret snapshot after a daemon replacement. Re-read
                # the pidfile next loop; persistent rejection means this
                # boundary will never authenticate, so stop burning budget.
                auth_rejections += 1
                if auth_rejections >= 5:
                    return None
            if exc.code == 503:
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
                    return None
                if (
                    isinstance(refusal, dict)
                    and refusal.get("kind") == protocol.LIFECYCLE_MAINTENANCE_KIND
                ):
                    # Maintenance owns this daemon generation. Re-polling its
                    # readiness boundary cannot help and would hammer the
                    # control plane until the whole diagnostic budget elapsed.
                    return None
            time.sleep(0.2)
            continue
        except (OSError, ValueError):
            time.sleep(0.2)
            continue
        auth_rejections = 0
        readiness = payload.get("readiness") if isinstance(payload, dict) else None
        if isinstance(readiness, dict):
            last_payload = readiness
            if readiness.get("phase") in ("ready", "failed"):
                return readiness
        time.sleep(0.1)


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
            diagnostics.stderr_note(f"{label}: daemon readiness failed ({detail}); run `{repair}`.", bounded=True)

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


class _ConversationAttachment:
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
        except (OSError, ValueError):
            # A dead or replaced daemon has already discarded the in-memory
            # lease.  A live daemon expires it by TTL if this best effort fails.
            pass

    def _report_spawn_give_up(self) -> None:
        if self._spawn_give_up_reported:
            return
        self._spawn_give_up_reported = True
        diagnostics.stderr_note(
            "daecore relay: automatic daemon restart stopped after its "
            "bounded recovery attempts; run `daecore restart`, then "
            "restart the MCP connection.",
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

    def _run(self) -> None:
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
            attach_host, attach_port, token = credentials
            try:
                status, payload = _post_attachment(
                    attach_host,
                    attach_port,
                    protocol.ATTACH_ROUTE_ACQUIRE,
                    token,
                    {"kind": "conversation"},
                    timeout=_ATTACH_CONTROL_TIMEOUT_SEC,
                )
            except (OSError, ValueError):
                self._stop.wait(retry_delay)
                retry_delay = min(5.0, retry_delay * 2.0)
                continue
            attachment_id = payload.get("attachment_id")
            if status != 200 or not isinstance(attachment_id, str) or not attachment_id:
                if status == 503 and protocol.supports_update_window(payload.get('capabilities')):
                    self._available()
                self._stop.wait(retry_delay)
                retry_delay = min(5.0, retry_delay * 2.0)
                continue
            retry_delay = 0.5
            if not self._set_lease(
                attach_host, attach_port, attachment_id, token,
            ):
                try:
                    _post_attachment(
                        attach_host,
                        attach_port,
                        protocol.ATTACH_ROUTE_RELEASE,
                        token,
                        {"attachment_id": attachment_id},
                        timeout=_ATTACH_RELEASE_TIMEOUT_SEC,
                    )
                except (OSError, ValueError):
                    pass
                return
            self._reset_spawn_budget()
            self._available()

            expires = payload.get("expires_in_sec")
            try:
                renew_after = max(1.0, min(30.0, float(expires) / 3.0))
            except (TypeError, ValueError, OverflowError):
                renew_after = 30.0
            while not self._stop.wait(renew_after):
                if startup.native_lifecycle_disabled():
                    break  # a later disable releases the lease below
                current = identity.attachment_credentials(self._host, self._port)
                if current is None or current != (attach_host, attach_port, token):
                    break
                try:
                    renew_status, renewed = _post_attachment(
                        attach_host,
                        attach_port,
                        protocol.ATTACH_ROUTE_RENEW,
                        token,
                        {"attachment_id": attachment_id},
                        timeout=_ATTACH_CONTROL_TIMEOUT_SEC,
                    )
                except (OSError, ValueError):
                    break
                if renew_status != 200:
                    break
                self._available()
                try:
                    renew_after = max(
                        1.0,
                        min(30.0, float(renewed.get("expires_in_sec")) / 3.0),
                    )
                except (TypeError, ValueError, OverflowError):
                    renew_after = 30.0
            # A transient renewal failure must not leave an old lease behind
            # while the worker acquires a replacement.  Release is harmless
            # when the daemon generation already disappeared.
            self._release_current()
        self._release_current()


# Native-free mirror of the envconf/config MCP tool-timeout default. The relay
# cannot import Daecore; parity is pinned by the relay contract tests.
_DEFAULT_TOOL_TIMEOUT_SEC = 30.0
# Headroom added to the daemon's effective per-tool timeout to get the relay's
# HTTP read timeout (see run_relay's docstring for the race this prevents).
_READ_TIMEOUT_BUFFER_SEC = 15.0


def _resolve_tool_timeout() -> float:
    """Resolve the daemon's EFFECTIVE per-tool timeout, native-free.

    The relay's HTTP read timeout must sit a buffer ABOVE whatever per-tool
    deadline the daemon actually enforces, or a legitimately slow tool trips the
    relay's ``_DaemonUnreachable`` (and a spurious respawn) against a daemon that
    is alive and about to answer.

    The daemon resolves its own timeout as ``env > config(mcp.tool_timeout_sec)
    > default`` (``tool_runtime.resolve_tool_timeout_seconds``). The relay cannot
    read the config -- it imports zero ``daecore`` -- so it must be TOLD the
    daemon's effective value. The daemon publishes it into the pidfile at bind
    time (``daemon_commands._write_pidfile_after_bind``); the relay reads it
    there. Resolution order, chosen so the relay always MATCHES the daemon
    rather than diverging from it:

      1. pidfile ``tool_timeout_sec`` -- the daemon's own effective value,
         authoritative. Resolved at startup AND re-read by the reconnect path
         (_refresh_session_timeout), so a config edit picked up by a swapped
         daemon stays in sync for the surviving relay -- not only across a fresh
         relay start.
      2. ``DAECORE_MCP_TOOL_TIMEOUT_SEC`` env -- a cold-start fallback for the
         window before any daemon has written a pidfile (the env mirrors the
         daemon's #1 precedence input, so it is a faithful estimate).
      3. the hardcoded default.

    A non-positive value disables the per-tool cap daemon-side; the relay then
    falls back to a fixed generous read timeout (see _read_timeout_from_pidfile).
    """
    pidfile = identity._read_pidfile()
    if pidfile is not None:
        recorded = pidfile.get("tool_timeout_sec")
        if recorded is not None:
            try:
                return float(recorded)
            except (TypeError, ValueError, OverflowError):
                pass
    return _env_float("DAECORE_MCP_TOOL_TIMEOUT_SEC", _DEFAULT_TOOL_TIMEOUT_SEC)


_DISABLED_TIMEOUT_READ_SEC = 90.0


def _read_timeout_from_pidfile() -> float:
    """Compute the relay's HTTP read timeout from the daemon's effective per-tool
    timeout (pidfile/env, via _resolve_tool_timeout) plus the buffer.

    Re-readable on demand so the reconnect path can refresh it after a daemon
    swap: the relay is built to OUTLIVE ``daecore update``, and a swap can change
    mcp.tool_timeout_sec. Resolving once at startup would leave the surviving
    relay racing a daemon that now enforces a LARGER cap. The reconnect path
    therefore re-reads the now-current pidfile value here.

    A value that sets no deadline (``protocol.enforced_tool_timeout``, the rule
    the daemon applies too) leaves the daemon without a per-tool cap; the relay
    then uses a fixed generous read timeout rather than blocking unbounded on a
    single POST.
    """
    tool_timeout = protocol.enforced_tool_timeout(_resolve_tool_timeout())
    if tool_timeout:
        return tool_timeout + _READ_TIMEOUT_BUFFER_SEC
    return _DISABLED_TIMEOUT_READ_SEC


# --------------------------------------------------------------------------- #
# stdlib SSE / JSON-RPC POST transport.
# --------------------------------------------------------------------------- #

class _EndpointChanged(Exception):
    """The daemon address answered a POST with a bodyless HTTP 404: the
    process behind it no longer serves the sessionless MCP surface, so the
    cached ``server/discover`` result is stale and the relay must re-attach."""


class _DaemonUnreachable(Exception):
    """The POST could not reach the daemon (connection refused / reset / timeout).

    ``never_sent`` is True ONLY for a provable non-execution: a REFUSED
    connection (the OS rejected the SYN, so the request body was never
    delivered), a pre-dispatch gate refusal (drain / maintenance, which
    answer 503 before any tool runs), or an unproven listener (no proved
    secret, or a failed challenge, so the frame was never built) -- safe to
    replay exactly once. A
    connect/read TIMEOUT or a mid-flight reset leaves ``never_sent=False``:
    the POST may have been received and applied, so a non-idempotent
    tools/call must NOT be auto-replayed.

    ``draining`` marks the drain-gate refusal specifically: the daemon is
    exiting but still TCP-bound, so recovery must wait for the port to drop
    before demand-starting the successor.
    """

    def __init__(self, *args, never_sent: bool = False, draining: bool = False):
        super().__init__(*args)
        self.never_sent = never_sent
        self.draining = draining


def _is_connection_refused(exc: BaseException) -> bool:
    """True only for a REFUSED connection -- the peer rejected the SYN, so the
    request body was never transmitted and a tool on the other side never ran.
    urllib wraps it as ``URLError(reason=ConnectionRefusedError)``; a bare
    ``ConnectionRefusedError`` can also surface. A timeout (connect OR read) and a
    reset are NOT refused (the POST may already have landed), so they return
    False -- the conservative side for an at-most-once write."""
    if isinstance(exc, ConnectionRefusedError):
        return True
    return isinstance(getattr(exc, 'reason', None), ConnectionRefusedError)


def _parse_sse_frames(body: str) -> list[dict]:
    """Extract every JSON object carried by ``data:`` lines in an SSE body.

    With ``json_response=False`` the daemon answers each POST with a buffered
    ``text/event-stream`` body. A synchronous tool yields exactly one ``data:``
    event today, but parsing EVERY event (not just the first ``data:`` line)
    keeps the relay correct if a future tool emits a
    notification before its result -- otherwise that notification would be
    silently dropped. A multi-line ``data:`` field per the SSE spec is the
    newline-join of its ``data:`` lines within one event (blank-line delimited).
    """
    frames: list[dict] = []
    data_lines: list[str] = []

    def _flush() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines)
        try:
            obj = json.loads(payload)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            frames.append(obj)
        data_lines.clear()

    for raw_line in body.splitlines():
        line = raw_line.rstrip("\r")
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            continue  # SSE comment / keep-alive
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
        # event:/id:/retry: fields carry no JSON-RPC payload for this relay.
    _flush()
    return frames


def _parse_response_body(body: str, content_type: str) -> list[dict]:
    """Return the JSON-RPC frames in a daemon POST response.

    Handles both response modes the daemon may use: SSE (default,
    ``json_response=False``) and plain ``application/json`` (if an operator flips
    ``json_response=True`` daemon-side). A plain-JSON body is a single object.
    """
    ctype = (content_type or "").lower()
    stripped = body.strip()
    if "text/event-stream" in ctype or stripped.startswith(("event:", "data:", ":")):
        return _parse_sse_frames(body)
    if not stripped:
        return []
    try:
        obj = json.loads(stripped)
    except ValueError:
        return []
    return [obj] if isinstance(obj, dict) else []


# Method -> params key whose value is mirrored as the ``Mcp-Name`` header.
# Mirrors the SDK's shared client-emit / server-validate table so both ends
# agree on the field by construction (``resources/read`` names by ``uri``).
_NAME_BEARING_METHODS = {
    "tools/call": "name",
    "prompts/get": "name",
    "resources/read": "uri",
}


def _header_value_safe(value: str) -> bool:
    """True when a host-controlled string can ride an HTTP header unmangled.

    ``http.client`` rejects CR/LF in a header value with ``ValueError``
    (header-injection guard) and encodes values latin-1 (``UnicodeEncodeError``
    above U+00FF); neither is in the transport's except-contract, so unsafe
    values must never reach ``urlopen``. Printable ASCII covers every
    legitimate tool/prompt name and resource URI.
    """
    return all(31 < ord(ch) < 127 for ch in value)


class _Unproven(Exception):
    """The listener did not prove this run's secret; nothing was sent."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Unauthenticated(Exception):
    """The daemon's authentication gate refused a frame before dispatch.

    Carries the daemon's typed error frames so the caller can settle the
    request with the reconnect instruction when no fresh credential exists.
    """

    def __init__(self, frames: list[dict]) -> None:
        super().__init__("transport authentication refused")
        self.frames = frames
# Endpoints the operator named explicitly (``DAECORE_DAEMON_URL`` or a
# caller-supplied URL). Such an endpoint is an operator decision the relay
# connects to and observes without local identity proof; when no local secret
# describes it, frames go bare and a gate on the far side answers with its
# typed refusal. The default endpoint never appears here: content for it
# leaves only behind a proved secret.
_EXPLICIT_URLS: set[str] = set()


def _post_jsonrpc(
    url: str,
    payload: dict,
    *,
    timeout: float,
    explicit: bool | None = None,
) -> list[dict]:
    """POST one JSON-RPC frame carrying a per-frame ticket for this run's secret.

    No content leaves for the default endpoint without a proved secret: the
    secret comes from one pidfile snapshot bound to the listener's health PID,
    and each frame first challenges the listener and sends only when the
    server proof matches. A listener that cannot be proved (no pidfile, a
    squatter, a daemon without the challenge route) is ``_DaemonUnreachable``
    with ``never_sent`` set: the frame provably never left, and recovery may
    wait for or start the real daemon. Because a respawned daemon mints a new
    secret, an unproven challenge first forgets the cached secret and re-reads
    the pidfile once.

    An operator-explicit endpoint (``explicit``, or a URL ``run_relay`` was
    handed) is the operator's decision: when no local secret describes it the
    frame goes bare, and a gate on the far side answers with its typed refusal
    that reaches the host unchanged.

    The daemon's authentication gate refuses before dispatch, so its typed
    401 is provable non-execution too: the relay forgets the cached secret,
    re-reads the pidfile once, mints a fresh ticket, and resends once. A
    second refusal settles the frame with the daemon's reconnect error so the
    host sees the cause instead of a silent stall.
    """
    try:
        host, port = protocol.parse_host_port(url)
    except ValueError:
        raise _DaemonUnreachable("daemon endpoint unparseable", never_sent=True) from None
    if explicit is None:
        explicit = url in _EXPLICIT_URLS

    def _send(secret: str | None) -> list[dict]:
        headers = _daemon_headers(payload)
        if secret is not None:
            ticket, reason = identity.acquire_ticket_detail(host, port, secret, timeout=min(timeout, 5.0))
            if ticket is None:
                raise _Unproven(reason)
            headers.update(protocol.ticket_header(ticket))
        return _post_jsonrpc_once(url, payload, timeout=timeout, headers=headers)

    def _fresh_secret(previous: str) -> str | None:
        identity._forget_secret(host, port)
        fresh = identity._secret_credential(host, port)
        return fresh if fresh and fresh != previous else None

    secret = identity._secret_credential(host, port)
    if secret is None:
        if not explicit:
            raise _DaemonUnreachable("daemon identity unproven", never_sent=True)
        try:
            return _send(None)
        except _Unauthenticated as refused:
            return refused.frames
    try:
        return _send(secret)
    except _Unproven as first:
        fresh = _fresh_secret(secret)
        if fresh is None:
            raise _DaemonUnreachable(
                f"daemon identity unproven ({first.reason})", never_sent=True,
            ) from first
        try:
            return _send(fresh)
        except _Unproven as again:
            raise _DaemonUnreachable(
                f"daemon identity unproven ({again.reason})", never_sent=True,
            ) from again
    except _Unauthenticated as refused:
        identity._forget_secret(host, port)
        fresh = identity._secret_credential(host, port)
        if fresh is None:
            return refused.frames
        try:
            return _send(fresh)
        except _Unauthenticated as again:
            return again.frames
        except _Unproven as again:
            raise _DaemonUnreachable(
                f"daemon identity unproven ({again.reason})", never_sent=True,
            ) from again


def _daemon_headers(payload: dict) -> dict:
    """HTTP headers for one JSON-RPC POST to the daemon.

    The SDK routes on ``MCP-Protocol-Version`` (the 2026-07-28 sessionless
    path) and the spec requires ``Mcp-Method`` (+ ``Mcp-Name`` for named
    calls). A value that cannot ride a header is skipped (the daemon then
    rejects the request with a structured error frame instead of the relay
    crashing in ``http.client``); ``_forward_request`` pre-empts that case
    with an invalid-params answer before the POST.
    """
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": _DAEMON_MCP_PROTOCOL_VERSION,
    }
    method = payload.get("method")
    if isinstance(method, str) and method and _header_value_safe(method):
        headers["Mcp-Method"] = method
    params = payload.get("params")
    name_key = _NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
    name = params.get(name_key) if name_key and isinstance(params, dict) else None
    if isinstance(name, str) and name and _header_value_safe(name):
        headers["Mcp-Name"] = name
    return headers


def _post_jsonrpc_once(
    url: str,
    payload: dict,
    *,
    timeout: float,
    headers: dict,
) -> list[dict]:
    """POST one JSON-RPC frame; return the daemon's response frames.

    ``headers`` is the complete envelope (daemon headers plus any credential);
    a typed 401 raises ``_Unauthenticated`` for ``_post_jsonrpc`` to settle.

    The frames are the JSON-RPC objects the daemon returned for this request
    (empty for a 202 with no body). An HTTP 404 with a JSON-RPC error body is
    the SDK's METHOD_NOT_FOUND answer and is delivered like any other; a
    BODYLESS 404 means the process at the address no longer serves the
    sessionless surface and raises ``_EndpointChanged``.
    ``_DaemonUnreachable`` on a transport failure.
    """
    from http.client import HTTPException
    from urllib.error import HTTPError

    data = json.dumps(payload).encode("utf-8")
    request = identity._build_request(url, data=data, headers=headers, method="POST")
    try:
        with identity.urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            status = response.status
            content_type = response.headers.get("Content-Type", "")
            raw = response.read()
    except HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except (OSError, ValueError, HTTPException):
            body = ""
        error_frames = _parse_response_body(body, exc.headers.get("Content-Type", ""))
        if exc.code == 404:
            if error_frames:
                # METHOD_NOT_FOUND: the daemon's real answer for a method the
                # 2026 surface does not define.
                return error_frames
            raise _EndpointChanged() from exc
        if exc.code == 503:
            refusal = None
            try:
                refusal = json.loads(body)
            except ValueError:
                refusal = None
            if isinstance(refusal, dict) and refusal.get("error") == protocol.DRAIN_REFUSAL_ERROR:
                # The drain gate refused BEFORE dispatch, so the tool provably
                # never ran — the same non-execution proof as a refused
                # connection. Route into unreachable recovery as never-sent
                # AND draining: recovery first waits for the draining daemon
                # to release the port (a draining listener still accepts TCP,
                # so a plain aliveness probe would skip the respawn), then
                # delivers the frame exactly once to the successor.
                raise _DaemonUnreachable(
                    protocol.DRAIN_REFUSAL_ERROR, never_sent=True, draining=True,
                ) from exc
            if (
                isinstance(refusal, dict)
                and refusal.get("kind") == protocol.LIFECYCLE_MAINTENANCE_KIND
            ):
                # The maintenance gate also refuses before dispatch — provable
                # non-execution — but the daemon is deliberately held, not
                # exiting: recovery must neither wait for the port to drop
                # nor spawn a sibling. Without this classification the raw
                # refusal body would be forwarded to the host as a frame
                # that is not JSON-RPC at all.
                raise _DaemonUnreachable(
                    "daemon in maintenance", never_sent=True,
                ) from exc
        if exc.code == 401:
            refusal = None
            try:
                refusal = json.loads(body)
            except ValueError:
                refusal = None
            if protocol.is_unauthenticated_refusal(refusal):
                # The authentication gate refused BEFORE dispatch: provable
                # non-execution, so the caller may resend once with a fresh
                # credential. The frames are the daemon's typed reconnect
                # error, delivered to the host when no resend is possible.
                raise _Unauthenticated(error_frames) from exc
        # Other HTTP errors still carry a JSON-RPC body in many cases; surface
        # the frames so an error reply reaches the host instead of a silent stall.
        return error_frames
    except OSError as exc:
        raise _DaemonUnreachable(
            str(exc), never_sent=_is_connection_refused(exc),
        ) from exc

    if status == 202:
        # Accepted notification / response with no body.
        return []
    body_text = raw.decode("utf-8", errors="replace")
    return _parse_response_body(body_text, content_type)


# --------------------------------------------------------------------------- #
# Relay protocol state carried across daemon generations.
# --------------------------------------------------------------------------- #

def _frame_id(frame: dict):
    return frame.get("id")


def _frame_method(frame: dict):
    return frame.get("method")


def _is_request(frame: dict) -> bool:
    """A JSON-RPC request has both a method and an id (a notification has a
    method but no id; a response has an id but no method)."""
    return _frame_method(frame) is not None and _frame_id(frame) is not None


def _is_notification(frame: dict) -> bool:
    return _frame_method(frame) is not None and _frame_id(frame) is None


class _RelayState:
    """Protocol state carried ACROSS daemon connections.

    The host runs the MCP ``initialize`` handshake once; the daemon has no
    session to lose, but the relay captures that handshake to answer it
    locally from ``server/discover`` and to identify the client on every
    request it forwards. Pending requests are tracked so a mid-swap call is
    replayed (protocol reads) or failed honestly (``tools/call`` writes),
    without importing the native-backed MCP SDK.
    """

    def __init__(self) -> None:
        self.initialize_request: dict | None = None
        # request id -> the original request frame (for replay / fail-back).
        self.pending: dict = {}

    def observe_downstream(self, frame: dict) -> None:
        """Record a host->daemon frame for cross-reconnect replay."""
        if _is_request(frame):
            self.pending[_frame_id(frame)] = frame
            if _frame_method(frame) == "initialize":
                self.initialize_request = frame

    def settle(self, request_id) -> None:
        """Drop a pending request once its response reached the host."""
        if request_id is not None:
            self.pending.pop(request_id, None)

    @staticmethod
    def is_replay_safe(frame: dict) -> bool:
        """True only for protocol-level requests; every ``tools/call`` fails
        back to the host instead (daecore recalls ACTIVATE returned records, so
        replaying one that may have already applied would double-count)."""
        return _frame_method(frame) != "tools/call"

    def split_pending(self) -> tuple[list[dict], list[dict]]:
        """Return ``(replayable, fail_back)`` over pending requests, excluding
        the captured initialize (the handshake replay answers it separately)."""
        init_id = _frame_id(self.initialize_request) if self.initialize_request else None
        replayable: list[dict] = []
        fail_back: list[dict] = []
        for request_id, frame in list(self.pending.items()):
            if request_id == init_id:
                continue
            (replayable if self.is_replay_safe(frame) else fail_back).append(frame)
        return replayable, fail_back


# Counts every relay-authored settle (retry-me, unserviceable, or an answer
# standing in for an unavailable daemon). The pump is single-threaded, so
# run_relay compares this around one frame to distinguish "returned without
# raising" from "demonstrably delivered" — a frame the relay settled itself
# must never close an outage episode as recovered.
_RETRY_ME_COUNT = 0


def _retry_me_error(request_id, message: str | None = None) -> dict:
    """A JSON-RPC error telling the host to retry a write that a daemon swap
    left unconfirmed, or to enable an installation deliberately disabled.
    ``message`` names a more specific cause when the caller knows one; a
    disabled installation always wins."""
    global _RETRY_ME_COUNT
    _RETRY_ME_COUNT += 1
    if startup.native_lifecycle_state() == "disabled":
        message = (
            "Daecore is disabled; tool calls are fenced until the operator "
            "runs `daecore enable`."
        )
    elif message is None:
        message = (
            "daecore daemon was slow or unreachable; the call is "
            "unconfirmed -- retry it"
        )
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32000, "message": message},
    }


def _unserviceable_error(request_id, reason: str) -> dict:
    """A JSON-RPC error for a request the process at the daemon address can
    never serve. ``reason`` says what it answered instead of a discover
    result; the message names the operator action, because unlike retry-me
    nothing clears the condition on its own. Counts as a relay-authored
    settle so an open outage is not closed as recovered by it."""
    global _RETRY_ME_COUNT
    _RETRY_ME_COUNT += 1
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": _UNSERVICEABLE_ERROR_CODE,
            "message": (
                f"the process at the daemon address {reason}, so it is not a "
                "Daecore daemon this relay can serve; stop it with the runtime "
                "that started it, then run `daecore restart`"
            ),
        },
    }


def _list_changed_notification() -> dict:
    """Nudge the host to re-list tools after a daemon swap (the new daemon may
    expose a different surface)."""
    return {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}


_UNAVAILABLE_INSTRUCTIONS = (
    "Daecore was unavailable when this session started; its tools appear once "
    "it is reachable. Reconnecting the Daecore MCP server (/mcp in Claude Code) "
    "loads its full guidance."
)


def _answer_locally(out, state: _RelayState, request_id, result: dict) -> None:
    """Answer a request in the daemon's place: a relay-authored settle."""
    global _RETRY_ME_COUNT
    _RETRY_ME_COUNT += 1
    state.settle(request_id)
    _write_frame(out, {"jsonrpc": "2.0", "id": request_id, "result": result})


def _settle_unavailable(out, state: _RelayState, session: dict, frame: dict) -> None:
    """Settle a frame while the daemon is disabled, unreachable, or mid-update.

    Hosts such as Claude Code do not retry a failed handshake, so the
    installation's own endpoint accepts ``initialize`` locally without tools
    and the session awaits them until the conversation worker announces them.
    An explicit endpoint has no worker that could, so its handshake is told to
    retry like every other request. The relay owns ``ping``.
    """
    global _RETRY_ME_COUNT
    request_id = _frame_id(frame)
    if request_id is None:
        # A dropped notification was not delivered either.
        _RETRY_ME_COUNT += 1
        return
    method = _frame_method(frame)
    if method == "initialize" and session.get("installation_endpoint"):
        _answer_locally(out, state, request_id, _initialize_result_from_discover(
            {"instructions": _UNAVAILABLE_INSTRUCTIONS}, frame,
        ))
        # Set only once the answer is written: the worker's announcement must
        # never reach the host ahead of its handshake.
        session["awaiting_tools"] = True
    elif method == "ping":
        _answer_locally(out, state, request_id, {})
    else:
        state.settle(request_id)
        _write_frame(out, _retry_me_error(request_id))


# --------------------------------------------------------------------------- #
# stdio framing.
# --------------------------------------------------------------------------- #

# The pump and the conversation worker's tool announcement share the host pipe.
_WRITE_LOCK = threading.Lock()


def _write_frame(out, frame: dict) -> None:
    """Write one JSON-RPC frame to the host over stdio (newline-delimited JSON,
    the MCP stdio transport framing)."""
    with _WRITE_LOCK:
        out.write(json.dumps(frame) + "\n")
        out.flush()


def _settle_retry(out, state: _RelayState, frame: dict) -> None:
    """Fail one request frame back to the host with retry-me and settle its id.

    The relay pump's last-resort backstop: when any handler raises for a frame,
    answer that frame (so the host retries) instead of letting the exception
    exit the read loop and kill the relay (host MCP dead). A notification (no
    id) has nothing to answer — drop it silently."""
    rid = _frame_id(frame)
    if rid is not None:
        state.settle(rid)
        _write_frame(out, _retry_me_error(rid))


def _deliver_responses(
    out,
    state: _RelayState,
    frame: dict,
    frames: list,
) -> None:
    """Relay the daemon's response frames and NEVER leave a request hanging.

    A bodyless HTTP error, a malformed 2xx body, or a 202 answered to a
    request all yield zero correlated frames from ``_post_jsonrpc``; without
    a backstop the host's pending id would wait forever — the silent stall
    the relay exists to prevent. When the inbound frame is a request and no
    response carried its id, settle it with retry-me. Notifications (no id)
    legitimately produce no frames and get no backstop.
    """
    rid = _frame_id(frame)
    answered = rid is None
    for response in frames:
        _write_frame(out, response)
        state.settle(_frame_id(response))
        if not answered and _frame_id(response) == rid:
            answered = True
    if not answered:
        state.settle(rid)
        _write_frame(out, _retry_me_error(rid))


def _stamp_transport_meta(
    frame: dict,
    cwd: str | None = identity._LAUNCH_CWD,
    episode: str | None = _EPISODE,
) -> dict:
    """Stamp relay transport metadata into a host->daemon REQUEST's ``params._meta``.

    Two keys: ``cwd`` (the relay's launch directory; the daemon resolves the
    request's workspace from it) and ``daecore/episode`` (the
    relay-minted connection episode; the daemon uses it as the stable
    ``agent_session`` identity). Both surface daemon-side as
    ``ctx.request_context.meta`` extras (``RequestParams.Meta`` allows extra
    keys). Mutates ``frame`` in place and returns it.

    Stamps REQUESTS only (a frame with both ``method`` and ``id``); notifications
    and responses carry no params the daemon scopes on. ``_meta`` is MERGED, never
    replaced, so a host-supplied ``_meta`` (e.g. ``progressToken``) is preserved.
    No-op when neither value is available. Pure stdlib (strings + dict inserts)
    -- it must stay import-free to keep the relay native-free.
    """
    if not _is_request(frame):
        return frame
    if not cwd and not episode:
        return frame
    params = frame.get("params")
    if not isinstance(params, dict):
        params = {}
        frame["params"] = params
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        meta = {}
        params["_meta"] = meta
    if cwd:
        meta[protocol.CWD_META_KEY] = cwd
    if episode:
        meta[protocol.EPISODE_META_KEY] = episode
    return frame


def _client_identity_from_state(state: _RelayState) -> tuple[dict, dict]:
    """The (clientInfo, clientCapabilities) pair for the request ``_meta`` stamps.

    Sourced from the host's captured initialize so the daemon sees the true
    runtime; a synthesized relay identity covers frames sent before any
    handshake was observed (the discover probe, a cold re-attach).
    """
    init = state.initialize_request if state is not None else None
    params = init.get("params") if isinstance(init, dict) else None
    info = params.get("clientInfo") if isinstance(params, dict) else None
    caps = params.get("capabilities") if isinstance(params, dict) else None
    if not isinstance(info, dict):
        info = {"name": "daecore-relay", "version": str(protocol.RELAY_PROTOCOL_VERSION)}
    if not isinstance(caps, dict):
        caps = {}
    return info, caps


def _stamp_daemon_meta(frame: dict, state: _RelayState) -> dict:
    """Stamp the daemon's request envelope into ``params._meta``.

    Version, client identity, and capabilities ride ``_meta`` per request in
    the sessionless protocol (``io.modelcontextprotocol/*`` keys).
    ``setdefault`` so a host that someday speaks 2026 natively wins. Requests
    only.
    """
    if not _is_request(frame):
        return frame
    params = frame.get("params")
    if not isinstance(params, dict):
        params = {}
        frame["params"] = params
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        meta = {}
        params["_meta"] = meta
    meta.setdefault(
        "io.modelcontextprotocol/protocolVersion", _DAEMON_MCP_PROTOCOL_VERSION,
    )
    info, caps = _client_identity_from_state(state)
    meta.setdefault("io.modelcontextprotocol/clientInfo", info)
    meta.setdefault("io.modelcontextprotocol/clientCapabilities", caps)
    return frame


# --------------------------------------------------------------------------- #
# Reconnect.
# --------------------------------------------------------------------------- #

def _discover(url: str, state: _RelayState, session: dict) -> None:
    """Refresh the daemon's ``server/discover`` result for this attachment.

    The result is the capability cache the host-facing ``initialize`` answer
    is synthesized from. The probe classifies what answered, and exactly one
    of ``discover``, ``unserviceable``, ``discover_error`` is set afterwards:

    - a result: attached, cache filled;
    - a provably unserviceable answer (method-not-found for
      ``server/discover``, an uncorrelated ``id: null`` error such as a
      pre-2026 session refusal, or a bodyless 404): attached to a process
      this relay cannot serve. ``unserviceable`` names the cause and every
      request is answered with it until a later probe finds a daemon;
    - the daemon's own typed error for the probe (an authentication or
      maintenance refusal delivered as a frame): attached, and the error is
      kept as ``discover_error`` for the host's ``initialize`` answer. The
      daemon spoke, so the relay relays;
    - no correlated frame at all (an empty body, a 503 body that is not
      JSON-RPC): ``_DaemonUnreachable`` with the caller's frame never sent,
      so the recovery path waits for or starts the daemon and re-attaches.
      ``_DaemonUnreachable`` from the transport propagates the same way.
    """
    seq = int(session.get("discover_seq", 0))
    session["discover_seq"] = seq + 1
    frame = {
        "jsonrpc": "2.0",
        "id": f"{_DISCOVER_ID_PREFIX}{seq}",
        "method": "server/discover",
        "params": {},
    }
    _stamp_daemon_meta(frame, state)
    _stamp_transport_meta(frame)
    # A capability cache belongs to the attachment that produced it: a probe
    # that fails leaves no attachment, so it must not answer a handshake
    # with a previous daemon's surface.
    session["attached"] = False
    session["discover"] = None
    session["discover_error"] = None
    session["unserviceable"] = None
    try:
        frames = _post_jsonrpc(url, frame, timeout=session["timeout"])
    except _EndpointChanged:
        session["attached"] = True
        session["unserviceable"] = "answered server/discover with a bodyless HTTP 404"
        return
    result = error = uncorrelated = None
    for response in frames:
        if not isinstance(response, dict):
            continue
        if protocol.is_unauthenticated_refusal(response):
            error = response.get("error")
            continue
        if _frame_id(response) == frame["id"]:
            if isinstance(response.get("result"), dict):
                result = response["result"]
            elif isinstance(response.get("error"), dict):
                error = response["error"]
        elif _frame_id(response) is None and isinstance(response.get("error"), dict):
            uncorrelated = response["error"]
    if result is not None:
        session["attached"] = True
        session["discover"] = result
        return
    if isinstance(error, dict) and error.get("code") == -32601:
        session["attached"] = True
        session["unserviceable"] = "answered server/discover with method-not-found"
        return
    if isinstance(error, dict):
        session["attached"] = True
        session["discover_error"] = error
        return
    if uncorrelated is not None:
        session["attached"] = True
        session["unserviceable"] = (
            "answered server/discover with an uncorrelated error "
            f"({uncorrelated.get('message')!r})"
        )
        return
    raise _DaemonUnreachable("server/discover drew no answer", never_sent=True)


def _initialize_result_from_discover(discover: dict | None, host_init: dict | None) -> dict:
    """Translate a cached ``server/discover`` result into the
    ``InitializeResult`` the stdio host expects.

    The host keeps its own protocol: ``protocolVersion`` echoes what it asked
    for.
    ``tools.listChanged`` is True because the RELAY emits the post-swap
    re-list nudge; ``subscribe`` and the other ``listChanged`` flags are False
    because nothing upstream delivers them (capability truth).
    """
    params = host_init.get("params") if isinstance(host_init, dict) else None
    requested = params.get("protocolVersion") if isinstance(params, dict) else None
    if not isinstance(requested, str) or not requested:
        requested = _MCP_PROTOCOL_VERSION
    discover = discover if isinstance(discover, dict) else {}
    dcaps = discover.get("capabilities")
    dcaps = dcaps if isinstance(dcaps, dict) else {}
    caps: dict = {"tools": {"listChanged": True}}
    if "prompts" in dcaps:
        caps["prompts"] = {"listChanged": False}
    if "resources" in dcaps:
        caps["resources"] = {"subscribe": False, "listChanged": False}
    # The 2026 DiscoverResult carries no serverInfo field; the runner stamps
    # the server's identity into the result's ``_meta`` instead.
    dmeta = discover.get("_meta")
    server_info = (
        dmeta.get("io.modelcontextprotocol/serverInfo")
        if isinstance(dmeta, dict) else None
    )
    if not isinstance(server_info, dict):
        server_info = {"name": "daecore", "version": "0"}
    result = {
        "protocolVersion": requested,
        "capabilities": caps,
        "serverInfo": server_info,
    }
    instructions = discover.get("instructions")
    if isinstance(instructions, str):
        result["instructions"] = instructions
    return result


def _reattach(url: str, state: _RelayState, session: dict) -> dict | None:
    """(Re)attach to a possibly new daemon.

    Refreshes the discover cache and records the generation of the daemon
    that answered, so swap detection compares against THIS attachment.
    Returns the synthesized ``initialize`` answer for a host whose handshake
    died unanswered, or None when no handshake was captured or the daemon
    answered no discover: a fabricated handshake would hide the failure and
    strip the server's real capabilities and instructions for the whole
    session.
    """
    _discover(url, state, session)
    session["daemon_generation"] = identity._daemon_generation_from_pidfile(url)
    if state.initialize_request is None or session.get("discover") is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": _frame_id(state.initialize_request),
        "result": _initialize_result_from_discover(
            session.get("discover"), state.initialize_request,
        ),
    }


def _refresh_session_timeout(session: dict) -> None:
    """Re-resolve the relay read timeout from the (now-current) pidfile after a
    daemon swap, unless the caller pinned an explicit timeout.

    The relay survives ``daecore update``; a swapped daemon may enforce a
    DIFFERENT effective tool timeout (e.g. the operator raised
    mcp.tool_timeout_sec in the same update). Without this re-read the surviving
    relay would keep its startup-cached timeout and race the new, slower daemon
    across exactly the swap the relay is built to span. The first attach re-reads
    too, because the pump can start before any daemon has published its value.
    Tests pass an explicit timeout, which this leaves untouched.
    """
    if session.get("explicit_timeout"):
        return
    session["timeout"] = _read_timeout_from_pidfile()


def _preflight_attach(
    url: str,
    frame: dict,
    state: _RelayState,
    session: dict,
    out,
) -> bool:
    """Attach on first use and refresh a stale attachment.

    Runs BEFORE the frame is posted, so there is no at-most-once replay risk.
    First frame of a relay lifetime: discover the daemon. Pidfile-generation
    change: re-discover (the swapped daemon may expose a different surface)
    and nudge a tool re-list so the host reconciles it. Returns whether a
    probe was posted for this frame.
    """
    if not session.get("attached"):
        _discover(url, state, session)
        session["daemon_generation"] = identity._daemon_generation_from_pidfile(url)
        # The pump may have started before this daemon published its timeout.
        _refresh_session_timeout(session)
        return True
    current = identity._daemon_generation_from_pidfile(url)
    recorded = session.get("daemon_generation")
    if recorded is None:
        session["daemon_generation"] = current
        return False
    if current is None or current == recorded:
        return False
    session["daemon_generation"] = current
    method = _frame_method(frame)
    if method is None or method == "initialize":
        _discover(url, state, session)
        return True
    _reattach(url, state, session)
    _refresh_session_timeout(session)
    _write_frame(out, _list_changed_notification())
    return True


def _resume_after_reconnect(
    out, state: _RelayState, init_response: dict | None,
) -> None:
    """Reconcile a daemon swap with the host: answer a died-mid-handshake
    initialize, fail pending writes honestly, and nudge a tool re-list.

    Pending READS are NOT auto-replayed here: under the per-POST transport the
    relay re-drives each still-pending read through the normal request path on
    its next host retry. Mirrors mcp_launcher._resume_after_reconnect's
    fail-back + list_changed contract; the SDK relay's read-replay is unneeded
    because there is no long-lived session pump to resume into.
    """
    init_id = _frame_id(state.initialize_request) if state.initialize_request else None
    if init_id is not None and init_id in state.pending and init_response is not None:
        state.settle(init_id)
        rewritten = dict(init_response)
        rewritten["id"] = init_id
        _write_frame(out, rewritten)

    _replayable, fail_back = state.split_pending()
    for frame in fail_back:
        request_id = _frame_id(frame)
        state.settle(request_id)
        _write_frame(out, _retry_me_error(request_id))
    _write_frame(out, _list_changed_notification())


# --------------------------------------------------------------------------- #
# Main pump.
# --------------------------------------------------------------------------- #

def _forward_request(
    url: str,
    frame: dict,
    state: _RelayState,
    session: dict,
    out,
) -> None:
    """Forward one host frame to the daemon and relay the answer to the host.

    The stdio host speaks the handshake protocol and the daemon the 2026
    sessionless one, so the relay translates. ``initialize`` is answered
    locally from the cached ``server/discover`` result -- or with the
    daemon's own typed refusal of the probe, or with the unserviceable error
    naming what answered instead of a daemon. Only the installation's own
    endpoint, disabled or unavailable, accepts the handshake without tools
    (``_settle_unavailable``); nothing is probed or proxied while Daecore is
    disabled. ``ping`` is answered locally (the 2026 surface
    does not define it; the daemon would answer METHOD_NOT_FOUND). ALL
    notifications are dropped: the protocol defines no client->server
    notifications over HTTP, so POSTing one only draws a malformed-request
    ``id: null`` error frame the host never asked for -- and the daemon has
    no cancellation handling for ``notifications/cancelled`` either way.
    Everything else posts with the daemon envelope. If the pidfile already
    proves a generation change before this frame is posted, the relay
    re-discovers first. ``_DaemonUnreachable`` propagates unchanged so
    run_relay's recovery path applies. Every frame settled without reaching
    the daemon counts as relay-authored, so it never closes an outage.
    """
    global _RETRY_ME_COUNT
    # Stamp transport meta (cwd + episode) BEFORE observe_downstream records
    # the frame, so both ride along on a recovery replay too
    # (observe_downstream stores the same dict reference into state.pending /
    # initialize_request).
    _stamp_transport_meta(frame)
    state.observe_downstream(frame)
    method = _frame_method(frame)
    rid = _frame_id(frame)
    if method == "tools/list" and rid is not None and session.get("awaiting_tools"):
        # Until the worker announces the daemon's tools, the session lists
        # none; the worker clears the flag before it writes the announcement.
        _answer_locally(out, state, rid, {"tools": []})
        return
    if startup.native_lifecycle_disabled():
        # A disabled installation or workspace is never probed or proxied.
        _settle_unavailable(out, state, session, frame)
        return
    if _is_notification(frame):
        # Nothing forwards a notification, so it neither probes the daemon
        # nor starts one ahead of the requests queued behind it.
        _RETRY_ME_COUNT += 1
        return
    probed = _preflight_attach(url, frame, state, session, out)
    if (
        method == "initialize" and rid is not None
        and session.get("discover") is None and not probed
    ):
        # The cache was left empty by the daemon's typed refusal of an earlier
        # probe: one fresh probe, so a refusal that has cleared since is not
        # reported stale to a host that is (re)connecting now.
        _discover(url, state, session)
    reason = session.get("unserviceable")
    if reason:
        # The process at the address provably serves no daemon surface, so
        # nothing is posted to it: every request is answered with the cause,
        # and the next frame probes again because the fix is a restart.
        session["attached"] = False
        if rid is not None:
            state.settle(rid)
            _write_frame(out, _unserviceable_error(rid, reason))
        return
    if method == "initialize" and rid is not None:
        state.settle(rid)
        discover = session.get("discover")
        if discover is None:
            # The daemon refused the probe with its own typed error: relay
            # it as the handshake's answer rather than a fabricated result
            # or a retry-me that hides the cause.
            error = session.get("discover_error")
            if isinstance(error, dict):
                _write_frame(out, {"jsonrpc": "2.0", "id": rid, "error": dict(error)})
            else:
                _write_frame(out, _retry_me_error(rid))
            return
        _write_frame(out, {
            "jsonrpc": "2.0", "id": rid,
            "result": _initialize_result_from_discover(discover, frame),
        })
        return
    if method == "ping":
        _answer_locally(out, state, rid, {})
        return
    name_key = _NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
    if name_key:
        params = frame.get("params")
        value = params.get(name_key) if isinstance(params, dict) else None
        if isinstance(value, str) and value and not _header_value_safe(value):
            # The value must ride the Mcp-Name header verbatim; an unsendable
            # value can never succeed, so answer honestly instead of letting
            # http.client raise inside the POST and the host loop on retry-me.
            _RETRY_ME_COUNT += 1
            state.settle(rid)
            _write_frame(out, {
                "jsonrpc": "2.0", "id": rid,
                "error": {
                    "code": -32602,
                    "message": (
                        f"request {name_key!r} value contains characters that "
                        "cannot be sent as an HTTP header (Mcp-Name); the "
                        "call cannot succeed as issued"
                    ),
                },
            })
            return
    _stamp_daemon_meta(frame, state)
    try:
        frames = _post_jsonrpc(url, frame, timeout=session["timeout"])
    except _EndpointChanged as exc:
        # A BODYLESS 404: the process behind this URL no longer serves the
        # sessionless surface (the daemon's METHOD_NOT_FOUND 404 carries a
        # JSON-RPC body and is delivered as a normal answer by _post_jsonrpc).
        # The attachment is gone; the one recovery path owns what follows:
        # it opens the outage episode, proves the listener's identity,
        # re-attaches, replays a protocol read once, and fails a tools/call
        # back because a 404 does not prove the call never ran.
        session["attached"] = False
        session["discover"] = None
        raise _DaemonUnreachable(
            "daemon endpoint changed shape (bodyless HTTP 404)",
        ) from exc
    _deliver_responses(out, state, frame, frames)


def _recover_unreachable_daemon(
    url: str,
    host: str,
    port: int,
    frame: dict,
    state: _RelayState,
    session: dict,
    out,
    spawn_timeout: float,
    *,
    never_sent: bool = False,
    draining: bool = False,
    allow_spawn: bool = True,
) -> bool:
    """Recover from a DOWN (not merely replaced) daemon, then settle ``frame``.

    Surviving the update sweep is necessary but NOT sufficient: the daemon is
    legitimately absent after its final-detach shutdown and during the update
    window, so a relay that only fails back forever would leave the host's MCP
    dead until a manual restart. This restores service by demand-starting the
    daemon. Readiness remains server-side admission for the recovered frame;
    this single-threaded stdio pump never waits for model warm-up.

    HARD GUARD: never spawn while ``_update_in_progress()`` -- the venv is being
    replaced, and spawning into it is the exact corruption the non-venv relay
    exists to avoid. While the lock is held the call fails back and the host's
    retries ride until it clears (the stdlib equivalent of the SDK's extended
    ``_UPDATE_RECONNECT_WINDOW_SEC``).

    A daemon that is still TCP-alive is "slow, not down" (a long tool tripped the
    relay's read timeout): skip the spawn -- a second ``daecore serve`` would
    only fail to bind the in-use port and churn -- and recover by re-attaching
    to the live daemon.

    The host's handshake never waits here for a daemon start: the
    installation's endpoint accepts it without tools, and the conversation
    worker starts the daemon and announces them (``_settle_unavailable``).
    """
    request_id = _frame_id(frame)
    if startup.native_lifecycle_disabled():
        _settle_unavailable(out, state, session, frame)
        return False
    daemon_alive = identity.tcp_alive(host, port)
    if startup._update_in_progress():
        _settle_unavailable(out, state, session, frame)
        return False
    if draining and daemon_alive and _frame_method(frame) != "initialize":
        # A draining daemon still accepts TCP while it refuses work, so the
        # aliveness probe alone would misread it as "slow, not down", skip
        # the respawn, and bounce the frame off the same refusal. The drain
        # ends with the process exiting (final-detach) or being terminated
        # by its replacer: wait — bounded — for the port to actually drop,
        # then take the ordinary demand-start path so the never-sent frame
        # really is delivered exactly once to the successor. The handshake
        # does not wait: the drain refusal settles it without tools.
        drain_deadline = time.monotonic() + min(30.0, max(5.0, spawn_timeout))
        while time.monotonic() < drain_deadline:
            if not identity.tcp_alive(host, port, timeout=0.5):
                break
            time.sleep(0.25)
        daemon_alive = identity.tcp_alive(host, port)
    if daemon_alive and allow_spawn and not identity._local_daemon_identity(host, port):
        # The locally managed endpoint is not identified by TCP occupancy.
        # A different process can take the old port between daemon death and
        # recovery; never re-attach to it or forward an MCP frame. Explicit
        # URLs set ``allow_spawn=False`` and remain operator-authorized remote
        # endpoints that cannot be proven through this installation's pidfile.
        _settle_unavailable(out, state, session, frame)
        return False
    if not daemon_alive:
        if (
            not allow_spawn
            or _frame_method(frame) == "initialize"
            or not startup.maybe_spawn_daemon(host, port, spawn_timeout)
        ):
            _settle_unavailable(out, state, session, frame)
            return False
        # Do not wait for the readiness boundary here. This function runs on
        # the one stdio pump, and the recovered frame's daemon-side deadline
        # already includes its bounded readiness wait. Blocking here would
        # freeze initialize/cancel/other frames for the full warm-up.

    # Daemon is reachable again (respawned, or alive-but-was-slow). Protocol
    # reads retry in-band. A tools/call is replayed only when the transport proves
    # the POST was never sent; maybe-applied calls still fail back.
    if _is_notification(frame):
        return False
    # A respawn / swap may have changed the daemon's effective tool timeout;
    # re-read it so the in-band retry below uses the current value, not the
    # startup-cached one.
    _refresh_session_timeout(session)
    # Recovery is STRICTLY at-most-once for state-changing calls. A timeout/reset
    # may have reached and applied inside the daemon, so a non-idempotent tool
    # (recall ACTIVATE, supersede_memory / annotate_memory, forget) cannot be
    # blindly replayed. Re-attach so subsequent frames work; replay
    # only protocol reads and tools/call frames whose connection was refused before
    # any POST left the relay.
    try:
        init_response = _reattach(url, state, session)
    except (_EndpointChanged, _DaemonUnreachable):
        # Daemon died during the discover. Settle the frame rather than
        # letting the raise escape run_relay's `except _DaemonUnreachable`
        # handler (which does NOT re-catch) and kill the relay pump -> host
        # MCP dead.
        _settle_unavailable(out, state, session, frame)
        return False
    reason = session.get("unserviceable")
    if reason:
        # Reachable, identified, and still not a daemon surface: nothing is
        # replayed into it. The host learns the cause; the next frame probes
        # again through _forward_request.
        session["attached"] = False
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _unserviceable_error(request_id, reason))
        return False
    if not _RelayState.is_replay_safe(frame):
        if never_sent:
            # The connection was REFUSED, so this tools/call never reached the
            # daemon and never executed. The daemon is reachable again (respawned
            # or recovered), so replay it exactly once instead of bothering the
            # host with retry-me -- this is the cold-start / demand-shutdown case
            # where the first call would otherwise ALWAYS fail back. A timeout or
            # reset leaves never_sent=False, so a maybe-applied call still fails
            # back below.
            _stamp_daemon_meta(frame, state)
            try:
                frames = _post_jsonrpc(url, frame, timeout=session["timeout"])
                _deliver_responses(out, state, frame, frames)
                return True
            except (_EndpointChanged, _DaemonUnreachable):
                if request_id is not None:
                    state.settle(request_id)
                    _write_frame(out, _retry_me_error(request_id))
                return False
        # maybe-applied tools/call: reconcile the swap (fails this call back with
        # retry-me via split_pending's fail-back + nudges a tool re-list). NOT
        # replayed -- the POST may already have applied.
        _resume_after_reconnect(out, state, init_response)
        return False
    if _frame_method(frame) == "initialize":
        # The re-attach already synthesized this handshake's answer from the
        # fresh discover; the daemon has no initialize to forward.
        if init_response is not None:
            state.settle(request_id)
            _write_frame(out, init_response)
            return True
        elif request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
        return False
    # Replay-safe protocol read: re-drive in-band under the fresh attachment.
    _stamp_daemon_meta(frame, state)
    try:
        frames = _post_jsonrpc(url, frame, timeout=session["timeout"])
        _deliver_responses(out, state, frame, frames)
        return True
    except (_EndpointChanged, _DaemonUnreachable):
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
        return False


def _notify_observer(observer, event: str, **fields) -> None:
    """Deliver one pump event to the optional observer, never letting it kill
    the pump. The observer is how a daecore-importing caller (the launcher)
    records continuity telemetry without this module importing daecore."""
    if observer is None:
        return
    try:
        observer(event, **fields)
    except Exception:  # noqa: BLE001 — telemetry must never break the transport
        pass


def run_relay(
    in_stream=None,
    out_stream=None,
    *,
    url: str | None = None,
    host: str | None = None,
    port: int | None = None,
    timeout: float | None = None,
    spawn_timeout: float | None = None,
    observer=None,
    hold_conversation: bool = False,
    allow_spawn: bool = True,
    explicit: bool | None = None,
) -> None:
    """Pump JSON-RPC frames from stdin to the daemon and back to stdout.

    Each line on ``in_stream`` is one JSON-RPC frame (the MCP stdio transport
    framing). Streams default to ``sys.stdin`` / ``sys.stdout``; ``url`` /
    ``host`` / ``port`` default to the resolved daemon endpoint. Exposed with
    injectable streams + endpoint so tests drive it without real stdio or a real
    daemon.

    ``observer``, when given, is a callable ``observer(event, **fields)``
    receiving pump continuity facts: ``"outage"`` (with ``reason``) the first
    time the daemon becomes unreachable, and ``"recovered"`` once a later
    frame demonstrably succeeds. ``hold_conversation`` is enabled only by the
    two shipped stdio entry points: the live pipe then owns one renewable
    conversation lease and releases it on EOF, and its worker announces the
    tools of a session whose handshake found the daemon unavailable.
    Injectable test pumps remain request-bounded unless they opt in
    explicitly. ``allow_spawn=False`` is
    required for an explicit remote/proxied URL: such an endpoint may be
    connected and observed, but it is not reproducible by a local serve spawn.
    """
    in_stream = in_stream if in_stream is not None else sys.stdin
    out_stream = out_stream if out_stream is not None else sys.stdout
    # A caller-supplied timeout (tests) is pinned: the swap re-read below must not
    # override it. A None timeout is relay-resolved and refreshable on reconnect.
    _explicit_timeout = timeout is not None
    caller_url = url is not None
    resolved_explicit = False
    if url is None or host is None or port is None:
        resolved_url, resolved_host, resolved_port, resolved_explicit = identity._resolve_daemon_url()
        url = url if url is not None else resolved_url
        host = host if host is not None else resolved_host
        port = port if port is not None else resolved_port
    if explicit is None:
        explicit = caller_url or resolved_explicit
    if explicit:
        # An operator-named endpoint: frames may go bare when no local secret
        # describes it (see ``_post_jsonrpc``). The default endpoint is never
        # marked, so its content leaves only behind a proved secret.
        _EXPLICIT_URLS.add(url)
    if timeout is None:
        # Headroom over the daemon's per-tool execution cap: the daemon enforces
        # its effective tool timeout and returns a clean JSON-RPC timeout error
        # at that bound. If the relay's HTTP read timed out at the SAME value it
        # would race the daemon -- a tool finishing near the cap could trip the
        # relay's _DaemonUnreachable (and spurious respawn) against a daemon that
        # is alive and about to answer. The buffer lets the daemon's own error
        # always arrive first.
        #
        # The daemon's effective timeout is env > config > default daemon-side.
        # The relay reads it from the pidfile the daemon publishes (so a config
        # change the relay's env never saw still keeps the buffer intact); see
        # _resolve_tool_timeout. Earlier this read env ONLY, so raising
        # mcp.tool_timeout_sec in config without also exporting the env var made
        # the daemon honor the larger cap while the relay's read timeout stayed
        # at the env/default -- a long-but-alive tool then spuriously failed
        # back. The pidfile source closes that divergence, and the reconnect path
        # RE-READS it so a swap that changes the cap stays in sync for the
        # surviving relay too.
        timeout = _read_timeout_from_pidfile()
    if spawn_timeout is None:
        spawn_timeout = _env_float("DAECORE_SPAWN_TIMEOUT", 60.0)

    state = _RelayState()
    # ``timeout`` lives in the mutable session dict so the reconnect path can
    # refresh it after a daemon swap (the relay outlives ``daecore update``, and
    # a swap can change the daemon's effective tool timeout). An explicit caller
    # ``timeout`` (tests) pins it: _explicit_timeout suppresses the swap re-read.
    session: dict = {
        "timeout": timeout,
        "explicit_timeout": _explicit_timeout,
        "daemon_generation": None,
        # Attachment state: the first frame discovers the daemon
        # (server/discover doubles as the probe and the capability cache);
        # _discover sets exactly one of the three answer fields.
        "attached": False,
        "discover": None,
        "discover_error": None,
        "unserviceable": None,
        # Only the installation's own endpoint has a worker that can announce
        # tools to a handshake answered without them.
        "installation_endpoint": allow_spawn,
    }
    # One outage spans every consecutive unreachable episode; it closes only
    # when a later frame demonstrably succeeds end to end, so a respawn that
    # never actually restored service does not report a recovery.
    outage_open = False

    def _announce_tools() -> None:
        # The worker attached: a session that awaits its tools learns they
        # exist, unless Daecore was disabled meanwhile.
        if not session.get("awaiting_tools") or startup.native_lifecycle_disabled():
            return
        session["awaiting_tools"] = False
        try:
            _write_frame(out_stream, _list_changed_notification())
        except (OSError, ValueError):
            pass  # The host is gone; the pump ends at EOF.

    attachment = (
        _ConversationAttachment(
            host, port, spawn_timeout, allow_spawn=allow_spawn,
            on_available=_announce_tools,
        )
        if hold_conversation
        else None
    )
    if attachment is not None:
        try:
            attachment.start()
        except RuntimeError as exc:
            # A helper-thread allocation failure must not kill the MCP pump.
            # Request spans and demand-start recovery remain available, even
            # though quiet-session residency is degraded for this relay.
            diagnostics.stderr_note(
                f"daecore relay: conversation attachment unavailable ({exc}); tools cannot appear later "
                "in this session, so reconnect this MCP server once Daecore is running.",
                bounded=True,
            )
            attachment = None
            # Nothing can announce tools later, so a handshake the daemon
            # cannot answer is refused rather than accepted without them.
            session["installation_endpoint"] = False
    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                frame = json.loads(line)
            except ValueError:
                continue
            if not isinstance(frame, dict):
                continue
            try:
                retry_marks_before = _RETRY_ME_COUNT
                _forward_request(url, frame, state, session, out_stream)
                if outage_open and _RETRY_ME_COUNT == retry_marks_before:
                    # Demonstrated delivery only: a frame the relay settled back
                    # with retry-me returned "successfully" too, and must not
                    # close the outage as recovered.
                    outage_open = False
                    _notify_observer(observer, "recovered")
            except _DaemonUnreachable as exc:
                if not outage_open:
                    outage_open = True
                    _notify_observer(
                        observer, "outage", reason=str(exc) or "daemon unreachable",
                    )
                try:
                    recovered = _recover_unreachable_daemon(
                        url, host, port, frame, state, session,
                        out_stream, spawn_timeout, never_sent=exc.never_sent,
                        draining=exc.draining,
                        allow_spawn=allow_spawn,
                    )
                    if outage_open and recovered:
                        outage_open = False
                        _notify_observer(observer, "recovered")
                except Exception:  # noqa: BLE001 — recovery must never kill the pump
                    _settle_retry(out_stream, state, frame)
            except Exception:  # noqa: BLE001 — no single frame may kill the relay pump
                # The relay is the transport every recall and memory flow rides; an
                # unexpected raise must fail THAT frame back to the host (retry-me) and
                # keep pumping, never exit the loop and leave the host MCP dead.
                _settle_retry(out_stream, state, frame)
    finally:
        if attachment is not None:
            attachment.close()


def start_parent_watchdog() -> None:
    """Exit when the spawning MCP host dies, even if the stdio pipe survives.

    stdin EOF is the normal shutdown signal, but on Windows the host<->relay
    pipe can be held open past the host's death by any process that inherited
    the handle; the relay then blocks in ``readline`` forever as an orphan
    running whatever relay code was current when it started (a refreshed
    relay FILE never refreshes a running relay PROCESS). The parent process
    is the authoritative lifetime signal: hold a SYNCHRONIZE handle from
    startup — a held handle also pins the pid against reuse — and hard-exit
    when it is signaled. Best-effort: when the parent cannot be watched, the
    EOF path remains the only shutdown signal, exactly as before. Stdlib
    only (ctypes + threading), per this module's native-free constraint.
    """
    try:
        ppid = os.getppid()
    except OSError:
        return
    if ppid <= 0:
        return
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000  # SYNCHRONIZE
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(synchronize, False, ppid)
        if not handle:
            return

        def _wait_for_parent() -> None:
            infinite = 0xFFFFFFFF
            kernel32.WaitForSingleObject(handle, infinite)
            diagnostics.stderr_note("daecore relay: host process exited; shutting down.", bounded=True)
            os._exit(0)
    else:
        def _wait_for_parent() -> None:
            while True:
                try:
                    if os.getppid() != ppid:
                        break
                except OSError:
                    break
                time.sleep(5.0)
            diagnostics.stderr_note("daecore relay: host process exited; shutting down.", bounded=True)
            os._exit(0)

    watchdog = threading.Thread(
        target=_wait_for_parent, name="daecore-relay-parent-watchdog",
        daemon=True,
    )
    try:
        watchdog.start()
    except RuntimeError:
        # This is a second lifetime signal. Stdio EOF remains authoritative,
        # so thread exhaustion degrades orphan detection rather than killing
        # the MCP transport before it can initialize.
        return


def force_utf8_stdio() -> None:
    """Force UTF-8 on the host stdio pipes.

    A piped subprocess on Windows defaults stdio to the locale code page
    (cp1252 here, not UTF-8 -- PEP 686's UTF-8 default lands in 3.15). MCP
    payloads carry arbitrary Unicode (memory
    content contains Vietnamese diacritics), so without this the first non-ASCII
    recall result raises UnicodeEncodeError in ``_write_frame`` and crashes the
    relay. The replaced SDK ``stdio_server`` forced UTF-8 explicitly; this keeps
    that guarantee.
    """
    for stream in (sys.stdin, sys.stdout):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", newline="\n")
        except (AttributeError, ValueError, OSError):
            pass


# Hosts allow a stdio server about 30 seconds to answer its handshake.
_HANDSHAKE_START_WAIT_SEC = 20.0


def _start_daemon_for_handshake(host: str, port: int, spawn_timeout: float) -> bool:
    """Start the daemon, waiting no longer than a host's handshake allows.

    The start keeps its whole budget on a background thread. One still running
    after the wait leaves the handshake to be answered without tools, and the
    conversation worker announces them once the daemon attaches.
    """
    started = threading.Event()
    finished = threading.Event()

    def _start() -> None:
        try:
            if startup.maybe_spawn_daemon(host, port, spawn_timeout):
                started.set()
        finally:
            finished.set()

    try:
        threading.Thread(target=_start, name="daecore-relay-start", daemon=True).start()
    except RuntimeError:
        # Run inline, the start could outlast the handshake; the conversation
        # worker starts the daemon and announces its tools instead.
        return False
    finished.wait(_HANDSHAKE_START_WAIT_SEC)
    return started.is_set()


def main() -> None:
    """Console / module entry point for the native-free relay.

    Resolves the endpoint, (best-effort) starts the daemon within the
    handshake's allowance, then runs the stdio<->HTTP pump. Hosts such as
    Claude Code do not restart a stdio server that exited, so a disabled
    installation, an update in progress, or a daemon that has not started
    does not end the relay: the pump accepts the handshake without tools, and
    its conversation worker announces them once the daemon is reachable.
    """
    force_utf8_stdio()
    start_parent_watchdog()
    try:
        url, host, port, explicit = identity._resolve_daemon_url()
    except (TypeError, ValueError) as exc:
        diagnostics.stderr_note(f"daecore relay: invalid daemon endpoint ({exc}).", bounded=True)
        sys.exit(2)
    spawn_timeout = _env_float("DAECORE_SPAWN_TIMEOUT", 60.0)

    available = False
    lifecycle = startup.native_lifecycle_state()
    if lifecycle != "enabled":
        diagnostics.stderr_note(
            "daecore relay: Daecore is disabled; its tools appear after "
            "`daecore enable`."
            if lifecycle == "disabled"
            else "daecore relay: the disable sentinel could not be read — "
            "failing closed; run `daecore status`.",
            bounded=True,
        )
    elif startup._update_in_progress():
        diagnostics.stderr_note(
            "daecore relay: Daecore is updating; some tools may be unavailable.",
            bounded=True,
        )
    elif not identity.tcp_alive(host, port):
        if explicit:
            diagnostics.stderr_note(
                f"daecore relay: explicit daemon endpoint {host}:{port} is "
                "unavailable; start that endpoint and retry.",
                bounded=True,
            )
            sys.exit(2)
        available = _start_daemon_for_handshake(host, port, spawn_timeout)
        if not available:
            diagnostics.stderr_note(
                f"daecore relay: no daemon answers at {host}:{port} yet; Daecore "
                "tools appear once it starts (run `daecore restart` if they do not).",
                bounded=True,
            )
    elif not explicit and not startup._wait_local_daemon_identity(
        host, port, min(5.0, max(0.0, spawn_timeout)),
    ):
        diagnostics.stderr_note(
            f"daecore relay: {host}:{port} is occupied but does not identify "
            "as this installation's Daecore daemon; refusing to forward MCP "
            "payloads.",
            bounded=True,
        )
        sys.exit(2)
    else:
        available = True

    if available:
        # Observe the daemon's authenticated readiness boundary WITHOUT
        # blocking the pump: the host's MCP `initialize` deadline starts the
        # moment the relay is spawned, and a cold model warm-up can outlast
        # it — a relay that waits here presents as a dead server rather than
        # a warming one. Per-request readiness is owned by the daemon
        # (recall-class calls park on the readiness event inside their own
        # tool deadline), so this wait is purely diagnostic: a failed
        # boundary prints the exact repair to stderr while MCP stays
        # connected and each recall returns the daemon's structured
        # integrity refusal.
        start_readiness_reporter(
            host, port, spawn_timeout, label="daecore relay",
        )

    run_relay(
        url=url,
        host=host,
        port=port,
        spawn_timeout=spawn_timeout,
        hold_conversation=True,
        allow_spawn=not explicit,
        explicit=explicit,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == startup._SPAWN_REQUEST_ARG:
        raise SystemExit(startup._run_daemon_spawn_broker(Path(sys.argv[2])))
    main()
