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
and ``scripts/relay_bundle.py`` inlines them into ``daecore/relay.py``,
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
verified), so this relay omits the SDK's standalone GET SSE stream. The relay
itself answers ``subscriptions/listen``: its swap nudge is the only change
notice there is, and a held stream would keep the daemon from going idle.

After a daemon swap (``daecore update``) the pidfile proves the generation
changed BEFORE the next frame is posted, so the relay re-discovers first and
nudges the host to re-list tools. When a POST fails instead, the relay mirrors
the ``daecore-mcp`` reconnect contract: protocol-level requests are replayed;
``tools/call`` requests fail back to the host with a retry-me error unless the
transport proves they never left (daecore recalls ACTIVATE returned records,
so a blind replay would double-count lifecycle events).

BOUNDED CONCURRENT FORWARDING
-----------------------------
The stdin reader admits at most eight requests to sender threads. A further
request waits for capacity. Initialize is an ordered barrier, and replies may
finish out of order afterwards. One state owner coordinates daemon generations
and reconnects; no network operation holds its lock. Each pending request owns
its original timeout and identity, so a late reply cannot settle a reused id.
Notifications remain ordered input and are dropped, except a cancellation.
That settles its request without a reply and closes the connection carrying a
tool call. Closing is how the sessionless protocol cancels: the daemon then
stops a call still waiting to run and discards the reply of one already running,
whose body finishes because a synchronous tool cannot be stopped from outside.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from daecore.relay_support import (
    conversation,
    diagnostics,
    environment,
    forwarding,
    http_transport,
    identity,
    jsonrpc,
    protocol,
    readiness,
    relay_state,
    spawn_broker,
    startup,
)

# The relay's HTTP read timeout: the daemon's tool deadline plus headroom, so
# the daemon's own timeout error always arrives first (see run_relay).
_READ_TIMEOUT_SEC = protocol.TOOL_RESPONSE_TIMEOUT_SEC


def _start_relay_attachment(state):
    """Start the renewable lease; only the state owner announces its tools."""
    def _announce_tools():
        if state.awaiting_tools:
            state.available()

    endpoint = state.endpoint
    attachment = conversation.ConversationAttachment(
        endpoint.host, endpoint.port, endpoint.spawn_timeout, allow_spawn=endpoint.allow_spawn,
        on_available=_announce_tools,
    )
    try:
        attachment.start()
    except RuntimeError as exc:
        # A helper-thread allocation failure must not kill the MCP pump.
        # Request spans and demand-start recovery remain available, even
        # though quiet-session residency is degraded for this relay.
        diagnostics.stderr_note(
            f"daecore relay: this session could not attach to Daecore "
            f"({diagnostics.exception_reason(exc)}); reconnect this MCP server once Daecore is running.",
            bounded=True,
        )
        attachment = None
        # Nothing can announce tools later, so a handshake the daemon
        # cannot answer is refused rather than accepted without them.
        state.installation_endpoint = False
    return attachment


def _resolve_endpoint(url, host, port, spawn_timeout, allow_spawn, explicit) -> relay_state.RelayEndpoint:
    """Fill in what the caller left out, and record an operator-named endpoint."""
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
        # describes it (see ``http_transport.post_jsonrpc``). The default endpoint is never
        # marked, so its content leaves only behind a proved secret.
        http_transport._EXPLICIT_URLS.add(url)
    if spawn_timeout is None:
        spawn_timeout = conversation._env_float("DAECORE_SPAWN_TIMEOUT", 60.0)
    return relay_state.RelayEndpoint(url, host, port, spawn_timeout, allow_spawn)


def _recover_attempt(attempt, state, failure) -> bool:
    """Open the outage and recover this attempt, without killing the pipe."""
    with state.locked():
        if not state.live(attempt):
            return False
        state.outage(str(failure) or 'daemon unreachable')
    try:
        return forwarding._recover_unreachable_daemon(
            attempt.frame, state, never_sent=failure.never_sent, draining=failure.draining,
        )
    except Exception:  # noqa: BLE001 - fail this frame without killing the pipe
        with state.locked():
            forwarding._settle_retry(state, attempt.frame)
        return False


def _process_attempt(attempt, state) -> None:
    """Forward one admitted request and record its delivery."""
    try:
        delivered = forwarding._forward_request(attempt.frame, state)
    except http_transport._DaemonUnreachable as exc:
        delivered = _recover_attempt(attempt, state, exc)
    except Exception:  # noqa: BLE001 - fail this frame without killing the pipe
        with state.locked():
            forwarding._settle_retry(state, attempt.frame)
        return
    if delivered:
        with state.locked():
            state.delivered(attempt)


class _Admission:
    """Admit requests to sender threads: at most eight at once, and initialize alone."""

    def __init__(self, state, senders, timeout: float) -> None:
        self.state = state
        self.senders = senders
        self.timeout = timeout
        self.capacity = threading.BoundedSemaphore(protocol.MAX_INFLIGHT_REQUESTS)

    def admit(self, frame: dict) -> None:
        state = self.state
        started_at = time.monotonic()
        with state.locked():
            if jsonrpc._frame_id(frame) in state.pending:
                return
        initialize = jsonrpc._frame_method(frame) == 'initialize'
        permits = protocol.MAX_INFLIGHT_REQUESTS if initialize else 1
        if not self._take(permits, started_at + self.timeout):
            state.write(jsonrpc._retry_me_error(jsonrpc._frame_id(frame)))
            return
        with state.locked():
            jsonrpc._stamp_transport_meta(frame)
            attempt = state.observe_downstream(frame, started_at=started_at)
        if attempt is None or initialize:
            try:
                if attempt is not None:
                    _process_attempt(attempt, state)
            finally:
                self._give_back(permits)
            return
        self._dispatch(attempt)

    def _take(self, permits: int, deadline: float) -> bool:
        acquired = 0
        for _ in range(permits):
            if not self.capacity.acquire(timeout=max(0.0, deadline - time.monotonic())):
                self._give_back(acquired)
                return False
            acquired += 1
        return True

    def _give_back(self, permits: int) -> None:
        for _ in range(permits):
            self.capacity.release()

    def _dispatch(self, attempt) -> None:
        try:
            future = self.senders.submit(_process_attempt, attempt, self.state)
        except RuntimeError:
            with self.state.locked():
                forwarding._settle_retry(self.state, attempt.frame)
            self.capacity.release()
        else:
            future.add_done_callback(lambda _future: self.capacity.release())


def _pump_frames(in_stream, state, timeout: float) -> None:
    """Read requests in order until EOF, which drains every admitted sender."""
    with ThreadPoolExecutor(
        max_workers=protocol.MAX_INFLIGHT_REQUESTS, thread_name_prefix='daecore-relay',
    ) as senders:
        admission = _Admission(state, senders, timeout)
        for frame in jsonrpc._relay_frames(in_stream):
            if jsonrpc._is_request(frame) and type(jsonrpc._frame_id(frame)) in (str, int):
                admission.admit(frame)
            else:
                state.cancel(jsonrpc._cancelled_request(frame))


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
    endpoint = _resolve_endpoint(url, host, port, spawn_timeout, allow_spawn, explicit)
    if timeout is None:
        # Headroom over the daemon's per-tool execution cap: the daemon enforces
        # its effective tool timeout and returns a clean JSON-RPC timeout error
        # at that bound. If the relay's HTTP read timed out at the SAME value it
        # would race the daemon -- a tool finishing near the cap could trip the
        # relay's http_transport._DaemonUnreachable (and spurious respawn) against a daemon that
        # is alive and about to answer. The buffer lets the daemon's own error
        # always arrive first.
        timeout = _READ_TIMEOUT_SEC

    state = relay_state._RelayState(out=out_stream, observer=observer, timeout=timeout, endpoint=endpoint)
    attachment = _start_relay_attachment(state) if hold_conversation else None
    try:
        _pump_frames(in_stream, state, timeout)
    finally:
        # EOF drains admitted work before releasing the conversation's lifetime.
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

    Piped subprocesses on Windows can use a legacy locale code page. MCP
    payloads and memory content can contain any script, so literal UTF-8
    input must not be decoded using that code page. Reconfigure both streams
    for consistent Unicode transport. The replaced SDK ``stdio_server``
    forced UTF-8 explicitly; this keeps that guarantee.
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
    environment.capture_handoffs()
    force_utf8_stdio()
    start_parent_watchdog()
    try:
        url, host, port, explicit = identity._resolve_daemon_url()
    except (TypeError, ValueError) as exc:
        diagnostics.stderr_note(f"daecore relay: the Daecore address setting is invalid ({exc}).", bounded=True)
        sys.exit(2)
    spawn_timeout = conversation._env_float("DAECORE_SPAWN_TIMEOUT", 60.0)

    available = False
    # Nothing this process can wait for cures a folder Daecore moved away from: the app's entry has
    # to change. Stopping here also keeps the start below from acting on the old folder while
    # Daecore's own service runs from the new one on the same port.
    moved = startup.native_home_refusal(missing=False)
    if moved is not None:
        diagnostics.stderr_note(startup.refusal_note(moved), bounded=True)
        sys.exit(2)
    lifecycle = startup.native_lifecycle_state()
    if lifecycle != "enabled":
        notice = protocol.TURNED_OFF_NOTICE if lifecycle == "disabled" else protocol.STAYS_OFF_NOTICE
        diagnostics.stderr_note(f"daecore relay: {notice}.", bounded=True)
    elif startup._update_in_progress():
        diagnostics.stderr_note(
            "daecore relay: Daecore is updating; some tools may be unavailable.",
            bounded=True,
        )
    elif explicit:
        if not identity.tcp_alive(host, port):
            diagnostics.stderr_note(
                f"daecore relay: nothing answers at the configured Daecore address "
                f"{host}:{port}; start Daecore there and retry.",
                bounded=True,
            )
            sys.exit(2)
        available = True
    elif identity._local_daemon_identity(host, port):
        available = True
    else:
        # Not started, or a listener without a published identity. The start's
        # election first settles a start whose spawner is gone, stopping the
        # process it left unpublished, and never starts `serve` into a listener
        # it cannot identify; the conversation worker announces tools later.
        available = _start_daemon_for_handshake(host, port, spawn_timeout)
        if not available:
            # The start first finishes or undoes an interrupted update or restore, which says why it is slow.
            diagnostics.stderr_note(
                "daecore relay: Daecore is finishing an interrupted update or restore before it starts; its "
                "tools appear once it is done (run `daecore restart` if they do not)."
                if startup._native_maintenance_artifact_refusal() is not None else
                f"daecore relay: Daecore is not answering at {host}:{port} yet; its "
                "tools appear once it starts (run `daecore restart` if they do not).",
                bounded=True,
            )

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
        readiness.start_readiness_reporter(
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
    if len(sys.argv) == 3 and sys.argv[1] == spawn_broker._SPAWN_REQUEST_ARG:
        raise SystemExit(spawn_broker._run_daemon_spawn_broker(Path(sys.argv[2])))
    main()
