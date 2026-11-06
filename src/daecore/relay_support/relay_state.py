"""One relay run's connection state, shared by every request it forwards."""
from __future__ import annotations

import os
import threading
import time
from collections import namedtuple
from concurrent.futures import Future
from contextlib import contextmanager

from daecore.relay_support import http_transport, identity, jsonrpc, pinned_http, protocol, startup


class RelayEndpoint(namedtuple('RelayEndpoint', 'url host port spawn_timeout allow_spawn')):
    """Where one relay run forwards, and whether it may start a daemon there."""

    __slots__ = ()


class DaemonConnection(namedtuple(
    'DaemonConnection', 'generation attached discover discover_error unserviceable probes',
    defaults=(None, False, None, None, None, 0),
)):
    """What the relay knows about the daemon at its address, replaced whole and never edited.

    ``generation`` is the daemon generation the relay last accepted. ``probes`` counts published discoveries, so a
    failed probe's request id is used again. An attached connection holds one answer: ``discover`` (the capability
    cache), ``discover_error`` (the daemon's own refusal of the probe) or ``unserviceable`` (why the process at this
    address can never be served).
    """

    __slots__ = ()


class _RelayAttempt:
    def __init__(self, frame, *, timeout, epoch, started_at=None):
        self.frame = frame
        started = time.monotonic() if started_at is None else started_at
        self.deadline = started + timeout
        self.execution_deadline = started + min(timeout, protocol.TOOL_TIMEOUT_SEC)
        self.epoch = epoch
        self.dispatched = False
        self.never_sent = False
        self.replayed = False
        self.outage_sequence = 0
        self.cancellation = pinned_http.Cancellation()

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise http_transport._DaemonUnreachable(
                'relay request deadline expired', never_sent=not self.dispatched or self.never_sent,
            )
        return remaining


class _RelayState:
    """Protocol state carried ACROSS daemon connections.

    The host runs the MCP ``initialize`` handshake once; the daemon has no
    session to lose, but the relay captures that handshake to answer it
    locally from ``server/discover`` and to identify the client on every
    request it forwards. Pending requests are tracked so a mid-swap call is
    replayed (protocol reads) or failed honestly (``tools/call`` writes),
    without importing the native-backed MCP SDK.
    """

    def __init__(self, *, out=None, observer=None, endpoint=None, timeout=protocol.TOOL_RESPONSE_TIMEOUT_SEC) -> None:
        self.initialize_request: dict | None = None
        # Only this owner mutates connection state. Network I/O never holds its lock.
        self._lock = threading.RLock()
        self._refresh = None
        self._announcement = threading.Event()
        self.out = out
        self.observer = observer
        self.endpoint = endpoint
        self.timeout = timeout
        self.connection = DaemonConnection()
        # Only the installation's own endpoint has a worker that can announce
        # tools to a handshake answered without them.
        self.installation_endpoint = endpoint is not None and endpoint.allow_spawn
        self.awaiting_tools = False
        # Open ``subscriptions/listen`` requests that asked for tool changes.
        self.tool_subscriptions: set = set()
        self.epoch = 0
        self._generation_seen = False
        self.outage_open = False
        self.outage_sequence = 0
        # request id -> this exact attempt, never just a reusable id.
        self.pending: dict = {}

    @contextmanager
    def locked(self):
        with self._lock:
            try:
                yield
            finally:
                self._announce()

    def _announce(self):
        if not self._announcement.is_set() or self.out is None:
            return
        init_id = jsonrpc._frame_id(self.initialize_request) if self.initialize_request else None
        initial = self.pending.get(init_id)
        if initial is not None and initial.frame is self.initialize_request:
            return
        if startup.native_lifecycle_disabled():
            return
        self._announcement.clear()
        self.awaiting_tools = False
        try:
            for frame in self._tool_refreshes():
                jsonrpc._write_frame(self.out, frame)
        except (OSError, ValueError):
            pass

    def _tool_refreshes(self):
        """Who hears of a tool change: a host that shook hands, or the streams others opened.

        A modern host never sends ``initialize``, and only hears what it asked for.
        """
        if self.initialize_request is not None:
            return [jsonrpc._list_changed_notification()]
        return [jsonrpc._list_changed_notification(request_id) for request_id in self.tool_subscriptions]

    def available(self):
        self._announcement.set()
        # Conversation renewal cannot wait behind a blocked host output.
        if self._lock.acquire(blocking=False):
            try:
                self._announce()
            finally:
                self._lock.release()

    def observe_downstream(self, frame: dict, *, started_at=None):
        """Record a host->daemon frame for cross-reconnect replay."""
        if jsonrpc._is_request(frame):
            request_id = jsonrpc._frame_id(frame)
            if type(request_id) not in (str, int):
                return None
            if request_id in self.pending:
                return None  # An active id cannot authorize another execution.
            attempt = _RelayAttempt(frame, timeout=self.timeout,
                                    epoch=self.epoch, started_at=started_at)
            self.pending[request_id] = attempt
            if jsonrpc._frame_method(frame) == "initialize":
                self.initialize_request = frame
            return attempt
        return None

    def live(self, attempt):
        return self.pending.get(jsonrpc._frame_id(attempt.frame)) is attempt and not attempt.cancellation.requested

    def attempt(self, frame):
        value = self.pending.get(jsonrpc._frame_id(frame))
        if value is None or value.frame is not frame or value.cancellation.requested:
            return None
        return value

    def notice_generation(self, generation, *, recovered=False):
        if generation is None and not recovered:
            return
        previous = self.connection.generation
        changed = self._generation_seen and (generation != previous or (generation is None and recovered))
        self._generation_seen = True
        self.connection = self.connection._replace(generation=generation)
        if not changed:
            return
        self.epoch += 1
        self.connection = self.connection._replace(attached=False, discover=None)
        self._announcement.set()
        for attempt in tuple(self.pending.values()):
            if not attempt.dispatched or attempt.never_sent:
                attempt.epoch = self.epoch
            # An outstanding transport still owns the proof of dispatch. Its
            # old epoch fences delivery, but only its outcome can distinguish a
            # challenge interrupted before POST from ambiguous tool execution.
            # An outstanding transport still owns the proof of dispatch. Its
            # old epoch fences delivery, but only its outcome can distinguish a
            # challenge interrupted before POST from ambiguous tool execution.

    def refresh(self, factory, attempt, *, recovered=False):
        """Share one discovery/recovery attempt, without locking across its I/O.

        ``factory`` gets the current connection and the leader's remaining time. It returns the next connection, or
        ``None`` when there is no daemon to ask.
        """
        with self.locked():
            future = self._refresh
            leader = future is None
            if leader:
                remaining = attempt.remaining()
                connection = self.connection
                future = self._refresh = Future()
        if not leader:
            try:
                return future.result(timeout=attempt.remaining())
            except TimeoutError as exc:
                raise http_transport._DaemonUnreachable('relay connection wait expired') from exc
        try:
            discovered = factory(connection, remaining)
            with self.locked():
                if discovered is None:
                    self.detach()
                else:
                    self._publish(discovered, recovered=recovered)
                self._refresh = None
            future.set_result(discovered is not None)
            return discovered is not None
        except BaseException as exc:
            with self.locked():
                self.detach()
                self._refresh = None
            future.set_exception(exc)
            raise

    def _publish(self, discovered, *, recovered):
        if identity._daemon_generation_from_pidfile(self.endpoint.url) != discovered.generation:
            raise http_transport._DaemonUnreachable('daemon changed before discovery was published')
        self.notice_generation(discovered.generation, recovered=recovered)
        self._generation_seen = True
        # The generation stays what notice_generation accepted: finding no pidfile does not forget the last one.
        self.connection = discovered._replace(generation=self.connection.generation)

    def detach(self):
        """Forget that a daemon is attached, keeping everything else it said."""
        self.connection = self.connection._replace(attached=False)

    def write(self, frame) -> None:
        """Write one frame to the host."""
        jsonrpc._write_frame(self.out, frame)

    def outage(self, reason):
        if not self.outage_open:
            self.outage_open = True
            self.outage_sequence += 1
            _notify_observer(self.observer, 'outage', reason=reason)

    def delivered(self, attempt):
        if self.outage_open and attempt.outage_sequence == self.outage_sequence:
            self.outage_open = False
            _notify_observer(self.observer, 'recovered')

    def settle(self, request_id) -> None:
        """Drop a pending request once its response reached the host."""
        if request_id is not None:
            self.pending.pop(request_id, None)

    def cancel(self, request_id) -> None:
        """Give up a request the host cancelled: nothing answers it, and its connection closes.

        Close first, without the lock: taking or leaving it can wait on a write
        the host has blocked, and only the reader, this thread, admits requests.
        A cancelled attempt reads as gone, so its own cut is never an outage.
        """
        if type(request_id) not in (str, int):
            return
        attempt = self.pending.get(request_id)
        if attempt is None:
            return
        attempt.cancellation.request()
        with self.locked():
            self.pending.pop(request_id, None)
            self.tool_subscriptions.discard(request_id)

    @staticmethod
    def is_replay_safe(frame: dict) -> bool:
        """True only for protocol-level requests; every ``tools/call`` fails
        back to the host instead (daecore recalls ACTIVATE returned records, so
        replaying one that may have already applied would double-count)."""
        return jsonrpc._frame_method(frame) != "tools/call"


def _client_identity_from_state(state: _RelayState) -> tuple[dict, dict]:
    """The (clientInfo, clientCapabilities) pair for the request ``_meta`` stamps.

    Sourced from the host's captured initialize so the daemon sees the true
    runtime; a synthesized relay identity covers frames sent before any
    handshake was observed (the discover probe, a cold re-attach). A host whose
    client sends only its library's name is labelled by setup through
    ``DAECORE_CLIENT_NAME``, which replaces the name alone.
    """
    init = state.initialize_request if state is not None else None
    params = init.get("params") if isinstance(init, dict) else None
    info = params.get("clientInfo") if isinstance(params, dict) else None
    caps = params.get("capabilities") if isinstance(params, dict) else None
    if not isinstance(info, dict):
        info = {"name": "daecore-relay", "version": str(protocol.RELAY_PROTOCOL_VERSION)}
    if not isinstance(caps, dict):
        caps = {}
    name = os.environ.get("DAECORE_CLIENT_NAME", "").strip()
    return ({**info, "name": name} if name else info), caps


def _stamp_daemon_meta(frame: dict, state: _RelayState) -> dict:
    """Stamp the daemon's request envelope into ``params._meta``.

    Version, client identity, and capabilities ride ``_meta`` per request in
    the sessionless protocol (``io.modelcontextprotocol/*`` keys).
    ``setdefault`` so a host that someday speaks 2026 natively wins. Requests
    only.
    """
    if not jsonrpc._is_request(frame):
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
        "io.modelcontextprotocol/protocolVersion", http_transport._DAEMON_MCP_PROTOCOL_VERSION,
    )
    info, caps = _client_identity_from_state(state)
    meta.setdefault("io.modelcontextprotocol/clientInfo", info)
    meta.setdefault("io.modelcontextprotocol/clientCapabilities", caps)
    return frame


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
