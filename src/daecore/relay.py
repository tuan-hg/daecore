"""Native-free, stdlib-only MCP relay that survives a Windows update sweep.

On Windows, ``daecore update`` cannot replace the venv cleanly while a
venv-launched MCP relay is alive, for two independent reasons:

  1. ``stop_venv_processes`` (the detached updater) force-kills every process
     whose ExecutablePath lives under the venv root. A relay launched from the
     venv ``python.exe`` / ``daecore-mcp.exe`` is therefore swept mid-update,
     and the host (Claude Code) does not auto-reconnect -- the operator must
     manually re-run ``/mcp``.
  2. Even a non-venv launch is insufficient if the relay imports managed
     runtime modules: their transitive dependencies can load native
     ``sqlcipher3`` / ``sqlite_vec`` / pydantic extensions from the venv. The
     OS then file-locks those files, so replacing the runtime can fail.

This module defeats BOTH locks. It is launched from a STABLE NON-VENV
interpreter (rendered by ``setup/render.py``), so the ExecutablePath sweep
misses it; and it imports ZERO ``daecore.*`` and ZERO third-party packages, so
no venv-resident native extension (``sqlcipher3``, ``sqlite_vec``,
``pydantic_core`` via ``mcp``, ``rpds``, ``watchfiles``, ...) is ever loaded
into this process. The ``daecore-mcp`` launcher imports ``mcp`` (whose pydantic
core is a native ``.pyd`` under the venv), so it can NOT be reused here -- this
is a deliberate reimplementation of the MCP streamable-HTTP CLIENT transport in
the standard library.

This module imports NOTHING from ``daecore`` and NOTHING from site-packages.
The only imports are the Python standard library. DO NOT add a ``from daecore
... import`` line or a third-party import: either re-locks a venv ``.pyd`` and
silently defeats the whole fix. A subprocess test asserts no native extension
under the venv is loaded after importing this module.

TRANSPORT MODEL
---------------
The daemon's ``/mcp`` endpoint is a stateful MCP streamable-HTTP server
(``json_response=False``). Each JSON-RPC request is one HTTP POST; the response
is a buffered ``text/event-stream`` body whose ``data:`` line(s) carry the
JSON-RPC reply (verified by the relay transport tests). The daemon emits NO
server-initiated messages outside a POST response
(daecore tools call no ``report_progress`` / ``ctx.info`` / ``send_log_message``
-- verified), so this relay omits the SDK's standalone GET SSE stream. Session
affinity is the ``Mcp-Session-Id`` response header, propagated on every
subsequent POST.

After a daemon swap (``daecore update``), the old session id is rejected with a
raw HTTP 404 (the SDK server's terminated-session status). If the pidfile proves
the daemon generation changed BEFORE a frame is posted, the relay re-handshakes
first and sends the frame only once under the fresh session. If the stale signal
arrives after a POST was attempted, the relay mirrors the ``daecore-mcp``
reconnect contract: protocol-level requests are replayed; ``tools/call``
requests fail back to the host with a retry-me error (daecore recalls ACTIVATE
returned records, so a blind replay would double-count lifecycle events).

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

import base64
import errno
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path


def urlopen(request, timeout=None):
    """Open one HTTP request through ``urllib.request``, imported on first use.

    ``urllib.request`` drags ``http.client`` and ``ssl`` into the process, and
    ``urllib.error`` drags ``tempfile``; together they are most of this module's
    import cost. Daemon, launcher, and setup code import this module for its
    wire contract on every CLI invocation, so both imports wait until the relay
    actually talks to a daemon; the error classes are imported inside the
    functions that catch them. Tests monkeypatch this name.
    """
    from urllib.request import urlopen as _urlopen

    if timeout is None:
        return _urlopen(request)
    return _urlopen(request, timeout=timeout)


def _build_request(url: str, *, data=None, headers=None, method=None):
    from urllib.request import Request

    return Request(url, data=data, headers=headers or {}, method=method)


# --------------------------------------------------------------------------- #
# Wire and control-plane contract.
#
# This module is the one owner of every literal the stdio relay, the daemon,
# the launcher, and setup must agree on: routes, headers, JSON keys, refusal
# kinds, file names, states, and schema numbers. Daemon-side code imports
# these names from here. Nothing here imports ``daecore``: the published relay
# copy under ``<home>/relay/`` must keep running with no managed runtime on
# the path, so the dependency points one way only.
# --------------------------------------------------------------------------- #

# Wire-protocol version of the relay <-> daemon contract (the stdio<->HTTP MCP
# proxy framing plus the /health, /attach*, and /admin shapes the relay depends
# on). Bump it ONLY when that contract changes in a way an older relay cannot
# proxy, never on an ordinary release: it is decoupled from the package
# version and fingerprint so a relay may adopt a different install of the same
# protocol across an in-place update without the host re-spawning it. A bump
# means an old relay must be replaced (the host reconnects via /mcp).
RELAY_PROTOCOL_VERSION = 1

DEFAULT_DAEMON_HOST = "127.0.0.1"
DEFAULT_DAEMON_PORT = 7424
MCP_ROUTE = "/mcp"
HEALTH_ROUTE = "/health"
ATTACH_ROUTE_ACQUIRE = "/attach"
ATTACH_ROUTE_RENEW = "/attach/renew"
ATTACH_ROUTE_RELEASE = "/attach/release"
ATTACH_ROUTE_READY = "/attach/ready"
# Transport authentication: every request except the public health tier
# presents a per-frame bearer ticket derived from the current run's attach
# secret, which itself never crosses the socket. The daemon's authentication
# gate refuses before dispatch with HTTP 401 and, on the MCP route, a JSON-RPC
# error frame carrying ``UNAUTHENTICATED_KIND`` so a relay that predates the
# gate forwards a readable reconnect instruction to its host.
AUTHORIZATION_HEADER = "Authorization"
BEARER_SCHEME = "Bearer"
UNAUTHENTICATED_KIND = "daecore.transport.unauthenticated"
UNAUTHENTICATED_ERROR_CODE = -32001
UNAUTHENTICATED_MESSAGE = (
    "Daecore daemon refused the request: transport authentication required. "
    "Reconnect this host so it starts a current relay."
)
# The health document a caller without a credential may read. Everything else
# in ``/health`` (home path, attachments, readiness, execution profile, lock
# state) is served only to an authenticated caller.
PUBLIC_HEALTH_FIELDS = (
    "pid",
    "version",
    "protocol_version",
    "runtime_fingerprint",
    "started_at",
    "drain",
)
# Exact refusal text the drain gate returns with HTTP 503; the relay's
# never-sent classification matches it.
DRAIN_REFUSAL_ERROR = "daemon draining"


# Per-frame tickets. A client posts a fresh nonce to ``/attach/challenge``;
# the daemon answers with ``challenge_answer``: its current bucket plus a keyed
# digest over the client nonce, which proves the listener holds this run's
# secret and lets issuance keep no state. The client then presents
# ``Bearer v1.<c>.<answer>.<HMAC(secret, "cli" | c | answer)>``; the daemon
# recomputes the answer for its current or previous bucket and remembers each
# accepted authenticator until its window closes, so a captured ticket cannot
# be replayed and an unauthenticated flood has nothing to evict.
ATTACH_ROUTE_CHALLENGE = "/attach/challenge"
TICKET_VERSION = "v1"
NONCE_HEX_LENGTH = 32
# Width of one challenge bucket. An answer verifies in the bucket that issued
# it and the next one, so a ticket lives between one and two widths.
CHALLENGE_TTL_SEC = 30.0
# A challenge body is one JSON object with a 32-hex nonce; anything larger is
# refused before it is read.
CHALLENGE_BODY_LIMIT = 1024
_BUCKET_HEX_LENGTH = 8
_ANSWER_LABEL = b"srv"
_CLIENT_TICKET_LABEL = b"cli"


def new_nonce() -> str:
    """A fresh client nonce: 16 random bytes as lower hex."""
    import secrets

    return secrets.token_hex(NONCE_HEX_LENGTH // 2)


def is_nonce(value) -> bool:
    return is_lower_hex(value, NONCE_HEX_LENGTH)


def _keyed_digest(secret: str, label: bytes, *parts: str) -> str:
    import hmac

    message = label + b"".join(part.encode("ascii") for part in parts)
    return hmac.new(secret.encode("ascii"), message, "sha256").hexdigest()


def challenge_bucket(now: float) -> int:
    """The challenge bucket a clock reading falls in."""
    return int(now // CHALLENGE_TTL_SEC)


def challenge_answer(secret: str, client_nonce: str, bucket: int) -> str:
    """The daemon's answer to a challenge: the bucket as eight hex digits, then
    the first 24 of ``HMAC(secret, "srv" | client_nonce | bucket)``.

    Deterministic for one client nonce and bucket, so issuing a challenge
    stores nothing and an unauthenticated flood has nothing to evict. Only a
    holder of the secret can produce or check the value, which is what proves
    the listener to the client before any content leaves.
    """
    head = f"{bucket & 0xFFFFFFFF:0{_BUCKET_HEX_LENGTH}x}"
    digest = _keyed_digest(secret, _ANSWER_LABEL, client_nonce, head)
    return head + digest[: NONCE_HEX_LENGTH - _BUCKET_HEX_LENGTH]


def challenge_answer_bucket(value) -> int | None:
    """The bucket a presented answer claims, or ``None`` when malformed."""
    if not is_nonce(value):
        return None
    return int(value[:_BUCKET_HEX_LENGTH], 16)


def challenge_answer_matches(secret: str, client_nonce: str, presented) -> bool:
    """Constant-time check that ``presented`` was minted from ``secret``."""
    bucket = challenge_answer_bucket(presented)
    if bucket is None:
        return False
    return proof_matches(challenge_answer(secret, client_nonce, bucket), presented)


def client_ticket_mac(secret: str, client_nonce: str, answer: str) -> str:
    """The authenticator a client presents once the answer verified."""
    return _keyed_digest(secret, _CLIENT_TICKET_LABEL, client_nonce, answer)


def proof_matches(expected: str, presented) -> bool:
    """Constant-time comparison that treats a malformed value as a mismatch."""
    import hmac

    if not isinstance(presented, str):
        return False
    try:
        return hmac.compare_digest(expected.encode("ascii"), presented.encode("ascii"))
    except UnicodeEncodeError:
        return False


def format_ticket(client_nonce: str, answer: str, mac: str) -> str:
    return f"{TICKET_VERSION}.{client_nonce}.{answer}.{mac}"


def parse_ticket(value) -> tuple[str, str, str] | None:
    """Split a presented ticket into ``(client_nonce, answer, mac)``.

    Anything that is not exactly ``v1.<nonce>.<nonce>.<64 lower hex>`` is
    ``None``; the caller treats that as a failed credential, never an error.
    """
    if not isinstance(value, str):
        return None
    parts = value.split(".")
    if len(parts) != 4 or parts[0] != TICKET_VERSION:
        return None
    _version, client_nonce, answer, mac = parts
    if not (is_nonce(client_nonce) and is_nonce(answer)):
        return None
    if not is_lower_hex(mac, 64):
        return None
    return client_nonce, answer, mac


def ticket_from_challenge(secret: str, client_nonce: str, presented) -> str | None:
    """The ticket for one verified challenge answer, or ``None`` when the
    answer does not prove ``secret``.

    Every first-party client derives its ticket here, so a listener that fails
    the proof receives nothing derived from the secret.
    """
    if not challenge_answer_matches(secret, client_nonce, presented):
        return None
    return format_ticket(
        client_nonce, presented, client_ticket_mac(secret, client_nonce, presented),
    )


def ticket_header(ticket: str) -> dict[str, str]:
    """The ``Authorization`` header carrying one per-frame ticket."""
    return {AUTHORIZATION_HEADER: f"{BEARER_SCHEME} {ticket}"}


# Why a challenge yielded no ticket. The reason names the cause in operator
# errors and Doctor findings; none of them ever sends content to the listener.
TICKET_OK = "ok"
TICKET_UNREACHABLE = "unreachable"
TICKET_NO_ROUTE = "no-route"
TICKET_UNPROVEN = "unproven"
TICKET_MALFORMED = "malformed"


def acquire_ticket_detail(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
    client_nonce: str | None = None,
) -> tuple[str | None, str]:
    """Challenge the daemon at ``host:port``; return ``(ticket, reason)``.

    ``ticket`` is ``None`` when the listener cannot be reached
    (``TICKET_UNREACHABLE``), has no challenge route (``TICKET_NO_ROUTE``),
    answers with something that is not a challenge (``TICKET_MALFORMED``), or
    answers with a proof that does not match ``secret`` (``TICKET_UNPROVEN``).
    In every one of those cases nothing derived from the secret has left this
    process, and the caller must not send content to that listener.
    """
    from urllib.error import HTTPError

    nonce = client_nonce or new_nonce()
    request = _build_request(
        http_url(host, port, ATTACH_ROUTE_CHALLENGE),
        data=json.dumps({"nonce": nonce}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout)) as response:  # noqa: S310 - localhost daemon
            if int(response.status) != 200:
                return None, TICKET_MALFORMED
            payload = json.loads(response.read(65_536).decode("utf-8"))
    except HTTPError as exc:
        return None, TICKET_NO_ROUTE if exc.code == 404 else TICKET_UNREACHABLE
    except OSError:
        return None, TICKET_UNREACHABLE
    except (UnicodeError, ValueError):
        return None, TICKET_MALFORMED
    if not isinstance(payload, dict):
        return None, TICKET_MALFORMED
    answer = payload.get("nonce")
    if not is_nonce(answer):
        return None, TICKET_MALFORMED
    ticket = ticket_from_challenge(secret, nonce, answer)
    if ticket is None:
        return None, TICKET_UNPROVEN
    return ticket, TICKET_OK


def acquire_ticket(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
    client_nonce: str | None = None,
) -> str | None:
    """Challenge the daemon and mint one ticket, or ``None`` when unproven."""
    return acquire_ticket_detail(
        host, port, secret, timeout=timeout, client_nonce=client_nonce,
    )[0]


def credential_header_detail(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
) -> tuple[dict[str, str] | None, str]:
    """One request's ``Authorization`` header plus the acquisition reason."""
    ticket, reason = acquire_ticket_detail(host, port, secret, timeout=timeout)
    return (None if ticket is None else ticket_header(ticket)), reason


def credential_header(
    host: str,
    port: int,
    secret: str,
    *,
    timeout: float = 2.0,
) -> dict[str, str] | None:
    """One request's ``Authorization`` header, or ``None`` when unproven."""
    return credential_header_detail(host, port, secret, timeout=timeout)[0]


def unauthenticated_jsonrpc_error(request_id, *, reconnect_required: bool = True) -> dict:
    """The typed JSON-RPC refusal the gate returns on the MCP route."""
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": UNAUTHENTICATED_ERROR_CODE,
            "message": UNAUTHENTICATED_MESSAGE,
            "data": {
                "kind": UNAUTHENTICATED_KIND,
                "reconnect_required": bool(reconnect_required),
            },
        },
    }


def public_health_view(snapshot: dict) -> dict:
    """Project a full health snapshot onto the unauthenticated field set.

    ``drain`` keeps only its ``state``; every other public field is copied as
    published. Missing fields stay missing rather than becoming ``None`` so the
    public document never asserts a value the daemon did not compute.
    """
    view: dict = {}
    for key in PUBLIC_HEALTH_FIELDS:
        if key not in snapshot:
            continue
        value = snapshot[key]
        if key == "drain":
            value = {"state": value.get("state")} if isinstance(value, dict) else None
        view[key] = value
    return view


def is_unauthenticated_refusal(payload) -> bool:
    """Whether a decoded refusal body is the gate's typed 401.

    Recognizes both the JSON-RPC shape (``error.data.kind``) used on the MCP
    route and the plain ``{"error", "kind"}`` shape used elsewhere.
    """
    if not isinstance(payload, dict):
        return False
    if payload.get("kind") == UNAUTHENTICATED_KIND:
        return True
    error = payload.get("error")
    if not isinstance(error, dict):
        return False
    data = error.get("data")
    return isinstance(data, dict) and data.get("kind") == UNAUTHENTICATED_KIND

# ``params._meta`` keys stamped on forwarded requests, and the delivery-receipt
# key and acknowledgement method (see the receipts section below).
CWD_META_KEY = "cwd"
EPISODE_META_KEY = "daecore/episode"
RECEIPT_META_KEY = "daecore/receipt"
RECEIPT_ACK_METHOD = "daecore/receipt/ack"

# ``kind`` of the structured lifecycle refusals printed to stderr as JSON.
LIFECYCLE_MAINTENANCE_KIND = "daecore.lifecycle.maintenance"
LIFECYCLE_DISABLED_KIND = "daecore.lifecycle.disabled"
UNINSTALL_RECOVERY_KIND = "daecore.lifecycle.uninstall-recovery"

# Files under the Daecore home the relay reads and the daemon or updater writes.
PIDFILE_NAME = "daemon.pid"
UPDATE_LOCK_NAME = "update.lock"
BOOT_LOG_NAME = "daemon-boot.log"
SENTINEL_FILENAME = "disabled"

# ``daemon.pid`` document schema and lifecycle states (parser below).
PIDFILE_SCHEMA = 2
PIDFILE_STATE_RUNNING = "running"
PIDFILE_STATE_DRAINING = "draining"
PIDFILE_STATE_SHUTDOWN_INCOMPLETE = "shutdown-incomplete"
PIDFILE_KNOWN_STATES = frozenset({
    PIDFILE_STATE_RUNNING,
    PIDFILE_STATE_DRAINING,
    PIDFILE_STATE_SHUTDOWN_INCOMPLETE,
})

# Durable external lifecycle records, kept outside every removable home
# (path builders and validators in the startup section).
LIFECYCLE_LOCK_NAME = "lifecycle.lock"
UNINSTALL_JOURNAL_NAME = "uninstall-transaction.json"
MAINTENANCE_INTENT_NAME = "maintenance-intent.json"
MAINTENANCE_MANIFEST_NAME = "maintenance-operation.json"
UNINSTALL_JOURNAL_SCHEMA_VERSION = 2
UNINSTALL_RECOVERABLE_PHASES = frozenset({
    "committed", "applying", "verifying", "recovery_failed",
})
UNINSTALL_JOURNAL_PHASES = frozenset({
    "prepared", "complete", *UNINSTALL_RECOVERABLE_PHASES,
})
MAINTENANCE_INTENT_SCHEMA_VERSION = 1
MAINTENANCE_INTENT_KEYS = frozenset({
    "schema_version",
    "operation",
    "owner_pid",
    "owner_start_identity",
    "correlation_id",
    "preexisting_user_disabled",
    "created_at",
    "intent_hash",
})
# Byte-range lock position inside ``lifecycle.lock``; far past the JSON body so
# Windows' mandatory byte locks leave the state readable while held.
LIFECYCLE_LOCK_BYTE = 1 << 29


# Canonical JSON and scalar validators for sealed control-plane records. The
# daemon's journals, intents, manifests, and relocation markers hash and
# validate through these, so a record the daemon sealed is one the relay reads.


def canonical_json_bytes(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def canonical_sha256(value) -> str:
    """Hex SHA-256 of the canonical JSON encoding of ``value``."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def is_lower_hex(value, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and value == value.lower()
        and all(char in "0123456789abcdef" for char in value)
    )


def is_unicode_scalar_text(value) -> bool:
    """Whether a value can be represented as canonical UTF-8 JSON."""
    return isinstance(value, str) and all(
        not 0xD800 <= ord(char) <= 0xDFFF for char in value
    )


def parse_time(value) -> datetime | None:
    """Parse a timezone-qualified ISO-8601 value and normalize it to UTC."""
    if not isinstance(value, str) or not value:
        return None
    normalized = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


# MCP protocol version the relay advertises if it must synthesize an initialize
# (it normally replays the host's captured initialize verbatim).
_MCP_PROTOCOL_VERSION = "2025-06-18"

# Modern (sessionless) MCP era. The SDK server era-routes on the
# ``MCP-Protocol-Version`` HTTP header: this value selects the 2026-07-28
# stateless path (no initialize, no ``Mcp-Session-Id``); handshake-era values
# (or no header) land on the legacy session transport.
_MODERN_MCP_PROTOCOL_VERSION = "2026-07-28"
_ERA_MODERN = "modern"
_ERA_LEGACY = "legacy"
_DISCOVER_ID_PREFIX = "daecore-relay-discover-"


def _relay_era_override() -> str | None:
    """``DAECORE_RELAY_ERA``: ``legacy`` pins the handshake path, ``modern``
    pins the 2026 envelope with no fallback; anything else -> auto-probe."""
    raw = os.environ.get("DAECORE_RELAY_ERA", "").strip().lower()
    return raw if raw in (_ERA_MODERN, _ERA_LEGACY) else None


# The directory the MCP host spawned this relay in == the workspace the user is
# editing. Captured ONCE at import (the relay never chdir's), so concurrent
# two-repo sessions each run a SEPARATE relay process whose launch cwd is its
# own workspace -- the per-request signal that scopes the shared-singleton
# daemon to each session's own workspace, independent of every other session's
# requests. Stamped onto each forwarded request as ``params._meta.cwd`` (see
# _stamp_transport_meta).
# Stdlib-only (a plain string) -- importing daecore to resolve this would
# re-lock the native .pyd, defeating the whole point of keeping this
# stdlib-only.
try:
    _LAUNCH_CWD: str | None = str(Path.cwd().resolve())
except OSError:
    _LAUNCH_CWD = None

# One connection episode per host<->relay attachment. Minted at import (the
# relay process IS the attachment), survives daemon swaps, dies with the
# relay. Stamped as ``params._meta['daecore/episode']`` so the daemon can
# attribute telemetry and rate limiting to one stable logical session
# instead of the SDK's per-request session proxy. Stdlib uuid only.
_EPISODE = str(uuid.uuid4())

# --------------------------------------------------------------------------- #
# Delivery receipts.
#
# The daemon attaches a sealed token to a recall result under
# ``result._meta['daecore/receipt']``. The relay STRIPS it before the frame
# reaches the host and acknowledges it back over the same daemon connection.
# The host never sees a token, so it can neither forge nor withhold one, and
# the acknowledgement proves a real delivery rather than a server-side guess.
#
# Acknowledgement never delays a response frame, never fails one, and never
# holds up the NEXT request for long either. A lost ack costs that delivery
# its lifecycle credit and nothing else, which is the correct direction to
# fail — credit is withheld, never invented.
#
# The relay pump is synchronous, so anything spent flushing is silence the
# host experiences between its request and its answer. There is therefore no
# in-flush retry ladder: each queued token gets at most one attempt per
# flush under a hard whole-flush budget, and a token whose outcome was not
# terminal waits for a LATER flush (the next response or request) with a
# short back-off, a bounded attempt count, and a local age limit that
# mirrors the daemon's token lifetime. The daemon's answer decides what is
# terminal; the relay reports every attempt to its observer so an operator
# can tell "never acknowledged" from "acknowledged and refused".
# --------------------------------------------------------------------------- #

# One attempt per token per flush, a short timeout, and a hard ceiling on the
# whole flush. The daemon is a localhost process; an ack that cannot land in
# this budget is retried at the next flush, not waited for now.
_RECEIPT_ACK_TIMEOUT = 0.25
_RECEIPT_FLUSH_BUDGET = 0.5
# Attempts per token across flushes, the wait before each retry, and the
# local age past which a token is dropped as expired (the daemon's own TTL).
_RECEIPT_MAX_ATTEMPTS = 4
_RECEIPT_RETRY_BACKOFF = (0.1, 0.5, 2.0)
_RECEIPT_LOCAL_TTL = 120.0
# Unacknowledged tokens waiting for a flush, oldest first. Bounded by the
# daemon's own per-episode issuance cap; the headroom absorbs a reconnect,
# and an overflow drops the oldest entry visibly rather than silently.
_RECEIPT_QUEUE_LIMIT = 32
_RECEIPT_QUEUE: list[dict] = []
# Observer for acknowledgement outcomes (``run_relay`` installs its caller's
# observer here so the flush, which has no pump context, can report).
_RECEIPT_OBSERVER = None

# Outcome classes reported per attempt. The first five are the daemon's own
# settlement outcomes; the rest are what the relay could observe without an
# adjudication. ``expired`` is also reported for a token the relay dropped on
# its own clock, without a post; ``abandoned`` is reported once, when a token
# leaves the queue with its attempts exhausted and no terminal answer.
ACK_OUTCOME_COMMITTED = "committed"
ACK_OUTCOME_DUPLICATE = "duplicate"
ACK_OUTCOME_EXPIRED = "expired"
ACK_OUTCOME_INVALID = "invalid"
ACK_OUTCOME_RETRYABLE = "retryable"
ACK_OUTCOME_PROTOCOL_FAILURE = "protocol_failure"
ACK_OUTCOME_TRANSPORT_FAILURE = "transport_failure"
ACK_OUTCOME_ABANDONED = "abandoned"
ACK_OUTCOME_OVERFLOW = "overflow"
_ACK_TERMINAL_OUTCOMES = frozenset({
    ACK_OUTCOME_COMMITTED,
    ACK_OUTCOME_DUPLICATE,
    ACK_OUTCOME_EXPIRED,
    ACK_OUTCOME_INVALID,
    ACK_OUTCOME_PROTOCOL_FAILURE,
})
# The daemon's wire vocabulary for the acknowledgement result.
_DAEMON_ACK_OUTCOMES = {
    "committed": ACK_OUTCOME_COMMITTED,
    "duplicate": ACK_OUTCOME_DUPLICATE,
    "expired": ACK_OUTCOME_EXPIRED,
    "invalid": ACK_OUTCOME_INVALID,
    "retryable_unavailable": ACK_OUTCOME_RETRYABLE,
}


def _strip_receipt(frame: dict) -> tuple[str, str] | None:
    """Remove a delivery receipt and return the acknowledgement material.

    Mutates ``frame`` in place. Queueing is deliberately left to the caller
    *after* the stripped frame has been written successfully. Otherwise a
    broken host pipe could mint lifecycle credit for evidence the host never
    received.
    """
    result = frame.get("result")
    if not isinstance(result, dict):
        return None
    meta = result.get("_meta")
    if not isinstance(meta, dict) or RECEIPT_META_KEY not in meta:
        return None
    token = meta.pop(RECEIPT_META_KEY, None)
    if not meta:
        result.pop("_meta", None)
    if not isinstance(token, str) or not token:
        return None
    content = result.get("content")
    body = None
    if isinstance(content, list) and content:
        first = content[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            body = first["text"]
    if body is None:
        return None
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return token, digest


def _ack_frame(token: str, digest: str) -> dict:
    """The bare acknowledgement request frame (no transport envelope).

    ``responseDigest`` is camelCase because that is the MCP wire name the
    daemon's params model validates against; the snake_case Python field
    name is rejected on the wire.
    """
    return {
        "jsonrpc": "2.0",
        "id": f"daecore-ack-{uuid.uuid4()}",
        "method": RECEIPT_ACK_METHOD,
        "params": {"token": token, "responseDigest": digest},
    }


def _ack_request(token: str, digest: str, state, era: str) -> dict:
    """One acknowledgement request as the daemon must receive it.

    The acknowledgement is a relay-authored request and rides the same
    envelope every forwarded request does: the transport stamps (launch
    directory and connection episode) in both eras, and in the sessionless
    era the ``io.modelcontextprotocol/*`` envelope the daemon's inbound
    classifier requires before dispatch. Without that envelope the modern
    daemon answers INVALID_PARAMS and the receipt never reaches settlement;
    with it on a legacy session the daemon would route the frame onto the
    modern path, so the stamp is era-gated exactly as it is for host frames.
    """
    frame = _ack_frame(token, digest)
    _stamp_transport_meta(frame)
    if era == _ERA_MODERN:
        _stamp_modern_meta(frame, state)
    return frame


def _queue_receipt(token: str, digest: str) -> None:
    """Queue one stripped receipt for acknowledgement at the next flush."""
    while len(_RECEIPT_QUEUE) >= _RECEIPT_QUEUE_LIMIT:
        dropped = _RECEIPT_QUEUE.pop(0)
        _notify_observer(
            _RECEIPT_OBSERVER, "receipt_ack",
            outcome=ACK_OUTCOME_OVERFLOW, attempt=int(dropped["attempts"]),
        )
    _RECEIPT_QUEUE.append({
        "token": token,
        "digest": digest,
        "queued_at": time.monotonic(),
        "attempts": 0,
        "not_before": 0.0,
    })


def _classify_ack_frames(frames, request_id) -> str:
    """The outcome class of one acknowledgement attempt from its answer.

    The daemon's correlated result names the settlement outcome; an error
    frame is a protocol failure (resending the identical frame cannot
    succeed); an uncorrelated or absent answer is a transport failure that a
    later flush may retry. The one error frame that is not about the frame
    is the gate's typed credential refusal, which :func:`_post_jsonrpc`
    returns rather than raises once a fresh ticket could not be minted: the
    daemon that holds this receipt is alive, so the token is kept for a
    later flush with a new ticket.
    """
    for frame in frames or ():
        if not isinstance(frame, dict) or frame.get("id") != request_id:
            continue
        result = frame.get("result")
        if isinstance(result, dict):
            return _DAEMON_ACK_OUTCOMES.get(
                str(result.get("outcome")), ACK_OUTCOME_PROTOCOL_FAILURE,
            )
        error = frame.get("error")
        if isinstance(error, dict):
            data = error.get("data")
            if isinstance(data, dict) and data.get("kind") == UNAUTHENTICATED_KIND:
                return ACK_OUTCOME_TRANSPORT_FAILURE
            return ACK_OUTCOME_PROTOCOL_FAILURE
    return ACK_OUTCOME_TRANSPORT_FAILURE


def _flush_receipts(url: str, session: dict, state, *, era: str) -> None:
    """Acknowledge queued receipts, oldest first. Never raises, never stalls.

    Called immediately after the response frame has been flushed to the host;
    a pre-request call also retries any tail left by an earlier flush. The
    host never waits for the acknowledgement before receiving its answer.
    Each token gets at most one attempt per flush. A terminal answer
    (committed, duplicate, expired, invalid, or a protocol error) removes the
    token; a retryable answer or a transport failure keeps it for a later
    flush after a short back-off, until its attempts or its local age run
    out. Every attempt is reported to the observer. ``era`` decides the
    envelope the acknowledgement carries and is the caller's session era.
    """
    deadline = time.monotonic() + _RECEIPT_FLUSH_BUDGET
    for entry in list(_RECEIPT_QUEUE):
        now = time.monotonic()
        if now >= deadline:
            break
        if now - entry["queued_at"] > _RECEIPT_LOCAL_TTL:
            _RECEIPT_QUEUE.remove(entry)
            _notify_observer(
                _RECEIPT_OBSERVER, "receipt_ack",
                outcome=ACK_OUTCOME_EXPIRED, attempt=int(entry["attempts"]),
            )
            continue
        if now < entry["not_before"]:
            continue
        entry["attempts"] += 1
        request = _ack_request(entry["token"], entry["digest"], state, era)
        try:
            frames, _sid = _post_jsonrpc(
                url,
                request,
                session_id=None if era == _ERA_MODERN else session.get("id"),
                timeout=_RECEIPT_ACK_TIMEOUT,
                era=era,
            )
            outcome = _classify_ack_frames(frames, request["id"])
        except Exception:  # noqa: BLE001 — an ack is never worth a failure
            outcome = ACK_OUTCOME_TRANSPORT_FAILURE
        _notify_observer(
            _RECEIPT_OBSERVER, "receipt_ack",
            outcome=outcome, attempt=int(entry["attempts"]),
        )
        if outcome in _ACK_TERMINAL_OUTCOMES:
            _RECEIPT_QUEUE.remove(entry)
        elif entry["attempts"] >= _RECEIPT_MAX_ATTEMPTS:
            _RECEIPT_QUEUE.remove(entry)
            _notify_observer(
                _RECEIPT_OBSERVER, "receipt_ack",
                outcome=ACK_OUTCOME_ABANDONED, attempt=int(entry["attempts"]),
            )
        else:
            backoff = _RECEIPT_RETRY_BACKOFF[
                min(entry["attempts"], len(_RECEIPT_RETRY_BACKOFF)) - 1
            ]
            entry["not_before"] = time.monotonic() + backoff


def _refuse_host_ack(out, state: _RelayState, frame: dict) -> bool:
    """Answer a host-originated acknowledgement with method-not-found.

    The acknowledgement method exists for the relay alone. A host that
    somehow learned the method name must not be able to reach it, because
    reaching it is how delivery credit is claimed.
    """
    if frame.get("method") != RECEIPT_ACK_METHOD:
        return False
    rid = _frame_id(frame)
    if rid is not None:
        state.settle(rid)
        _write_frame(out, {
            "jsonrpc": "2.0", "id": rid,
            "error": {"code": -32601, "message": "Method not found"},
        })
    return True


# --------------------------------------------------------------------------- #
# Inlined home / pidfile / url resolution (stdlib-only duplicates of
# daecore.paths.home and mcp_launcher._read_pidfile / _resolve_daemon_url).
# --------------------------------------------------------------------------- #

def daecore_home() -> Path:
    """Resolve the Daecore home: ``DAECORE_HOME`` when set to a non-blank
    value, else ``~/.daecore``.

    ``daecore.paths.home`` delegates here so the relay, the daemon, and the
    CLI resolve one directory. The directory is not created; callers create
    on demand.
    """
    override = os.environ.get("DAECORE_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".daecore"


def user_sentinel_path(home: Path) -> Path:
    """The installation-wide disable sentinel."""
    return home / SENTINEL_FILENAME


def project_sentinel_path(project_root: Path) -> Path:
    """The workspace-scoped disable sentinel under ``<root>/.daecore``."""
    return (project_root / ".daecore").resolve() / SENTINEL_FILENAME


def disable_sentinel_state(paths) -> str:
    """Compose the tri-state disable probe over sentinel ``paths``.

    A readable sentinel anywhere is ``disabled``. Otherwise a path the
    filesystem would not answer for (permission fault, damaged storage) leaves
    the composition ``indeterminate``, because the fence the operator may have
    set there cannot be ruled out by the paths that did read cleanly; only
    when every path is definitely absent is the state ``enabled``.
    ``Path.exists()`` swallows those faults into ``False``, so the stat runs
    directly. Gates that admit a spawn, a serve, or a mutation treat
    ``indeterminate`` as fenced.
    """
    state = "enabled"
    for candidate in paths:
        try:
            candidate.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            state = "indeterminate"
            continue
        return "disabled"
    return state


def _native_lifecycle_state() -> str:
    """Disable state for this relay: user scope plus the launch workspace."""
    candidates = [user_sentinel_path(daecore_home())]
    if _LAUNCH_CWD is not None:
        candidates.append(project_sentinel_path(Path(_LAUNCH_CWD)))
    return disable_sentinel_state(candidates)


def _native_lifecycle_disabled() -> bool:
    """True when the relay must not proxy or spawn.

    Indeterminate fails CLOSED: the daemon this relay proxies serves
    mutation tools, so a fence that cannot be ruled out refuses rather
    than serves through.
    """
    return _native_lifecycle_state() != "enabled"


def pidfile_path(home: Path) -> Path:
    """The daemon's published identity record under ``home``."""
    return home / PIDFILE_NAME


def _pidfile_path() -> Path:
    return pidfile_path(daecore_home())


_BOOT_LOG_ROTATE_BYTES = 1_000_000


def boot_log_path(home: Path) -> Path:
    """The bounded log every daemon spawner appends the child's stderr to."""
    return home / BOOT_LOG_NAME


def open_daemon_boot_log(cmd: list[str], home: Path):
    """Open the shared daemon boot log for a spawned daemon's stderr, or None.

    A spawn whose stderr goes to DEVNULL dies invisibly (faulthandler, atexit,
    and the CLI crash handler all live inside the process and cannot record a
    death the process does not get to handle), so the relay and the launcher
    append daemon stderr to one bounded log. Best-effort: any failure returns
    None and the caller falls back to DEVNULL; a failed rotation degrades to
    appending in place.
    """
    path = boot_log_path(home)
    try:
        try:
            if path.stat().st_size > _BOOT_LOG_ROTATE_BYTES:
                os.replace(path, path.with_name(path.name + ".1"))
        except OSError:
            pass
        handle = open(path, "ab")
    except OSError:
        return None
    try:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        handle.write(
            f"--- spawn {stamp} spawner_pid={os.getpid()} cmd={cmd}\n".encode(
                "utf-8", "replace",
            )
        )
        handle.flush()
    except OSError:
        try:
            handle.close()
        except OSError:
            pass
        return None
    return handle


def _open_daemon_boot_log(cmd: list[str]):
    return open_daemon_boot_log(cmd, daecore_home())


def update_lock_path(home: Path) -> Path:
    """The persistent OS-lock file ``daecore update`` holds while it installs."""
    return home / UPDATE_LOCK_NAME


def read_lock_state(path: Path) -> dict | None:
    """Return a held-handle lock's JSON state, or None if absent or corrupt.

    A reader must never unlink the persistent OS-lock inode. Only the lock
    owner publishes active/idle state; deleting the file could let another
    holder lock a replacement inode while the first still holds the old one.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def pid_is_alive(pid) -> bool:
    """Whether ``pid`` names a live process, probed with the minimal right.

    Windows: ``OpenProcess(SYNCHRONIZE)``; a handle means alive and is closed
    at once. Never ``os.kill`` there: signal 0 can terminate the target instead
    of probing it. POSIX: ``os.kill(pid, 0)``; ``ProcessLookupError`` is gone,
    ``PermissionError`` is alive but unsignalable, a clean return is alive.
    Non-integer, boolean, and non-positive values are never alive.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000  # SYNCHRONIZE
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def update_in_progress(home: Path) -> bool:
    """True while ``daecore update`` records an active, live owner under ``home``.

    Held iff the lock's JSON ``state`` is ``active`` and the recorded pid is
    alive; mtime never decides. A crashed updater leaves ``active`` behind with
    a dead pid (the OS released the lock when the process died), so that reads
    False. The file is never unlinked here: the lock's own acquire/release
    protocol owns its lifecycle, and a reader that deleted it could let a
    second updater create and lock a new inode while the first is still
    installing.
    """
    state = read_lock_state(update_lock_path(home))
    if state is None or state.get("state") != "active":
        return False
    raw_pid = state.get("pid")
    if isinstance(raw_pid, bool):
        return False
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError):
        return False
    return pid_is_alive(pid)


def _update_in_progress() -> bool:
    return update_in_progress(daecore_home())


def parse_pidfile_document(raw: str) -> dict | None:
    """Classify one ``daemon.pid`` document.

    Returns ``{kind, schema, state, pid, fields}`` or ``None`` when the
    document is absent-equivalent or malformed. ``kind`` is ``current``
    (this schema), ``legacy`` (pre-schema dict or bare integer PID), or
    ``unsupported`` (newer schema). ``daecore.daemon.pidfile`` wraps this dict
    into its ``PidfileRead`` record; trust is decided per caller from its
    documented row, never here. The relay's own rows: ``host``/``port``/
    ``tool_timeout_sec``/``python_executable`` plus the generation tuple from
    ``fields``; ``attach_token`` only from a ``current`` document.
    """
    text = raw.strip()
    if not text:
        return None
    try:
        pid = int(text)
    except ValueError:
        pid = None
    if pid is not None and pid > 0:
        return {
            "kind": "legacy", "schema": None, "state": PIDFILE_STATE_RUNNING,
            "pid": pid, "fields": {"pid": pid},
        }
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    raw_pid = data.get("pid")
    if isinstance(raw_pid, bool):
        parsed_pid = None
    else:
        try:
            parsed_pid = int(raw_pid) if raw_pid is not None else None
        except (TypeError, ValueError):
            parsed_pid = None
    if parsed_pid is not None and parsed_pid <= 0:
        parsed_pid = None
    state = data.get("state")
    if not isinstance(state, str) or not state:
        state = PIDFILE_STATE_RUNNING
    schema = data.get("schema")
    if schema is None:
        kind = "legacy"
        schema_value = None
    elif not isinstance(schema, bool) and isinstance(schema, int) and schema == PIDFILE_SCHEMA:
        kind = "current"
        schema_value = schema
    elif not isinstance(schema, bool) and isinstance(schema, int) and schema > PIDFILE_SCHEMA:
        kind = "unsupported"
        schema_value = schema
    else:
        return None
    fields = dict(data)
    fields["pid"] = parsed_pid
    return {
        "kind": kind, "schema": schema_value, "state": state,
        "pid": parsed_pid, "fields": fields,
    }


def read_pidfile_record(path: Path) -> dict | None:
    """Read and classify the pidfile at ``path``; None if absent, unreadable,
    or malformed."""
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    return parse_pidfile_document(raw)


def _read_pidfile_record() -> dict | None:
    return read_pidfile_record(_pidfile_path())


def _read_pidfile() -> dict | None:
    """Return the pidfile's field dict or None if absent / corrupt.

    Tolerates a partial / mid-write file (the daemon writes-then-renames, but a
    relay on a slow filesystem could race the rename window). Always a dict —
    a legacy bare-integer document surfaces as ``{"pid": N}``.
    """
    record = _read_pidfile_record()
    return None if record is None else record["fields"]


def _daemon_generation_from_pidfile(url: str) -> tuple[str, int, str, str, str] | None:
    """Return the daemon generation serving ``url``, if the pidfile proves it.

    The relay cannot import daemon identity helpers. The pidfile is the daemon's
    stdlib-readable generation marker; when a long-lived relay sees it change for
    the same host/port, its cached MCP session id is stale before the next POST.
    """
    pidfile = _read_pidfile()
    if not pidfile:
        return None
    try:
        url_host, url_port = parse_host_port(url)
        pid_host = str(pidfile["host"])
        pid_port = int(pidfile["port"])
    except (KeyError, TypeError, ValueError):
        return None
    if pid_host != url_host or pid_port != url_port:
        return None

    pid = pidfile.get("pid")
    started_at = pidfile.get("started_at")
    runtime_fingerprint = pidfile.get("runtime_fingerprint")
    if pid is None and started_at is None and runtime_fingerprint is None:
        return None
    return (
        pid_host,
        pid_port,
        "" if pid is None else str(pid),
        "" if started_at is None else str(started_at),
        "" if runtime_fingerprint is None else str(runtime_fingerprint),
    )


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def ensure_mcp_path(url: str) -> str:
    """Append ``/mcp`` to a bare root URL; leave an explicit path untouched."""
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(url)
    if parsed.path in ("", "/"):
        return urlunparse(parsed._replace(path=MCP_ROUTE))
    return url


def parse_host_port(url: str) -> tuple[str, int]:
    """Extract ``(host, port)`` from an absolute http(s) daemon URL."""
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
        raise ValueError("daemon URL must be an absolute http(s) URL")
    try:
        port = parsed.port if parsed.port is not None else DEFAULT_DAEMON_PORT
    except ValueError as exc:
        raise ValueError("daemon URL carries an invalid port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("daemon URL port must be between 1 and 65535")
    return parsed.hostname, port


def http_url(host: str, port: int, path: str) -> str:
    """Build an HTTP URL, bracketing an IPv6 host exactly once."""
    if not path.startswith('/'):
        raise ValueError('HTTP endpoint path must start with /')
    normalized = str(host).strip()
    authority_host = (
        normalized
        if normalized.startswith('[') and normalized.endswith(']')
        else f'[{normalized}]' if ':' in normalized else normalized
    )
    return f'http://{authority_host}:{int(port)}{path}'


def resolve_daemon_url(home: Path) -> tuple[str, str, int, bool]:
    """Return ``(url, host, port, explicit)`` for the daemon to probe or proxy.

    Order: ``DAECORE_DAEMON_URL`` -> the pidfile under ``home`` -> the default
    loopback host with ``DAECORE_DAEMON_PORT`` (default 7424). The last
    element marks an explicit operator override, trusted as an operator
    decision and never authorizing a local spawn. An explicit bare root URL
    gains ``/mcp``; a path the operator chose is kept. A malformed URL or port
    raises ``ValueError`` so callers report it instead of probing a guess.
    """
    explicit_url = os.environ.get("DAECORE_DAEMON_URL", "").strip()
    if explicit_url:
        host, port = parse_host_port(explicit_url)
        return ensure_mcp_path(explicit_url), host, port, True

    record = read_pidfile_record(pidfile_path(home))
    pidfile = None if record is None else record["fields"]
    if pidfile and "host" in pidfile and "port" in pidfile:
        try:
            host = str(pidfile["host"])
            raw_port = pidfile["port"]
            if isinstance(raw_port, bool):
                raise ValueError("boolean port")
            port = int(raw_port)
            if not host or not 1 <= port <= 65535:
                raise ValueError("invalid endpoint")
            return http_url(host, port, MCP_ROUTE), host, port, False
        except (TypeError, ValueError):
            pass

    raw_port = os.environ.get("DAECORE_DAEMON_PORT", "").strip()
    try:
        port = int(raw_port) if raw_port else DEFAULT_DAEMON_PORT
    except ValueError as exc:
        raise ValueError("DAECORE_DAEMON_PORT must be an integer port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("DAECORE_DAEMON_PORT must be between 1 and 65535")
    url = http_url(DEFAULT_DAEMON_HOST, port, MCP_ROUTE)
    return url, DEFAULT_DAEMON_HOST, port, False


def _resolve_daemon_url() -> tuple[str, str, int, bool]:
    return resolve_daemon_url(daecore_home())


def tcp_alive(host: str, port: int, timeout: float = 2.0) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def read_daemon_health(
    host: str,
    port: int,
    timeout: float = 1.0,
    *,
    secret: str | None = None,
) -> dict | None:
    """Read the health document, native-free.

    Without ``secret`` the daemon serves the public identity tier only; with
    the current run's attach secret a ticket is minted first and the full
    document is served. A listener that fails the challenge yields ``None``.
    """
    headers = None
    if secret:
        headers = credential_header(host, port, secret, timeout=max(0.1, timeout))
        if headers is None:
            return None
    request = _build_request(
        http_url(host, port, HEALTH_ROUTE), headers=headers, method='GET',
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout)) as response:  # noqa: S310
            if int(response.status) != 200:
                return None
            payload = json.loads(response.read(65_536).decode('utf-8'))
    except (OSError, UnicodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def health_identifies_daecore(payload: dict | None) -> bool:
    """Whether a ``/health`` document names a Daecore daemon.

    Identity is a non-empty ``version``, a ``drain`` object, and a positive
    integer ``pid``; callers compare that pid with the pidfile before trusting
    the listener.
    """
    if not isinstance(payload, dict):
        return False
    raw_pid = payload.get('pid')
    return (
        isinstance(payload.get('version'), str)
        and bool(payload.get('version'))
        and isinstance(payload.get('drain'), dict)
        and not isinstance(raw_pid, bool)
        and isinstance(raw_pid, int)
        and raw_pid > 0
    )


def _local_daemon_identity(host: str, port: int) -> bool:
    """Prove the local listener and pidfile describe one Daecore process."""
    health = read_daemon_health(host, port)
    if not health_identifies_daecore(health):
        return False
    record = _read_pidfile_record()
    if record is None or record.get('kind') not in {'current', 'legacy'}:
        return False
    fields = record.get('fields')
    if not isinstance(fields, dict):
        return False
    raw_pid = fields.get('pid')
    if (
        isinstance(raw_pid, bool)
        or not isinstance(raw_pid, int)
        or raw_pid <= 0
        or health.get('pid') != raw_pid
    ):
        return False
    if 'host' in fields or 'port' in fields:
        try:
            published_host = str(fields['host'])
            raw_port = fields['port']
            if isinstance(raw_port, bool):
                return False
            published_port = int(raw_port)
        except (KeyError, TypeError, ValueError):
            return False
        if not _same_daemon_endpoint(
            host, port, published_host, published_port,
        ):
            return False
    return True


def _wait_local_daemon_identity(
    host: str,
    port: int,
    timeout: float,
    *,
    process=None,
) -> bool:
    """Wait for health + pidfile publication, never for model readiness."""
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        if _local_daemon_identity(host, port):
            return True
        if process is not None and process.poll() is not None:
            return False
        time.sleep(0.1)
    return _local_daemon_identity(host, port)


def _same_daemon_endpoint(
    requested_host: str,
    requested_port: int,
    published_host: str,
    published_port: int,
) -> bool:
    """Whether two endpoint spellings name the same published loopback bind.

    The attach token belongs to exactly the host/port in the pidfile. Never
    send it to an explicit foreign URL. The only spelling equivalence accepted
    without DNS is the fixed loopback set the daemon itself permits by default.
    """
    if int(requested_port) != int(published_port):
        return False

    def _host(value: str) -> str:
        return str(value).strip().strip('[]').rstrip('.').casefold()

    requested = _host(requested_host)
    published = _host(published_host)
    if requested == published:
        return True
    loopback = {'localhost', '127.0.0.1', '::1'}
    return requested in loopback and published in loopback


def _usable_attach_token(value) -> bool:
    """Whether a pidfile value is safe to place in an HTTP header."""
    if not isinstance(value, str) or not value:
        return False
    try:
        value.encode('ascii')
    except UnicodeEncodeError:
        return False
    return True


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
        record = _read_pidfile_record()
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
            except (KeyError, TypeError, ValueError):
                return None
            if (
                not published_host.strip()
                or not 1 <= published_port <= 65535
                or not _same_daemon_endpoint(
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
        if not _usable_attach_token(token):
            if record is not None and record["state"] == PIDFILE_STATE_SHUTDOWN_INCOMPLETE:
                # An interrupted-shutdown marker never gains an attach token;
                # waiting cannot help.
                return None
            # Cold spawn: the pidfile (and its token) appear moments after
            # the port binds — keep waiting. But a daemon that is ALREADY
            # serving while no usable token exists (foreign-home explicit
            # URL, a recovery record without a token) can never
            # authenticate: give it a short grace, then proceed.
            if tcp_alive(host, port, timeout=0.4):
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
        health = read_daemon_health(
            target_host,
            target_port,
            timeout=min(1.0, max(0.1, remaining)),
        )
        if not health_identifies_daecore(health) or health.get("pid") != raw_pid:
            # The pidfile may have outlived its daemon and the port may now
            # belong to another service. Never disclose the bearer token on
            # endpoint occupancy alone. A transient health miss is retried
            # within the caller's existing readiness budget.
            time.sleep(min(0.2, max(0.0, remaining)))
            continue
        credential = credential_header(
            target_host, target_port, token, timeout=min(2.0, max(0.1, remaining)),
        )
        if credential is None:
            # Health named this pidfile's PID but the listener could not
            # prove the secret: not a daemon this relay may wait on.
            return None
        request = _build_request(
            http_url(target_host, target_port, ATTACH_ROUTE_READY),
            data=json.dumps({"wait_sec": min(55.0, remaining)}).encode("utf-8"),
            headers={"Content-Type": "application/json", **credential},
            method="POST",
        )
        try:
            with urlopen(request, timeout=min(58.0, remaining + 3.0)) as response:  # noqa: S310 - localhost daemon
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
                    and refusal.get("error") == DRAIN_REFUSAL_ERROR
                ):
                    # This daemon cannot become ready again. The caller will
                    # re-resolve after the replacement/final-detach boundary;
                    # do not hammer a known draining process for the rest of
                    # the readiness budget.
                    return None
                if (
                    isinstance(refusal, dict)
                    and refusal.get("kind") == LIFECYCLE_MAINTENANCE_KIND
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
            print(
                f"{label}: daemon readiness failed ({detail}); run `{repair}`.",
                file=sys.stderr,
            )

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


def _attachment_credentials(
    host: str,
    port: int,
    *,
    states: tuple[str, ...] = (PIDFILE_STATE_RUNNING,),
) -> tuple[str, int, str] | None:
    """Return credentials only for the daemon named by one pidfile snapshot.

    A stale pidfile plus a newly occupied port is not identity. Verify the
    listener's health PID against the PID from this same document before any
    ticket derived from the secret can leave the relay. ``states`` is the set
    of pidfile states the caller accepts: leases need a running daemon, while
    frame credentials also cover a draining one.
    """
    record = _read_pidfile_record()
    if (
        record is None
        or record.get("kind") != "current"
        or record.get("state") not in states
    ):
        return None
    fields = record.get("fields")
    if not isinstance(fields, dict):
        return None
    try:
        published_host = str(fields["host"])
        raw_port = fields["port"]
        if isinstance(raw_port, bool):
            raise ValueError("boolean port")
        published_port = int(raw_port)
    except (KeyError, TypeError, ValueError):
        return None
    token = fields.get("attach_token")
    if (
        not published_host.strip()
        or not 1 <= published_port <= 65535
        or not _same_daemon_endpoint(host, port, published_host, published_port)
        or not _usable_attach_token(token)
    ):
        return None
    raw_pid = fields.get("pid")
    if isinstance(raw_pid, bool) or not isinstance(raw_pid, int) or raw_pid <= 0:
        return None
    health = read_daemon_health(published_host, published_port)
    if not health_identifies_daecore(health) or health.get("pid") != raw_pid:
        return None
    return published_host, published_port, token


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

    credential = credential_header(host, port, token, timeout=max(0.1, timeout))
    if credential is None:
        # The listener did not prove it holds this run's secret; nothing
        # derived from the secret is sent. Status 0 is a transport-level
        # failure the lease machinery already treats as "not renewed".
        return 0, {"error": "daemon identity unproven"}
    request = _build_request(
        http_url(host, port, path),
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    try:
        with urlopen(request, timeout=max(0.1, timeout)) as response:  # noqa: S310 - localhost daemon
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
    """

    def __init__(
        self,
        host: str,
        port: int,
        spawn_timeout: float,
        *,
        allow_spawn: bool = True,
    ) -> None:
        self._host = host
        self._port = port
        self._spawn_timeout = spawn_timeout
        self._allow_spawn = bool(allow_spawn)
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
                ATTACH_ROUTE_RELEASE,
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
        print(
            "daecore relay: automatic daemon restart stopped after its "
            "bounded recovery attempts; run `daecore restart`, then "
            "restart the MCP connection.",
            file=sys.stderr,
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
        if tcp_alive(self._host, self._port, timeout=0.4):
            return
        if (
            _native_lifecycle_disabled()
            or _update_in_progress()
        ):
            return
        if self._spawn_attempts >= _ATTACH_SPAWN_ATTEMPT_LIMIT:
            self._report_spawn_give_up()
            return
        now = time.monotonic()
        if self._spawn_budget_started_at is None:
            self._spawn_budget_started_at = now
        remaining = self._spawn_budget_sec - (now - self._spawn_budget_started_at)
        if remaining <= 0:
            self._report_spawn_give_up()
            return
        self._spawn_attempts += 1
        started = _maybe_spawn_daemon(
            self._host,
            self._port,
            min(self._spawn_timeout, remaining),
        )
        elapsed = time.monotonic() - self._spawn_budget_started_at
        if not started and (
            self._spawn_attempts >= _ATTACH_SPAWN_ATTEMPT_LIMIT
            or elapsed >= self._spawn_budget_sec
        ):
            self._report_spawn_give_up()

    def _run(self) -> None:
        retry_delay = 0.5
        while not self._stop.is_set():
            credentials = _attachment_credentials(self._host, self._port)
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
                    ATTACH_ROUTE_ACQUIRE,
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
                        ATTACH_ROUTE_RELEASE,
                        token,
                        {"attachment_id": attachment_id},
                        timeout=_ATTACH_RELEASE_TIMEOUT_SEC,
                    )
                except (OSError, ValueError):
                    pass
                return
            self._reset_spawn_budget()

            expires = payload.get("expires_in_sec")
            try:
                renew_after = max(1.0, min(30.0, float(expires) / 3.0))
            except (TypeError, ValueError):
                renew_after = 30.0
            while not self._stop.wait(renew_after):
                current = _attachment_credentials(self._host, self._port)
                if current is None or current != (attach_host, attach_port, token):
                    break
                try:
                    renew_status, renewed = _post_attachment(
                        attach_host,
                        attach_port,
                        ATTACH_ROUTE_RENEW,
                        token,
                        {"attachment_id": attachment_id},
                        timeout=_ATTACH_CONTROL_TIMEOUT_SEC,
                    )
                except (OSError, ValueError):
                    break
                if renew_status != 200:
                    break
                try:
                    renew_after = max(
                        1.0,
                        min(30.0, float(renewed.get("expires_in_sec")) / 3.0),
                    )
                except (TypeError, ValueError):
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
    > default`` (``tool_runtime._resolve_timeout_seconds``). The relay cannot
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
    pidfile = _read_pidfile()
    if pidfile is not None:
        recorded = pidfile.get("tool_timeout_sec")
        if recorded is not None:
            try:
                return float(recorded)
            except (TypeError, ValueError):
                pass
    return _env_float("DAECORE_MCP_TOOL_TIMEOUT_SEC", _DEFAULT_TOOL_TIMEOUT_SEC)


_DISABLED_TIMEOUT_READ_SEC = 90.0


def _read_timeout_from_pidfile() -> float:
    """Compute the relay's HTTP read timeout from the daemon's effective per-tool
    timeout (pidfile/env, via _resolve_tool_timeout) plus the buffer.

    Re-readable on demand so the reconnect path can refresh it after a daemon
    swap: the relay is built to OUTLIVE ``daecore update``, and a swap can change
    mcp.tool_timeout_sec. Resolving once at startup would leave the surviving
    relay racing a daemon that now enforces a LARGER cap (the very Finding-1
    divergence, re-surfaced across the swap). The reconnect path therefore
    re-reads the now-current pidfile value here.

    A non-positive effective timeout means the daemon enforces no per-tool cap;
    the relay then uses a fixed generous read timeout rather than blocking
    unbounded on a single POST.
    """
    tool_timeout = _resolve_tool_timeout()
    if tool_timeout > 0:
        return tool_timeout + _READ_TIMEOUT_BUFFER_SEC
    return _DISABLED_TIMEOUT_READ_SEC


# --------------------------------------------------------------------------- #
# stdlib SSE / JSON-RPC POST transport.
# --------------------------------------------------------------------------- #

class _SessionTerminated(Exception):
    """The daemon answered a POST with HTTP 404 -> the session id is stale
    (the daemon was likely replaced by ``daecore update``)."""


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

    def __init__(self, frames: list[dict], session_id: str | None) -> None:
        super().__init__("transport authentication refused")
        self.frames = frames
        self.session_id = session_id


# Attach secret per daemon endpoint. Filled from one proved pidfile snapshot
# (``_attachment_credentials`` binds the health PID to the document) and
# forgotten on a typed 401 so the next frame re-reads the pidfile once. A
# draining daemon still answers its drain gate only to an authenticated
# frame, so the secret resolves for ``draining`` records too; lease
# acquisition keeps its ``running``-only rule.
_SECRET_CACHE: dict[tuple[str, int], str] = {}
_SECRET_STATES = (PIDFILE_STATE_RUNNING, PIDFILE_STATE_DRAINING)
# Endpoints the operator named explicitly (``DAECORE_DAEMON_URL`` or a
# caller-supplied URL). Such an endpoint is an operator decision the relay
# connects to and observes without local identity proof; when no local secret
# describes it, frames go bare and a gate on the far side answers with its
# typed refusal. The default endpoint never appears here: content for it
# leaves only behind a proved secret.
_EXPLICIT_URLS: set[str] = set()


def daemon_secret_for(host: str, port: int) -> str | None:
    """The attach secret for the running or draining daemon proven at ``host:port``.

    First-party control callers (replace, maintenance fence, retrieval) mint
    their tickets from this; it applies the same pidfile-to-health identity
    proof the relay applies before any credential leaves the process.
    """
    credentials = _attachment_credentials(host, port, states=_SECRET_STATES)
    return None if credentials is None else credentials[2]


def _secret_credential(host: str, port: int) -> str | None:
    key = (host, port)
    secret = _SECRET_CACHE.get(key)
    if secret is None:
        credentials = _attachment_credentials(host, port, states=_SECRET_STATES)
        if credentials is None:
            return None
        secret = credentials[2]
        _SECRET_CACHE[key] = secret
    return secret


def _forget_secret(host: str, port: int) -> None:
    _SECRET_CACHE.pop((host, port), None)


def _post_jsonrpc(
    url: str,
    payload: dict,
    *,
    session_id: str | None,
    timeout: float,
    era: str = _ERA_LEGACY,
    explicit: bool | None = None,
) -> tuple[list[dict], str | None]:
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
        host, port = parse_host_port(url)
    except ValueError:
        raise _DaemonUnreachable("daemon endpoint unparseable", never_sent=True) from None
    if explicit is None:
        explicit = url in _EXPLICIT_URLS

    def _send(secret: str | None) -> tuple[list[dict], str | None]:
        headers = _era_headers(payload, session_id=session_id, era=era)
        if secret is not None:
            ticket, reason = acquire_ticket_detail(host, port, secret, timeout=min(timeout, 5.0))
            if ticket is None:
                raise _Unproven(reason)
            headers.update(ticket_header(ticket))
        return _post_jsonrpc_once(
            url, payload, session_id=session_id, timeout=timeout, era=era,
            headers=headers,
        )

    def _fresh_secret(previous: str) -> str | None:
        _forget_secret(host, port)
        fresh = _secret_credential(host, port)
        return fresh if fresh and fresh != previous else None

    secret = _secret_credential(host, port)
    if secret is None:
        if not explicit:
            raise _DaemonUnreachable("daemon identity unproven", never_sent=True)
        try:
            return _send(None)
        except _Unauthenticated as refused:
            return refused.frames, refused.session_id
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
        _forget_secret(host, port)
        fresh = _secret_credential(host, port)
        if fresh is None:
            return refused.frames, refused.session_id
        try:
            return _send(fresh)
        except _Unauthenticated as again:
            return again.frames, again.session_id
        except _Unproven as again:
            raise _DaemonUnreachable(
                f"daemon identity unproven ({again.reason})", never_sent=True,
            ) from again


def _era_headers(payload: dict, *, session_id: str | None, era: str) -> dict:
    """Era-correct HTTP headers for one JSON-RPC POST.

    Modern (2026-07-28): the SDK era-routes on ``MCP-Protocol-Version`` and
    the spec requires ``Mcp-Method`` (+ ``Mcp-Name`` for named calls); no
    session header exists in that era. Legacy: ``Mcp-Session-Id`` affinity.
    A value that cannot ride a header is skipped (the daemon then rejects the
    request with a structured error frame instead of the relay crashing in
    ``http.client``); ``_forward_request_modern`` pre-empts that case with an
    invalid-params answer before the POST.
    """
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if era == _ERA_MODERN:
        headers["MCP-Protocol-Version"] = _MODERN_MCP_PROTOCOL_VERSION
        method = payload.get("method")
        if isinstance(method, str) and method and _header_value_safe(method):
            headers["Mcp-Method"] = method
        params = payload.get("params")
        name_key = _NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
        name = params.get(name_key) if name_key and isinstance(params, dict) else None
        if isinstance(name, str) and name and _header_value_safe(name):
            headers["Mcp-Name"] = name
    elif session_id:
        headers["Mcp-Session-Id"] = session_id
    return headers


def _post_jsonrpc_once(
    url: str,
    payload: dict,
    *,
    session_id: str | None,
    timeout: float,
    era: str = _ERA_LEGACY,
    headers: dict,
) -> tuple[list[dict], str | None]:
    """POST one JSON-RPC frame; return ``(response_frames, session_id)``.

    ``headers`` is the complete envelope (era headers plus any credential);
    a typed 401 raises ``_Unauthenticated`` for ``_post_jsonrpc`` to settle.

    ``response_frames`` is the list of JSON-RPC objects the daemon returned for
    this request (empty for a notification, which the daemon answers 202 with no
    body). ``era`` selects the header envelope (legacy session affinity vs the
    2026 sessionless headers) and the meaning of HTTP 404: legacy 404 is a
    terminated session (``_SessionTerminated``); modern 404 is the SDK's
    METHOD_NOT_FOUND status and carries a JSON-RPC error body, which is
    delivered like any other answer -- only a BODYLESS modern 404 (the endpoint
    changed shape, e.g. swapped to a legacy daemon) raises
    ``_SessionTerminated``. ``_DaemonUnreachable`` on a transport failure.
    """
    from urllib.error import HTTPError

    data = json.dumps(payload).encode("utf-8")
    request = _build_request(url, data=data, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            status = response.status
            new_session = response.headers.get("Mcp-Session-Id") or session_id
            content_type = response.headers.get("Content-Type", "")
            raw = response.read()
    except HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            body = ""
        error_frames = _parse_response_body(body, exc.headers.get("Content-Type", ""))
        if exc.code == 404:
            if era == _ERA_MODERN and error_frames:
                # METHOD_NOT_FOUND in the sessionless era: the daemon's real
                # answer for a method the 2026 surface does not define.
                return error_frames, session_id
            raise _SessionTerminated() from exc
        if exc.code == 503:
            refusal = None
            try:
                refusal = json.loads(body)
            except ValueError:
                refusal = None
            if isinstance(refusal, dict) and refusal.get("error") == DRAIN_REFUSAL_ERROR:
                # The drain gate refused BEFORE dispatch, so the tool provably
                # never ran — the same non-execution proof as a refused
                # connection. Route into unreachable recovery as never-sent
                # AND draining: recovery first waits for the draining daemon
                # to release the port (a draining listener still accepts TCP,
                # so a plain aliveness probe would skip the respawn), then
                # delivers the frame exactly once to the successor.
                raise _DaemonUnreachable(
                    DRAIN_REFUSAL_ERROR, never_sent=True, draining=True,
                ) from exc
            if (
                isinstance(refusal, dict)
                and refusal.get("kind") == LIFECYCLE_MAINTENANCE_KIND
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
            if is_unauthenticated_refusal(refusal):
                # The authentication gate refused BEFORE dispatch: provable
                # non-execution, so the caller may resend once with a fresh
                # credential. The frames are the daemon's typed reconnect
                # error, delivered to the host when no resend is possible.
                raise _Unauthenticated(error_frames, session_id) from exc
        # Other HTTP errors still carry a JSON-RPC body in many cases; surface
        # the frames so an error reply reaches the host instead of a silent stall.
        return error_frames, session_id
    except OSError as exc:
        raise _DaemonUnreachable(
            str(exc), never_sent=_is_connection_refused(exc),
        ) from exc

    if status == 202:
        # Accepted notification / response with no body.
        return [], new_session
    body_text = raw.decode("utf-8", errors="replace")
    return _parse_response_body(body_text, content_type), new_session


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

    The host runs the MCP ``initialize`` handshake once; a replacement daemon
    knows nothing about that session, so the relay captures the handshake and
    replays it to acquire a fresh ``Mcp-Session-Id``. Pending requests are
    tracked so a mid-swap call is replayed (protocol reads) or failed honestly
    (``tools/call`` writes), without importing the native-backed MCP SDK.
    """

    def __init__(self) -> None:
        self.initialize_request: dict | None = None
        self.initialized_notification: dict | None = None
        # request id -> the original request frame (for replay / fail-back).
        self.pending: dict = {}

    def observe_downstream(self, frame: dict) -> None:
        """Record a host->daemon frame for cross-reconnect replay."""
        method = _frame_method(frame)
        if _is_request(frame):
            self.pending[_frame_id(frame)] = frame
            if method == "initialize":
                self.initialize_request = frame
        elif method == "notifications/initialized":
            self.initialized_notification = frame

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


# Counts every relay-authored retry-me settle. The pump is single-threaded,
# so run_relay compares this around one frame to distinguish "returned
# without raising" from "demonstrably delivered" — a frame the relay failed
# back to the host must never close an outage episode as recovered.
_RETRY_ME_COUNT = 0


def _retry_me_error(request_id) -> dict:
    """A JSON-RPC error telling the host to retry a write that a daemon swap
    left unconfirmed, or to enable an installation deliberately disabled."""
    global _RETRY_ME_COUNT
    _RETRY_ME_COUNT += 1
    if _native_lifecycle_state() == "disabled":
        message = (
            "Daecore is disabled; tool calls are fenced until the operator "
            "runs `daecore enable`."
        )
    else:
        message = (
            "daecore daemon was slow or unreachable; the call is "
            "unconfirmed -- retry it"
        )
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32000, "message": message},
    }


def _list_changed_notification() -> dict:
    """Nudge the host to re-list tools after a daemon swap (the new daemon may
    expose a different surface)."""
    return {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}


# --------------------------------------------------------------------------- #
# stdio framing.
# --------------------------------------------------------------------------- #

def _write_frame(out, frame: dict) -> None:
    """Write one JSON-RPC frame to the host over stdio (newline-delimited JSON,
    the MCP stdio transport framing)."""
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
    *,
    url: str,
    session: dict,
    era: str | None = None,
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
        # Strip BEFORE the write: the token must never reach the host, and
        # this is the single funnel every response frame passes through.
        acknowledgement = _strip_receipt(response)
        _write_frame(out, response)
        if acknowledgement is not None:
            # Queue only after `_write_frame` completed (it flushes stdout).
            _queue_receipt(*acknowledgement)
        state.settle(_frame_id(response))
        if not answered and _frame_id(response) == rid:
            answered = True
    if not answered:
        state.settle(rid)
        _write_frame(out, _retry_me_error(rid))
    # Same-turn acknowledgement: the response is already flushed, so the
    # final recall in a conversation no longer depends on a later request.
    _flush_receipts(url, session, state, era=era)


def _stamp_transport_meta(
    frame: dict,
    cwd: str | None = _LAUNCH_CWD,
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
    if not _is_request(frame) or (not cwd and not episode):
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
        meta[CWD_META_KEY] = cwd
    if episode:
        meta[EPISODE_META_KEY] = episode
    return frame


def _client_identity_from_state(state: _RelayState) -> tuple[dict, dict]:
    """The (clientInfo, clientCapabilities) pair for modern ``_meta`` stamps.

    Sourced from the host's captured initialize so the daemon sees the true
    runtime; a synthesized relay identity covers frames sent before any
    handshake was observed (the era probe, a cold re-attach).
    """
    init = state.initialize_request if state is not None else None
    params = init.get("params") if isinstance(init, dict) else None
    info = params.get("clientInfo") if isinstance(params, dict) else None
    caps = params.get("capabilities") if isinstance(params, dict) else None
    if not isinstance(info, dict):
        info = {"name": "daecore-relay", "version": str(RELAY_PROTOCOL_VERSION)}
    if not isinstance(caps, dict):
        caps = {}
    return info, caps


def _stamp_modern_meta(frame: dict, state: _RelayState) -> dict:
    """Stamp the 2026-era request envelope into ``params._meta``.

    Version, client identity, and capabilities ride ``_meta`` per request in
    the sessionless era (``io.modelcontextprotocol/*`` keys). ``setdefault``
    so a host that someday speaks 2026 natively wins. Requests only.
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
        "io.modelcontextprotocol/protocolVersion", _MODERN_MCP_PROTOCOL_VERSION,
    )
    info, caps = _client_identity_from_state(state)
    meta.setdefault("io.modelcontextprotocol/clientInfo", info)
    meta.setdefault("io.modelcontextprotocol/clientCapabilities", caps)
    return frame


# --------------------------------------------------------------------------- #
# Reconnect.
# --------------------------------------------------------------------------- #

def _probe_era(url: str, state: _RelayState, session: dict) -> None:
    """Resolve the daemon's era once per attachment/generation.

    ``server/discover`` doubles as the probe and the capability cache: a
    modern daemon answers it sessionless (SDK era-routing on the version
    header); anything else — legacy daemon, error frame, terminated, HTTP
    error — degrades to the legacy handshake path. ``DAECORE_RELAY_ERA``
    pins either era; forced-modern stays modern even when the probe fails so
    an operator surfaces the real error instead of a silent fallback.
    """
    override = _relay_era_override()
    if override == _ERA_LEGACY:
        session["era"] = _ERA_LEGACY
        session["discover"] = None
        return
    seq = int(session.get("discover_seq", 0))
    session["discover_seq"] = seq + 1
    frame = {
        "jsonrpc": "2.0",
        "id": f"{_DISCOVER_ID_PREFIX}{seq}",
        "method": "server/discover",
        "params": {},
    }
    _stamp_modern_meta(frame, state)
    _stamp_transport_meta(frame)
    try:
        frames, _sid = _post_jsonrpc(
            url, frame, session_id=None, timeout=session["timeout"],
            era=_ERA_MODERN,
        )
    except (_SessionTerminated, _DaemonUnreachable):
        session["era"] = _ERA_MODERN if override == _ERA_MODERN else _ERA_LEGACY
        session["discover"] = None
        return
    result = next(
        (f.get("result") for f in frames
         if _frame_id(f) == frame["id"] and isinstance(f.get("result"), dict)),
        None,
    )
    if result is not None:
        session["era"] = _ERA_MODERN
        session["discover"] = result
    elif override == _ERA_MODERN:
        session["era"] = _ERA_MODERN
        session["discover"] = None
    else:
        session["era"] = _ERA_LEGACY
        session["discover"] = None


def _reinitialize(
    url: str, state: _RelayState, timeout: float,
) -> tuple[str | None, dict | None]:
    """Replay the captured initialize against the (possibly new) daemon to get a
    fresh session id. Returns ``(session_id, init_response_frame)``.

    The init request is sent under its ORIGINAL host id so the daemon's reply id
    matches what the host expects if its own handshake died unanswered. Raises
    ``_DaemonUnreachable`` if the daemon cannot be reached.
    """
    if state.initialize_request is None:
        return None, None
    frames, session_id = _post_jsonrpc(
        url, state.initialize_request, session_id=None, timeout=timeout,
    )
    init_response = next(
        (f for f in frames if _frame_id(f) == _frame_id(state.initialize_request)),
        None,
    )
    if state.initialized_notification is not None and session_id:
        # Best-effort: re-send notifications/initialized so the daemon promotes
        # the session out of the initializing state.
        try:
            _post_jsonrpc(
                url, state.initialized_notification,
                session_id=session_id, timeout=timeout,
            )
        except (_SessionTerminated, _DaemonUnreachable):
            pass
    return session_id, init_response


def _initialize_result_from_discover(discover: dict | None, host_init: dict | None) -> dict:
    """Translate a cached ``server/discover`` result into the legacy
    ``InitializeResult`` the stdio host expects.

    The host keeps its own era: ``protocolVersion`` echoes what it asked for.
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


def _reattach(url: str, state: _RelayState, session: dict) -> tuple[str | None, dict | None]:
    """Era-aware (re)attachment to a possibly new daemon.

    Probes the era first (a swap may upgrade OR downgrade the daemon), then:
    modern -> refresh the discover cache and synthesize the init answer for a
    died-mid-handshake host (no upstream handshake exists to replay);
    legacy -> the existing captured-initialize replay. Returns
    ``(session_id, init_response_frame)`` -- the ``_reinitialize`` contract.
    A modern attachment with NO discover cache (forced-modern against an
    unreachable/legacy endpoint) synthesizes nothing: a fabricated handshake
    would hide the failure and strip the server's real capabilities and
    instructions for the whole session.
    """
    _probe_era(url, state, session)
    # The probe attached to whatever daemon answers NOW; record its generation
    # so swap detection compares against THIS attachment. (Modern attachments
    # return session_id=None below, which _set_session_id deliberately leaves
    # out of generation bookkeeping.)
    session["daemon_generation"] = _daemon_generation_from_pidfile(url)
    if session.get("era") == _ERA_MODERN:
        init_response = None
        if (state.initialize_request is not None
                and session.get("discover") is not None):
            init_response = {
                "jsonrpc": "2.0",
                "id": _frame_id(state.initialize_request),
                "result": _initialize_result_from_discover(
                    session.get("discover"), state.initialize_request,
                ),
            }
        return None, init_response
    return _reinitialize(url, state, session["timeout"])


def _refresh_session_timeout(session: dict) -> None:
    """Re-resolve the relay read timeout from the (now-current) pidfile after a
    daemon swap, unless the caller pinned an explicit timeout.

    The relay survives ``daecore update``; a swapped daemon may enforce a
    DIFFERENT effective tool timeout (e.g. the operator raised
    mcp.tool_timeout_sec in the same update). Without this re-read the surviving
    relay would keep its startup-cached timeout and race the new, slower daemon
    -- the Finding-1 divergence re-surfacing across exactly the swap the relay is
    built to span. Tests pass an explicit timeout, which this leaves untouched.
    """
    if session.get("explicit_timeout"):
        return
    session["timeout"] = _read_timeout_from_pidfile()


def _set_session_id(session: dict, url: str, session_id: str | None) -> None:
    """Update legacy session affinity and remember the daemon generation behind it.

    ``session_id`` is None for every modern-era attachment (the 2026 era has no
    session): generation bookkeeping for those is owned by the attach paths
    (``_preflight_attach`` / ``_reattach``), so a None here must NOT clear the
    just-recorded generation -- wiping it would blind swap detection for the
    next frame.
    """
    old_session_id = session.get("id")
    session["id"] = session_id
    if session_id is None:
        return
    if session_id != old_session_id or session.get("daemon_generation") is None:
        session["daemon_generation"] = _daemon_generation_from_pidfile(url)


def _preflight_attach(
    url: str,
    frame: dict,
    state: _RelayState,
    session: dict,
    out,
) -> None:
    """Resolve the era on first use and refresh a stale attachment.

    Runs BEFORE the frame is posted, so there is no at-most-once replay risk.
    First frame of a relay lifetime: probe the era. Pidfile-generation change:
    re-probe (the swapped daemon may speak a DIFFERENT era, including a
    downgrade) and, in the legacy era, re-handshake; either way nudge a tool
    re-list so the host reconciles a possibly different surface.
    """
    if session.get("era") is None:
        _probe_era(url, state, session)
        session["daemon_generation"] = _daemon_generation_from_pidfile(url)
        return
    current = _daemon_generation_from_pidfile(url)
    recorded = session.get("daemon_generation")
    if recorded is None:
        session["daemon_generation"] = current
        return
    if current is None or current == recorded:
        return
    session["daemon_generation"] = current
    method = _frame_method(frame)
    if method is None or method == "initialize":
        session["era"] = None
        _probe_era(url, state, session)
        return
    session_id, _init_response = _reattach(url, state, session)
    _set_session_id(session, url, session_id)
    _refresh_session_timeout(session)
    _write_frame(out, _list_changed_notification())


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
    timeout: float,
) -> None:
    """Forward one host frame to the daemon and relay responses to the host.

    ``session`` is a 1-key mutable dict ``{"id": <session_id or None>}`` so the
    reconnect path can rotate the session id in place. On a stale-session 404 the
    relay re-initializes once and retries the original frame under the new
    session; a ``tools/call`` is NOT auto-retried (it fails back to the host).
    If the pidfile already proves a generation change before this frame is
    posted, the relay re-handshakes first so this frame is sent only once under
    a fresh session.
    """
    # Stamp transport meta (cwd + episode) BEFORE observe_downstream records
    # the frame, so both ride along on the reconnect replay too
    # (observe_downstream stores the same dict reference into state.pending /
    # initialize_request).
    if _refuse_host_ack(out, state, frame):
        return
    _stamp_transport_meta(frame)
    state.observe_downstream(frame)
    is_notification = _is_notification(frame)
    _preflight_attach(url, frame, state, session, out)
    if session.get("era") == _ERA_MODERN:
        _forward_request_modern(url, frame, state, session, out)
        return
    # Oldest receipt first, on the connection that delivered it, before this
    # frame occupies the session. Never inside _deliver_responses: an ack
    # must not sit between a response and the host that is waiting for it.
    _flush_receipts(url, session, state, era=_ERA_LEGACY)
    try:
        frames, new_session = _post_jsonrpc(
            url, frame, session_id=session["id"], timeout=session["timeout"],
        )
    except _SessionTerminated:
        session_id, init_response = _reinitialize(url, state, timeout)
        _set_session_id(session, url, session_id)
        # The daemon may have been swapped (its terminated-session 404 is the
        # update signal); re-read its possibly-changed effective tool timeout.
        _refresh_session_timeout(session)
        _resume_after_reconnect(out, state, init_response)
        if is_notification:
            return
        if not _RelayState.is_replay_safe(frame):
            # tools/call: already failed back by _resume_after_reconnect.
            return
        # Protocol read: retry once under the fresh session (at the refreshed
        # read timeout, so a swapped slower daemon isn't tripped on the retry).
        try:
            frames, new_session = _post_jsonrpc(
                url, frame, session_id=session["id"], timeout=session["timeout"],
            )
            _set_session_id(session, url, new_session)
        except (_SessionTerminated, _DaemonUnreachable):
            request_id = _frame_id(frame)
            if request_id is not None:
                state.settle(request_id)
                _write_frame(out, _retry_me_error(request_id))
            return
    else:
        _set_session_id(session, url, new_session)

    _deliver_responses(
        out, state, frame, frames, url=url, session=session, era=_ERA_LEGACY,
    )


def _forward_request_modern(
    url: str,
    frame: dict,
    state: _RelayState,
    session: dict,
    out,
) -> None:
    """Forward one host frame under the 2026 sessionless era.

    Era translation happens here: ``initialize`` is answered locally from the
    cached ``server/discover`` result (the modern era has no handshake to
    forward) -- or failed back with retry-me when no discover result exists,
    so a forced-modern start against an unreachable daemon surfaces instead
    of fabricating a handshake. ``ping`` is answered locally (the 2026
    surface does not define it; the daemon would answer METHOD_NOT_FOUND).
    ALL notifications are dropped: the 2026 protocol defines no
    client->server notifications over HTTP, so POSTing one only draws a
    malformed-request ``id: null`` error frame the host never asked for --
    and the daemon has no cancellation handling for ``notifications/cancelled``
    either way. Everything else posts with the modern envelope and no session
    affinity. ``_DaemonUnreachable`` propagates unchanged so run_relay's
    recovery path applies.
    """
    method = _frame_method(frame)
    if method == "initialize":
        if session.get("discover") is None:
            # Forced-modern start (or a probe that raced a booting daemon):
            # one refresh attempt so the synthesized answer carries real
            # capabilities/instructions when the daemon is reachable.
            _probe_era(url, state, session)
        if session.get("discover") is None:
            _settle_retry(out, state, frame)
            return
        rid = _frame_id(frame)
        state.settle(rid)
        _write_frame(out, {
            "jsonrpc": "2.0", "id": rid,
            "result": _initialize_result_from_discover(
                session.get("discover"), frame,
            ),
        })
        return
    if _is_notification(frame):
        return
    if method == "ping":
        rid = _frame_id(frame)
        state.settle(rid)
        _write_frame(out, {"jsonrpc": "2.0", "id": rid, "result": {}})
        return
    name_key = _NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
    if name_key:
        params = frame.get("params")
        value = params.get(name_key) if isinstance(params, dict) else None
        if isinstance(value, str) and value and not _header_value_safe(value):
            # The value must ride the Mcp-Name header verbatim; an unsendable
            # value can never succeed, so answer honestly instead of letting
            # http.client raise inside the POST and the host loop on retry-me.
            rid = _frame_id(frame)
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
    _stamp_modern_meta(frame, state)
    _flush_receipts(url, session, state, era=_ERA_MODERN)
    try:
        frames, _sid = _post_jsonrpc(
            url, frame, session_id=None,
            timeout=session["timeout"], era=_ERA_MODERN,
        )
    except _SessionTerminated:
        # A BODYLESS 404 in the modern era means the endpoint behind this URL
        # changed shape (e.g. swapped to a legacy daemon) -- a modern daemon's
        # METHOD_NOT_FOUND 404 carries a JSON-RPC body and is delivered as a
        # normal answer by _post_jsonrpc. Re-resolve on the next frame; fail
        # this one back honestly.
        session["era"] = None
        session["discover"] = None
        _settle_retry(out, state, frame)
        return
    _deliver_responses(
        out, state, frame, frames, url=url, session=session, era=_ERA_MODERN,
    )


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
    only fail to bind the in-use port and churn -- and recover by re-handshaking
    against the live daemon.
    """
    request_id = _frame_id(frame)
    if _native_lifecycle_disabled():
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
        return False
    daemon_alive = tcp_alive(host, port)
    if _update_in_progress():
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
        return False
    if draining and daemon_alive:
        # A draining daemon still accepts TCP while it refuses work, so the
        # aliveness probe alone would misread it as "slow, not down", skip
        # the respawn, and bounce the frame off the same refusal. The drain
        # ends with the process exiting (final-detach) or being terminated
        # by its replacer: wait — bounded — for the port to actually drop,
        # then take the ordinary demand-start path so the never-sent frame
        # really is delivered exactly once to the successor.
        drain_deadline = time.monotonic() + min(30.0, max(5.0, spawn_timeout))
        while time.monotonic() < drain_deadline:
            if not tcp_alive(host, port, timeout=0.5):
                break
            time.sleep(0.25)
        daemon_alive = tcp_alive(host, port)
    if daemon_alive and allow_spawn and not _local_daemon_identity(host, port):
        # The locally managed endpoint is not identified by TCP occupancy.
        # A different process can take the old port between daemon death and
        # recovery; never re-handshake or forward an MCP frame to it. Explicit
        # URLs set ``allow_spawn=False`` and remain operator-authorized remote
        # endpoints that cannot be proven through this installation's pidfile.
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
        return False
    if not daemon_alive:
        if not allow_spawn:
            if request_id is not None:
                state.settle(request_id)
                _write_frame(out, _retry_me_error(request_id))
            return False
        if not _maybe_spawn_daemon(host, port, spawn_timeout):
            if request_id is not None:
                state.settle(request_id)
                _write_frame(out, _retry_me_error(request_id))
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
    # blindly replayed. Reinitialize the session so subsequent frames work; replay
    # only protocol reads and tools/call frames whose connection was refused before
    # any POST left the relay.
    try:
        session_id, init_response = _reattach(url, state, session)
        _set_session_id(session, url, session_id)
    except (_SessionTerminated, _DaemonUnreachable):
        # Daemon died in the probe->reinit window. Fail the frame back with
        # retry-me rather than letting the raise escape run_relay's
        # `except _DaemonUnreachable` handler (which does NOT re-catch) and kill
        # the relay pump -> host MCP dead.
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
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
            era = session.get("era") or _ERA_LEGACY
            if era == _ERA_MODERN:
                _stamp_modern_meta(frame, state)
            try:
                frames, new_session = _post_jsonrpc(
                    url, frame,
                    session_id=None if era == _ERA_MODERN else session["id"],
                    timeout=session["timeout"], era=era,
                )
                if era != _ERA_MODERN:
                    _set_session_id(session, url, new_session)
                _deliver_responses(
                    out, state, frame, frames,
                    url=url, session=session, era=era,
                )
                return True
            except (_SessionTerminated, _DaemonUnreachable):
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
        # The reinit already satisfied this handshake; re-POSTing would run a
        # second initialize on the now-initialized session. Forward the reinit's
        # response under the host's original id instead.
        if init_response is not None:
            state.settle(request_id)
            _write_frame(out, init_response)
            return True
        elif request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
        return False
    # Replay-safe protocol read: re-drive in-band under the fresh attachment.
    era = session.get("era") or _ERA_LEGACY
    if era == _ERA_MODERN:
        _stamp_modern_meta(frame, state)
    try:
        frames, new_session = _post_jsonrpc(
            url, frame,
            session_id=None if era == _ERA_MODERN else session["id"],
            timeout=session["timeout"], era=era,
        )
        if era != _ERA_MODERN:
            _set_session_id(session, url, new_session)
        _deliver_responses(
            out, state, frame, frames,
            url=url, session=session, era=era,
        )
        return True
    except (_SessionTerminated, _DaemonUnreachable):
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
    conversation lease and releases it on EOF. Injectable test pumps remain
    request-bounded unless they opt in explicitly. ``allow_spawn=False`` is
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
        resolved_url, resolved_host, resolved_port, resolved_explicit = _resolve_daemon_url()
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
    # The receipt flush runs outside the pump loop's scope (after a response
    # is written, or before a request posts), so its outcome reports reach
    # the same observer through the module.
    global _RECEIPT_OBSERVER
    _RECEIPT_OBSERVER = observer
    # ``timeout`` lives in the mutable session dict so the reconnect path can
    # refresh it after a daemon swap (the relay outlives ``daecore update``, and
    # a swap can change the daemon's effective tool timeout). An explicit caller
    # ``timeout`` (tests) pins it: _explicit_timeout suppresses the swap re-read.
    session: dict = {
        "id": None,
        "timeout": timeout,
        "explicit_timeout": _explicit_timeout,
        "daemon_generation": None,
        # Era state: an env pin seeds it directly; None means auto-probe on
        # the first frame (server/discover doubles as probe + capability cache).
        "era": _relay_era_override(),
        "discover": None,
    }
    # One outage spans every consecutive unreachable episode; it closes only
    # when a later frame demonstrably succeeds end to end, so a respawn that
    # never actually restored service does not report a recovery.
    outage_open = False
    attachment = (
        _ConversationAttachment(
            host, port, spawn_timeout, allow_spawn=allow_spawn,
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
            print(
                f"daecore relay: conversation attachment unavailable ({exc}).",
                file=sys.stderr,
            )
            attachment = None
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
                _forward_request(
                    url, frame, state, session, out_stream, session["timeout"],
                )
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
        _RECEIPT_OBSERVER = None
        if attachment is not None:
            attachment.close()


# --------------------------------------------------------------------------- #
# Daemon spawn (cold start) WITHOUT importing daecore.
# --------------------------------------------------------------------------- #

class UnsafeControlPathError(RuntimeError):
    """The external control path resolves inside a removable Daecore home."""


def validate_external_control_dir(control: Path, removable_homes) -> Path:
    """Resolve ``control`` and refuse it inside any removable home.

    The lifecycle lease, the uninstall journal, and the maintenance intent must
    outlive the home they govern: a control file inside the home would vanish
    with a purge and lose the barrier that refuses the next spawn.
    """
    resolved = control.expanduser().resolve(strict=False)
    for home in removable_homes:
        removable = Path(home).expanduser().resolve(strict=False)
        if resolved == removable or resolved.is_relative_to(removable):
            raise UnsafeControlPathError(
                f'lifecycle control path {resolved} is inside removable '
                f'Daecore home {removable}'
            )
    return resolved


def _external_state_root() -> Path:
    if os.name == 'nt':
        base = os.environ.get('LOCALAPPDATA')
        root = Path(base) if base else Path.home() / 'AppData' / 'Local'
        return root / 'DaecoreControl' / 'control'
    state = os.environ.get('XDG_STATE_HOME')
    root = Path(state) if state else Path.home() / '.local' / 'state'
    return root / 'daecore-control' / 'control'


def lifecycle_control_dir(home: Path) -> Path:
    """Per-user OS-lease directory outside every removable home.

    POSIX prefers ``XDG_RUNTIME_DIR`` so a stale lease cannot outlive a
    reboot; the durable state directory is the fallback.
    """
    if os.name != 'nt':
        runtime = os.environ.get('XDG_RUNTIME_DIR')
        if runtime:
            control = Path(runtime) / 'daecore-control' / 'control'
            return validate_external_control_dir(control, (home,))
    return validate_external_control_dir(_external_state_root(), (home,))


def lifecycle_state_dir(home: Path) -> Path:
    """Durable per-user lifecycle state that survives a POSIX reboot."""
    return validate_external_control_dir(_external_state_root(), (home,))


def lifecycle_lock_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / LIFECYCLE_LOCK_NAME


def uninstall_journal_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / UNINSTALL_JOURNAL_NAME


def maintenance_intent_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / MAINTENANCE_INTENT_NAME


def maintenance_manifest_path(home: Path) -> Path:
    return lifecycle_state_dir(home) / MAINTENANCE_MANIFEST_NAME


def maintenance_refusal(
    *,
    reason: str,
    active: bool = True,
    mode=None,
    operation=None,
    retryable: bool = True,
    owner_pid=None,
    owner_start_identity=None,
    correlation_id=None,
) -> dict:
    """The structured lifecycle refusal every spawner prints as one JSON line.

    A refusal caused by ``daecore disable`` is ``daecore.lifecycle.disabled``;
    every other lease or artifact barrier is ``daecore.lifecycle.maintenance``.
    """
    return {
        'kind': (
            LIFECYCLE_DISABLED_KIND
            if operation == 'disable'
            else LIFECYCLE_MAINTENANCE_KIND
        ),
        'active': active,
        'mode': mode,
        'operation': operation,
        'retryable': retryable,
        'owner_pid': owner_pid,
        'owner_start_identity': owner_start_identity,
        'correlation_id': correlation_id,
        'reason': reason,
    }


def uninstall_recovery_refusal(
    *,
    status: str,
    spawn_allowed: bool,
    reason: str,
    transaction_id=None,
    disposition=None,
    applied: bool = False,
) -> dict:
    """The structured uninstall-journal verdict; only ``pending`` is retryable."""
    return {
        'kind': UNINSTALL_RECOVERY_KIND,
        'status': status,
        'spawn_allowed': spawn_allowed,
        'retryable': status == 'pending',
        'reason': reason,
        'transaction_id': transaction_id,
        'disposition': disposition,
        'applied': applied,
    }


def validate_maintenance_intent(payload) -> str | None:
    """Validate one durable maintenance intent; the first defect, or ``None``.

    The daemon raises the returned text and the relay refuses with it, so both
    readers reject exactly the same documents for exactly the same reason.
    """
    if not isinstance(payload, dict):
        return 'maintenance intent root is not an object'
    if set(payload) != MAINTENANCE_INTENT_KEYS:
        return 'maintenance intent fields do not match the supported schema'
    schema_version = payload['schema_version']
    if type(schema_version) is not int or schema_version != MAINTENANCE_INTENT_SCHEMA_VERSION:
        return 'unsupported maintenance intent schema'
    operation = payload['operation']
    if (
        not is_unicode_scalar_text(operation)
        or not operation.strip()
        or operation != operation.strip()
    ):
        return 'maintenance intent operation is invalid'
    owner_pid = payload['owner_pid']
    if type(owner_pid) is not int or owner_pid <= 0:
        return 'maintenance intent owner PID is invalid'
    owner_start = payload['owner_start_identity']
    if (
        not is_unicode_scalar_text(owner_start)
        or not owner_start.strip()
        or owner_start != owner_start.strip()
    ):
        return 'maintenance intent owner identity is invalid'
    if not is_lower_hex(payload['correlation_id'], 32):
        return 'maintenance intent correlation id is invalid'
    if type(payload['preexisting_user_disabled']) is not bool:
        return 'maintenance intent prior disable state is invalid'
    if parse_time(payload['created_at']) is None:
        return 'maintenance intent creation time is invalid'
    intent_hash = payload['intent_hash']
    if not is_lower_hex(intent_hash, 64):
        return 'maintenance intent hash is invalid'
    fields = {key: payload[key] for key in MAINTENANCE_INTENT_KEYS if key != 'intent_hash'}
    if intent_hash != canonical_sha256(fields):
        return 'maintenance intent hash mismatch'
    return None


def validate_uninstall_journal(payload) -> str | None:
    """Validate one uninstall journal's structure and intent shape.

    Shared by the daemon's reader and the relay's spawn barrier. Product-side
    semantics the relay cannot check -- the frozen key-deletion plan and the
    bundle proof -- stay with the daemon.
    """
    if not isinstance(payload, dict):
        return 'uninstall journal root is not an object'
    if payload.get('schema_version') != UNINSTALL_JOURNAL_SCHEMA_VERSION:
        return 'unsupported uninstall journal schema'
    intent = payload.get('intent')
    if not isinstance(intent, dict):
        return 'uninstall journal intent is missing'
    plan_hash = payload.get('plan_hash')
    if not isinstance(plan_hash, str) or plan_hash != canonical_sha256(intent):
        return 'uninstall journal plan hash mismatch'
    transaction_id = payload.get('transaction_id')
    if not isinstance(transaction_id, str) or not transaction_id:
        return 'uninstall transaction id is invalid'
    phase = payload.get('phase')
    if phase not in UNINSTALL_JOURNAL_PHASES:
        return 'uninstall transaction phase is invalid'
    if not isinstance(payload.get('created_at'), str) or not isinstance(
        payload.get('updated_at'), str,
    ):
        return 'uninstall transaction timestamps are invalid'
    completed = payload.get('completed_steps')
    if not isinstance(completed, list) or not all(
        isinstance(step, str) and step for step in completed
    ):
        return 'uninstall completed-step ledger is invalid'
    disposition = payload.get('disposition')
    if disposition is not None and not isinstance(disposition, str):
        return 'uninstall disposition is invalid'
    last_error = payload.get('last_error')
    if last_error is not None and not isinstance(last_error, str):
        return 'uninstall recovery error is invalid'
    purge = intent.get('purge')
    if not isinstance(purge, bool):
        return 'uninstall journal purge intent is invalid'
    if 'scope' in intent or 'system_removal' in intent:
        return 'current uninstall journal contains retired scope fields'
    store_targets = intent.get('store_targets')
    if not isinstance(store_targets, list):
        return 'uninstall journal store targets are invalid'
    for target in store_targets:
        if not isinstance(target, dict):
            return 'uninstall journal store target is invalid'
        logical = target.get('logical_path')
        physical = target.get('physical_path')
        if (
            not isinstance(logical, str)
            or not logical
            or not isinstance(physical, str)
            or not physical
            or target.get('terminal_state') != 'absent'
            or not Path(physical).is_absolute()
        ):
            return 'uninstall journal store target is invalid'
    if not purge and store_targets:
        return 'non-purge uninstall journal contains destructive store targets'
    system_home = intent.get('system_home')
    if not isinstance(system_home, str) or not Path(system_home).is_absolute():
        return 'uninstall journal system home is invalid'
    key_plan = intent.get('key_deletion')
    bundle_proof = intent.get('bundle_proof')
    if purge:
        if not isinstance(key_plan, dict):
            return 'purge journal lacks its frozen key-deletion plan'
        if bundle_proof is not None:
            return 'purge journal carries a memory-preservation proof'
    else:
        if key_plan is not None:
            return 'non-purge journal contains a key-deletion plan'
        if not isinstance(bundle_proof, dict):
            return 'uninstall journal lacks its bundle-adoption proof'
    if phase == 'prepared':
        if disposition != 'staged' or completed:
            return 'prepared uninstall journal disposition is invalid'
    elif phase in UNINSTALL_RECOVERABLE_PHASES:
        if disposition != 'recovery_required':
            return 'recoverable uninstall journal disposition is invalid'
    elif disposition not in {'rolled_back', 'purged' if purge else 'uninstalled'}:
        return 'completed uninstall journal disposition is inconsistent with intent'
    return None


def _lifecycle_lock_path() -> Path:
    return lifecycle_lock_path(daecore_home())


def _uninstall_journal_path() -> Path:
    return uninstall_journal_path(daecore_home())


def _maintenance_intent_path() -> Path:
    return maintenance_intent_path(daecore_home())


def _maintenance_manifest_path() -> Path:
    return maintenance_manifest_path(daecore_home())


def _native_maintenance_failure(reason: str) -> dict:
    return maintenance_refusal(reason=reason, mode='maintenance')


def _native_maintenance_intent_refusal() -> dict | None:
    """Refuse a spawn while a durable maintenance intent stands or cannot be read."""
    try:
        path = _maintenance_intent_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (UnsafeControlPathError, OSError, ValueError) as exc:
        return _native_maintenance_failure(
            f'maintenance intent unavailable: {type(exc).__name__}: {exc}',
        )
    reason = validate_maintenance_intent(payload)
    if reason is not None:
        return _native_maintenance_failure(reason)
    return maintenance_refusal(
        reason='durable maintenance intent is active',
        mode='maintenance',
        operation=payload['operation'],
        owner_pid=payload['owner_pid'],
        owner_start_identity=payload['owner_start_identity'],
        correlation_id=payload['correlation_id'],
    )


def _native_maintenance_manifest_refusal() -> dict | None:
    """Treat any independently present operation manifest as a spawn barrier."""
    try:
        path = _maintenance_manifest_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (UnsafeControlPathError, OSError, ValueError) as exc:
        return _native_maintenance_failure(
            f'maintenance manifest unavailable: {type(exc).__name__}: {exc}',
        )
    operation = payload.get('operation') if isinstance(payload, dict) else None
    refusal = _native_maintenance_failure(
        'durable maintenance manifest exists without a usable intent',
    )
    if isinstance(operation, str) and operation.strip() == operation and operation:
        refusal['operation'] = operation
    return refusal


def _native_maintenance_artifact_refusal() -> dict | None:
    """Refuse when either language-neutral maintenance artifact is present."""
    intent = _native_maintenance_intent_refusal()
    if intent is not None:
        return intent
    return _native_maintenance_manifest_refusal()


def _native_uninstall_failure(reason: str) -> dict:
    return uninstall_recovery_refusal(status='failed', spawn_allowed=False, reason=reason)


def _native_uninstall_spawn_refusal() -> dict | None:
    """Refuse startup for a committed/full or completed uninstall journal."""
    try:
        path = _uninstall_journal_path()
        payload = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    except (UnsafeControlPathError, OSError, ValueError) as exc:
        return _native_uninstall_failure(
            f'cannot verify uninstall journal: {type(exc).__name__}: {exc}',
        )
    reason = validate_uninstall_journal(payload)
    if reason is not None:
        return _native_uninstall_failure(reason)
    phase = payload['phase']
    disposition = payload['disposition']
    if phase == 'prepared' or disposition == 'rolled_back':
        # No live mutation is authorised yet, or staging was already undone:
        # the central serve entry rolls staging back under its own leases.
        return None
    if phase in UNINSTALL_RECOVERABLE_PHASES:
        status = 'pending'
        reason = 'a committed uninstall requires automatic recovery'
    else:
        status = 'uninstalled'
        reason = 'Daecore is uninstalled; run daecore install before startup'
    return uninstall_recovery_refusal(
        status=status,
        spawn_allowed=False,
        reason=reason,
        transaction_id=payload['transaction_id'],
        disposition=disposition,
    )


def _native_lifecycle_spawn_refusal() -> dict | None:
    """Probe the OS-held lifecycle lease.

    The JSON body is diagnostic only; stale metadata never refuses a spawn
    once the OS lease is free. Failure to verify is fail-closed and retryable.
    """
    try:
        path = _lifecycle_lock_path()
    except UnsafeControlPathError as exc:
        return maintenance_refusal(
            reason=f'cannot verify lifecycle control lease: {type(exc).__name__}: {exc}',
        )
    if not path.exists():
        return None
    fd: int | None = None
    unlock_lock = None
    acquired = False
    try:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0)
        fd = os.open(path, flags, 0o600)
        if os.name == 'nt':
            import msvcrt

            def lock() -> None:
                os.lseek(fd, LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

            def unlock_lock() -> None:
                os.lseek(fd, LIFECYCLE_LOCK_BYTE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock() -> None:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock_lock() -> None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        try:
            lock()
            acquired = True
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                raise
            try:
                payload = json.loads(path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                payload = {}
            if not isinstance(payload, dict):
                payload = {}
            return maintenance_refusal(
                reason='lifecycle maintenance/startup lease is active',
                mode=payload.get('mode'),
                operation=payload.get('operation'),
                owner_pid=payload.get('owner_pid'),
                owner_start_identity=payload.get('owner_start_identity'),
                correlation_id=payload.get('correlation_id'),
            )
        unlock_lock()
        acquired = False
        return None
    except OSError as exc:
        return maintenance_refusal(
            reason=f'cannot verify lifecycle control lease: {type(exc).__name__}: {exc}',
        )
    finally:
        if fd is not None:
            if acquired and unlock_lock is not None:
                try:
                    unlock_lock()
                except OSError:
                    pass
            os.close(fd)


def read_runtime_pointer(link: Path) -> Path | None:
    """Read ``runtime/current``: a symlink (POSIX) or a UTF-8 text marker (Windows).

    A broken symlink still yields its dead target so a caller can classify the
    install as broken rather than absent. An empty marker, a directory, or an
    unreadable file is ``None``.
    """
    try:
        if link.is_symlink():
            return Path(os.readlink(link))
        if link.is_file():
            text = link.read_text(encoding="utf-8").strip()
            return Path(text) if text else None
    except (OSError, UnicodeError):
        return None
    return None


def installed_package_root(runtime_root: Path) -> Path | None:
    """The one installed ``daecore`` package tree under a runtime, found without
    trusting distribution metadata."""
    try:
        root = Path(runtime_root).expanduser().resolve()
    except OSError:
        return None
    candidates = [root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        candidates.extend(sorted((root / base).glob("python*/site-packages")))
    sites = [site for site in candidates if (site / "daecore" / "__init__.py").is_file()]
    if len(sites) != 1:
        return None
    try:
        return (sites[0] / "daecore").resolve()
    except OSError:
        return None


def installed_distribution_evidence(runtime_root: Path) -> tuple[Path, str, str] | None:
    """``(package_root, version, RECORD)`` for the single complete Daecore
    distribution under a runtime, or ``None``."""
    package_root = installed_package_root(runtime_root)
    if package_root is None:
        return None
    dist_dirs = sorted(
        path for path in package_root.parent.glob("daecore-*.dist-info") if path.is_dir()
    )
    if len(dist_dirs) != 1:
        return None
    try:
        metadata_text = (dist_dirs[0] / "METADATA").read_text(encoding="utf-8")
        record = (dist_dirs[0] / "RECORD").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    version = next(
        (
            line.partition(":")[2].strip()
            for line in metadata_text.splitlines()
            if line.lower().startswith("version:")
        ),
        "",
    )
    if not version:
        return None
    return package_root, version, record


def _runtime_target_has_daecore(target: Path) -> bool:
    """One complete distribution with a non-empty RECORD, checked without importing it."""
    evidence = installed_distribution_evidence(target)
    return evidence is not None and bool(evidence[2].strip())


def _current_runtime_python() -> Path | None:
    """Resolve ``runtime/current`` to a trusted interpreter, or ``None``.

    The target must resolve inside this installation's runtime directory
    before its interpreter is trusted, matching the runtime owner's sandbox
    rule; the pointer reader itself is shared with that owner.
    """
    runtime_root = daecore_home() / "runtime"
    current = runtime_root / "current"
    raw = read_runtime_pointer(current)
    if raw is None:
        return None
    try:
        root = runtime_root.resolve()
        target = raw.resolve() if raw.is_absolute() else (current.parent / raw).resolve()
        target.relative_to(root)
    except (OSError, ValueError):
        return None
    if not _runtime_target_has_daecore(target):
        return None
    candidates = (
        (target / "Scripts" / "pythonw.exe", target / "Scripts" / "python.exe")
        if os.name == "nt"
        else (target / "bin" / "python",)
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _command_key(prefix: list[str]) -> tuple[str, ...]:
    """Return a platform-normalized identity for one spawn prefix."""
    first = os.path.normcase(os.path.abspath(os.path.expanduser(prefix[0])))
    return (first, *prefix[1:])


def _daecore_serve_commands() -> list[list[str]]:
    """Resolve ordered daemon argv prefixes without importing ``daecore``.

    Resolution order:

      1. The sandboxed ``runtime/current`` interpreter. This avoids console and
         venv redirectors that can re-enter a host-owned Windows Job Object.
      2. The pidfile's recorded ``python_executable`` (the venv interpreter the
         last daemon ran under) -> ``[<python>, "-m", "daecore.cli"]``.
      3. ``DAECORE_CLI`` env override (the venv ``daecore`` console script,
         rendered into the MCP host env by setup) -> ``[<cli>]``.
      4. A PATH lookup for ``daecore`` -> ``[<cli>]``.

    Every structurally plausible fallback is retained. The spawn coordinator
    advances only after it can prove the prior child exited, and therefore can
    recover from a package that exists on disk but fails during import.
    """
    commands: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add(prefix: list[str]) -> None:
        key = _command_key(prefix)
        if key not in seen:
            seen.add(key)
            commands.append(prefix)

    current_python = _current_runtime_python()
    if current_python is not None:
        add([str(current_python), "-m", "daecore.cli"])

    pidfile = _read_pidfile()
    if pidfile:
        recorded = pidfile.get("python_executable")
        if isinstance(recorded, str) and Path(recorded).expanduser().is_file():
            add([str(Path(recorded).expanduser()), "-m", "daecore.cli"])

    explicit = os.environ.get("DAECORE_CLI", "").strip()
    if explicit and Path(explicit).expanduser().is_file():
        add([str(Path(explicit).expanduser())])

    from shutil import which

    found = which("daecore")
    if found:
        add([found])
    return commands


def _windowless_prefix(prefix: list[str] | None) -> list[str] | None:
    """Rewrite a daemon-spawn prefix to a GUI-subsystem interpreter on Windows.

    A bare ``daecore.exe`` (a console-subsystem pip entry-point) launched with
    ``DETACHED_PROCESS`` STILL gets a visible console on Windows -- and that
    console OWNS the daemon, so closing it kills the daemon. ``pythonw.exe`` is
    GUI-subsystem: it has no console to show or to close, while ``DETACHED_PROCESS``
    still makes the daemon outlive this relay. So prefer ``pythonw.exe -m
    daecore.cli`` (mirrors ``mcp_launcher`` daemon spawn). No-op off Windows or
    when no sibling ``pythonw.exe`` exists (then the console-exe path stands)."""
    if os.name != "nt" or not prefix:
        return prefix
    first = Path(prefix[0])
    # daecore.exe (or any non-python console entry-point) -> sibling pythonw.exe.
    if first.suffix.lower() == ".exe" and first.stem.lower() not in ("python", "pythonw"):
        pyw = first.with_name("pythonw.exe")
        return [str(pyw), "-m", "daecore.cli"] if pyw.is_file() else prefix
    # python.exe -m daecore.cli -> pythonw.exe -m daecore.cli.
    if first.name.lower() == "python.exe":
        pyw = first.with_name("pythonw.exe")
        if pyw.is_file():
            return [str(pyw), *prefix[1:]]
    return prefix


_SPAWN_REQUEST_ARG = "--daecore-daemon-spawn-request"
_SPAWN_REQUEST_SCHEMA = 1
_SPAWN_REQUEST_MAX_BYTES = 1_048_576
_SPAWN_REQUEST_STALE_SEC = 300.0
_SPAWN_RESULT_WAIT_SEC = 5.0


def _windows_process_in_job() -> bool:
    """Whether this process belongs to any Windows Job Object.

    MCP hosts commonly place stdio servers in a kill-on-close job. A child
    inherits that job unless every job in the parent chain permits explicit
    breakaway; console detachment alone does not change that ownership.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.IsProcessInJob.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.BOOL),
        ]
        kernel32.IsProcessInJob.restype = wintypes.BOOL
        in_job = wintypes.BOOL()
        queried = kernel32.IsProcessInJob(
            kernel32.GetCurrentProcess(), None, ctypes.byref(in_job),
        )
        return bool(queried and in_job.value)
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def _spawn_request_path() -> Path:
    directory = daecore_home() / "relay"
    directory.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - _SPAWN_REQUEST_STALE_SEC
    try:
        candidates = tuple(directory.glob(".daemon-spawn-*.json"))
    except OSError:
        candidates = ()
    for candidate in candidates:
        try:
            if candidate.stat().st_mtime < cutoff:
                candidate.unlink(missing_ok=True)
        except OSError:
            pass
    return directory / (
        f".daemon-spawn-{os.getpid()}-{uuid.uuid4().hex}.json"
    )


def _write_spawn_request(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: str | None,
    boot_log_path: str | None,
) -> Path:
    path = _spawn_request_path()
    payload = json.dumps({
        "schema": _SPAWN_REQUEST_SCHEMA,
        "cmd": list(cmd),
        "env": dict(env),
        "cwd": cwd,
        "boot_log": boot_log_path,
    }, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    if len(payload) > _SPAWN_REQUEST_MAX_BYTES:
        raise OSError("daemon spawn environment exceeds the bounded request size")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def _spawn_result_path(request_path: Path) -> Path:
    return request_path.with_name(f"{request_path.stem}-result.json")


def _write_spawn_result(request_path: Path, *, pid: int | None) -> None:
    """Publish whether the outside-job broker created a daemon child."""
    result = _spawn_result_path(request_path)
    temporary = result.with_name(
        f"{result.stem}-{uuid.uuid4().hex}.json"
    )
    payload = json.dumps(
        {
            "schema": _SPAWN_REQUEST_SCHEMA,
            "accepted": pid is not None,
            "pid": pid,
        },
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, result)
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


class _WindowsPidProcess:
    """Minimal ``Popen.poll`` equivalent for an outside-job child PID."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        if os.name != "nt":
            return None
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.OpenProcess(0x00100000, False, self.pid)
            if not handle:
                # ERROR_INVALID_PARAMETER means the PID no longer exists.
                return 0 if ctypes.get_last_error() == 87 else None
            try:
                wait = kernel32.WaitForSingleObject(handle, 0)
                return 0 if wait == 0 else None
            finally:
                kernel32.CloseHandle(handle)
        except (AttributeError, OSError, TypeError, ValueError):
            # An unverifiable child is treated as running: never double-spawn.
            return None


def _broker_python() -> Path:
    base = getattr(sys, "_base_executable", None)
    executable = (
        Path(base) if isinstance(base, str) and Path(base).is_file()
        else Path(sys.executable)
    )
    if executable.name.lower() == "python.exe":
        windowless = executable.with_name("pythonw.exe")
        if windowless.is_file():
            return windowless
    return executable


def _spawn_via_windows_broker(
    cmd: list[str],
    *,
    env: dict[str, str],
    cwd: str | None,
    boot_log_path: str | None,
) -> tuple[bool, object | None]:
    """Ask WMI to create a broker outside the host's Job Object.

    Microsoft documents ``Win32_Process.Create`` children as outside the
    caller's job. The command line carries only this script and a private
    request path; the exact daemon environment stays in that short-lived file
    rather than becoming process-list data.
    """
    import subprocess
    from shutil import which

    request = _write_spawn_request(
        cmd, env=env, cwd=cwd, boot_log_path=boot_log_path,
    )
    broker_command = subprocess.list2cmdline([
        str(_broker_python()),
        str(Path(__file__).resolve()),
        _SPAWN_REQUEST_ARG,
        str(request),
    ])
    powershell = which("powershell.exe") or which("pwsh.exe")
    if powershell is None:
        request.unlink(missing_ok=True)
        return False, None
    source = (
        "$ErrorActionPreference='Stop';"
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{CommandLine=$env:DAECORE_WMI_SPAWN_COMMAND};"
        "if([int]$r.ReturnValue -ne 0){throw "
        "('Win32_Process.Create failed: '+[string]$r.ReturnValue)}"
    )
    encoded = base64.b64encode(source.encode("utf-16-le")).decode("ascii")
    broker_env = dict(os.environ)
    broker_env["DAECORE_WMI_SPAWN_COMMAND"] = broker_command
    accepted = False
    try:
        completed = subprocess.run(
            [powershell, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
            env=broker_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        accepted = completed.returncode == 0
        if not accepted:
            return False, None
        result_path = _spawn_result_path(request)
        deadline = time.monotonic() + _SPAWN_RESULT_WAIT_SEC
        while time.monotonic() < deadline:
            try:
                raw_result = result_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                time.sleep(0.05)
                continue
            except (OSError, UnicodeError):
                try:
                    result_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return True, None
            try:
                result_path.unlink()
            except OSError:
                pass
            try:
                result = json.loads(raw_result)
            except ValueError:
                return True, None
            if (
                not isinstance(result, dict)
                or set(result) != {"schema", "accepted", "pid"}
                or result.get("schema") != _SPAWN_REQUEST_SCHEMA
                or type(result.get("accepted")) is not bool
            ):
                return True, None
            if not result["accepted"]:
                return False, None
            pid = result.get("pid")
            if type(pid) is not int or pid <= 0:
                return True, None
            return True, _WindowsPidProcess(pid)
        # WMI accepted the broker but its child result is unknown. Treat that
        # as a live unobservable process so the caller never double-spawns.
        return True, None
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    finally:
        if not accepted:
            try:
                request.unlink(missing_ok=True)
            except OSError:
                pass


def _run_daemon_spawn_broker(request_path: Path) -> int:
    """Consume one private request and start the daemon outside the host job."""
    import subprocess

    try:
        raw = request_path.read_bytes()
    except OSError:
        return 2
    finally:
        try:
            request_path.unlink(missing_ok=True)
        except OSError:
            pass
    if len(raw) > _SPAWN_REQUEST_MAX_BYTES:
        return 2
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        return 2
    if not isinstance(data, dict) or set(data) != {
        "schema", "cmd", "env", "cwd", "boot_log",
    }:
        return 2
    cmd = data.get("cmd")
    env = data.get("env")
    cwd = data.get("cwd")
    boot_log_path = data.get("boot_log")
    if (
        data.get("schema") != _SPAWN_REQUEST_SCHEMA
        or not isinstance(cmd, list)
        or not cmd
        or not all(isinstance(item, str) and item for item in cmd)
        or not isinstance(env, dict)
        or not all(isinstance(key, str) and isinstance(value, str)
                   for key, value in env.items())
        or (cwd is not None and not isinstance(cwd, str))
        or (boot_log_path is not None and not isinstance(boot_log_path, str))
    ):
        return 2
    stderr = subprocess.DEVNULL
    log_handle = None
    if boot_log_path:
        try:
            log_handle = open(boot_log_path, "ab")
            stderr = log_handle
        except OSError:
            pass
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": stderr,
        "close_fds": True,
        "env": env,
        "cwd": cwd,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(cmd, **kwargs)
    except OSError as exc:
        if log_handle is not None:
            try:
                log_handle.write(
                    f"daecore spawn broker failed: {type(exc).__name__}: {exc}\n".encode(
                        "utf-8", "replace",
                    )
                )
                log_handle.flush()
            except OSError:
                pass
        _write_spawn_result(request_path, pid=None)
        return 1
    finally:
        if log_handle is not None:
            try:
                log_handle.close()
            except OSError:
                pass
    _write_spawn_result(request_path, pid=process.pid)
    return 0


def _spawn_daemon_process(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    cwd: str | None,
    boot_log,
) -> tuple[bool, object | None]:
    """Spawn directly when uncontained; use the WMI broker inside a job."""
    import subprocess

    child_env = dict(os.environ) if env is None else dict(env)
    boot_log_path = None if boot_log is None else str(Path(boot_log.name))
    if os.name == "nt" and _windows_process_in_job():
        if boot_log is not None:
            boot_log.close()
        try:
            return _spawn_via_windows_broker(
                cmd,
                env=child_env,
                cwd=cwd,
                boot_log_path=boot_log_path,
            )
        except OSError:
            return False, None
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": boot_log if boot_log is not None else subprocess.DEVNULL,
        "close_fds": True,
        "env": child_env,
        "cwd": cwd,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = subprocess.Popen(cmd, **kwargs)
    except OSError:
        return False, None
    finally:
        if boot_log is not None:
            try:
                boot_log.close()
            except OSError:
                pass
    return True, process


_DAEMON_SPAWN_ELECTION = threading.Lock()
_DAEMON_SPAWN_POLL_SEC = 0.1


def _spawn_turn(
    host: str,
    port: int,
    *,
    deadline: float,
) -> str:
    """Return ``ready``, ``lead``, or ``refused`` for one cold-start attempt.

    The lifecycle lease is transient coordination. ``daecore enable`` can
    still own it after removing the disable sentinel, and another relay can
    own it while its daemon is starting. Neither case is a failed first call:
    wait inside this caller's existing spawn budget, adopt the peer daemon if
    it appears, or become the spawn leader after the lease clears.
    """
    last_lifecycle_refusal: dict | None = None
    while True:
        refusal = _native_uninstall_spawn_refusal()
        if refusal is not None:
            print(json.dumps(refusal, sort_keys=True), file=sys.stderr)
            return "refused"
        refusal = _native_maintenance_artifact_refusal()
        if refusal is not None:
            lifecycle_refusal = _native_lifecycle_spawn_refusal()
            if lifecycle_refusal is not None:
                print(json.dumps(lifecycle_refusal, sort_keys=True), file=sys.stderr)
                return "refused"
            # The native-free relay cannot adjudicate encrypted operation
            # journals. Elect a leader so the package-backed ``serve`` child
            # can run the one recovery coordinator before daemon startup.
            return "lead"
        lifecycle = _native_lifecycle_state()
        if lifecycle != "enabled":
            print(
                "daecore relay: Daecore is disabled; run `daecore enable` to resume."
                if lifecycle == "disabled"
                else "daecore relay: the disable sentinel could not be read — "
                "failing closed; run `daecore status`.",
                file=sys.stderr,
            )
            return "refused"
        if _update_in_progress():
            return "refused"
        if _local_daemon_identity(host, port):
            return "ready"
        refusal = _native_lifecycle_spawn_refusal()
        if refusal is None:
            return "lead"
        last_lifecycle_refusal = refusal
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(
                json.dumps(last_lifecycle_refusal, sort_keys=True),
                file=sys.stderr,
            )
            return "refused"
        time.sleep(min(_DAEMON_SPAWN_POLL_SEC, remaining))


def _maybe_spawn_daemon(host: str, port: int, timeout: float) -> bool:
    """Converge one missing local daemon within ``timeout``.

    The attachment worker and the request pump can discover the same missing
    daemon concurrently. One in-process election prevents duplicate children;
    the lifecycle-lease loop in :func:`_spawn_turn` converges with leaders in
    other relay processes. Returns only after this installation's health and
    pidfile identify the daemon, never from a bare TCP bind.

    On Windows the child must leave the host's Job Object as well as detach
    from its console. Otherwise closing the stdio relay can kill the daemon
    before its final-attachment grace and pidfile cleanup run.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    remaining = max(0.0, deadline - time.monotonic())
    if not _DAEMON_SPAWN_ELECTION.acquire(timeout=remaining):
        return _local_daemon_identity(host, port)
    try:
        turn = _spawn_turn(host, port, deadline=deadline)
        if turn == "ready":
            return True
        if turn != "lead":
            return False

        attempted: set[tuple[str, ...]] = set()
        for candidate in _daecore_serve_commands():
            prefix = _windowless_prefix(candidate)
            if not prefix:
                continue
            key = _command_key(prefix)
            if key in attempted:
                continue
            attempted.add(key)
            if deadline - time.monotonic() <= 0:
                return False
            cmd = [*prefix, "serve", "--host", host, "--port", str(port)]
            boot_log = _open_daemon_boot_log(cmd)
            accepted, process = _spawn_daemon_process(
                cmd,
                env=dict(os.environ),
                cwd=None,
                boot_log=boot_log,
            )
            if not accepted:
                continue
            remaining = max(0.0, deadline - time.monotonic())
            if _wait_local_daemon_identity(
                host,
                port,
                remaining,
                process=process,
            ):
                return True
            if process is None:
                return False
            try:
                exit_code = process.poll()
            except Exception:
                return False
            if exit_code is None:
                return False
        return _local_daemon_identity(host, port)
    finally:
        _DAEMON_SPAWN_ELECTION.release()


def _start_parent_watchdog() -> None:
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
            try:
                print(
                    "daecore relay: host process exited; shutting down.",
                    file=sys.stderr,
                )
            except OSError:
                pass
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
            try:
                print(
                    "daecore relay: host process exited; shutting down.",
                    file=sys.stderr,
                )
            except OSError:
                pass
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


def _force_utf8_stdio() -> None:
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


def main() -> None:
    """Console / module entry point for the native-free relay.

    Refuses cleanly while an update is in progress (the host reconnects after),
    resolves + (best-effort) spawns the daemon, then runs the stdio<->HTTP pump.
    """
    _force_utf8_stdio()
    _start_parent_watchdog()
    lifecycle = _native_lifecycle_state()
    if lifecycle != "enabled":
        print(
            "daecore relay: Daecore is disabled; run `daecore enable` to resume."
            if lifecycle == "disabled"
            else "daecore relay: the disable sentinel could not be read — "
            "failing closed; run `daecore status`.",
            file=sys.stderr,
        )
        sys.exit(0)
    if _update_in_progress():
        print(
            "daecore relay: a daecore update is in progress; "
            "retry after it completes.",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        url, host, port, explicit = _resolve_daemon_url()
    except (TypeError, ValueError) as exc:
        print(f"daecore relay: invalid daemon endpoint ({exc}).", file=sys.stderr)
        sys.exit(2)
    spawn_timeout = _env_float("DAECORE_SPAWN_TIMEOUT", 60.0)

    if not tcp_alive(host, port):
        if explicit:
            print(
                f"daecore relay: explicit daemon endpoint {host}:{port} is "
                "unavailable; start that endpoint and retry.",
                file=sys.stderr,
            )
            sys.exit(2)
        if not _maybe_spawn_daemon(host, port, spawn_timeout):
            print(
                f"daecore relay: no daemon at {host}:{port} and could not start "
                "one; run `daecore restart` and retry.",
                file=sys.stderr,
            )
            sys.exit(2)
    elif not explicit and not _wait_local_daemon_identity(
        host, port, min(5.0, max(0.0, spawn_timeout)),
    ):
        print(
            f"daecore relay: {host}:{port} is occupied but does not identify "
            "as this installation's Daecore daemon; refusing to forward MCP "
            "payloads.",
            file=sys.stderr,
        )
        sys.exit(2)

    # Observe the daemon's authenticated readiness boundary WITHOUT blocking
    # the pump: the host's MCP `initialize` deadline starts the moment the
    # relay is spawned, and a cold model warm-up can outlast it — a relay
    # that waits here presents as a dead server rather than a warming one.
    # Per-request readiness is owned by the daemon (recall-class calls park
    # on the readiness event inside their own tool deadline), so this wait
    # is purely diagnostic: a failed boundary prints the exact repair to
    # stderr while MCP stays connected and each recall returns the daemon's
    # structured integrity refusal.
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
    if len(sys.argv) == 3 and sys.argv[1] == _SPAWN_REQUEST_ARG:
        raise SystemExit(_run_daemon_spawn_broker(Path(sys.argv[2])))
    main()
