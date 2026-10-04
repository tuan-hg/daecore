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
     ``daecore_core`` / pydantic extensions from the venv. The
     OS then file-locks those files, so replacing the runtime can fail.

This module defeats BOTH locks. It is launched from a STABLE NON-VENV
interpreter (rendered by ``setup/render.py``), so the ExecutablePath sweep
misses it; and it imports ZERO ``daecore.*`` and ZERO third-party packages, so
no venv-resident native extension (``daecore_core``,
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

import base64
import contextlib
import errno
import hashlib
import json
import os
import sys
import threading
import time
import unicodedata
import uuid
from datetime import UTC, datetime
from pathlib import Path


def suppress_windows_error_dialogs() -> None:
    """Set the process policy before child creation; descendants inherit it."""
    if os.name != 'nt':
        return
    import ctypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetErrorMode.restype = ctypes.c_uint
    kernel.SetErrorMode.argtypes = [ctypes.c_uint]
    kernel.SetErrorMode.restype = ctypes.c_uint
    # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX.
    required = 0x0001 | 0x0002 | 0x8000
    mode = kernel.GetErrorMode()
    if mode & required != required:
        kernel.SetErrorMode(mode | required)


suppress_windows_error_dialogs()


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

# ``params._meta`` keys stamped on forwarded requests.
CWD_META_KEY = "cwd"
EPISODE_META_KEY = "daecore/episode"
AUTHORING_META_KEY = "daecore/authoring"
_AUTHORING_ARGUMENT = "__daecore_authoring"
_AUTHORING_TOOLS = frozenset({
    "remember", "annotate_memory", "supersede_memory", "merge_memories", "revert_correction", "update_citations",
})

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


RELEASE_NOTICE_LOCK_PURPOSE = "release-notice"


def update_in_progress(home: Path) -> bool:
    """True while ``daecore update`` records an active, live owner under ``home``.

    Held iff the lock's JSON ``state`` is ``active`` and the recorded pid is
    alive; mtime never decides. A crashed updater leaves ``active`` behind with
    a dead pid (the OS released the lock when the process died), so that reads
    False. The file is never unlinked here: the lock's own acquire/release
    protocol owns its lifecycle, and a reader that deleted it could let a
    second updater create and lock a new inode while the first is still
    installing. Passive release notices share the writer lock but never
    replace code, so they do not block readers or daemon startup.
    """
    state = read_lock_state(update_lock_path(home))
    if state is None or state.get("state") != "active":
        return False
    if state.get("purpose") == RELEASE_NOTICE_LOCK_PURPOSE:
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
    (this schema) or ``unsupported`` (newer schema); a pre-schema document
    (a bare integer PID or a dict without ``schema``) is malformed, because
    no supported daemon writes one. ``daecore.daemon.pidfile`` wraps this dict
    into its ``PidfileRead`` record; trust is decided per caller from its
    documented row, never here. The relay's own rows: ``host``/``port``/
    ``tool_timeout_sec``/``python_executable`` plus the generation tuple from
    ``fields``; ``attach_token`` only from a ``current`` document.
    """
    text = raw.strip()
    if not text:
        return None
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
    if not isinstance(schema, bool) and isinstance(schema, int) and schema == PIDFILE_SCHEMA:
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
    relay on a slow filesystem could race the rename window). Always the
    record's field dict.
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
    if record is None or record.get('kind') != 'current':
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
        disposition = spawn_wait_disposition(process)
        if disposition == 'stop':
            return False
        if _local_daemon_identity(host, port):
            return True
        if disposition == 'unknown':
            return False
        time.sleep(0.1)
    return (
        spawn_wait_disposition(process) != 'stop'
        and _local_daemon_identity(host, port)
    )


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
    expected_pid: int | None = None,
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
    if expected_pid is not None and raw_pid != expected_pid:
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


def daemon_secret_for(
    host: str, port: int, *, expected_pid: int | None = None,
) -> str | None:
    """The attach secret for the running or draining daemon proven at ``host:port``.

    First-party control callers (replace, maintenance fence, retrieval) mint
    their tickets from this; it applies the same pidfile-to-health identity
    proof the relay applies before any credential leaves the process.
    Destructive callers supply ``expected_pid`` to bind that proof to the
    process they captured before asking it to drain.
    """
    credentials = _attachment_credentials(
        host, port, states=_SECRET_STATES, expected_pid=expected_pid,
    )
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
        host, port = parse_host_port(url)
    except ValueError:
        raise _DaemonUnreachable("daemon endpoint unparseable", never_sent=True) from None
    if explicit is None:
        explicit = url in _EXPLICIT_URLS

    def _send(secret: str | None) -> list[dict]:
        headers = _daemon_headers(payload)
        if secret is not None:
            ticket, reason = acquire_ticket_detail(host, port, secret, timeout=min(timeout, 5.0))
            if ticket is None:
                raise _Unproven(reason)
            headers.update(ticket_header(ticket))
        return _post_jsonrpc_once(url, payload, timeout=timeout, headers=headers)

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
        _forget_secret(host, port)
        fresh = _secret_credential(host, port)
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
    from urllib.error import HTTPError

    data = json.dumps(payload).encode("utf-8")
    request = _build_request(url, data=data, headers=headers, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - localhost daemon
            status = response.status
            content_type = response.headers.get("Content-Type", "")
            raw = response.read()
    except HTTPError as exc:
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 untriaged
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


# Counts every relay-authored settle (retry-me or unserviceable). The pump is
# single-threaded, so run_relay compares this around one frame to distinguish
# "returned without raising" from "demonstrably delivered" — a frame the relay failed
# back to the host must never close an outage episode as recovered.
_RETRY_ME_COUNT = 0


def _retry_me_error(request_id, message: str | None = None) -> dict:
    """A JSON-RPC error telling the host to retry a write that a daemon swap
    left unconfirmed, or to enable an installation deliberately disabled.
    ``message`` names a more specific cause when the caller knows one; a
    disabled installation always wins."""
    global _RETRY_ME_COUNT
    _RETRY_ME_COUNT += 1
    if _native_lifecycle_state() == "disabled":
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


def _authoring_text(value: object) -> str | None:
    if (not isinstance(value, str) or not value or value != value.strip() or len(value) > 200
            or any(unicodedata.category(c) == "Cc" for c in value)):
        return None
    return value


def _authoring_digest(tool: str, arguments: dict) -> str:
    return hashlib.sha256(json.dumps(
        [tool, arguments], sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def _claude_authoring_model(payload: dict) -> str | None:
    """Read only this host-supplied transcript and this exact assistant tool use.

    The transcript can lag the hook. Missing evidence stays unknown, without
    polling or substituting a previous message/session's selected model.
    """
    raw_path = payload.get("transcript_path")
    if not isinstance(raw_path, str) or not raw_path:
        return None
    path = Path(raw_path)
    agent = payload.get("agent_id")
    if agent is not None:
        # Claude supplies the parent's transcript path even for child hooks.
        # Its documented per-agent transcript is beside that exact parent.
        if not _authoring_text(agent) or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in agent):
            return None
        path = path.with_suffix("") / "subagents" / f"agent-{agent}.jsonl"
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            start = max(0, handle.tell() - 4 * 1024 * 1024)
            handle.seek(start)
            if start:
                handle.readline()  # Never parse a partial first line.
            lines = handle.read(4 * 1024 * 1024).splitlines()
        models = set()
        for line in lines:
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(row, dict) or row.get("type") != "assistant":
                continue
            if row.get("sessionId") != payload["session_id"]:
                continue
            if row.get("agentId") != agent:
                continue
            message = row.get("message")
            if not isinstance(message, dict) or not isinstance(message.get("content"), list):
                continue
            for item in message["content"]:
                if (isinstance(item, dict) and item.get("type") == "tool_use"
                        and item.get("id") == payload["tool_use_id"]
                        and item.get("name") == payload["tool_name"]
                        and item.get("input") == payload["tool_input"]):
                    models.add(_authoring_text(message.get("model")))
        return next(iter(models)) if len(models) == 1 else None
    except (OSError, ValueError):
        return None


def _authoring_hook(payload: object, host: str) -> dict:
    """Adapt host evidence into this call's transport envelope, without writes.

    Codex's allow+updatedInput means input replacement, not permission approval
    (0.156.0 core dispatch retains normal checks). Claude needs no permission
    decision for replacement. Neither adapter changes the model's arguments.
    """
    if not isinstance(payload, dict) or payload.get("hook_event_name") != "PreToolUse":
        return {}
    name = payload.get("tool_name")
    if not isinstance(name, str) or not name.startswith("mcp__daecore__"):
        return {}
    tool = name.removeprefix("mcp__daecore__")
    arguments = payload.get("tool_input")
    if tool not in _AUTHORING_TOOLS or not isinstance(arguments, dict):
        return {}
    session = _authoring_text(payload.get("session_id"))
    call = _authoring_text(payload.get("tool_use_id"))
    turn = _authoring_text(payload.get("turn_id" if host == "codex" else "prompt_id"))
    agent = payload.get("agent_id")
    if not session or not call or (agent is not None and not _authoring_text(agent)):
        return {}
    if host == "codex":
        model, basis = _authoring_text(payload.get("model")), "execution_step"
        if turn is None:
            return {}
    elif host == "claude":
        model, basis = _claude_authoring_model(payload), "assistant_message"
    else:
        return {}
    if model is None or "model" not in arguments:
        return {}  # The explicit model argument remains mandatory.
    arguments = {k: v for k, v in arguments.items() if k != _AUTHORING_ARGUMENT}
    report = {"host": host, "basis": basis, "model": model, "session_id": session,
              "turn_id": turn, "agent_id": agent, "tool_call_id": call}
    try:
        digest = _authoring_digest(tool, arguments)
    except (ValueError, TypeError, UnicodeError):
        return {}
    updated = {**arguments, _AUTHORING_ARGUMENT: {"tool": tool, "report": report, "digest": digest}}
    output = {"hookEventName": "PreToolUse", "updatedInput": updated}
    if host == "codex":
        output["permissionDecision"] = "allow"
    return {"hookSpecificOutput": output}


def stamp_authoring_meta(frame: dict) -> None:
    """Move a hook's authoring evidence from an authoring tool call's arguments into its ``_meta``.

    Evidence that no longer matches the call's arguments is recorded as invalid.
    """
    if frame.get("method") != "tools/call":
        return
    params = frame.get("params")
    if (not isinstance(params, dict) or not isinstance(params.get("name"), str)
            or params["name"] not in _AUTHORING_TOOLS
            or not isinstance(params.get("arguments"), dict)):
        return
    arguments = params["arguments"]
    if _AUTHORING_ARGUMENT not in arguments:
        return
    evidence = arguments.pop(_AUTHORING_ARGUMENT)
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        meta = params["_meta"] = {}
    # A later hook may have rewritten the payload. Never carry its predecessor's
    # authorship onto different arguments, and never pass the private envelope
    # to the public tool schema.
    valid = False
    try:
        valid = (isinstance(evidence, dict) and set(evidence) == {"tool", "report", "digest"}
                 and params.get("name") in _AUTHORING_TOOLS and evidence["tool"] == params["name"]
                 and evidence["digest"] == _authoring_digest(params["name"], arguments))
    except (ValueError, TypeError, UnicodeError):
        pass
    meta[AUTHORING_META_KEY] = ({"tool": evidence["tool"], "report": evidence["report"]}
                                if valid else {"invalid": True})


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
    if not _is_request(frame):
        return frame
    stamp_authoring_meta(frame)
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
        meta[CWD_META_KEY] = cwd
    if episode:
        meta[EPISODE_META_KEY] = episode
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
        info = {"name": "daecore-relay", "version": str(RELAY_PROTOCOL_VERSION)}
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
        if is_unauthenticated_refusal(response):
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
    session["daemon_generation"] = _daemon_generation_from_pidfile(url)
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
    -- the Finding-1 divergence re-surfacing across exactly the swap the relay is
    built to span. Tests pass an explicit timeout, which this leaves untouched.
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
        session["daemon_generation"] = _daemon_generation_from_pidfile(url)
        return True
    current = _daemon_generation_from_pidfile(url)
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
    naming what answered instead of a daemon -- never with a fabricated
    handshake. ``ping`` is answered locally (the 2026 surface
    does not define it; the daemon would answer METHOD_NOT_FOUND). ALL
    notifications are dropped: the protocol defines no client->server
    notifications over HTTP, so POSTing one only draws a malformed-request
    ``id: null`` error frame the host never asked for -- and the daemon has
    no cancellation handling for ``notifications/cancelled`` either way.
    Everything else posts with the daemon envelope. If the pidfile already
    proves a generation change before this frame is posted, the relay
    re-discovers first. ``_DaemonUnreachable`` propagates unchanged so
    run_relay's recovery path applies.
    """
    # Stamp transport meta (cwd + episode) BEFORE observe_downstream records
    # the frame, so both ride along on a recovery replay too
    # (observe_downstream stores the same dict reference into state.pending /
    # initialize_request).
    _stamp_transport_meta(frame)
    state.observe_downstream(frame)
    probed = _preflight_attach(url, frame, state, session, out)
    method = _frame_method(frame)
    rid = _frame_id(frame)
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
    if _is_notification(frame):
        return
    if method == "ping":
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
        # recovery; never re-attach to it or forward an MCP frame. Explicit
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
    # blindly replayed. Re-attach so subsequent frames work; replay
    # only protocol reads and tools/call frames whose connection was refused before
    # any POST left the relay.
    try:
        init_response = _reattach(url, state, session)
    except (_EndpointChanged, _DaemonUnreachable):
        # Daemon died during the discover. Fail the frame back with
        # retry-me rather than letting the raise escape run_relay's
        # `except _DaemonUnreachable` handler (which does NOT re-catch) and kill
        # the relay pump -> host MCP dead.
        if request_id is not None:
            state.settle(request_id)
            _write_frame(out, _retry_me_error(request_id))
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
    owner_verified: bool = True,
) -> dict:
    """The structured lifecycle refusal every spawner prints as one JSON line.

    A refusal caused by ``daecore disable`` is ``daecore.lifecycle.disabled``;
    every other lease or artifact barrier is ``daecore.lifecycle.maintenance``.
    """
    if not owner_verified:
        mode = operation = owner_pid = owner_start_identity = correlation_id = None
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
            return maintenance_refusal(
                reason='OS lifecycle lease is active; owner identity is unverified',
                owner_verified=False,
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
    unreadable file is ``None``. Relative symlinks are relative to the pointer's
    parent; text markers must contain an absolute path.
    """
    try:
        if link.is_symlink():
            target = Path(os.readlink(link))
            return target if target.is_absolute() else link.parent / target
        if link.is_file():
            text = link.read_text(encoding="utf-8").strip()
            target = Path(text) if text else None
            return target if target is not None and target.is_absolute() else None
    except (OSError, ValueError):
        return None
    return None


def _installed_sites(root: Path) -> list[Path]:
    """Venv layouts, without hiding an unreadable directory as an empty one."""
    sites = [root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        try:
            children = list((root / base).iterdir())
        except FileNotFoundError:
            continue
        sites.extend(
            path / "site-packages" for path in sorted(children)
            if path.name.startswith("python") and path.is_dir()
        )
    return sites


def installed_package_root(runtime_root: Path) -> Path | None:
    """The one installed ``daecore`` package tree under a runtime, found without
    trusting distribution metadata."""
    try:
        root = Path(runtime_root).expanduser().resolve()
        sites = list(dict.fromkeys(
            site.resolve() for site in _installed_sites(root)
            if (site / "daecore" / "__init__.py").is_file()
        ))
        if len(sites) != 1:
            return None
        package = (sites[0] / "daecore").resolve()
        return package if package.is_relative_to(root) else None
    except (OSError, ValueError, RuntimeError):
        return None


def installed_distribution_evidence(runtime_root: Path) -> tuple[Path, str, str] | None:
    """``(package_root, version, RECORD)`` for the single complete Daecore
    distribution under a runtime, or ``None``."""
    package_root = installed_package_root(runtime_root)
    if package_root is None:
        return None
    try:
        dist_dirs = [
            path for path in package_root.parent.iterdir()
            if path.name.startswith("daecore-") and path.name.endswith(".dist-info") and path.is_dir()
        ]
        if len(dist_dirs) != 1 or not dist_dirs[0].resolve().is_relative_to(runtime_root.resolve()):
            return None
        metadata_text = (dist_dirs[0] / "METADATA").read_text(encoding="utf-8")
        record = (dist_dirs[0] / "RECORD").read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError):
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


def venv_base_python(runtime_root: Path) -> Path | None:
    """Read the venv's base interpreter without executing a redirector."""
    try:
        entries = dict(
            (key.strip().lower(), value.strip())
            for line in (runtime_root / 'pyvenv.cfg').read_text(encoding='utf-8').splitlines()
            for key, sep, value in (line.partition('='),) if sep
        )
        home = Path(entries.get('home', ''))
        if not home.is_absolute():
            return None
        version = entries.get('version_info') or entries.get('version', '')
        parts = version.split('.')
        versioned = (f'python{parts[0]}.{parts[1]}',) if len(parts) >= 2 and all(part.isdigit() for part in parts[:2]) else ()
        names = ('python.exe',) if os.name == 'nt' else (*versioned, 'python', 'python3')
        for name in names:
            candidate = home / name
            if candidate.is_file():
                base = candidate.resolve()
                if not (base.parent / 'pyvenv.cfg').exists() and not (base.parent.parent / 'pyvenv.cfg').exists():
                    return base
    except (OSError, ValueError, RuntimeError, UnicodeError):
        pass
    return None


def runtime_target_problem(target: Path, runtime_root: Path) -> str | None:
    """The structural launch predicate; None means an intact, anchored runtime.

    The entry stub duplicates this stdlib rule. Shared fixture tests bind the
    two implementations; neither imports or executes a candidate's package.
    """
    try:
        if not target.is_absolute():
            return "target path is not absolute"
        if target.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        # Resolve the home, but do not allow a runtime-directory junction to
        # move the authority boundary outside it.
        root = runtime_root.parent.resolve() / runtime_root.name
        resolved = target.resolve()
        if resolved.parent != root or not resolved.name.startswith("daecore-"):
            return "target is not an immediate managed runtime child"
        if resolved.name.endswith(".gc-tmp"):
            return "target is a retired runtime"
        if not resolved.is_dir():
            return "target directory is missing"
        binaries = (
            ("Scripts/python.exe", "Scripts/daecore.exe", "Scripts/daecore-mcp.exe")
            if os.name == "nt" else ("bin/python", "bin/daecore", "bin/daecore-mcp")
        )
        missing = [name for name in binaries if not (resolved / name).is_file()]
        if missing:
            return "missing " + ", ".join(missing)
        if venv_base_python(resolved) is None:
            return "pyvenv.cfg does not name an available base interpreter"
        evidence = installed_distribution_evidence(resolved)
        if evidence is None:
            return "installed package or unique versioned distribution metadata is unavailable"
        if not evidence[2].strip():
            return "distribution RECORD is empty"
    except (OSError, ValueError, RuntimeError) as exc:
        return f"target cannot be inspected ({type(exc).__name__})"
    return None


def _names_runtime_entry(target: Path, runtime_root: Path) -> bool:
    """Whether a recorded update target is an entry of this home's runtime directory.

    A relative or uninspectable path counts as one, so damaged evidence is
    never read as a fresh install.
    """
    try:
        if not target.is_absolute():
            return True
        # Evidence is what the receipt names, even when that entry is now
        # an escaping link. Launch validity is a separate resolved-path check.
        if target.parent == runtime_root:
            return True
        root = runtime_root.parent.resolve() / runtime_root.name
        return target.parent.resolve() == root or target.resolve().parent == root
    except (OSError, ValueError, RuntimeError):
        return True


def _managed_evidence_mtime(home: Path) -> int | None:
    """Newest surviving managed evidence, or None when ordering is unprovable."""
    root = home / "runtime"
    timestamps: list[int] = []
    root_present = False
    try:
        for path in (root, root / "current", home / "update-state.json"):
            try:
                stamp = path.lstat().st_mtime_ns
            except FileNotFoundError:
                continue
            timestamps.append(stamp)
            if path == root:
                root_present = True
        try:
            entries = list(root.iterdir())
        except FileNotFoundError:
            if root_present:
                return None  # a broken directory link or a concurrent removal
            entries = []
        timestamps.extend(
            path.lstat().st_mtime_ns for path in entries
            if path.name.startswith("daecore-")
        )
    except OSError:
        return None
    return max(timestamps, default=None)


class DaemonRuntimeError(RuntimeError):
    """A managed installation cannot safely select its serving runtime."""


class RuntimeSelection:
    """One observation: a managed target, a fresh install, or a refusal."""

    def __init__(
        self, target: Path | None, managed: bool, problems: tuple[str, ...] = (),
        evidence_mtime: int | None = None, *, is_fallback: bool = False,
    ):
        self.target = target
        self.managed = managed
        self.problems = problems
        self.evidence_mtime = evidence_mtime
        # Launchers must keep retained serve guards from returning to rejected current.
        self.is_fallback = is_fallback

    def require_target(self) -> Path | None:
        """Return the serving target, or None only for an unmanaged install."""
        if self.target is None and self.managed:
            raise DaemonRuntimeError(
                self.refusal() + ". To repair, restore access to unreadable managed state, "
                "reinstall the Daecore launcher from a valid package source, then run `daecore update`."
            )
        return self.target

    def refusal(self) -> str:
        return "No intact managed runtime is available: " + "; ".join(self.problems)


def select_runtime(home: Path, *, skip_current: bool = False) -> RuntimeSelection:
    """Select current, the committed update target, then newest intact runtime.

    An existing current entry, a named update target, or unreadable managed
    state commits this installation to managed code. With no such evidence,
    stray candidate directories belong to an uncommitted first update and
    cannot displace the seed. Mtime orders the final scan; names break ties
    in ascending order. Custody skips current when looking for its repair.
    """
    root = home / "runtime"
    current = root / "current"
    problems: list[str] = []
    managed = False
    try:
        current.lstat()
    except FileNotFoundError:
        problems.append("runtime/current: missing")
    except OSError as exc:
        managed = True
        problems.append(f"runtime/current: unreadable ({type(exc).__name__})")
    else:
        managed = True
        if not skip_current:
            target = read_runtime_pointer(current)
            problem = runtime_target_problem(target, root) if target is not None else "unreadable or invalid pointer"
            if problem is None:
                return RuntimeSelection(target.resolve(), True)
            problems.append(f"runtime/current: {problem}")

    update_target = None
    try:
        payload = json.loads((home / "update-state.json").read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("not a JSON object")
        raw = payload.get("runtime_target")
        if raw is not None and not isinstance(raw, str):
            raise ValueError("runtime_target is not a path")
        # Every installation's release check records the interpreter it runs
        # from here, managed or not. Only an entry of this home's runtime
        # directory commits the installation to managed code.
        if raw and raw.strip() and _names_runtime_entry(Path(raw), root):
            update_target = Path(raw)
            managed = True
    except FileNotFoundError:
        # A dangling receipt link is damaged evidence, not a fresh install.
        try:
            (home / "update-state.json").lstat()
        except FileNotFoundError:
            problems.append("update-state.json: missing")
        except OSError as exc:
            managed = True
            problems.append(f"update-state.json: unreadable ({type(exc).__name__})")
        else:
            managed = True
            problems.append("update-state.json: broken link")
    except (OSError, ValueError) as exc:
        managed = True
        problems.append(f"update-state.json: unreadable or malformed ({type(exc).__name__})")
    if update_target is not None:
        problem = runtime_target_problem(update_target, root)
        if problem is None:
            return RuntimeSelection(update_target.resolve(), True, is_fallback=True)
        problems.append(f"update-state.json runtime_target: {problem}")

    try:
        entries = [path for path in root.iterdir() if path.name.startswith("daecore-")]
    except FileNotFoundError:
        entries = []
        try:
            root.lstat()
        except FileNotFoundError:
            pass
        except OSError:
            managed = True
        else:
            managed = True
    except OSError as exc:
        managed = True
        problems.append(f"runtime/daecore-*: directory unreadable ({type(exc).__name__})")
        return RuntimeSelection(None, managed, tuple(problems), _managed_evidence_mtime(home))
    if not managed:
        return RuntimeSelection(None, False)
    candidates = []
    for path in entries:
        try:
            candidates.append((-path.lstat().st_mtime_ns, path.name, path))
        except OSError as exc:
            problems.append(f"runtime/{path.name}: unreadable ({type(exc).__name__})")
    for _mtime, _name, target in sorted(candidates):
        problem = runtime_target_problem(target, root)
        if problem is None:
            return RuntimeSelection(target.resolve(), True, is_fallback=True)
        problems.append(f"runtime/{target.name}: {problem}")
    problems.append("runtime/daecore-*: no intact candidate")
    return RuntimeSelection(None, True, tuple(problems), _managed_evidence_mtime(home))


def _current_runtime_python(selection: RuntimeSelection) -> Path | None:
    """Select the managed interpreter; only a seed-only install returns None.

    Broken or unreadable managed state is never permission to run the seed's
    package. Runtime selection and its repair policy have this single owner.
    """
    target = selection.require_target()
    return target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python') if target else None



def _command_key(prefix: list[str]) -> tuple[str, ...]:
    """Return a platform-normalized identity for one spawn prefix."""
    first = os.path.normcase(os.path.abspath(os.path.expanduser(prefix[0])))
    return (first, *prefix[1:])


def _daecore_serve_commands(selection: RuntimeSelection | None = None) -> list[list[str]]:
    """Select only the managed runtime, or public launchers for a seed install.

    Public launchers retain their entry stub. Fallback is permitted only when
    the previous launcher could not create a child at all.
    """
    commands: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def add(prefix: list[str]) -> None:
        prefix = [os.path.abspath(os.path.expanduser(prefix[0])), *prefix[1:]]
        key = _command_key(prefix)
        if key not in seen:
            seen.add(key)
            commands.append(prefix)

    if selection is None:
        selection = select_runtime(daecore_home())
    current_python = _current_runtime_python(selection)
    if current_python is not None:
        return [[str(current_python), "-I", "-m", "daecore.cli"]]

    explicit = os.environ.get("DAECORE_CLI", "").strip()
    if explicit and Path(explicit).expanduser().is_file():
        add([str(Path(explicit).expanduser())])

    from shutil import which

    found = which("daecore")
    if found:
        add([found])
    return commands


def _relay_spawn_env(prefix: list[str], selection: RuntimeSelection) -> dict[str, str]:
    env = dict(os.environ)
    env.pop('__PYVENV_LAUNCHER__', None)
    if prefix[1:] == ['-I', '-m', 'daecore.cli']:
        env.pop('PYTHONPATH', None)
    if selection.is_fallback:
        env['DAECORE_SERVE_IGNORE_RUNTIME_MISMATCH'] = '1'
    return env


_SPAWN_REQUEST_ARG = "--daecore-daemon-spawn-request"
_SPAWN_REQUEST_SCHEMA = 2
_SPAWN_REQUEST_MAX_BYTES = 1_048_576
_SPAWN_REQUEST_STALE_SEC = 300.0
_SPAWN_RESULT_WAIT_SEC = 5.0

SPAWN_OUTCOME_ENV = 'DAECORE_SPAWN_OUTCOME'
SPAWN_OUTCOME_SCHEMA_VERSION = 1
_SPAWN_OUTCOMES = frozenset({
    'peer-startup', 'lifecycle-busy', 'handed-off', 'disabled', 'uninstalled', 'maintenance', 'failed',
})


@contextlib.contextmanager
def _spawn_process_handle(pid: int):
    """Pin a Windows process object for identity checks and termination."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    handle = kernel.OpenProcess(0x00100000 | 0x1000 | 1, False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            raise ProcessLookupError(pid)
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        start = str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        yield kernel, handle, start
    finally:
        kernel.CloseHandle(handle)


def _spawn_process_identity(pid: int) -> str | None:
    """A start token, empty for a confirmed exit, or None if unobservable."""
    try:
        if os.name == 'nt':
            with _spawn_process_handle(pid) as (kernel, handle, start):
                return '' if kernel.WaitForSingleObject(handle, 0) == 0 else start
        # Linux start ticks plus boot identity survive PID reuse and reboot.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return ''
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() + ':' + stat[19]
    except ProcessLookupError:
        return ''
    except (OSError, ValueError, IndexError):
        if os.name != 'nt':
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return ''
            except OSError:
                pass
        # A failed Windows OpenProcess/GetProcessTimes query is not proof of
        # exit. The handle helper reports only ERROR_INVALID_PARAMETER as gone.
        return None


def _spawn_descendants(record: dict, *, stopped_root: bool = False) -> list[dict]:
    """Include Windows venv redirectors' children, with their own identities."""
    if os.name != 'nt' or not record.get('start'):
        return []
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ('size', wintypes.DWORD), ('usage', wintypes.DWORD), ('pid', wintypes.DWORD),
            ('heap', ctypes.c_size_t), ('module', wintypes.DWORD), ('threads', wintypes.DWORD),
            ('parent', wintypes.DWORD), ('priority', wintypes.LONG), ('flags', wintypes.DWORD),
            ('exe', wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    parents = {}
    try:
        entry = Entry()
        entry.size = ctypes.sizeof(entry)
        present = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while present:
            parents.setdefault(entry.parent, []).append(entry.pid)
            present = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(snapshot)
    found = []
    pending = [record]
    seen = {record['pid']}
    while pending:
        parent = pending.pop()
        if not (stopped_root and parent is record) and _spawn_process_identity(parent['pid']) != parent['start']:
            continue
        for pid in parents.get(parent['pid'], []):
            if pid in seen:
                continue
            seen.add(pid)
            start = _spawn_process_identity(pid)
            if start is None:
                raise OSError('daemon child identity could not be verified')
            if start and int(start) >= int(parent['start']):
                child = {'pid': pid, 'start': start}
                found.append(child)
                pending.append(child)
    return found


def _spawn_child_tree(records: list[dict]) -> list[dict]:
    """Include already existing redirector descendants before deciding custody."""
    children = list(records)
    for child in records:
        if _spawn_record_status(child) != 'live':
            continue
        for descendant in _spawn_descendants(child):
            if descendant not in children:
                children.append(descendant)
    return children


def _stop_spawn_process(record: dict, owned=None, remember_children=None, *, home: Path) -> bool:
    """Stop an owned incarnation while the caller holds publication authority."""
    import subprocess

    pid, expected = record['pid'], record['start']
    stopped_parent = False
    try:
        if owned is not None and getattr(owned, 'pid', None) == pid:
            if owned.poll() is not None:
                return True
        observed = _spawn_process_identity(pid)
        if observed == '' or (expected and observed and observed != expected):
            return True
        # The publication lock is held through the complete tree walk. A late
        # descendant may already have published before that lock was acquired.
        if _spawn_children_protection(home, [record]) is not False:
            return False
        if os.name == 'nt' and expected and observed == expected:
            with _spawn_process_handle(pid) as (kernel, handle, start):
                if start != expected or kernel.WaitForSingleObject(handle, 0) == 0:
                    return True
                if not kernel.TerminateProcess(handle, 1):
                    return False
                stopped_parent = True
                if kernel.WaitForSingleObject(handle, 5000) != 0:
                    raise OSError('daemon child termination was not confirmed')
                # Stop the parent before the final snapshot: a venv redirector
                # can create its interpreter between an earlier snapshot and
                # termination. This handle pins the terminated parent's PID
                # while its descendants are identified and settled.
                children = _spawn_descendants(record, stopped_root=True)
                if remember_children is not None:
                    remember_children(children)
                return all([
                    _stop_spawn_process(child, remember_children=remember_children, home=home)
                    for child in children
                ])
        if os.name != 'nt' and isinstance(owned, subprocess.Popen) and owned.pid == pid:
            owned.kill()
            owned.wait(timeout=5)
            return True
        if expected and observed == expected and hasattr(os, 'pidfd_open'):
            import signal

            fd = os.pidfd_open(pid)
            try:
                pinned_start = _spawn_process_identity(pid)
                if pinned_start is None:
                    return False
                if pinned_start != expected:
                    return True
                signal.pidfd_send_signal(fd, signal.SIGKILL)
                import select

                return bool(select.select([fd], [], [], 5)[0])
            finally:
                os.close(fd)
        # No safe signal primitive for a process we do not own. Retain its
        # identity in the pending record rather than signal a reusable PID.
        return False
    except ProcessLookupError:
        return True
    except (OSError, subprocess.TimeoutExpired):
        if stopped_parent:
            raise
        return False


def _pending_spawn_path(home: Path) -> Path:
    return lifecycle_control_dir(home) / 'spawn-pending.json'


# Process control permits three waits of at most 300 seconds for one child.
# The WMI dispatch can spend 10 seconds in PowerShell and 5 awaiting its result.
# A relay with a longer explicit allowance records that allowance instead.
SPAWN_RECOVERY_WAIT_SEC = 3 * 300.0 + 15.0


def _read_spawn_pending(path: Path) -> dict:
    if path.stat().st_size > 4096:
        raise ValueError('oversized pending spawn record')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not is_lower_hex(payload.get('attempt'), 32):
        raise ValueError('invalid pending spawn record')
    return payload


def _write_spawn_pending(path: Path, payload: dict) -> None:
    """Replace metadata without losing the original reservation on interruption."""
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _spawn_record_status(record) -> str:
    if not isinstance(record, dict) or type(record.get('pid')) is not int or not 0 < record['pid'] <= 0xFFFFFFFF:
        return 'unknown'
    expected = record.get('start')
    if expected is not None and not isinstance(expected, str):
        return 'unknown'
    observed = _spawn_process_identity(record['pid'])
    if observed == '' or (expected and observed and expected != observed):
        return 'gone'
    return 'live' if expected and observed == expected else 'unknown'


def _spawn_children_protection(home: Path, children: list[dict]) -> bool | None:
    """Protect the pidfile's daemon; None means its ownership is unreadable.

    Compare recorded child incarnations with the OS before treating a PID as
    this attempt's child. Unobservable identity cannot authorize stopping a
    process claimed by the pidfile. Stale-daemon recovery owns that decision.
    """
    try:
        raw = pidfile_path(home).read_text(encoding='utf-8')
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError):
        return None
    record = parse_pidfile_document(raw)
    if record is None or record['kind'] != 'current' or record['pid'] is None:
        return None
    for child in children:
        if child['pid'] != record['pid']:
            continue
        status = _spawn_record_status(child)
        if status == 'gone':
            continue
        if status != 'live':
            return None
        created = _spawn_created_at(child)
        published = record['fields'].get('started_at')
        import math

        if created is None or type(published) not in (int, float):
            return None
        try:
            if not math.isfinite(published) or published <= 0:
                return None
        except OverflowError:
            return None
        # Older Python runtimes stamp publication with a coarse wall clock.
        # A sub-tick difference is uncertainty, not proof of a reused PID.
        resolution = time.get_clock_info('time').resolution
        if os.name == 'nt':
            import ctypes

            adjustment, increment, disabled = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.c_int()
            query = ctypes.WinDLL('kernel32', use_last_error=True).GetSystemTimeAdjustment
            query.argtypes = [ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_int)]
            query.restype = ctypes.c_int
            if not query(ctypes.byref(adjustment), ctypes.byref(increment), ctypes.byref(disabled)):
                return None
            resolution = max(resolution, increment.value / 10_000_000)
        if published > time.time() + resolution:
            return None
        # Linux btime is in whole seconds and start ticks are also rounded.
        # They bound creation; they do not prove an exact wall timestamp.
        precision = 0.0 if os.name == 'nt' else 1.0 + 1.0 / os.sysconf('SC_CLK_TCK')
        if published >= created + precision:
            return True
        if published >= created:
            return None
        return None if created - published <= resolution else False
    return False


def _spawn_created_at(record: dict) -> float | None:
    """Native creation time, or its lower bound for Linux's rounded fields."""
    try:
        if os.name == 'nt':
            return (int(record['start']) - 116444736000000000) / 10_000_000
        boot, ticks = record['start'].rsplit(':', 1)
        if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != boot:
            return None
        for line in Path('/proc/stat').read_text().splitlines():
            if line.startswith('btime '):
                return int(line.split()[1]) + int(ticks) / os.sysconf('SC_CLK_TCK')
    except (OSError, ValueError, TypeError, AttributeError, OverflowError):
        pass
    return None


PIDFILE_WRITE_RETRY_DELAYS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)


@contextlib.contextmanager
def pidfile_publication_lock(path: Path):
    """Serialize publication and settlement through the same held OS lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f'.{path.name}.publish.lock').open('a+') as stream:
        for delay in PIDFILE_WRITE_RETRY_DELAYS:
            if delay:
                time.sleep(delay)
            try:
                if os.name == 'nt':
                    import msvcrt

                    stream.seek(0xFFFFFFFE)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}:
                    raise
        else:
            raise OSError(f'timed out waiting to publish daemon pidfile: {path}')
        yield


def _spawn_recovery_snapshot(home: Path):
    """Read independently durable ownership and time even if child state is lost."""
    path = _pending_spawn_path(home)
    try:
        stamp = path.stat().st_mtime
    except FileNotFoundError:
        return None
    damaged = False
    reason = None
    try:
        payload = _read_spawn_pending(path)
    except (OSError, ValueError):
        # Older or damaged reservations have no readable recorded write time.
        # Preserve their last write time once in a repaired envelope; polling
        # and subsequent cancellation must not restart the recovery allowance.
        payload = {'attempt': uuid.uuid4().hex}
        damaged = True
        reason = 'pending reservation is unreadable'
    attempt = None
    state = None
    raw_state = {}
    value = payload.get('path')
    if isinstance(value, str) and Path(value).is_absolute() and Path(value).name == f".daemon-outcome-{payload['attempt']}.json":
        attempt = DaemonSpawnAttempt.__new__(DaemonSpawnAttempt)
        attempt.path = Path(value)
        attempt.identity = payload['attempt']
        attempt.process = None
        attempt.pending_path = path
        try:
            state = raw_state = attempt._read()
        except (OSError, ValueError, KeyError, TypeError):
            reason = 'spawn state is missing or unreadable'
            try:
                if attempt.state_path.stat().st_size <= 16384:
                    raw_state = json.loads(attempt.state_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                pass
    else:
        reason = payload.get('recovery_reason') or reason or 'spawn state reference is unreadable'
    if not isinstance(raw_state, dict):
        raw_state = {}
    owner = payload.get('owner', raw_state.get('owner'))
    for key, default in (('written_at', min(stamp, time.time())), ('startup_allowance_sec', SPAWN_RECOVERY_WAIT_SEC)):
        value = payload.get(key)
        minimum = SPAWN_RECOVERY_WAIT_SEC if key == 'startup_allowance_sec' else 0
        maximum = threading.TIMEOUT_MAX if key == 'startup_allowance_sec' else time.time()
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            payload[key] = default
            damaged = True
    if 'owner' not in payload:
        payload['owner'] = owner
        damaged = True
    if damaged and reason:
        payload['recovery_reason'] = reason
    remaining = max(0.0, payload['written_at'] + payload['startup_allowance_sec'] - time.time())
    children = raw_state.get('children', [])
    if not isinstance(children, list) or raw_state.get('attempt') != payload['attempt']:
        children = []
    children = [child for child in children[:128] if isinstance(child, dict) and set(child) == {'pid', 'start'}]
    owner_status = _spawn_record_status(owner)
    child_statuses = [_spawn_record_status(child) for child in children]
    if state is not None:
        if state.get('settling'):
            reason = 'settlement was interrupted'
        elif state.get('launching'):
            reason = 'dispatch was interrupted'
        elif 'unknown' in child_statuses:
            reason = 'child identity is unobservable'
        elif owner_status == 'unknown':
            reason = 'owner identity is unobservable'
    return {
        'path': path, 'payload': payload, 'attempt': attempt, 'state': state,
        'owner': owner_status, 'children': children, 'child_statuses': child_statuses,
        'remaining': remaining, 'reason': reason, 'damaged': damaged,
    }


def pending_spawn_message(home: Path) -> str | None:
    """One actionable line for both native relays and package-backed callers."""
    import math

    try:
        snapshot = _spawn_recovery_snapshot(home)
    except OSError:
        return f'daecore: startup reservation {_pending_spawn_path(home)} is unreadable; remaining wait unknown (I/O failure).'
    if snapshot is None:
        return None
    reason = snapshot['reason'] or 'the elected spawner has not finished'
    if snapshot['owner'] == 'live':
        reason = 'the recorded owner is still alive'
    elif 'live' in snapshot['child_statuses']:
        reason = 'a recorded child still needs settlement'
    return (f"daecore: startup reservation {snapshot['path']} blocks daemon start; "
            f"remaining wait {math.ceil(snapshot['remaining'])}s minimum ({reason}).")


def settle_pending_spawn(home: Path) -> bool:
    """Recover a previous unsettled attempt while holding spawn.lock.

    Proven live owners are never expired, and proven live children must be
    settled. Lost evidence after owner death or an unobservable owner has a
    bounded lifetime: startup/lifetime leases still enforce one serving daemon.
    """
    path = _pending_spawn_path(home)
    try:
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        payload, attempt, state = (snapshot[key] for key in ('payload', 'attempt', 'state'))
        if snapshot['damaged']:
            _write_spawn_pending(path, payload)
        cancelled = payload.get('cancelled') or (state or {}).get('cancelled')
        if state and (state.get('settled') or snapshot['owner'] == 'gone' or cancelled):
            interrupted = state.get('launching') or state.get('settling')
            if not interrupted or 'live' in snapshot['child_statuses']:
                if attempt.finish():
                    return True
        snapshot = _spawn_recovery_snapshot(home)
        if snapshot is None:
            return True
        if snapshot['owner'] == 'live' or snapshot['remaining'] > 0:
            return False
        # The dispatch lock proves a broker is still alive even after its
        # requester dies. Never retire its authority while it can create a child.
        with contextlib.ExitStack() as held:
            directories = [home / 'relay']
            if attempt is not None:
                directories.append(attempt.path.parent)
            locked = []
            for directory in directories:
                if directory.exists() and not any(os.path.samefile(directory, other) for other in locked):
                    held.enter_context(DaemonSpawnAttempt._locked(directory))
                    locked.append(directory)
            publication_home = attempt.path.parent.parent if attempt is not None else home
            held.enter_context(pidfile_publication_lock(pidfile_path(publication_home)))
            snapshot = _spawn_recovery_snapshot(home)
            if snapshot is None:
                return True
            if snapshot['owner'] == 'live' or snapshot['remaining'] > 0:
                return False
            children = _spawn_child_tree(snapshot['children'])
            statuses = [_spawn_record_status(child) for child in children]
            protection = _spawn_children_protection(publication_home, children)
            if protection is None and 'live' in statuses:
                return False
            if protection is False:
                for child, status in zip(children, statuses):
                    if status == 'live' and not _stop_spawn_process(child, home=publication_home):
                        return False
            # Unknown publication authorizes no stop. After the bound, lost
            # evidence may retire only when no recorded child is proven live.
            # The one election serializes retirement and its audit line. No
            # later contender can repeatedly announce the same stale record.
            path.unlink()
            log_home = attempt.path.parent.parent if attempt is not None else home
            message = (f'daecore: released abandoned startup reservation {path}; '
                       f"reason={snapshot['reason'] or 'startup ownership could not be proved'}; "
                       f"waited {snapshot['payload']['startup_allowance_sec']:g}s")
            try:
                with boot_log_path(log_home).open('ab') as stream:
                    stream.write((message + '\n').encode('utf-8'))
            except OSError:
                print(message, file=sys.stderr)
            if attempt is not None:
                for artifact in (attempt.path, attempt.state_path):
                    try:
                        artifact.unlink(missing_ok=True)
                    except OSError:
                        pass
            return True
    except FileNotFoundError:
        return not path.exists()
    except (OSError, ValueError, KeyError, TypeError):
        return False


class DaemonSpawnAttempt:
    """One private result channel plus a direct or brokered child monitor."""

    def __init__(self, env: dict[str, str]) -> None:
        directory = daecore_home() / 'relay'
        directory.mkdir(parents=True, exist_ok=True)
        self.identity = uuid.uuid4().hex
        self.path = directory / f'.daemon-outcome-{self.identity}.json'
        self.process = None
        self.pending_path = None
        with self._locked(directory):
            self._sweep_stale(directory)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump({'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity, 'outcome': 'pending'}, stream)
            self._write({
                'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': self.identity,
                'owner': {'pid': os.getpid(), 'start': _spawn_process_identity(os.getpid())},
                'children': [],
            })
        env[SPAWN_OUTCOME_ENV] = str(self.path)

    @property
    def state_path(self) -> Path:
        # Older managed runtimes publish schema-1 outcomes by replacing the
        # entire result. Their admission receipt must not erase child custody.
        return self.path.with_name(f'.daemon-start-{self.identity}.json')

    def reserve(self, startup_allowance_sec: float = SPAWN_RECOVERY_WAIT_SEC) -> None:
        path = _pending_spawn_path(daecore_home())
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked(self.path.parent):
            state = self._read()
            with path.open('x', encoding='utf-8') as stream:
                json.dump({
                    'attempt': self.identity, 'path': str(self.path), 'owner': state['owner'],
                    'written_at': time.time(), 'startup_allowance_sec': max(SPAWN_RECOVERY_WAIT_SEC, startup_allowance_sec),
                }, stream)
                stream.flush()
                os.fsync(stream.fileno())
            self.pending_path = path
            state['reserved'] = True
            self._write(state)

    def _read(self) -> dict:
        if self.state_path.stat().st_size > 16384:
            raise ValueError('oversized spawn reservation')
        payload = json.loads(self.state_path.read_text(encoding='utf-8'))
        if (
            not isinstance(payload, dict)
            or payload.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != self.identity
            or not is_lower_hex(self.identity, 32)
            or self.path.name != f'.daemon-outcome-{self.identity}.json'
            or not isinstance(payload.get('children'), list)
            or len(payload['children']) > 128
            or any(not isinstance(child, dict) or set(child) != {'pid', 'start'}
                   or type(child['pid']) is not int or not 0 < child['pid'] <= 0xFFFFFFFF
                   or (child['start'] is not None and not isinstance(child['start'], str))
                   for child in payload['children'])
        ):
            raise ValueError('spawn reservation identity changed')
        return payload

    def _write(self, payload: dict) -> None:
        # Callers hold the result lock; a partial write fails closed on recovery.
        with self.state_path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())

    def _release_pending(self) -> None:
        if self.pending_path is not None and self.pending_path.exists():
            state = _read_spawn_pending(self.pending_path)
            if state.get('attempt') == self.identity:
                self.pending_path.unlink(missing_ok=True)

    def finish(self) -> bool:
        """Cancel dispatch, settle children, then retire the attempt's authority."""
        try:
            if not self.state_path.exists():
                return self.pending_path is None or not self.pending_path.exists() or (
                    _read_spawn_pending(self.pending_path).get('attempt') != self.identity
                )
            if self.pending_path is not None:
                # Cancellation must remain visible even when a paused broker
                # holds the result lock longer than this waiter's lock budget.
                pending = _read_spawn_pending(self.pending_path)
                if pending.get('attempt') != self.identity:
                    return False
                _write_spawn_pending(self.pending_path, {**pending, 'cancelled': True})
            with self._locked(self.path.parent), pidfile_publication_lock(pidfile_path(self.path.parent.parent)):
                state = self._read()
                if state.get('settled'):
                    self._release_pending()
                    self.path.unlink(missing_ok=True)
                    self.state_path.unlink(missing_ok=True)
                    return True
                state['cancelled'] = True
                children = state['children'] = _spawn_child_tree(state.get('children', []))
                self._write(state)
                protection = _spawn_children_protection(self.path.parent.parent, children)
                if protection is None:
                    return False
                if not protection:
                    interrupted = bool(state.get('settling'))
                    state['settling'] = True
                    self._write(state)

                    def remember_children(found):
                        for child in found:
                            if child not in children:
                                children.append(child)
                        self._write(state)

                    log = boot_log_path(self.path.parent.parent)
                    try:
                        with log.open('ab') as stream:
                            stream.write(b'daecore: daemon start failed or timed out; stopping owned children before releasing spawn election\n')
                    except OSError:
                        pass
                    settled = [
                        _stop_spawn_process(child, self.process, remember_children, home=self.path.parent.parent)
                        for child in list(children)
                    ]
                    state['settling'] = interrupted
                    self._write(state)
                    if interrupted or state.get('launching') or not all(settled):
                        return False
                state['settled'] = True
                self._write(state)
                self._release_pending()
                self.path.unlink(missing_ok=True)
                self.state_path.unlink()
            poll = getattr(self.process, 'poll', None)
            if callable(poll):
                poll()  # Reap a directly owned POSIX child.
            return True
        except (OSError, ValueError, KeyError, TypeError):
            # The next elected spawner retries settlement or bounded recovery.
            return False

    @staticmethod
    @contextlib.contextmanager
    def _locked(directory: Path):
        # Publication replaces the result inode. Serialize on a separate,
        # persistent file so close and stale cleanup cannot race that replace.
        # This lock is independent of spawn.lock, held by the waiting spawner.
        fd = os.open(
            directory / '.daemon-outcomes.lock',
            os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600,
        )
        try:
            deadline = time.monotonic() + 1.0
            while True:
                try:
                    if os.name == 'nt':
                        import msvcrt

                        os.lseek(fd, 0xFFFFFFFE, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if (
                        exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}
                        or time.monotonic() >= deadline
                    ):
                        raise
                    time.sleep(0.01)
            yield
        finally:
            os.close(fd)

    @staticmethod
    def _sweep_stale(directory: Path) -> None:
        import re

        # reserve() shares this publication lock with the sweep. The external
        # reservation, not a state-file flag, protects both named artifacts.
        protected = set()
        try:
            pending = _read_spawn_pending(_pending_spawn_path(directory.parent))
            outcome = Path(pending['path'])
            protected = {outcome, outcome.with_name(f".daemon-start-{pending['attempt']}.json")}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            return  # Cannot prove which artifacts a damaged record still owns.
        # Age out unreferenced leftovers after a day, at most 128 per attempt.
        # Include the longer temporary names used by earlier publishers.
        cutoff = time.time() - 86400
        removed = 0
        with os.scandir(directory) as entries:
            for entry in entries:
                if not re.fullmatch(
                    r'\.daemon-(?:outcome-[0-9a-f]{32}\.(?:json(?:\.[0-9a-f]{32}\.tmp)?|tmp)|start-[0-9a-f]{32}\.json)',
                    entry.name,
                ):
                    continue
                if Path(entry.path) in protected:
                    continue
                try:
                    if entry.is_file(follow_symlinks=False) and entry.stat().st_mtime < cutoff:
                        os.unlink(entry.path)
                        removed += 1
                        if removed >= 128:
                            break
                except (OSError, ValueError, AttributeError):
                    pass

    @property
    def pid(self):
        return getattr(self.process, 'pid', None)

    def poll(self):
        return self.process.poll() if self.process is not None else None

    def outcome(self) -> str | None:
        try:
            # Windows readers do not share deletion: an unlocked read can
            # reject the publisher's rename and lose the only child result.
            with self._locked(self.path.parent):
                if self.path.stat().st_size > 4096:
                    return None
                payload = json.loads(self.path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(payload, dict)
            or set(payload) != {'schema', 'attempt', 'outcome', 'pid'}
            or type(payload.get('schema')) is not int
            or payload['schema'] != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != self.identity
            or not isinstance(payload.get('outcome'), str)
            or payload.get('outcome') not in _SPAWN_OUTCOMES
            or type(payload.get('pid')) is not int
            or payload['pid'] <= 0
        ):
            return None
        return payload['outcome']

    def close(self) -> None:
        if self.pending_path is not None:
            finish_spawn_attempt(self)
            return
        try:
            with self._locked(self.path.parent):
                self.path.unlink(missing_ok=True)
                self.state_path.unlink(missing_ok=True)
                self._release_pending()
        except (OSError, ValueError):
            # Leave cleanup to the bounded sweep if serialization is
            # unavailable; never unlink underneath an active publisher.
            pass


def tracked_daemon_popen(cmd, *, reservation_path: Path | None = None, **kwargs):
    """Serialize child creation/identity publication with attempt cancellation.

    The broker and serve handoff use the same reservation as the spawner.
    Removing it prevents even a broker dispatched after the caller timed out
    from creating a child. Holding its lock covers the creation-to-record gap.
    """
    import subprocess

    if os.name == 'nt':
        kwargs['creationflags'] = kwargs.get('creationflags', 0) | subprocess.CREATE_NO_WINDOW
    value = kwargs.get('env', {}).get(SPAWN_OUTCOME_ENV)
    if not value:
        return subprocess.Popen(cmd, **kwargs)
    attempt = DaemonSpawnAttempt.__new__(DaemonSpawnAttempt)
    attempt.path = Path(value)
    attempt.identity = attempt.path.stem.removeprefix('.daemon-outcome-')
    with attempt._locked(attempt.path.parent):
        state = attempt._read()
        if state.get('cancelled'):
            raise OSError('daemon spawn attempt was cancelled')
        if state.get('reserved'):
            # Recovery may retire an unreadable attempt while a broker is
            # paused. Its private state cannot authorize a later dispatch.
            # A WMI broker inherits the service's environment. Its caller
            # supplies the already resolved control path across that boundary.
            pending = _read_spawn_pending(
                reservation_path if reservation_path is not None
                else _pending_spawn_path(attempt.path.parent.parent)
            )
            if pending['attempt'] != attempt.identity:
                raise OSError('daemon spawn reservation was released')
        state['launching'] = True
        attempt._write(state)
        try:
            process = subprocess.Popen(cmd, **kwargs)
        except OSError:
            state['launching'] = False
            attempt._write(state)
            raise
        pid = getattr(process, 'pid', None)
        if type(pid) is int:
            state.setdefault('children', []).append({'pid': pid, 'start': _spawn_process_identity(pid)})
        state['launching'] = False
        try:
            attempt._write(state)
        except OSError:
            # Acceptance is already certain. Return the direct handle; the
            # incomplete reservation remains fail-closed if recovery needs it.
            pass
        return process


def publish_spawn_outcome(outcome: str, *, only_if_pending: bool = False) -> None:
    """Atomically answer the spawner without changing the CLI exit contract.

    An absent or unwritable channel never changes serving admission. Its
    consumer treats missing evidence as an unclassified exit, never a peer
    startup or permission to try another launcher.
    """
    if outcome not in _SPAWN_OUTCOMES:
        raise ValueError('unknown daemon spawn outcome')
    value = os.environ.get(SPAWN_OUTCOME_ENV)
    if not value:
        return
    path = Path(value)
    # Do not append a second UUID to the reservation's full name: on Windows
    # that can exceed the path limit even when the reservation itself fits.
    temporary = path.with_name(f'.daemon-outcome-{uuid.uuid4().hex}.tmp')
    try:
        with DaemonSpawnAttempt._locked(path.parent):
            if path.stat().st_size > 4096:
                return
            reservation = json.loads(path.read_text(encoding='utf-8'))
            if (
                not isinstance(reservation, dict)
                or reservation.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
                or not is_lower_hex(reservation.get('attempt'), 32)
                or path.name != f".daemon-outcome-{reservation['attempt']}.json"
                # Handoff is pending until the successor decides admission.
                or (only_if_pending and reservation.get('outcome') not in {'pending', 'handed-off'})
            ):
                return
            payload = {
                'schema': SPAWN_OUTCOME_SCHEMA_VERSION, 'attempt': reservation['attempt'],
                'outcome': outcome, 'pid': os.getpid(),
            }
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
    except (OSError, ValueError):
        pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def report_spawn_failure(function):
    """Record unclassified early returns and exceptions from the serve entry."""
    from functools import wraps

    @wraps(function)
    def wrapped(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        finally:
            publish_spawn_outcome('failed', only_if_pending=True)
    return wrapped


def spawn_wait_disposition(process) -> str:
    """Classify typed evidence; poll is only liveness, never an exit-code policy."""
    if process is None:
        return 'wait'
    reader = getattr(process, 'outcome', None)
    outcome = reader() if callable(reader) else None
    exited = False
    if outcome is None:
        try:
            exited = process.poll() is not None
        except OSError:
            return 'wait'
        if exited and callable(reader):
            # Exit observation follows all of the child's publication work.
            # The first read may have raced its final atomic result write.
            outcome = reader()
    if outcome in {'peer-startup', 'lifecycle-busy', 'handed-off'}:
        return 'wait'
    if outcome in _SPAWN_OUTCOMES:
        return 'stop'
    return 'unknown' if exited else 'wait'


def finish_spawn_attempt(process) -> None:
    if isinstance(process, DaemonSpawnAttempt) and not process.finish():
        print(pending_spawn_message(process.path.parent.parent) or
              f'daecore: daemon start could not be settled: {process.path}', file=sys.stderr)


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
    from shutil import which

    path = _spawn_request_path()
    executable = os.path.abspath(which(cmd[0], path=env.get('PATH')) or os.path.expanduser(cmd[0]))
    payload = json.dumps({
        "schema": _SPAWN_REQUEST_SCHEMA,
        "cmd": [executable, *cmd[1:]],
        "env": dict(env),
        # WMI supplies its own working directory to the broker. Preserve the
        # caller's directory so every relative path override keeps its meaning.
        "cwd": os.path.abspath(cwd) if cwd is not None else os.getcwd(),
        "boot_log": os.path.abspath(boot_log_path) if boot_log_path is not None else None,
        "reservation": str(_pending_spawn_path(daecore_home())),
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
    if executable.name.lower() == "pythonw.exe":
        executable = executable.with_name("python.exe")
    return executable.absolute()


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
    # The broker uses a console interpreter with explicit no-window flags;
    # it never relies on a GUI venv redirector's error behavior.
    source = (
        "$ErrorActionPreference='Stop';"
        "$s=New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly "
        # WMI's ErrorMode uses its own value map: critical=2, GP=8, open=16.
        "-Property @{CreateFlags=[uint32]134218240;ShowWindow=[uint16]0;ErrorMode=[uint16]26};"
        "$r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
        "-Arguments @{CommandLine=$env:DAECORE_WMI_SPAWN_COMMAND;ProcessStartupInformation=$s};"
        "if([int]$r.ReturnValue -ne 0){exit 3}"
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
        if completed.returncode == 3:
            return False, None
        accepted = True
        if completed.returncode != 0:
            return True, None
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
    except subprocess.TimeoutExpired:
        # The WMI request may have created a broker before its client timed
        # out. Preserve the request and wait; a second launcher is unsafe.
        accepted = True
        return True, None
    except OSError:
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
        "schema", "cmd", "env", "cwd", "boot_log", "reservation",
    }:
        return 2
    cmd = data.get("cmd")
    env = data.get("env")
    cwd = data.get("cwd")
    boot_log_path = data.get("boot_log")
    reservation = data.get("reservation")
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
        or not isinstance(reservation, str)
    ):
        return 2
    reservation_path = Path(reservation)
    if not reservation_path.is_absolute() or reservation_path.name != 'spawn-pending.json':
        return 2
    try:
        # Preserve the external-control invariant without consulting the WMI
        # service's home or control environment. This validation creates nothing.
        control = validate_external_control_dir(reservation_path.parent, (request_path.parent.parent,))
    except (OSError, RuntimeError, ValueError):
        return 2
    reservation_path = control / reservation_path.name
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
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = tracked_daemon_popen(cmd, reservation_path=reservation_path, **kwargs)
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


def spawn_daemon_process(
    cmd: list[str],
    *,
    env: dict[str, str] | None,
    cwd: str | None,
    boot_log,
    startup_allowance_sec: float = SPAWN_RECOVERY_WAIT_SEC,
) -> tuple[bool, object | None]:
    """Spawn directly when uncontained; use the WMI broker inside a job."""
    import subprocess

    child_env = dict(os.environ) if env is None else dict(env)
    attempt = DaemonSpawnAttempt(child_env)
    try:
        attempt.reserve(startup_allowance_sec)
    except OSError:
        attempt.close()
        if boot_log is not None:
            boot_log.close()
        raise
    boot_log_path = None if boot_log is None else str(Path(boot_log.name))
    if os.name == "nt" and _windows_process_in_job():
        if boot_log is not None:
            boot_log.close()
        try:
            accepted, attempt.process = _spawn_via_windows_broker(
                cmd,
                env=child_env,
                cwd=cwd,
                boot_log_path=boot_log_path,
            )
            if not accepted:
                attempt.close()
                return False, None
            return True, attempt
        except OSError:
            attempt.close()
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
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )
    else:
        kwargs["start_new_session"] = True
    try:
        process = tracked_daemon_popen(cmd, **kwargs)
    except OSError:
        attempt.close()
        return False, None
    finally:
        if boot_log is not None:
            try:
                boot_log.close()
            except OSError:
                pass
    attempt.process = process
    return True, attempt


_DAEMON_SPAWN_ELECTION = threading.Lock()
_DAEMON_SPAWN_POLL_SEC = 0.1


@contextlib.contextmanager
def daemon_spawn_election(home: Path):
    """Try the same user-wide OS lock as process_control.spawn_lock.

    The Windows byte matches _exclusive_lock's past-EOF byte. Interoperability
    tests cover both directions; the relay cannot import the package helper.
    Closing the handle, including on process death, releases ownership. The
    persistent file must never be unlinked or replaced by a contender.
    """
    path = lifecycle_control_dir(home) / 'spawn.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_BINARY', 0), 0o600)
    try:
        try:
            if os.name == 'nt':
                import msvcrt

                os.lseek(fd, 0xFFFFFFFE, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}:
                raise
            yield False
            return
        yield settle_pending_spawn(home)
    finally:
        os.close(fd)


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


def _spawn_elected_daemon(host: str, port: int, *, deadline: float) -> bool:
    """Recheck admission and keep one accepted child inside the held election."""
    turn = _spawn_turn(host, port, deadline=deadline)
    if turn == 'ready':
        return True
    if turn != 'lead':
        return False
    selection = select_runtime(daecore_home())
    for index, prefix in enumerate(_daecore_serve_commands(selection)):
        if deadline - time.monotonic() <= 0:
            return False
        if index:
            turn = _spawn_turn(host, port, deadline=deadline)
            if turn != 'lead':
                return turn == 'ready'
        cmd = [*prefix, 'serve', '--host', host, '--port', str(port)]
        accepted, process = spawn_daemon_process(
            cmd, env=_relay_spawn_env(prefix, selection), cwd=None,
            boot_log=_open_daemon_boot_log(cmd),
            startup_allowance_sec=max(SPAWN_RECOVERY_WAIT_SEC, deadline - time.monotonic()),
        )
        if not accepted:
            continue
        try:
            return _wait_local_daemon_identity(
                host, port, max(0.0, deadline - time.monotonic()), process=process,
            )
        finally:
            finish_spawn_attempt(process)
    return _local_daemon_identity(host, port)


def _maybe_spawn_daemon(host: str, port: int, timeout: float) -> bool:
    """Elect across threads and processes, then start or attach within a budget.

    Losers observe identity without taking the lifecycle lease. The elected
    relay owns spawn.lock through child refusal, failure, publication, or its
    deadline. Serve's startup and lifetime leases remain authoritative if a
    relay dies between creating a child and that child's startup acquisition.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    if not _DAEMON_SPAWN_ELECTION.acquire(timeout=max(0.0, deadline - time.monotonic())):
        return _local_daemon_identity(host, port)
    try:
        while True:
            refusal = _native_uninstall_spawn_refusal()
            if refusal is not None:
                print(json.dumps(refusal, sort_keys=True), file=sys.stderr)
                return False
            with daemon_spawn_election(daecore_home()) as elected:
                if elected:
                    return _spawn_elected_daemon(host, port, deadline=deadline)
            if (
                _native_lifecycle_state() == 'enabled'
                and not _update_in_progress()
                and _native_maintenance_artifact_refusal() is None
                and _local_daemon_identity(host, port)
            ):
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                message = pending_spawn_message(daecore_home())
                if message:
                    print(message, file=sys.stderr)
                return False
            time.sleep(min(_DAEMON_SPAWN_POLL_SEC, remaining))
    except (OSError, UnsafeControlPathError, DaemonRuntimeError) as exc:
        print(f'daecore relay: cannot start daemon: {exc}', file=sys.stderr)
        return False
    finally:
        _DAEMON_SPAWN_ELECTION.release()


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


def authoring_hook_main(host: str) -> None:
    """Small optional entrypoint used by setup's rollback-safe hook bootstrap."""
    force_utf8_stdio()
    try:
        payload = json.loads(sys.stdin.read(1024 * 1024))
        output = _authoring_hook(payload, host)
    except (ValueError, TypeError, OSError):
        output = {}
    print(json.dumps(output, ensure_ascii=False))


def main() -> None:
    """Console / module entry point for the native-free relay.

    Refuses cleanly while an update is in progress (the host reconnects after),
    resolves + (best-effort) spawns the daemon, then runs the stdio<->HTTP pump.
    """
    force_utf8_stdio()
    if len(sys.argv) == 3 and sys.argv[1] == "--authoring-hook":
        authoring_hook_main(sys.argv[2])
        return
    start_parent_watchdog()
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
