"""Wire and control-plane contract shared by the stdio relay, the daemon, the launcher and setup.

This module is the one owner of every literal they must agree on: routes, headers, JSON keys, refusal kinds,
file names, states and schema numbers, with the ticket derivations and the record validators that read them.
The daemon imports these names. The Rust build reads the same constants
from the generated startup helper, which imports only the standard library.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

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

# Exported to the Rust program by relay/contract.py. MCP versions with an
# initialize exchange on the host side and a sessionless service can differ.
_MCP_PROTOCOL_VERSION = "2025-11-25"
_DAEMON_MCP_PROTOCOL_VERSION = "2026-07-28"
_DISCOVER_ID_PREFIX = "daecore-relay-discover-"
_SUBSCRIPTION_META_KEY = "io.modelcontextprotocol/subscriptionId"
_UNAVAILABLE_INSTRUCTIONS = (
    "Daecore was unavailable when this session started; its tools appear once "
    "it is reachable. Reconnecting the Daecore MCP server (/mcp in Claude Code) "
    "loads its full guidance."
)
_ATTACH_CONTROL_TIMEOUT_SEC = 5
_ATTACH_RELEASE_TIMEOUT_SEC = 2
_ATTACH_SPAWN_ATTEMPT_LIMIT = 3
_HANDSHAKE_START_WAIT_SEC = 20


def endpoint_digest(url: str, host: str, port: int, explicit: bool) -> str:
    """Bind the manual connection to the checked endpoint without exposing its URL in argv."""
    return hashlib.sha256(json.dumps([url, host, port, explicit]).encode()).hexdigest()


# MCP tools and HTTP retrieval share one execution deadline. The relay and CLI allow another
# 15 seconds for the response, independently of daemon startup and attachment.
TOOL_TIMEOUT_SEC = 30.0
TOOL_RESPONSE_TIMEOUT_SEC = TOOL_TIMEOUT_SEC + 15.0
MAX_INFLIGHT_REQUESTS = 8
TOOL_TIMEOUT_META_KEY = 'daecore/toolTimeoutSec'


def tool_timeout(params) -> float:
    """Clamp an optional relay execution allowance; malformed limits never reset it."""
    meta = params.get('_meta') if isinstance(params, dict) else None
    if not isinstance(meta, dict) or TOOL_TIMEOUT_META_KEY not in meta:
        return TOOL_TIMEOUT_SEC
    value = meta[TOOL_TIMEOUT_META_KEY]
    if type(value) not in (int, float) or value < 0 or (type(value) is float and not math.isfinite(value)):
        raise ValueError('tool timeout must be a finite nonnegative number')
    return float(min(value, TOOL_TIMEOUT_SEC))


# Optional update-window negotiation, independent of relay framing version.
# A predecessor advertises this only once it implements the frozen facade and
# fence handshake. Missing or unknown versions retain ordinary offline update.
UPDATE_WINDOW_CAPABILITY = 'update_frozen_reads'
UPDATE_WINDOW_VERSION = 1
UPDATE_WINDOW_ROUTE = '/admin/maintenance/read-window'
UPDATE_WINDOW_READ_TOOLS = frozenset({'recall', 'browse', 'inspect', 'health'})
MCP_TOOL_MAINTENANCE_ERROR_CODE = -32035


def supports_update_window(capabilities) -> bool:
    if not isinstance(capabilities, dict):
        return False
    version = capabilities.get(UPDATE_WINDOW_CAPABILITY)
    return type(version) is int and version == UPDATE_WINDOW_VERSION


def update_window_refusal(retry_after_sec: int) -> dict:
    """MCP error fields shared by the daemon and relay; never a queued write.

    The retry hint comes from this machine's measured update intervals. A
    caller without that evidence retains offline mode and its existing error.
    """
    if type(retry_after_sec) is not int or retry_after_sec <= 0:
        raise ValueError('an update refusal requires a positive measured retry estimate')
    return {
        'code': MCP_TOOL_MAINTENANCE_ERROR_CODE,
        'message': f'Daecore is updating; retry in about {retry_after_sec} s',
        'data': {
            'maintenance_active': True,
            'retryable': True,
            'retry_after_sec': retry_after_sec,
        },
    }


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
TICKET_TIMED_OUT = "timed-out"
TICKET_NO_ROUTE = "no-route"
TICKET_UNPROVEN = "unproven"
TICKET_MALFORMED = "malformed"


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

# ``kind`` of the structured lifecycle refusals printed to stderr as JSON.
LIFECYCLE_MAINTENANCE_KIND = "daecore.lifecycle.maintenance"
LIFECYCLE_DISABLED_KIND = "daecore.lifecycle.disabled"
UNINSTALL_RECOVERY_KIND = "daecore.lifecycle.uninstall-recovery"
HOME_UNAVAILABLE_KIND = "daecore.lifecycle.home-unavailable"

# The words people and agents read about Daecore's on/off state, the same
# wherever the relay, launcher, server, spawn guard or CLI says it; tests
# compare these names, so a wording change is one edit here.
TURNED_OFF_NOTICE = "Daecore is turned off; run `daecore enable` to turn it back on"
ON_OFF_UNREADABLE = "Daecore cannot read its on/off setting"
STAYS_OFF_NOTICE = f"{ON_OFF_UNREADABLE}, so it stays off; run `daecore status`"
# The readiness failure Daecore reports when a model will not load, and the
# one command that repairs missing or damaged local models.
READINESS_MODELS_MISSING = "models-missing"
MODEL_REPAIR_COMMAND = "daecore update --models"

# Files under the Daecore home the relay reads and the daemon or updater writes.
PIDFILE_NAME = "daemon.pid"
UPDATE_LOCK_NAME = "update.lock"
BOOT_LOG_NAME = "daemon-boot.log"
SENTINEL_FILENAME = "disabled"
# One marker per disabled workspace, named for its folder; nothing is written in the workspace.
DISABLED_WORKSPACES_DIRNAME = "disabled-workspaces"

# ``daemon.pid`` document schema and lifecycle states (parser below).
PIDFILE_SCHEMA = 3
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
SPAWN_LOCK_NAME = "spawn.lock"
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
UNINSTALL_INTENT_KEYS = frozenset({
    "purge", "system_home", "store_targets", "home_id",
    "key_deletion", "bundle_proof", "manifest", "host_items",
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
    try:
        return parsed.astimezone(UTC)
    except OverflowError:
        # A representable local time can fall outside the UTC range.
        return None


RELEASE_NOTICE_LOCK_PURPOSE = "release-notice"


def parse_pidfile_document(raw: str) -> dict | None:
    """Classify one ``daemon.pid`` document.

    Returns ``{kind, schema, state, pid, fields}`` or ``None`` when the
    document is absent-equivalent or malformed. ``kind`` is ``current``
    (this schema) or ``unsupported`` (newer schema); a pre-schema document
    (a bare integer PID or a dict without ``schema``) is malformed, because
    no supported daemon writes one. ``daecore.daemon.pidfile`` wraps this dict
    into its ``PidfileRead`` record; trust is decided per caller from its
    documented row, never here. The relay's own rows: ``host``/``port``/
    ``python_executable`` plus the generation tuple from ``fields``;
    ``attach_token`` only from a ``current`` document.
    """
    text = raw.strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    raw_pid = data.get("pid")
    if isinstance(raw_pid, bool):
        parsed_pid = None
    else:
        try:
            parsed_pid = int(raw_pid) if raw_pid is not None else None
        except (TypeError, ValueError, OverflowError):
            # OverflowError: JSON numbers beyond float range parse as infinite.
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
    """Build a daemon HTTPS URL, bracketing an IPv6 host exactly once."""
    if not path.startswith('/'):
        raise ValueError('HTTP endpoint path must start with /')
    normalized = str(host).strip()
    authority_host = (
        normalized
        if normalized.startswith('[') and normalized.endswith(']')
        else f'[{normalized}]' if ':' in normalized else normalized
    )
    return f'https://{authority_host}:{int(port)}{path}'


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
    """The structured uninstall-journal verdict. Waiting cures none: a person finishes or repairs it."""
    return {
        'kind': UNINSTALL_RECOVERY_KIND,
        'status': status,
        'spawn_allowed': spawn_allowed,
        'retryable': False,
        'reason': reason,
        'transaction_id': transaction_id,
        'disposition': disposition,
        'applied': applied,
    }


def home_refusal(*, status: str, home: str, moved_to: str | None = None) -> dict:
    """The verdict on a folder that is no Daecore home: ``moved``, ``set_aside`` or ``missing``.

    Waiting cannot cure any of them, so none is retryable.
    """
    return {
        'kind': HOME_UNAVAILABLE_KIND,
        'status': status,
        'spawn_allowed': False,
        'retryable': False,
        'home': home,
        'moved_to': moved_to,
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
    created_at = payload['created_at']
    # fromisoformat accepts any one character between date and time, including
    # an unpaired surrogate that the intent hash cannot encode.
    if not is_unicode_scalar_text(created_at) or parse_time(created_at) is None:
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
    try:
        matches = isinstance(plan_hash, str) and plan_hash == canonical_sha256(intent)
    except UnicodeEncodeError:
        # An escaped lone surrogate has no UTF-8 form, so no plan hash can match.
        matches = False
    if not matches:
        return 'uninstall journal plan hash mismatch'
    transaction_id = payload.get('transaction_id')
    if not isinstance(transaction_id, str) or not transaction_id:
        return 'uninstall transaction id is invalid'
    phase = payload.get('phase')
    if not isinstance(phase, str) or phase not in UNINSTALL_JOURNAL_PHASES:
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
    if set(intent) != UNINSTALL_INTENT_KEYS:
        return 'uninstall journal intent fields do not match the supported schema'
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
