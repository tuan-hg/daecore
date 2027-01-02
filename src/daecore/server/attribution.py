"""Shared MCP request attribution: agent runtime + connection-episode identity.

Single owner of the (agent_runtime, agent_session) contract consumed by
search telemetry, the rate limiter, and the tool-call audit. Under MCP SDK v2 the
``ServerSession`` handlers receive is a per-request proxy, so an identity
stamped on it dies with the request; the durable carriers are, in precedence
order:

1. the relay-attested connection episode in ``params._meta['daecore/episode']``
   (minted once per host<->relay attachment; survives daemon swaps),
2. for handshake-era connections, a stamp-once id in the SDK ``Connection``
   per-connection scratch ``state`` (stdio and legacy streamable HTTP),
3. the fail-closed ``unattributed_session`` constant for modern-era requests
   that carry no episode (the modern ``Connection`` is per-request, so its
   scratch would fragment exactly like the session proxy),
4. one process-lifetime id for ctx-less callers (CLI, warmup, tests).

The episode is transport-supplied. An authenticated direct client can still
claim one; it grants no authority and feeds only telemetry and rate-limit
bucketing.
"""
from __future__ import annotations

import re
import uuid as _uuid_mod

from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

from daecore.memory.records.authoring import model_key, model_name, validate_host_report
from daecore.relay_support.protocol import CWD_META_KEY, EPISODE_META_KEY, PROGRAM_META_KEY

CONNECTION_STATE_KEY = 'daecore_episode'
UNATTRIBUTED_SESSION = 'unattributed_session'
_UNKNOWN_RUNTIME = 'unknown'
_EPISODE_MAX_LEN = 128

# One id per daemon process for ctx-less attribution. Previously three
# modules each minted their own, so a ctx-less recall, rate-limit key, and
# tool-runtime id in one process were mutually unattributable.
_PROCESS_SESSION_ID = str(_uuid_mod.uuid4())


def extract_agent_attribution(ctx) -> tuple[str, str]:
    """Return ``(agent_runtime, agent_session)`` for an MCP Context."""
    return _runtime_name(ctx), _session_identity(ctx)


def from_program(ctx) -> bool:
    """Whether a program sent the request, as its relay marks it, and not an agent app with a person before it."""
    return (_request_meta(ctx) or {}).get(PROGRAM_META_KEY) is True


def is_agent_host(ctx) -> bool:
    """Whether the caller is an agent app that can show its user a suggestion. A name grants no access.

    Agent apps send their own names, and setup cannot list them all. Setup's
    readiness check and the installation verifier call health under the MCP
    SDK's default name, ``mcp``; a caller that sends no name is ``unknown``.
    A program names itself too, so the relay marks its requests.
    """
    return not from_program(ctx) and _runtime_name(ctx) not in {_UNKNOWN_RUNTIME, 'mcp'}


def memory_producer_id(agent_runtime: str | None) -> str:
    """Return durable authored provenance for one trusted host adapter.

    ``unknown`` is a telemetry sentinel, not a producer identity.  A request
    without MCP client information therefore records the honest generic
    ``host-agent`` subtype instead of persisting that diagnostic sentinel.
    The model-facing tool has no producer argument, so callers cannot select
    this value themselves.
    """
    normalized = str(agent_runtime or '').strip()
    if not normalized or normalized == _UNKNOWN_RUNTIME:
        return 'host-agent'
    return normalized


def telemetry_client_id(agent_runtime: str | None, agent_session: str | None) -> str:
    """The ``runtime:session`` identity every telemetry row carries.

    One spelling for read-audit, write-audit, rate-limit, timeout, and busy
    rows, so one session can be followed across all of them.
    """
    return f'{agent_runtime or _UNKNOWN_RUNTIME}:{agent_session}'


def _runtime_name(ctx) -> str:
    if ctx is None:
        return _UNKNOWN_RUNTIME
    try:
        params = ctx.session.client_params
    except (AttributeError, ValueError):
        params = None
    if params is None:
        return _UNKNOWN_RUNTIME
    info = getattr(params, 'client_info', None)
    name = getattr(info, 'name', None) if info is not None else None
    if not name:
        return _UNKNOWN_RUNTIME
    return '-'.join(str(name).lower().split()) or _UNKNOWN_RUNTIME


def _session_identity(ctx) -> str:
    if ctx is None:
        return _PROCESS_SESSION_ID
    episode = _episode_from_meta(ctx)
    if episode is not None:
        return episode
    try:
        conn = ctx.session._connection
    except (AttributeError, ValueError):
        return UNATTRIBUTED_SESSION
    if getattr(conn, 'protocol_version', None) not in HANDSHAKE_PROTOCOL_VERSIONS:
        return UNATTRIBUTED_SESSION
    state = getattr(conn, 'state', None)
    if not isinstance(state, dict):
        return UNATTRIBUTED_SESSION
    existing = state.get(CONNECTION_STATE_KEY)
    if existing is None:
        # Requests use separate SDK session proxies. setdefault binds all of
        # them to one connection identity even when first requests race.
        existing = state.setdefault(CONNECTION_STATE_KEY, str(_uuid_mod.uuid4()))
    return existing if isinstance(existing, str) and existing else UNATTRIBUTED_SESSION


def _episode_from_meta(ctx) -> str | None:
    """Read the relay-stamped episode from the SDK's request metadata."""
    meta = _request_meta(ctx)
    value = meta.get(EPISODE_META_KEY) if meta is not None else None
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()[:_EPISODE_MAX_LEN]


def request_cwd(ctx) -> str | None:
    """Read the relay's launch directory; absent evidence stays unresolved."""
    meta = _request_meta(ctx)
    value = meta.get(CWD_META_KEY) if meta is not None else None
    return value if isinstance(value, str) and value.strip() else None


def _request_meta(ctx) -> dict | None:
    """SDK v2 carries request metadata as a dictionary on every protocol."""
    try:
        meta = ctx.request_context.meta
    except (AttributeError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


class InvalidModelDeclaration(ValueError):
    """A caller declared an authoring model the write cannot record."""


def declared_model(model: object) -> str | None:
    """Normalize the caller-declared authoring model; ``None`` declares unknown.

    This is provenance the caller asserts, not a verified fact: Daecore never
    guesses a model from the client, the session, or its own serving models.
    Spelling is preserved after trimming so distinct declarations stay
    distinct attribution groups.
    """
    try:
        return model_name(model)
    except ValueError as exc:
        raise InvalidModelDeclaration(str(exc)) from exc


# Codex sends its turn's metadata, the model among it, with every tool call.
CODEX_TURN_META_KEY = 'x-codex-turn-metadata'
CODEX_CALL_META_KEY = 'callId'


def _host_report(meta: dict) -> dict | None:
    """The per-call model evidence a host sent with this request, if any.

    Raises ``ValueError`` when the evidence is present but cannot be read.
    """
    turn = meta.get(CODEX_TURN_META_KEY)
    if turn is None:
        return None
    if not isinstance(turn, dict):
        raise ValueError('host turn metadata must be an object')
    return validate_host_report({
        'host': 'codex', 'basis': 'execution_step', 'model': turn.get('model'),
        'session_id': turn.get('session_id'), 'turn_id': turn.get('turn_id'), 'agent_id': None,
        'tool_call_id': meta.get(CODEX_CALL_META_KEY),
    })


# A model name's words: runs of letters and runs of digits, compared without case.
_MODEL_WORDS = re.compile(r'[^\W\d_]+|\d+')


def _names_reported_model(declared: str, reported: str) -> bool:
    """Whether a declaration names the model the host reported.

    One model in two spellings does, compared as filters and groups compare
    models. So does its family given by the reported name's leading words, as
    an agent's instructions often name it: "GPT-6" for ``gpt-6.3-astra``.
    Another version, a name that only starts alike (``gpt-6`` for ``gpt-60``)
    and a longer name than the host reports do not.
    """
    if model_key(declared) == model_key(reported):
        return True
    words = _MODEL_WORDS.findall(declared.lower())
    return bool(words) and _MODEL_WORDS.findall(reported.lower())[:len(words)] == words


def resolve_model_attribution(model: object, ctx) -> tuple[str | None, dict, list[str]]:
    """Resolve only evidence carried by this invocation, never a session cache."""
    declared = declared_model(model)  # Host evidence never excuses an invalid declaration.
    attribution = {'source': 'unknown' if declared is None else 'caller_declared',
                   'declared_model': declared}
    notices = []
    try:
        report = _host_report(_request_meta(ctx) or {})
    except (ValueError, TypeError):
        notices.append('authoring_model_evidence_unavailable')
    else:
        if report is not None:
            attribution = {'source': 'host_reported', 'declared_model': declared, 'host_report': report}
            if declared is not None and not _names_reported_model(declared, report['model']):
                notices.append('authoring_model_conflict')
            return report['model'], attribution, notices
    if declared is None:
        notices.append('authoring_model_unknown')
    return declared, attribution, notices


def declared_client(agent_runtime: str | None) -> str | None:
    """The MCP client name as the host declared it, or ``None`` for none.

    The telemetry sentinel for a missing client never becomes a recorded
    client, and neither does the generic producer subtype a write falls
    back to; an unknown client is stored as null.
    """
    normalized = str(agent_runtime or '').strip()
    if not normalized or normalized == _UNKNOWN_RUNTIME:
        return None
    return normalized
