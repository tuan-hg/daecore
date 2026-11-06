"""Attach to a daemon through ``server/discover`` and answer the host's handshake from it."""
from __future__ import annotations

from daecore.relay_support import http_transport, identity, jsonrpc, protocol, relay_state

# The version answered to a host whose initialize named none: the newest
# protocol that has an initialize handshake.
# The host-facing handshake is answered locally: the daemon speaks the
# sessionless protocol and has no initialize to forward.
_MCP_PROTOCOL_VERSION = "2025-11-25"

_DISCOVER_ID_PREFIX = "daecore-relay-discover-"

_UNAVAILABLE_INSTRUCTIONS = (
    "Daecore was unavailable when this session started; its tools appear once "
    "it is reachable. Reconnecting the Daecore MCP server (/mcp in Claude Code) "
    "loads its full guidance."
)


def _answer_locally(state, request_id, result: dict) -> None:
    """Answer a request in the daemon's place: a relay-authored settle."""
    state.settle(request_id)
    state.write({"jsonrpc": "2.0", "id": request_id, "result": result})


def _open_subscription(frame: dict, state) -> None:
    """Hold a modern host's ``subscriptions/listen`` open here, where the swap nudge starts.

    The daemon never sees it, because a held stream would keep it from going
    idle or draining. The request stays pending without an answer or a sender
    slot until the host cancels it or the pipe closes.
    """
    request_id = jsonrpc._frame_id(frame)
    params = frame.get("params")
    wanted = params.get("notifications") if isinstance(params, dict) else None
    honored = {}
    if isinstance(wanted, dict) and wanted.get("toolsListChanged") is True:
        honored["toolsListChanged"] = True
        state.tool_subscriptions.add(request_id)
    state.write(jsonrpc._subscription_acknowledged(request_id, honored))


def _for_host(frame: dict, response: dict) -> dict:
    """The daemon's answer as the host reads it: discovery gains the relay's own tool refresh."""
    if jsonrpc._frame_method(frame) != "server/discover":
        return response
    result = response.get("result")
    capabilities = result.get("capabilities") if isinstance(result, dict) else None
    tools = capabilities.get("tools") if isinstance(capabilities, dict) else None
    if not isinstance(tools, dict):
        return response
    capabilities = {**capabilities, "tools": {**tools, "listChanged": True}}
    return {**response, "result": {**result, "capabilities": capabilities}}


def _settle_unavailable(state, frame: dict) -> None:
    """Settle a frame while the daemon is disabled, unreachable, or mid-update.

    Hosts such as Claude Code do not retry a failed handshake, so the
    installation's own endpoint accepts ``initialize`` locally without tools
    and the session awaits them until the conversation worker announces them.
    An explicit endpoint has no worker that could, so its handshake is told to
    retry like every other request. The relay owns ``ping``.
    """
    request_id = jsonrpc._frame_id(frame)
    if request_id is None:
        return
    method = jsonrpc._frame_method(frame)
    if method == "initialize" and state.installation_endpoint:
        _answer_locally(state, request_id, _initialize_result_from_discover(
            {"instructions": _UNAVAILABLE_INSTRUCTIONS}, frame,
        ))
        # Set only once the answer is written: the worker's announcement must
        # never reach the host ahead of its handshake.
        state.awaiting_tools = True
    elif method == "ping":
        _answer_locally(state, request_id, {})
    else:
        state.settle(request_id)
        state.write(jsonrpc._retry_me_error(request_id))


def _discovery_answers(frames, request_id):
    """Collect discovery replies without letting unrelated frames replace them."""
    result = error = uncorrelated = None
    for response in frames:
        if not isinstance(response, dict):
            continue
        if protocol.is_unauthenticated_refusal(response):
            error = response.get("error")
            continue
        if jsonrpc._frame_id(response) == request_id:
            if isinstance(response.get("result"), dict):
                result = response["result"]
            elif isinstance(response.get("error"), dict):
                error = response["error"]
        elif jsonrpc._frame_id(response) is None and isinstance(response.get("error"), dict):
            uncorrelated = response["error"]
    return result, error, uncorrelated


def _discover(state, connection, *, timeout) -> relay_state.DaemonConnection:
    """Ask the daemon ``server/discover`` and return the connection it establishes.

    The result is the capability cache the host-facing ``initialize`` answer
    is synthesized from. The probe classifies what answered, and the returned
    connection holds exactly one of ``discover``, ``unserviceable``,
    ``discover_error``:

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
      JSON-RPC): ``http_transport._DaemonUnreachable`` with the caller's frame never sent,
      so the recovery path waits for or starts the daemon and re-attaches.
      ``http_transport._DaemonUnreachable`` from the transport propagates the same way.
    """
    url = state.endpoint.url
    frame = {
        "jsonrpc": "2.0",
        "id": f"{_DISCOVER_ID_PREFIX}{connection.probes}",
        "method": "server/discover",
        "params": {},
    }
    relay_state._stamp_daemon_meta(frame, state)
    jsonrpc._stamp_transport_meta(frame)

    def attached(generation, **answer):
        # A capability cache belongs to the attachment that produced it, so
        # nothing the previous daemon said carries over.
        return relay_state.DaemonConnection(generation, True, probes=connection.probes + 1, **answer)

    try:
        generation = identity._daemon_generation_from_pidfile(url)
        kwargs = {'generation': generation} if generation is not None else {}
        frames = http_transport.post_jsonrpc(url, frame, timeout=timeout, **kwargs)
        if identity._daemon_generation_from_pidfile(url) != generation:
            raise http_transport._DaemonUnreachable('daemon changed during discovery', never_sent=True)
    except http_transport._EndpointChanged:
        return attached(connection.generation, unserviceable="answered server/discover with a bodyless HTTP 404")
    result, error, uncorrelated = _discovery_answers(frames, frame["id"])
    if result is not None:
        return attached(generation, discover=result)
    if isinstance(error, dict) and error.get("code") == -32601:
        return attached(generation, unserviceable="answered server/discover with method-not-found")
    if isinstance(error, dict):
        return attached(generation, discover_error=error)
    if uncorrelated is not None:
        return attached(generation, unserviceable=(
            "answered server/discover with an uncorrelated error "
            f"({uncorrelated.get('message')!r})"
        ))
    raise http_transport._DaemonUnreachable("server/discover drew no answer", never_sent=True)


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


def _preflight_attach(frame, state) -> None:
    """Share discovery, then use only the cache for the currently observed daemon."""
    with state.locked():
        attempt = state.attempt(frame)
        if attempt is None:
            return
        state.notice_generation(identity._daemon_generation_from_pidfile(state.endpoint.url))
        connection = state.connection
        needs_probe = not connection.attached or (
            jsonrpc._frame_method(frame) == 'initialize' and connection.discover is None
        )
    if needs_probe:
        state.refresh(lambda current, timeout: _discover(state, current, timeout=timeout), attempt)


def _answer_initialize(frame: dict, state) -> bool:
    """Answer the host's handshake with the discovered surface or its typed refusal."""
    rid = jsonrpc._frame_id(frame)
    state.settle(rid)
    discover = state.connection.discover
    if discover is None:
        # Relay the daemon's own refusal instead of fabricating a result or
        # replacing its cause with a generic retry instruction.
        error = state.connection.discover_error
        if isinstance(error, dict):
            state.write({"jsonrpc": "2.0", "id": rid, "error": dict(error)})
        else:
            state.write(jsonrpc._retry_me_error(rid))
        return isinstance(error, dict)
    state.write({
        "jsonrpc": "2.0", "id": rid,
        "result": _initialize_result_from_discover(discover, frame),
    })
    return True
