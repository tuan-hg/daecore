"""JSON-RPC frames on the host's stdio pipe: reading, stamping and writing them."""
from __future__ import annotations

import json
import threading
import uuid

from daecore.relay_support import identity, protocol, startup

#: JSON-RPC error code for a request the process at the daemon address can
#: never serve (it answers no ``server/discover``). Distinct from retry-me
#: (-32000): the condition clears only by an operator action, never by itself.
_UNSERVICEABLE_ERROR_CODE = -32001

_SUBSCRIPTION_META_KEY = "io.modelcontextprotocol/subscriptionId"


# One connection episode per host<->relay attachment. Minted at import (the
# relay process IS the attachment), survives daemon swaps, dies with the
# relay. Stamped as ``params._meta['daecore/episode']`` so the daemon can
# attribute telemetry and rate limiting to one stable logical session
# instead of the SDK's per-request session proxy. Stdlib uuid only.
_EPISODE = str(uuid.uuid4())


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


def _cancelled_request(frame: dict):
    """The request a host's cancellation names, or ``None`` for any other frame."""
    if _frame_method(frame) != "notifications/cancelled" or not _is_notification(frame):
        return None
    params = frame.get("params")
    return params.get("requestId") if isinstance(params, dict) else None


def _retry_me_error(request_id, message: str | None = None) -> dict:
    """A JSON-RPC error telling the host to retry a write that a daemon swap
    left unconfirmed, or to enable an installation deliberately disabled.
    ``message`` names a more specific cause when the caller knows one; a
    disabled installation always wins."""
    if startup.native_lifecycle_state() == "disabled":
        message = f"{protocol.TURNED_OFF_NOTICE}."
    elif message is None:
        message = "Daecore did not answer in time, so this call may not have run; retry it."
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": -32000, "message": message},
    }


def _unserviceable_error(request_id, reason: str) -> dict:
    """A JSON-RPC error for a request the process at the daemon address can
    never serve. ``reason`` says what it answered instead of a discover
    result; the message names the operator action, because unlike retry-me
    nothing clears the condition on its own."""
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": _UNSERVICEABLE_ERROR_CODE,
            "message": (
                f"The program on Daecore's port is not a Daecore this connection can use (it {reason}); "
                "stop it, then run `daecore restart`."
            ),
        },
    }


def _list_changed_notification(subscription=None) -> dict:
    """Nudge the host to re-list tools after a daemon swap (the new daemon may
    expose a different surface). A modern host hears it on the stream it opened."""
    frame = {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}
    if subscription is not None:
        frame["params"] = {"_meta": {_SUBSCRIPTION_META_KEY: subscription}}
    return frame


def _subscription_acknowledged(subscription, honored: dict) -> dict:
    """Open a stream: the first message on it, naming what the relay will deliver."""
    return {
        "jsonrpc": "2.0",
        "method": "notifications/subscriptions/acknowledged",
        "params": {"_meta": {_SUBSCRIPTION_META_KEY: subscription}, "notifications": honored},
    }


# The pump and the conversation worker's tool announcement share the host pipe.
_WRITE_LOCK = threading.Lock()


def _write_frame(out, frame: dict) -> None:
    """Write one JSON-RPC frame to the host over stdio (newline-delimited JSON,
    the MCP stdio transport framing)."""
    with _WRITE_LOCK:
        out.write(json.dumps(frame) + "\n")
        out.flush()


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


def _relay_frames(in_stream):
    """Read one valid object frame at a time, skipping the existing malformed inputs."""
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
        yield frame
