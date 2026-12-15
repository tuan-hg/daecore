"""HTTP headers and response parsing for the installed service check."""
from __future__ import annotations

import json

from daecore.relay_support import protocol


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


def parse_response_body(body: str, content_type: str) -> list[dict]:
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


def header_value_safe(value: str) -> bool:
    """True when a host-controlled string can ride an HTTP header unmangled.

    ``http.client`` rejects CR/LF in a header value with ``ValueError``
    (header-injection guard) and encodes values latin-1 (``UnicodeEncodeError``
    above U+00FF); neither is in the transport's except-contract, so unsafe
    values must never reach ``urlopen``. Printable ASCII covers every
    legitimate tool/prompt name and resource URI.
    """
    return all(31 < ord(ch) < 127 for ch in value)


def daemon_headers(payload: dict) -> dict:
    """Include the method and safe name header required by the sessionless MCP endpoint."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": protocol._DAEMON_MCP_PROTOCOL_VERSION,
    }
    method = payload.get("method")
    if isinstance(method, str) and method and header_value_safe(method):
        headers["Mcp-Method"] = method
    params = payload.get("params")
    name_key = _NAME_BEARING_METHODS.get(method) if isinstance(method, str) else None
    name = params.get(name_key) if name_key and isinstance(params, dict) else None
    if isinstance(name, str) and name and header_value_safe(name):
        headers["Mcp-Name"] = name
    return headers
