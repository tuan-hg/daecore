"""Request fixtures using the pinned SDK's actual connection and session types."""
from mcp.server.connection import Connection
from mcp.server.context import ServerRequestContext
from mcp.server.mcpserver import Context
from mcp.server.session import ServerSession
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS


def request_context(name='test-host', *, version='2025-06-18', meta=None, connection=None):
    if connection is None:
        envelope = Connection.from_envelope(version, {'name': name, 'version': '1'}, {})
        if version in HANDSHAKE_PROTOCOL_VERSIONS:
            connection = Connection.for_loop(envelope.outbound, protocol_version_hint=version)
            connection.client_params = envelope.client_params
        else:
            connection = envelope
    session = ServerSession(None, connection)
    request = ServerRequestContext(session=session, lifespan_context=None, protocol_version=version,
                                   method='tools/call', meta=dict(meta or {}))
    return Context(request_context=request), connection
