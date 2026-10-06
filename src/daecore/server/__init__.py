"""The Daecore MCP server: application, transports and serving lifetime."""

# The installed updater probes candidate runtimes through this name. Remove
# it once that updater uses daecore.server.application; new callers use the
# application module directly.
from daecore.server.application import mcp

__all__ = ['mcp']
