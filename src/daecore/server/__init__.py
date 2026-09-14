"""Daecore MCP application and process entrypoints."""
from daecore.server.application import mcp
from daecore.server.transport import run_http, run_stdio

__all__ = ['mcp', 'run_http', 'run_stdio']

if __name__ == '__main__':
    run_stdio()
