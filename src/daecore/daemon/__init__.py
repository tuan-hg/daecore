"""Daemon lifecycle primitives: graceful drain, shutdown coordination.

This subpackage owns the state machines that sit above the MCPServer HTTP
transport — pieces the auto-update layer plugs into without reaching
into the server module's globals.
"""
