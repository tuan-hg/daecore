"""Daemon lifecycle primitives: graceful drain, shutdown coordination.

This subpackage owns the state machines that sit above the MCPServer HTTP
transport — pieces the explicit updater plugs into without reaching
into the server module's globals.
"""
