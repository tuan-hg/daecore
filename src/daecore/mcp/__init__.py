"""MCP-side primitives: rate limiting, transport helpers.

Kept separate from `daecore.server` so the rate-limit logic is unit-
testable without spinning up MCPServer + Starlette.
"""
