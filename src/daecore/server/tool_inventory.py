"""Public MCP tool inventory derived from the operation authority."""

from __future__ import annotations

from typing import Any


def _authority_tool_names() -> frozenset[str]:
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    return frozenset(MCP_ENTRYPOINT_OPERATION_TYPES)


PUBLIC_MCP_TOOL_NAMES = _authority_tool_names()


def registered_mcp_tool_names(server: Any) -> frozenset[str]:
    """Read the pinned SDK's registry at application construction."""
    names = tuple(str(tool.name) for tool in server._tool_manager.list_tools())
    if len(names) != len(set(names)):
        raise RuntimeError('MCPServer tool registry contains duplicate names')
    return frozenset(names)


def require_public_mcp_tool_inventory(server: Any) -> frozenset[str]:
    """Fail construction when registration, operations, and guidance disagree."""
    registered = registered_mcp_tool_names(server)
    if registered != PUBLIC_MCP_TOOL_NAMES:
        raise RuntimeError(
            'registered MCP tools differ from the operation authority '
            f'(missing={sorted(PUBLIC_MCP_TOOL_NAMES - registered)}, '
            f'dangling={sorted(registered - PUBLIC_MCP_TOOL_NAMES)})'
        )
    return registered


__all__ = [
    'PUBLIC_MCP_TOOL_NAMES',
    'registered_mcp_tool_names',
    'require_public_mcp_tool_inventory',
]
