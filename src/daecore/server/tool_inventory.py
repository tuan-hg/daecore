"""Public MCP tool inventory derived from the operation authority."""

from __future__ import annotations

from typing import Any


def _authority_tool_names() -> frozenset[str]:
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    return frozenset(MCP_ENTRYPOINT_OPERATION_TYPES)


PUBLIC_MCP_TOOL_NAMES = _authority_tool_names()


def registered_mcp_tool_names(server: Any) -> frozenset[str]:
    """Read the live SDK registry across the production and test seams."""
    manager = getattr(server, '_tool_manager', None)
    list_tools = getattr(manager, 'list_tools', None)
    if callable(list_tools):
        names = tuple(str(tool.name) for tool in list_tools())
        if len(names) != len(set(names)):
            raise RuntimeError('MCPServer tool registry contains duplicate names')
        return frozenset(names)
    direct = getattr(server, '_tools', None)
    if isinstance(direct, list | tuple | set | frozenset):
        names = tuple(str(name) for name in direct)
        if len(names) != len(set(names)):
            raise RuntimeError('MCPServer tool registry contains duplicate names')
        return frozenset(names)
    raise RuntimeError('MCPServer tool registry is unavailable')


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
