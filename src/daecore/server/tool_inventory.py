"""Public MCP tool inventory derived from the operation authority."""

from __future__ import annotations

import functools
from typing import Any


def _authority_tool_names() -> frozenset[str]:
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    return frozenset(MCP_ENTRYPOINT_OPERATION_TYPES)


PUBLIC_MCP_TOOL_NAMES = _authority_tool_names()

# The served schema leaves null out of an argument whose null only means "not
# given": an omitted argument says that, and some hosts mishandle nullable
# unions. An argument whose null means something of its own, such as "nothing
# names the model", carries this mark, which keeps its null and is never
# served itself. A null an argument's type accepted before is still accepted;
# only the served schema stops offering it.
KEEP_NULL = {'x-daecore-keep-null': True}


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


@functools.cache
def write_audit_tools() -> frozenset[str]:
    """The public tools whose operations mutate memory.

    A call to one of them is audited as `write_audit` and runs through the
    memory-mutation path; every other tool's call is a `read_audit` row, so
    a session's Daecore use can be counted on both sides from one plaintext
    log. Derived from the operation registry, the one owner of which
    entrypoints mutate, so a new mutating tool needs no second list; a test
    pins the expected set. Resolved once, on first use; rendering and the
    tool guard share it.
    """
    from daecore.operations.registry import (
        MCP_ENTRYPOINT_OPERATION_TYPES,
        OPERATION_REGISTRY,
    )

    return frozenset(
        name
        for name, operation_type in MCP_ENTRYPOINT_OPERATION_TYPES.items()
        if any(
            claim.effect.value != 'observe'
            for claim in OPERATION_REGISTRY[operation_type].authorities
        )
    )


__all__ = [
    'KEEP_NULL',
    'PUBLIC_MCP_TOOL_NAMES',
    'registered_mcp_tool_names',
    'require_public_mcp_tool_inventory',
    'write_audit_tools',
]
