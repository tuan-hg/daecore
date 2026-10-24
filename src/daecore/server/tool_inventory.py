"""Public MCP tool inventory derived from the operation authority."""

from __future__ import annotations

import functools
from typing import Any


def _authority_tool_names() -> frozenset[str]:
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    return frozenset(MCP_ENTRYPOINT_OPERATION_TYPES)


PUBLIC_MCP_TOOL_NAMES = _authority_tool_names()

# Tools whose served schemas also meet both providers' strict tool mode: every
# property required, every object closed. Anthropic caps a request's strict
# schemas at 24 optional and 16 union-typed parameters. Inspect's optional
# reviewed-state guard uses the ordinary typed schema, keeping room for the
# write preconditions without changing token-or-null inputs. Every tool still
# validates its inputs on the server; this selection only shapes generation.
STRICT_MCP_TOOL_NAMES = frozenset({'recall', 'remember', 'supersede_memory', 'health'})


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
    'STRICT_MCP_TOOL_NAMES',
    'PUBLIC_MCP_TOOL_NAMES',
    'registered_mcp_tool_names',
    'require_public_mcp_tool_inventory',
    'write_audit_tools',
]
