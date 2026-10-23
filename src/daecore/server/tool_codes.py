"""Wire codes of MCP tool refusals, and the exit status of a timeout hard exit.

The request screen, the content gates, the execution runtime and the call audit all name these codes, so they
live below all four. The maintenance code is shared with the standalone relay
in ``relay_support.protocol``.
"""
from __future__ import annotations

MCP_TOOL_TIMEOUT_ERROR_CODE = -32030
MCP_TOOL_BUSY_ERROR_CODE = -32031
MCP_TOOL_CONFIG_ERROR_CODE = -32032
MCP_TOOL_STORE_LOCKED_ERROR_CODE = -32033
MCP_TOOL_OPERATION_REFUSED_ERROR_CODE = -32036
MCP_TOOL_WARMING_ERROR_CODE = -32037
MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE = -32038
MCP_TOOL_ACCELERATOR_ERROR_CODE = -32039
MCP_TOOL_LOCK_FAULT_ERROR_CODE = -32040
MCP_TOOL_TIMEOUT_HARD_EXIT_CODE = 124

__all__ = [
    'MCP_TOOL_ACCELERATOR_ERROR_CODE',
    'MCP_TOOL_BUSY_ERROR_CODE',
    'MCP_TOOL_CONFIG_ERROR_CODE',
    'MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE',
    'MCP_TOOL_LOCK_FAULT_ERROR_CODE',
    'MCP_TOOL_OPERATION_REFUSED_ERROR_CODE',
    'MCP_TOOL_STORE_LOCKED_ERROR_CODE',
    'MCP_TOOL_TIMEOUT_ERROR_CODE',
    'MCP_TOOL_TIMEOUT_HARD_EXIT_CODE',
    'MCP_TOOL_WARMING_ERROR_CODE',
]
