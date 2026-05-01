"""Brand identifier constants.

Single source of truth for the package name, display name, sentinel keys,
env-var prefix, hook filename prefix, and runtime directory name. Every
other module derives identifiers from here so a future rename (or a fork)
flips one file instead of grepping the codebase.

Forward names are derived from the package distribution metadata when
available, with a source-tree fallback.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import distribution as _distribution

try:
    _PKG = _distribution(__package__).metadata["Name"].lower()
except (PackageNotFoundError, KeyError):
    _PKG = "daecore"

PACKAGE_NAME: str = _PKG
DISPLAY_NAME: str = _PKG.capitalize()
ENV_PREFIX: str = _PKG.upper() + "_"
HOOK_PREFIX: str = _PKG
RUNTIME_DIR_NAME: str = "." + _PKG
SENTINEL_FIELD: str = f"_{_PKG}_owned"
SENTINEL_VALUE: str = f"claude.mcp.{_PKG}@1"
MCP_SERVER_NAME: str = _PKG

__all__ = [
    "PACKAGE_NAME",
    "DISPLAY_NAME",
    "ENV_PREFIX",
    "HOOK_PREFIX",
    "RUNTIME_DIR_NAME",
    "SENTINEL_FIELD",
    "SENTINEL_VALUE",
    "MCP_SERVER_NAME",
]
