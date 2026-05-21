"""Tool sub-package — imports fire @mcp.tool() decorator side-effects."""
from daecore.server.tools import (
    admin,  # noqa: F401
    memory,  # noqa: F401
    recall,  # noqa: F401 — decorator side-effects
)
