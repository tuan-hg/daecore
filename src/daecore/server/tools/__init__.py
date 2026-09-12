"""Tool sub-package — imports fire @mcp.tool(structured_output=False) decorator side-effects."""
from daecore.server.tools import (
    admin,  # noqa: F401
    correction,  # noqa: F401 — decorator side-effects
    inspect,  # noqa: F401 — decorator side-effects
    memory,  # noqa: F401
    recall,  # noqa: F401 — decorator side-effects
)
