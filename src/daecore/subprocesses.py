"""Small platform controls for non-interactive child processes."""
from __future__ import annotations

import subprocess
import sys


def no_window_kwargs() -> dict[str, int]:
    """Prevent a background child from allocating a Windows console window."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


__all__ = ["no_window_kwargs"]
