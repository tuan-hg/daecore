"""Backward-compatible alias for `daecore_mcp_launcher.py`."""
from __future__ import annotations

import runpy
from pathlib import Path


runpy.run_path(
    str(Path(__file__).with_name("daecore_mcp_launcher.py")),
    run_name="__main__",
)
