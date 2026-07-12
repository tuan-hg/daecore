"""Source-checkout entry point for the packaged MCP launcher."""
from __future__ import annotations

import sys
from pathlib import Path


def _main() -> None:
    src_root = Path(__file__).resolve().parents[1] / 'src'
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    from daecore.scripts.mcp_launcher import run_source_entrypoint

    run_source_entrypoint(Path(__file__).resolve())


if __name__ == "__main__":
    _main()
