"""Only a Windows broker request can invoke the helper as a script."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore.relay_support import spawn_broker

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == spawn_broker._SPAWN_REQUEST_ARG:
        raise SystemExit(spawn_broker._run_daemon_spawn_broker(Path(sys.argv[2])))
    raise SystemExit("Run daecore setup to refresh this connection, then reconnect the agent.")
