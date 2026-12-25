"""Hidden daemon entrypoint adapter."""
from __future__ import annotations

import os


def cmd_serve(args):
    from daecore.daemon_process.serve import run_daemon

    port = getattr(args, 'port', None)
    if port is None and os.environ.get('DAECORE_DAEMON_PORT', '').strip():
        from daecore.relay_support.identity import configured_daemon_port

        port = configured_daemon_port()
    return run_daemon(
        host=getattr(args, 'host', '127.0.0.1'),
        port=int(port) if port is not None else None,
        pidfile=getattr(args, 'pidfile', None),
        allow_remote=bool(getattr(args, 'allow_remote', False)),
    )
