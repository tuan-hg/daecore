"""Hidden daemon entrypoint adapter."""
from __future__ import annotations


def cmd_serve(args):
    from daecore.daemon.serve import run_daemon

    return run_daemon(
        host=getattr(args, 'host', '127.0.0.1'),
        port=int(getattr(args, 'port', 7424)),
        pidfile=getattr(args, 'pidfile', None),
        allow_remote=bool(getattr(args, 'allow_remote', False)),
    )
