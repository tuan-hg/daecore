"""Hidden daemon entrypoint adapter."""
from __future__ import annotations


def cmd_serve(args):
    from daecore.daemon.serve import run_daemon

    port = getattr(args, 'port', None)
    if port is None:
        from daecore.daemon.process_control import settings_daemon_port
        from daecore.relay_support.identity import configured_daemon_port

        port = configured_daemon_port(settings_daemon_port)
    return run_daemon(
        host=getattr(args, 'host', '127.0.0.1'),
        port=int(port),
        pidfile=getattr(args, 'pidfile', None),
        allow_remote=bool(getattr(args, 'allow_remote', False)),
    )
