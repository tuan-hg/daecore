"""HTTP and stdio process entrypoints for the registered MCP application."""
from __future__ import annotations

import asyncio
import os
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path

from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.protocol import STAYS_OFF_NOTICE, TURNED_OFF_NOTICE
from daecore.server import boot as server_boot
from daecore.server import boot_profile
from daecore.server.application import create_application
from daecore.server.lifecycle import serving_lifetime


def run_stdio() -> None:
    """Serve MCP over stdio in this process, for the launcher's daemon-free `off` mode.

    Warm-up runs on its own thread, because a client waits only so long for the `initialize` handshake
    (Codex: 60 s). While Daecore is disabled this prints one line and returns.
    """
    from daecore.daemon.spawn_guard import (
        maintenance_artifact_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    maintenance = maintenance_artifact_spawn_refusal()
    if maintenance is not None:
        render_daemon_spawn_refusal(maintenance, bounded=True)
        return

    try:
        from daecore.enablement import sentinel_state_any
        project_root = Path(os.environ.get('CLAUDE_PROJECT_DIR') or os.getcwd())
        state = sentinel_state_any(project_root=project_root)
    except Exception as exc:  # noqa: BLE001 - a gate that cannot run fails closed
        # This server accepts writes, so a switch that cannot be read counts as off.
        stderr_note(f'daecore: {STAYS_OFF_NOTICE} ({exc}).', bounded=True)
        return
    if state != 'enabled':
        stderr_note(f"daecore: {TURNED_OFF_NOTICE if state == 'disabled' else STAYS_OFF_NOTICE}.", bounded=True)
        return

    import anyio

    from daecore.server.response_write import serve_stdio

    with serving_lifetime():
        server_boot.common_boot(start_lifecycle_services=False)
        anyio.run(serve_stdio, create_application())


def _server(config, session_end):
    """uvicorn's server, which enters ``session_end`` inside its own signal handling.

    On macOS and Linux that takes the stop signals over. uvicorn would wait for every open stream and then end the
    process, before memory is closed.
    """
    import uvicorn

    class Server(uvicorn.Server):
        @contextmanager
        def capture_signals(self):
            with super().capture_signals(), session_end or nullcontext():
                yield

    return Server(config)


async def serve_http(mcp, host: str, port: int, listener_failed: threading.Event,
                     certificate: str, private_key: bytes, sockets=None, session_end=None) -> None:
    """Report a lost listener to its lifetime owner without hiding the error.

    ``sockets`` holds listeners already bound, which spares a caller that needs its port in advance
    from racing for one. ``session_end`` is a context that hears the end of the user's session while this serves.
    """
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def report_failure(loop, context):
        if context.get('message') == 'Accept failed on a socket':
            try:
                owned = context['socket'].getsockname()[1] == port
            except (KeyError, AttributeError, IndexError, OSError, TypeError):
                owned = False
            if owned:
                # Windows' proactor closes this listener after reporting the
                # error. The daemon must drain itself: another process cannot
                # authenticate a dead listener to replace its lock owner.
                listener_failed.set()
        if previous is None:
            loop.default_exception_handler(context)
        else:
            previous(loop, context)

    loop.set_exception_handler(report_failure)
    try:
        from mcp.server.transport_security import TransportSecuritySettings

        from daecore.daemon.tls import server_config

        security = None
        if host in {'127.0.0.1', 'localhost', '::1'}:
            security = TransportSecuritySettings(
                enable_dns_rebinding_protection=True,
                allowed_hosts=['127.0.0.1:*', 'localhost:*', '[::1]:*'],
                allowed_origins=['https://127.0.0.1:*', 'https://localhost:*', 'https://[::1]:*'],
            )
        config = server_config(
            mcp.streamable_http_app(host=host, transport_security=security), host=host, port=port,
            certificate=certificate, private_key=private_key, log_level=mcp.settings.log_level.lower(),
        )
        await _server(config, session_end).serve(sockets=sockets)
    finally:
        loop.set_exception_handler(previous)


def run_http(
    host: str = '127.0.0.1', port: int = 7424, *, listener_failed: threading.Event,
    certificate: str, private_key: bytes, session_end=None,
) -> None:
    """Daemon entry: boot, then serve MCP over `streamable-http` on `host:port`.

    The CLI refuses a remote bind, and the attachment registry decides how long the daemon lives.
    """
    with serving_lifetime():
        failure = None
        try:
            server_boot.common_boot(start_lifecycle_services=True)
            import anyio

            with boot_profile.timed('application_build'):
                application = create_application()
            anyio.run(serve_http, application, host, port, listener_failed, certificate, private_key, None, session_end)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            from daecore.daemon.drain import get_controller

            try:
                get_controller().request_drain()
            except Exception as exc:
                if failure is None:
                    raise
                failure.add_note(f'Drain request also failed: {exc!r}')
