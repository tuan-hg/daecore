"""HTTP and stdio process entrypoints for the registered MCP application."""
from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

from daecore.agent_use.features import AgentFeatures
from daecore.classifier.installation import installed
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.protocol import STAYS_OFF_NOTICE, TURNED_OFF_NOTICE
from daecore.server import boot as server_boot
from daecore.server import boot_profile
from daecore.server.application import create_application
from daecore.server.lifecycle import serving_lifetime


def run_stdio() -> None:
    """Serve MCP over stdio in this process, for the launcher's daemon-free `off` mode.

    The MCP `initialize` handshake must complete within the client's
    `startup_timeout_sec` (Codex: 60s). Warmup loads ONNX models and may
    rebuild the index — easily >60s on Windows cold start. Runs it in a
    daemon thread so the handshake is unblocked; tool calls that land
    during warmup wait on `_singleton_lock` instead of on stdio.

    Durable lifecycle gate: if `daecore disable` has been called,
    exit 0 silently with one stderr line. The MCP client surfaces the
    clean disconnect rather than blocking on a half-warm server. An
    UNREADABLE sentinel refuses the same way (fail closed): this server
    admits mutation traffic, so a fence that cannot be ruled out must not
    be served through.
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
        # A gate that cannot run is the same ambiguity as an unreadable
        # sentinel: fail CLOSED. This server admits remember/supersede
        # traffic and entry-path forget sweeps, so it must not start against
        # a workspace whose fence cannot be ruled out.
        stderr_note(f'daecore: {STAYS_OFF_NOTICE} ({exc}).', bounded=True)
        return
    if state != 'enabled':
        stderr_note(f"daecore: {TURNED_OFF_NOTICE if state == 'disabled' else STAYS_OFF_NOTICE}.", bounded=True)
        return

    import anyio

    from daecore.server.response_write import serve_stdio

    with serving_lifetime():
        server_boot.common_boot(start_lifecycle_services=False)
        anyio.run(serve_stdio, agent_application())


def agent_application():
    """The MCP application for this installation's features."""
    return create_application(AgentFeatures(classifier_installed=installed()))


async def serve_http(mcp, host: str, port: int, listener_failed: threading.Event,
                     certificate: str, private_key: bytes, sockets=None) -> None:
    """Report a lost listener to its lifetime owner without hiding the error.

    ``sockets`` holds listeners already bound, which spares a caller that needs its port in advance
    from racing for one.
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
        import uvicorn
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
        await uvicorn.Server(config).serve(sockets=sockets)
    finally:
        loop.set_exception_handler(previous)


def run_http(
    host: str = '127.0.0.1', port: int = 7424, *, listener_failed: threading.Event,
    certificate: str, private_key: bytes,
) -> None:
    """Daemon entry: serve MCP over `streamable-http` on `host:port`.

    Pairs with `cmd_serve` (CLI) and the auto-spawn launcher. Localhost
    bind is enforced by the CLI; this function passes the endpoint to
    MCPServer and starts the transport. Lifetime is owned by the daemon's
    attachment registry: public requests and attachment leases hold the
    process open, and the final detach drives shutdown through the drain
    machinery.
    """
    with serving_lifetime():
        failure = None
        try:
            server_boot.common_boot(start_lifecycle_services=True)
            import anyio

            with boot_profile.timed('application_build'):
                application = agent_application()
            anyio.run(serve_http, application, host, port, listener_failed, certificate, private_key)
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
